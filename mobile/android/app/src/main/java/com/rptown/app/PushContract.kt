package com.rptown.app

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.ComponentName
import android.content.Context
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.PowerManager
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import android.util.Log
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.net.URI
import java.net.URLDecoder
import java.net.URLEncoder
import java.nio.charset.StandardCharsets
import java.security.KeyStore
import java.util.concurrent.CopyOnWriteArraySet
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

object PushContract {
    const val PLUGIN_NAME = "CompanionPush"
    const val CHANNEL_KEEPALIVE_ID = "channel_keepalive"
    const val CHANNEL_CHAT_ID = "channel_chat"
    const val CHANNEL_TOWN_EVENTS_ID = "channel_town_events"

    const val NOTIF_ID_KEEPALIVE = 1001
    const val NOTIF_ID_CHAT_BASE = 2000
    const val NOTIF_ID_TOWN_EVENT_BASE = 72_000

    const val HEARTBEAT_INTERVAL_MS = 35_000L
    const val HEARTBEAT_PONG_TIMEOUT_MS = 15_000L

    const val WS_STATE_CONNECTED = "connected"
    const val WS_STATE_CONNECTING = "connecting"
    const val WS_STATE_RECONNECTING = "reconnecting"
    const val WS_STATE_DISCONNECTED = "disconnected"
    const val WS_STATE_UNAVAILABLE = "unavailable"

    const val FGS_TYPE_REMOTE_MESSAGING = "remoteMessaging"
    const val FGS_TYPE_BIT_REMOTE_MESSAGING = 0x200

    const val EXTRA_DEEP_LINK_URL = "com.rptown.app.extra.DEEP_LINK_URL"
    const val EXTRA_DEEP_LINK_PATH = "com.rptown.app.extra.DEEP_LINK_PATH"
    const val EXTRA_CHARACTER_ID = "com.rptown.app.extra.CHARACTER_ID"
}

data class DeepLinkPayload(
    val url: String,
    val path: String,
    val characterId: String?
)

data class IncomingPushMessage(
    val msgId: String,
    val characterId: String?,
    val characterName: String,
    val body: String
)

data class IncomingTownEventPush(
    val msgId: String,
    val eventType: String,
    val title: String,
    val body: String,
    val characterId: String?,
    val deepLinkPath: String?
)

data class PersistedPushConfig(
    val serverUrl: String,
    val token: String,
    val autoStartEnabled: Boolean
)

data class PushRuntimeSnapshot(
    val serviceRunning: Boolean = false,
    val wsState: String = PushContract.WS_STATE_DISCONNECTED,
    val serverUrl: String? = null,
    val lastHeartbeatAtMs: Long? = null,
    val lastAckMsgId: String? = null,
    val lastAckAtMs: Long? = null,
    val lastError: String? = null
)

/**
 * Pure JVM-testable protocol helpers aligned 1:1 with `frontend/src/lib/nativePush.ts`,
 * `backend/app/api/map.py` (`/api/ws?client=android_apk`), and `backend/app/proactive/dispatcher.py`.
 */
object PushProtocol {
    private val PURE_HEX_RE = Regex("^[0-9a-fA-F]{32,}$")
    private val BASE64URL_RE = Regex("^[A-Za-z0-9_-]{16,}$")

    fun normalizeServerUrl(raw: String?): String? {
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty() || trimmed.any { it.isWhitespace() }) return null
        return try {
            val uri = URI(trimmed)
            val scheme = uri.scheme?.lowercase() ?: return null
            if (scheme != "http" && scheme != "https") return null
            val host = uri.host?.takeIf { it.isNotBlank() } ?: return null
            if (uri.rawUserInfo != null) return null
            val portPart = if (uri.port != -1) ":${uri.port}" else ""
            val cleanPath = (uri.rawPath ?: "").trimEnd('/')
            "$scheme://$host$portPart$cleanPath"
        } catch (_: Exception) {
            null
        }
    }

    fun buildWsUrl(normalizedServerUrl: String): String {
        val wsBase = when {
            normalizedServerUrl.startsWith("https://", ignoreCase = true) ->
                "wss://" + normalizedServerUrl.substring("https://".length)
            normalizedServerUrl.startsWith("http://", ignoreCase = true) ->
                "ws://" + normalizedServerUrl.substring("http://".length)
            else -> normalizedServerUrl
        }.trimEnd('/')
        return "$wsBase/api/ws?client=android_apk"
    }

    fun isValidBase64UrlToken(token: String?): Boolean {
        val trimmed = token?.trim().orEmpty()
        if (trimmed.isEmpty() || PURE_HEX_RE.matches(trimmed)) return false
        return BASE64URL_RE.matches(trimmed)
    }

    fun maskTokenTail(token: String?): String {
        val trimmed = token?.trim().orEmpty()
        if (trimmed.isEmpty()) return "none"
        return if (trimmed.length <= 4) "••••" else "••••${trimmed.takeLast(4)}"
    }

    fun encodePathSegment(segment: String): String {
        return URLEncoder.encode(segment, StandardCharsets.UTF_8.name())
            .replace("+", "%20")
            .replace("%7E", "~")
    }

    fun buildChatDeepLink(characterId: String?): DeepLinkPayload {
        val cleanId = characterId?.trim()?.takeIf { it.isNotEmpty() && it != "." && it != ".." }
        return if (cleanId != null) {
            val encoded = encodePathSegment(cleanId)
            DeepLinkPayload(
                url = "rptown://phone/$encoded",
                path = "/phone/$encoded",
                characterId = cleanId
            )
        } else {
            DeepLinkPayload(
                url = "rptown://phone",
                path = "/phone",
                characterId = null
            )
        }
    }

    fun parseDeepLink(rawUrlOrPath: String?): DeepLinkPayload? {
        val trimmed = rawUrlOrPath?.trim().orEmpty()
        if (trimmed.isEmpty()) return null

        var rawQuery: String? = null
        val rawPath: String = if (trimmed.startsWith("/")) {
            if (trimmed.startsWith("//")) return null
            val fragmentless = trimmed.substringBefore('#')
            val qIdx = fragmentless.indexOf('?')
            if (qIdx >= 0) rawQuery = fragmentless.substring(qIdx + 1)
            if (qIdx >= 0) fragmentless.substring(0, qIdx) else fragmentless
        } else {
            try {
                val uri = URI(trimmed)
                rawQuery = uri.rawQuery
                when (uri.scheme?.lowercase()) {
                    "rptown" -> {
                        val host = (uri.host ?: "").trim('/')
                        val rest = (uri.rawPath ?: "").trimStart('/')
                        if (host == "phone" || host == "room" || host == "keep-alive" ||
                            host == "town" || host == "schedule"
                        ) {
                            if (rest.isNotEmpty()) "/$host/$rest" else "/$host"
                        } else {
                            if (host.isNotEmpty() && (rest == "schedule" || rest.startsWith("schedule/"))) {
                                return null
                            }
                            if (rest.isNotEmpty()) "/$rest" else ""
                        }
                    }
                    "https", "http" -> uri.rawPath ?: ""
                    else -> return null
                }
            } catch (_: Exception) {
                return null
            }
        }

        val collapsed = rawPath.replace(Regex("/{2,}"), "/").trimEnd('/')
        val normalized = if (collapsed.isEmpty()) "/" else collapsed
        val segments = normalized.split('/').filter { it.isNotEmpty() }
        if (segments.isEmpty()) return null

        for (seg in segments) {
            val decoded = safeUrlDecode(seg)
            if (seg == "." || seg == ".." || decoded == "." || decoded == ".." || decoded.contains('/') || decoded.contains('\\')) {
                return null
            }
        }

        if (segments[0] == "schedule") {
            if (segments.size != 1) return null
            val query = parseScheduleQuery(rawQuery) ?: return null
            val schedulePath = buildString {
                append("/schedule")
                val params = mutableListOf<String>()
                query.tab?.let { params += "tab=${encodePathSegment(it)}" }
                query.characterId?.let { params += "char=${encodePathSegment(it)}" }
                if (params.isNotEmpty()) append("?").append(params.joinToString("&"))
            }
            return DeepLinkPayload(
                url = "rptown://schedule${schedulePath.removePrefix("/schedule")}",
                path = schedulePath,
                characterId = query.characterId
            )
        }

        val validatedPath: String = when (segments[0]) {
            "phone" -> when (segments.size) {
                1 -> "/phone"
                2 -> "/phone/${segments[1]}"
                else -> return null
            }
            "room" -> if (segments.size == 2) "/room/${segments[1]}" else return null
            "keep-alive" -> if (segments.size == 1) "/keep-alive" else return null
            else -> return null
        }

        val charId = if (validatedPath.startsWith("/phone/")) {
            safeUrlDecode(validatedPath.removePrefix("/phone/")).takeIf { it.isNotEmpty() }
        } else {
            null
        }
        val canonicalUrl = if (trimmed.startsWith("rptown://", ignoreCase = true) ||
            trimmed.startsWith("https://", ignoreCase = true) ||
            trimmed.startsWith("http://", ignoreCase = true)
        ) {
            trimmed
        } else {
            "rptown://${validatedPath.removePrefix("/")}"
        }

        return DeepLinkPayload(
            url = canonicalUrl,
            path = validatedPath,
            characterId = charId
        )
    }

    fun extractPushMessage(rawText: String): IncomingPushMessage? {
        return try {
            val root = JSONObject(rawText)
            if (root.optString("type", "") != "proactive.push") return null
            val payload = root.optJSONObject("payload")

            val msgId = optNonBlankString(root, "msg_id")
                ?: optNonBlankString(payload, "msg_id")
                ?: optNonBlankString(root, "message_id")
                ?: optNonBlankString(payload, "message_id")
                ?: optNonBlankString(root, "record_id")
                ?: optNonBlankString(payload, "record_id")
                ?: return null

            val characterId = optNonBlankString(root, "character_id")
                ?: optNonBlankString(payload, "character_id")

            val characterName = optNonBlankString(root, "character_name")
                ?: optNonBlankString(payload, "character_name")
                ?: "潮汐小镇"

            val body = optNonBlankString(root, "body")
                ?: optNonBlankString(payload, "body")
                ?: optNonBlankString(root, "content")
                ?: optNonBlankString(payload, "content")
                ?: "发来了一条新消息"

            IncomingPushMessage(
                msgId = msgId,
                characterId = characterId,
                characterName = characterName,
                body = body
            )
        } catch (_: Exception) {
            null
        }
    }

    fun extractTownEventPush(rawText: String): IncomingTownEventPush? {
        return try {
            val root = JSONObject(rawText)
            if (root.optString("type", "") != "town.event_push") return null
            val payload = root.optJSONObject("payload")
            val msgId = optNonBlankString(root, "msg_id")
                ?: optNonBlankString(payload, "msg_id")
                ?: return null

            IncomingTownEventPush(
                msgId = msgId,
                eventType = optNonBlankString(root, "event_type")
                    ?: optNonBlankString(payload, "event_type")
                    ?: "",
                title = optNonBlankString(root, "title")
                    ?: optNonBlankString(payload, "title")
                    ?: "潮汐小镇动态",
                body = optNonBlankString(root, "body")
                    ?: optNonBlankString(payload, "body")
                    ?: "小镇有新动态",
                characterId = optNonBlankString(root, "character_id")
                    ?: optNonBlankString(payload, "character_id"),
                deepLinkPath = optNonBlankString(root, "deep_link_path")
                    ?: optNonBlankString(payload, "deep_link_path")
            )
        } catch (_: Exception) {
            null
        }
    }

    fun resolveTownEventDeepLink(deepLinkPath: String?, characterId: String?): DeepLinkPayload {
        return parseDeepLink(deepLinkPath) ?: buildChatDeepLink(characterId)
    }

    fun shouldPostTownEventNotification(appInForeground: Boolean): Boolean = !appInForeground

    fun buildPingFrame(): String = """{"type":"ping"}"""

    fun buildAckFrame(msgId: String): String {
        return JSONObject()
            .put("type", "ack")
            .put("msg_id", msgId)
            .toString()
    }

    fun computeBackoffDelayMs(attempt: Int, isAuthError: Boolean, jitterRatio: Double = 0.0): Long {
        val clampedAttempt = attempt.coerceAtLeast(0)
        val baseMs = if (isAuthError) {
            (60_000L shl clampedAttempt.coerceAtMost(2)).coerceAtMost(300_000L)
        } else {
            (1_000L shl clampedAttempt.coerceAtMost(5)).coerceAtMost(30_000L)
        }
        val clampedJitter = jitterRatio.coerceIn(-0.2, 0.2)
        return (baseMs * (1.0 + clampedJitter)).toLong().coerceAtLeast(500L)
    }

    private data class ScheduleDeepLinkQuery(
        val tab: String?,
        val characterId: String?
    )

    /** Returns null for an invalid whitelisted parameter; unknown parameters are ignored. */
    private fun parseScheduleQuery(rawQuery: String?): ScheduleDeepLinkQuery? {
        if (rawQuery.isNullOrEmpty()) return ScheduleDeepLinkQuery(tab = null, characterId = null)

        var tab: String? = null
        var characterId: String? = null
        var sawTab = false
        var sawCharacterId = false

        for (pair in rawQuery.split('&')) {
            if (pair.isEmpty()) continue
            val equalsIndex = pair.indexOf('=')
            val rawName = if (equalsIndex >= 0) pair.substring(0, equalsIndex) else pair
            val name = decodeQueryComponent(rawName) ?: return null
            if (name != "tab" && name != "char") continue
            val rawValue = if (equalsIndex >= 0) pair.substring(equalsIndex + 1) else ""
            val value = decodeQueryComponent(rawValue) ?: return null

            when (name) {
                "tab" -> {
                    if (sawTab || (value != "timeline" && value != "backstage" && value != "diary")) return null
                    sawTab = true
                    tab = value
                }
                "char" -> {
                    if (sawCharacterId || !isSafeScheduleCharacterId(value)) return null
                    sawCharacterId = true
                    characterId = value
                }
            }
        }
        return ScheduleDeepLinkQuery(tab = tab, characterId = characterId)
    }

    private fun isSafeScheduleCharacterId(value: String): Boolean {
        return value.isNotBlank() && value != "." && value != ".." &&
            !value.contains('/') && !value.contains('\\') &&
            value.none { Character.isISOControl(it) }
    }

    private fun decodeQueryComponent(raw: String): String? {
        return try {
            URLDecoder.decode(raw, StandardCharsets.UTF_8.name())
        } catch (_: Exception) {
            null
        }
    }

    private fun optNonBlankString(obj: JSONObject?, key: String): String? {
        if (obj == null || !obj.has(key) || obj.isNull(key)) return null
        val value = obj.opt(key) ?: return null
        if (value == JSONObject.NULL) return null
        return value.toString().trim().takeIf { it.isNotEmpty() }
    }

    private fun safeUrlDecode(raw: String): String {
        return try {
            URLDecoder.decode(raw, StandardCharsets.UTF_8.name())
        } catch (_: Exception) {
            raw
        }
    }
}

/**
 * Shared in-process state store connecting `CompanionPushService`, `BootReceiver`,
 * and `PushPlugin` without AIDL boilerplate.
 */
object PushRuntimeState {
    private val snapshotRef = AtomicReference(PushRuntimeSnapshot())
    private val appInForeground = AtomicBoolean(false)
    private val listeners = CopyOnWriteArraySet<(PushRuntimeSnapshot) -> Unit>()
    private val pendingDeepLinkRef = AtomicReference<DeepLinkPayload?>(null)

    fun current(): PushRuntimeSnapshot = snapshotRef.get()

    fun setAppInForeground(inForeground: Boolean) {
        appInForeground.set(inForeground)
    }

    fun isAppInForeground(): Boolean = appInForeground.get()

    fun update(transform: (PushRuntimeSnapshot) -> PushRuntimeSnapshot): PushRuntimeSnapshot {
        while (true) {
            val prev = snapshotRef.get()
            val next = transform(prev)
            if (snapshotRef.compareAndSet(prev, next)) {
                if (next != prev) {
                    for (listener in listeners) {
                        try {
                            listener(next)
                        } catch (_: Exception) {
                            // Isolate individual listeners
                        }
                    }
                }
                return next
            }
        }
    }

    fun addListener(listener: (PushRuntimeSnapshot) -> Unit) {
        listeners.add(listener)
    }

    fun removeListener(listener: (PushRuntimeSnapshot) -> Unit) {
        listeners.remove(listener)
    }

    fun setPendingDeepLink(payload: DeepLinkPayload?) {
        pendingDeepLinkRef.set(payload)
    }

    fun consumePendingDeepLink(): DeepLinkPayload? {
        return pendingDeepLinkRef.getAndSet(null)
    }
}

/**
 * Persists native push config in `MODE_PRIVATE` SharedPreferences with the device token
 * encrypted by Android Keystore AES-256-GCM (`ks:v1:`). Never logs raw tokens.
 */
class PushConfigStore(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun saveConfig(serverUrl: String, token: String, autoStartEnabled: Boolean): Boolean {
        val encrypted = encryptToken(token) ?: return false
        return prefs.edit()
            .putString(KEY_SERVER_URL, serverUrl)
            .putString(KEY_TOKEN_ENC, encrypted)
            .putBoolean(KEY_AUTO_START, autoStartEnabled)
            .commit()
    }

    fun setAutoStartEnabled(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_AUTO_START, enabled).commit()
    }

    fun loadServerUrl(): String? {
        return prefs.getString(KEY_SERVER_URL, null)?.trim()?.takeIf { it.isNotEmpty() }
    }

    fun loadConfig(): PersistedPushConfig? {
        val serverUrl = PushProtocol.normalizeServerUrl(prefs.getString(KEY_SERVER_URL, null)) ?: return null
        val encToken = prefs.getString(KEY_TOKEN_ENC, null)?.takeIf { it.isNotBlank() } ?: return null
        val token = decryptToken(encToken) ?: return null
        if (!PushProtocol.isValidBase64UrlToken(token)) return null
        val autoStart = prefs.getBoolean(KEY_AUTO_START, false)
        return PersistedPushConfig(serverUrl = serverUrl, token = token, autoStartEnabled = autoStart)
    }

    private fun getOrCreateKey(): SecretKey {
        val keyStore = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
        val existing = keyStore.getEntry(KEY_ALIAS, null) as? KeyStore.SecretKeyEntry
        if (existing != null) return existing.secretKey

        val keyGenerator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, ANDROID_KEYSTORE)
        val spec = KeyGenParameterSpec.Builder(
            KEY_ALIAS,
            KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
        )
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256)
            .build()
        keyGenerator.init(spec)
        return keyGenerator.generateKey()
    }

    private fun encryptToken(plainToken: String): String? {
        return try {
            val cipher = Cipher.getInstance(TRANSFORMATION)
            cipher.init(Cipher.ENCRYPT_MODE, getOrCreateKey())
            val iv = cipher.iv
            val cipherBytes = cipher.doFinal(plainToken.toByteArray(StandardCharsets.UTF_8))
            val combined = ByteArray(1 + iv.size + cipherBytes.size)
            combined[0] = iv.size.toByte()
            System.arraycopy(iv, 0, combined, 1, iv.size)
            System.arraycopy(cipherBytes, 0, combined, 1 + iv.size, cipherBytes.size)
            TOKEN_PREFIX + Base64.encodeToString(combined, Base64.NO_WRAP)
        } catch (err: Exception) {
            Log.e(TAG, "Keystore AES-GCM encryption failed (${err.javaClass.simpleName})")
            null
        }
    }

    private fun decryptToken(stored: String): String? {
        if (!stored.startsWith(TOKEN_PREFIX)) {
            Log.w(TAG, "Unexpected token encoding prefix; clearing invalid stored token")
            prefs.edit().remove(KEY_TOKEN_ENC).apply()
            return null
        }
        return try {
            val combined = Base64.decode(stored.removePrefix(TOKEN_PREFIX), Base64.NO_WRAP)
            if (combined.size < 2) return null
            val ivLen = combined[0].toInt() and 0xFF
            if (ivLen < 12 || combined.size <= 1 + ivLen) return null
            val iv = combined.copyOfRange(1, 1 + ivLen)
            val cipherBytes = combined.copyOfRange(1 + ivLen, combined.size)
            val cipher = Cipher.getInstance(TRANSFORMATION)
            cipher.init(Cipher.DECRYPT_MODE, getOrCreateKey(), GCMParameterSpec(128, iv))
            String(cipher.doFinal(cipherBytes), StandardCharsets.UTF_8)
        } catch (err: Exception) {
            Log.w(TAG, "Keystore AES-GCM decryption failed (${err.javaClass.simpleName}); clearing corrupted token")
            prefs.edit().remove(KEY_TOKEN_ENC).apply()
            null
        }
    }

    companion object {
        private const val TAG = "PushConfigStore"
        private const val PREFS_NAME = "companion_push_prefs"
        private const val KEY_SERVER_URL = "server_url"
        private const val KEY_TOKEN_ENC = "token_enc"
        private const val KEY_AUTO_START = "auto_start_enabled"
        private const val ANDROID_KEYSTORE = "AndroidKeyStore"
        private const val KEY_ALIAS = "rptown_companion_push_aes_v1"
        private const val TRANSFORMATION = "AES/GCM/NoPadding"
        private const val TOKEN_PREFIX = "ks:v1:"
    }
}

object NotificationChannels {
    fun ensureChannels(context: Context) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val manager = context.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return

        val keepAliveChannel = NotificationChannel(
            PushContract.CHANNEL_KEEPALIVE_ID,
            "推送保活服务",
            NotificationManager.IMPORTANCE_MIN
        ).apply {
            description = "维持 Android 16 remoteMessaging 后台推送长连接（静音折叠，不弹窗）"
            setShowBadge(false)
            setSound(null, null)
            enableVibration(false)
            enableLights(false)
            lockscreenVisibility = Notification.VISIBILITY_SECRET
        }

        val chatChannel = NotificationChannel(
            PushContract.CHANNEL_CHAT_ID,
            "角色聊天消息",
            NotificationManager.IMPORTANCE_HIGH
        ).apply {
            description = "接收小镇角色发来的主动手机消息（高优先级响铃横幅通知）"
            setShowBadge(true)
            enableVibration(true)
            enableLights(true)
            lockscreenVisibility = Notification.VISIBILITY_PUBLIC
        }

        val townEventsChannel = NotificationChannel(
            PushContract.CHANNEL_TOWN_EVENTS_ID,
            "小镇动态通知",
            NotificationManager.IMPORTANCE_HIGH
        ).apply {
            description = "接收角色醒来、幕后小剧场与今日日记等后台动态通知"
            setShowBadge(true)
            enableVibration(true)
            enableLights(true)
            lockscreenVisibility = Notification.VISIBILITY_PUBLIC
        }

        manager.createNotificationChannel(keepAliveChannel)
        manager.createNotificationChannel(chatChannel)
        manager.createNotificationChannel(townEventsChannel)
    }
}

object SystemPushDiagnostics {
    fun isNotificationsAuthorized(context: Context): Boolean {
        val appEnabled = NotificationManagerCompat.from(context).areNotificationsEnabled()
        if (!appEnabled) return false
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.POST_NOTIFICATIONS
            ) == PackageManager.PERMISSION_GRANTED
        } else {
            true
        }
    }

    fun isIgnoringBatteryOptimizations(context: Context): Boolean {
        val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return false
        return pm.isIgnoringBatteryOptimizations(context.packageName)
    }

    /**
     * Inspects the real foregroundServiceType declared on CompanionPushService in the installed APK.
     * Never fabricates "remoteMessaging" if the manifest declares a forbidden type.
     */
    fun readDeclaredForegroundServiceType(context: Context): String {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) {
            return PushContract.FGS_TYPE_REMOTE_MESSAGING
        }
        return try {
            val cn = ComponentName(context, CompanionPushService::class.java)
            val info = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                context.packageManager.getServiceInfo(cn, PackageManager.ComponentInfoFlags.of(0))
            } else {
                @Suppress("DEPRECATION")
                context.packageManager.getServiceInfo(cn, 0)
            }
            val mask = info.foregroundServiceType
            when {
                (mask and ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC) != 0 -> "dataSync"
                (mask and PushContract.FGS_TYPE_BIT_REMOTE_MESSAGING) != 0 -> PushContract.FGS_TYPE_REMOTE_MESSAGING
                mask == 0 -> "none"
                else -> "0x${mask.toString(16)}"
            }
        } catch (_: Exception) {
            "unknown"
        }
    }
}
