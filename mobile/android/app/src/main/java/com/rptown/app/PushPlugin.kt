package com.rptown.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import com.getcapacitor.JSObject
import com.getcapacitor.Plugin
import com.getcapacitor.PluginCall
import com.getcapacitor.PluginMethod
import com.getcapacitor.annotation.CapacitorPlugin
import com.getcapacitor.annotation.Permission
import com.getcapacitor.annotation.PermissionCallback
import org.json.JSONObject
import java.util.concurrent.atomic.AtomicLong

/**
 * Capacitor 8 bridge plugin (`CompanionPush`) exposing real Android 16 system diagnostics,
 * `remoteMessaging` foreground service lifecycle controls, system settings shortcuts,
 * and notification Deep Link dispatch to the React SPA (`frontend/src/lib/nativePush.ts`).
 */
@CapacitorPlugin(
    name = "CompanionPush",
    permissions = [
        Permission(
            alias = "notifications",
            strings = [Manifest.permission.POST_NOTIFICATIONS]
        )
    ]
)
class PushPlugin : Plugin() {

    private lateinit var configStore: PushConfigStore
    private val lastAutoRestoreAttemptAtMs = AtomicLong(NO_RESTORE_ATTEMPT)
    private val runtimeListener: (PushRuntimeSnapshot) -> Unit = { snapshot ->
        if (hasListeners(EVENT_STATUS_CHANGED)) {
            notifyListeners(EVENT_STATUS_CHANGED, buildStatusObject(snapshot))
        }
    }

    override fun load() {
        super.load()
        val appContext = context.applicationContext
        NotificationChannels.ensureChannels(appContext)
        configStore = PushConfigStore(appContext)

        val storedUrl = configStore.loadServerUrl()
        if (storedUrl != null && PushRuntimeState.current().serverUrl == null) {
            PushRuntimeState.update { it.copy(serverUrl = storedUrl) }
        }
        PushRuntimeState.addListener(runtimeListener)

        // Capture cold-start notification/URI deep link from MainActivity launch intent
        // so it is never lost before the React SPA finishes mounting its listeners.
        captureDeepLinkFromIntent(activity?.intent, dispatchIfListening = true)
        ensureAutoStartServiceRunning(REASON_APP_FOREGROUND_RESTORE)
    }

    override fun handleOnNewIntent(intent: Intent?) {
        super.handleOnNewIntent(intent)
        captureDeepLinkFromIntent(intent, dispatchIfListening = true)
    }

    override fun handleOnResume() {
        super.handleOnResume()
        ensureAutoStartServiceRunning(REASON_APP_FOREGROUND_RESTORE)
        // Auto-refresh OS permission & battery optimization states when returning from System Settings.
        if (hasListeners(EVENT_STATUS_CHANGED)) {
            notifyListeners(EVENT_STATUS_CHANGED, buildStatusObject(PushRuntimeState.current()))
        }
        flushPendingDeepLinkIfListening()
    }

    override fun handleOnDestroy() {
        PushRuntimeState.removeListener(runtimeListener)
        super.handleOnDestroy()
    }

    @PluginMethod
    fun getKeepAliveStatus(call: PluginCall) {
        call.resolve(buildStatusObject(PushRuntimeState.current()))
    }

    @PluginMethod
    fun startService(call: PluginCall) {
        val rawUrl = call.getString("serverUrl")
        val normalizedUrl = PushProtocol.normalizeServerUrl(rawUrl)
        if (normalizedUrl == null) {
            call.resolve(actionResult(false, "INVALID_SERVER_URL", "服务端地址格式无效，仅支持 http:// 或 https:// 完整地址"))
            return
        }

        val rawToken = call.getString("token")?.trim().orEmpty()
        if (rawToken.isEmpty()) {
            call.resolve(actionResult(false, "MISSING_TOKEN", "缺少设备认证令牌（base64url Token）"))
            return
        }
        if (!PushProtocol.isValidBase64UrlToken(rawToken)) {
            call.resolve(actionResult(false, "INVALID_TOKEN_SHAPE", "设备令牌不符合 base64url 安全格式（禁止纯十六进制）"))
            return
        }

        val appContext = context.applicationContext
        NotificationChannels.ensureChannels(appContext)
        val saved = configStore.saveConfig(normalizedUrl, rawToken, autoStartEnabled = true)
        if (!saved) {
            call.resolve(actionResult(false, "STORAGE_ERROR", "加密保存设备令牌失败，请稍后重试"))
            return
        }

        try {
            val startIntent = CompanionPushService.createStartIntent(appContext, reason = "plugin")
            ContextCompat.startForegroundService(appContext, startIntent)
            Log.i(TAG, "Requested CompanionPushService start (server=$normalizedUrl, token=${PushProtocol.maskTokenTail(rawToken)})")
            call.resolve(actionResult(true, null, "已启动原生 remoteMessaging 保活推送服务"))
        } catch (err: Exception) {
            val detail = "${err.javaClass.simpleName}: ${err.message ?: "启动失败"}"
            Log.e(TAG, "Failed to start CompanionPushService: $detail")
            PushRuntimeState.update { state ->
                state.copy(
                    serviceRunning = false,
                    wsState = PushContract.WS_STATE_DISCONNECTED,
                    serverUrl = normalizedUrl,
                    lastError = "启动前台服务失败（$detail）"
                )
            }
            call.resolve(actionResult(false, "FGS_START_FAILED", "启动原生保活服务失败：$detail"))
        }
    }

    @PluginMethod
    fun stopService(call: PluginCall) {
        val appContext = context.applicationContext
        configStore.setAutoStartEnabled(false)
        try {
            CompanionPushService.stop(appContext)
            PushRuntimeState.update { state ->
                state.copy(
                    serviceRunning = false,
                    wsState = PushContract.WS_STATE_DISCONNECTED,
                    lastError = null
                )
            }
            call.resolve(actionResult(true, null, "已停止原生保活推送服务"))
        } catch (err: Exception) {
            call.resolve(actionResult(false, "NATIVE_STOP_FAILED", "停止原生保活服务失败：${err.message ?: err.javaClass.simpleName}"))
        }
    }

    @PluginMethod
    fun requestNotificationPermission(call: PluginCall) {
        val appContext = context.applicationContext
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
            val enabled = SystemPushDiagnostics.isNotificationsAuthorized(appContext)
            val result = JSObject().apply {
                put("ok", enabled)
                put("granted", enabled)
                put("message", if (enabled) "通知权限已开启" else "系统通知总开关已关闭，请前往系统通知设置开启")
            }
            call.resolve(result)
            return
        }

        val hasRuntimePerm = ContextCompat.checkSelfPermission(
            appContext,
            Manifest.permission.POST_NOTIFICATIONS
        ) == PackageManager.PERMISSION_GRANTED
        val systemEnabled = NotificationManagerCompat.from(appContext).areNotificationsEnabled()

        if (hasRuntimePerm && systemEnabled) {
            call.resolve(JSObject().apply {
                put("ok", true)
                put("granted", true)
                put("message", "通知权限已开启")
            })
            return
        }

        if (hasRuntimePerm && !systemEnabled) {
            call.resolve(JSObject().apply {
                put("ok", false)
                put("granted", false)
                put("code", "NOTIFICATIONS_DISABLED_IN_SETTINGS")
                put("message", "系统通知总开关已关闭，请点击「系统通知设置」开启")
            })
            return
        }

        requestPermissionForAlias("notifications", call, "notificationsPermissionCallback")
    }

    @PermissionCallback
    private fun notificationsPermissionCallback(call: PluginCall) {
        val granted = SystemPushDiagnostics.isNotificationsAuthorized(context.applicationContext)
        if (hasListeners(EVENT_STATUS_CHANGED)) {
            notifyListeners(EVENT_STATUS_CHANGED, buildStatusObject(PushRuntimeState.current()))
        }
        val result = JSObject().apply {
            put("ok", granted)
            put("granted", granted)
            if (!granted) {
                put("code", "PERMISSION_DENIED")
                put("message", "未授予通知权限，可在系统通知设置中手动开启")
            } else {
                put("message", "已授予通知权限")
            }
        }
        call.resolve(result)
    }

    @PluginMethod
    fun openNotificationSettings(call: PluginCall) {
        val pkg = context.packageName
        val primary = Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).apply {
            putExtra(Settings.EXTRA_APP_PACKAGE, pkg)
            putExtra("app_package", pkg)
            putExtra("app_uid", context.applicationInfo.uid)
        }
        val fallback = buildAppDetailsIntent(pkg)
        if (launchSettingsWithFallback(primary, fallback)) {
            call.resolve(actionResult(true, null, "已打开系统通知设置"))
        } else {
            call.resolve(actionResult(false, "SETTINGS_OPEN_FAILED", "无法打开系统通知设置页面"))
        }
    }

    @PluginMethod
    fun openBatteryOptimizationSettings(call: PluginCall) {
        val pkg = context.packageName
        val alreadyIgnored = SystemPushDiagnostics.isIgnoringBatteryOptimizations(context.applicationContext)
        val candidates = if (!alreadyIgnored) {
            arrayOf(
                Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:$pkg")),
                Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS),
                buildAppDetailsIntent(pkg)
            )
        } else {
            arrayOf(
                Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS),
                buildAppDetailsIntent(pkg)
            )
        }

        if (launchSettingsWithFallback(*candidates)) {
            val msg = if (!alreadyIgnored) {
                "已发起忽略电池优化申请，请选择允许后台高耗电"
            } else {
                "已打开系统电池优化管理页"
            }
            call.resolve(actionResult(true, null, msg))
        } else {
            call.resolve(actionResult(false, "SETTINGS_OPEN_FAILED", "无法打开系统电池优化设置页面"))
        }
    }

    @PluginMethod
    fun openAppDetailsSettings(call: PluginCall) {
        val intent = buildAppDetailsIntent(context.packageName)
        if (launchSettingsWithFallback(intent)) {
            call.resolve(actionResult(true, null, "已打开系统应用详情设置"))
        } else {
            call.resolve(actionResult(false, "SETTINGS_OPEN_FAILED", "无法打开系统应用详情设置页面"))
        }
    }

    @PluginMethod
    fun getPendingDeepLink(call: PluginCall) {
        resolvePendingDeepLink(call)
    }

    @PluginMethod
    fun getLaunchDeepLink(call: PluginCall) {
        resolvePendingDeepLink(call)
    }

    private fun ensureAutoStartServiceRunning(reason: String) {
        if (!::configStore.isInitialized) return
        if (PushRuntimeState.current().serviceRunning) return

        val cfg = try {
            configStore.loadConfig()
        } catch (err: Exception) {
            Log.w(TAG, "Auto-restore skipped ($reason): failed to load push config (${err.javaClass.simpleName})")
            return
        }
        if (cfg == null || !cfg.autoStartEnabled) return

        val now = SystemClock.elapsedRealtime()
        val prev = lastAutoRestoreAttemptAtMs.get()
        if (prev != NO_RESTORE_ATTEMPT && now - prev < AUTO_RESTORE_COOLDOWN_MS) {
            return
        }
        if (!lastAutoRestoreAttemptAtMs.compareAndSet(prev, now)) {
            return
        }

        val appContext = context.applicationContext
        try {
            NotificationChannels.ensureChannels(appContext)
            val startIntent = CompanionPushService.createStartIntent(appContext, reason = reason)
            ContextCompat.startForegroundService(appContext, startIntent)
            Log.i(
                TAG,
                "Auto-restored CompanionPushService in foreground (reason=$reason, server=${cfg.serverUrl}, token=${PushProtocol.maskTokenTail(cfg.token)})"
            )
        } catch (err: Exception) {
            val detail = "${err.javaClass.simpleName}: ${err.message ?: "unknown error"}"
            Log.w(TAG, "Failed to auto-restore CompanionPushService ($reason): $detail")
        }
    }

    private fun resolvePendingDeepLink(call: PluginCall) {
        val pending = PushRuntimeState.consumePendingDeepLink()
        val obj = JSObject()
        putNullable(obj, "url", pending?.url)
        putNullable(obj, "path", pending?.path)
        putNullable(obj, "characterId", pending?.characterId)
        call.resolve(obj)
    }

    private fun buildStatusObject(snapshot: PushRuntimeSnapshot): JSObject {
        val appContext = context.applicationContext
        val now = System.currentTimeMillis()
        val hbMs = snapshot.lastHeartbeatAtMs
        val hbAgoSec: Long? = if (hbMs != null && hbMs > 0L) {
            maxOf(0L, (now - hbMs) / 1000L)
        } else {
            null
        }
        val effectiveServerUrl = snapshot.serverUrl ?: configStore.loadServerUrl()

        return JSObject().apply {
            put("androidApiLevel", Build.VERSION.SDK_INT)
            put("notificationsEnabled", SystemPushDiagnostics.isNotificationsAuthorized(appContext))
            put("batteryOptimizationIgnored", SystemPushDiagnostics.isIgnoringBatteryOptimizations(appContext))
            put("serviceRunning", snapshot.serviceRunning)
            put("foregroundServiceType", SystemPushDiagnostics.readDeclaredForegroundServiceType(appContext))
            put("wsState", snapshot.wsState)
            put("wsConnected", snapshot.wsState == PushContract.WS_STATE_CONNECTED)
            putNullable(this, "serverUrl", effectiveServerUrl)
            putNullable(this, "lastHeartbeatAtMs", hbMs)
            putNullable(this, "lastHeartbeatAgoSec", hbAgoSec)
            putNullable(this, "lastAckMsgId", snapshot.lastAckMsgId)
            putNullable(this, "lastAckAtMs", snapshot.lastAckAtMs)
            putNullable(this, "lastError", snapshot.lastError)
        }
    }

    private fun captureDeepLinkFromIntent(intent: Intent?, dispatchIfListening: Boolean) {
        if (intent == null) return
        if ((intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) != 0) return
        if (intent.getBooleanExtra(EXTRA_DEEP_LINK_CONSUMED, false)) return

        val payload = extractDeepLinkFromIntent(intent) ?: return
        markIntentDeepLinkConsumed(intent)

        if (dispatchIfListening && hasListeners(EVENT_DEEP_LINK)) {
            PushRuntimeState.setPendingDeepLink(null)
            notifyListeners(EVENT_DEEP_LINK, payload.toJSObject())
            Log.i(TAG, "Dispatched deep link to WebView: path=${payload.path}")
        } else {
            PushRuntimeState.setPendingDeepLink(payload)
            Log.i(TAG, "Cached pending deep link for WebView hydration: path=${payload.path}")
        }
    }

    private fun flushPendingDeepLinkIfListening() {
        if (!hasListeners(EVENT_DEEP_LINK)) return
        val pending = PushRuntimeState.consumePendingDeepLink() ?: return
        notifyListeners(EVENT_DEEP_LINK, pending.toJSObject())
        Log.i(TAG, "Flushed cached pending deep link to WebView: path=${pending.path}")
    }

    private fun markIntentDeepLinkConsumed(intent: Intent) {
        try {
            intent.putExtra(EXTRA_DEEP_LINK_CONSUMED, true)
            intent.removeExtra(PushContract.EXTRA_DEEP_LINK_URL)
            intent.removeExtra(PushContract.EXTRA_DEEP_LINK_PATH)
            intent.removeExtra(PushContract.EXTRA_CHARACTER_ID)
            intent.removeExtra(LEGACY_EXTRA_DEEP_LINK)
        } catch (_: Exception) {
            // Ignore non-mutable intent implementations
        }
    }

    private fun extractDeepLinkFromIntent(intent: Intent?): DeepLinkPayload? {
        if (intent == null) return null
        val candidates = listOfNotNull(
            intent.getStringExtra(PushContract.EXTRA_DEEP_LINK_URL)?.trim()?.takeIf { it.isNotEmpty() },
            intent.getStringExtra(PushContract.EXTRA_DEEP_LINK_PATH)?.trim()?.takeIf { it.isNotEmpty() },
            intent.getStringExtra(LEGACY_EXTRA_DEEP_LINK)?.trim()?.takeIf { it.isNotEmpty() },
            intent.dataString?.trim()?.takeIf { it.isNotEmpty() },
            intent.getStringExtra(PushContract.EXTRA_CHARACTER_ID)
                ?.trim()
                ?.takeIf { it.isNotEmpty() }
                ?.let { "/phone/${PushProtocol.encodePathSegment(it)}" }
        )
        for (candidate in candidates) {
            val parsed = PushProtocol.parseDeepLink(candidate)
            if (parsed != null) return parsed
        }
        return null
    }

    private fun buildAppDetailsIntent(pkg: String): Intent {
        return Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
            data = Uri.fromParts("package", pkg, null)
        }
    }

    private fun launchSettingsWithFallback(vararg intents: Intent): Boolean {
        val launcher = activity ?: context
        for (intent in intents) {
            try {
                if (launcher !is android.app.Activity) {
                    intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                launcher.startActivity(intent)
                return true
            } catch (_: Exception) {
                // try next fallback intent
            }
        }
        return false
    }

    private fun DeepLinkPayload.toJSObject(): JSObject {
        return JSObject().apply {
            put("url", url)
            put("path", path)
            putNullable(this, "characterId", characterId)
        }
    }

    private fun actionResult(ok: Boolean, code: String?, message: String): JSObject {
        return JSObject().apply {
            put("ok", ok)
            if (code != null) put("code", code)
            put("message", message)
        }
    }

    private fun putNullable(obj: JSObject, key: String, value: Any?) {
        if (value == null) {
            obj.put(key, JSONObject.NULL)
        } else {
            obj.put(key, value)
        }
    }

    companion object {
        private const val TAG = "PushPlugin"
        private const val EVENT_DEEP_LINK = "deepLink"
        private const val EVENT_STATUS_CHANGED = "statusChanged"
        private const val EXTRA_DEEP_LINK_CONSUMED = "com.rptown.app.extra.DEEP_LINK_CONSUMED"
        private const val LEGACY_EXTRA_DEEP_LINK = "EXTRA_DEEP_LINK"
        private const val REASON_APP_FOREGROUND_RESTORE = "app_foreground_restore"
        private const val AUTO_RESTORE_COOLDOWN_MS = 5_000L
        private const val NO_RESTORE_ATTEMPT = -1L
    }
}
