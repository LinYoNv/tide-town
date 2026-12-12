package com.rptown.app

import android.app.Notification
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.ConnectivityManager
import android.net.Network
import android.net.Uri
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.app.ServiceCompat
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import org.json.JSONObject
import java.util.LinkedHashSet
import java.util.Random
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit

/**
 * Android 16 (API 36) native foreground service (`foregroundServiceType="remoteMessaging"`).
 *
 * Runs an independent OkHttp WebSocket client completely outside WebView JS so the push channel
 * survives screen-off Doze/OriginOS WebView freezes and recents task swipe-away:
 * - 35s application-level ping/pong heartbeat + 15s pong watchdog
 * - Exponential backoff reconnect + ConnectivityManager.NetworkCallback Wi-Fi/5G switch recovery
 * - Immediate ACKs for chat and town-event frames before notification handling
 * - Separate keepalive, chat, and town-event notification channels
 */
class CompanionPushService : Service() {

    private lateinit var configStore: PushConfigStore
    private lateinit var okHttpClient: OkHttpClient
    private lateinit var executor: ScheduledExecutorService
    private val jitterRandom = Random()

    private var connectivityManager: ConnectivityManager? = null
    private var networkCallback: ConnectivityManager.NetworkCallback? = null

    @Volatile
    private var isDestroyed = false

    // All fields below are accessed exclusively on `executor` thread.
    private var activeConfig: PersistedPushConfig? = null
    private var activeWebSocket: WebSocket? = null
    private var connectionGen: Long = 0L
    private var reconnectAttempt: Int = 0
    private var awaitingPong: Boolean = false
    private var activeNetworkHandle: Long? = null

    private var heartbeatFuture: ScheduledFuture<*>? = null
    private var pongWatchdogFuture: ScheduledFuture<*>? = null
    private var reconnectFuture: ScheduledFuture<*>? = null
    private var networkDebounceFuture: ScheduledFuture<*>? = null
    private val recentMsgIds = LinkedHashSet<String>()

    override fun onCreate() {
        super.onCreate()
        NotificationChannels.ensureChannels(this)
        configStore = PushConfigStore(this)
        okHttpClient = OkHttpClient.Builder()
            .connectTimeout(15, TimeUnit.SECONDS)
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .writeTimeout(15, TimeUnit.SECONDS)
            .retryOnConnectionFailure(false)
            .build()
        executor = Executors.newSingleThreadScheduledExecutor { runnable ->
            Thread(runnable, "CompanionPushWS").apply { isDaemon = true }
        }
        registerNetworkCallback()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // Android 12–16 mandates calling startForeground() promptly after startForegroundService().
        promoteToForeground("正在连接推送通道...")

        val action = intent?.action ?: ACTION_START
        if (action == ACTION_STOP) {
            Log.i(TAG, "Received explicit stop action")
            stopGracefully()
            return START_NOT_STICKY
        }

        val config = configStore.loadConfig()
        if (config == null || !config.autoStartEnabled) {
            Log.w(TAG, "Missing valid push configuration or service disabled; stopping foreground service")
            PushRuntimeState.update { state ->
                state.copy(
                    serviceRunning = false,
                    wsState = PushContract.WS_STATE_DISCONNECTED,
                    serverUrl = configStore.loadServerUrl(),
                    lastError = "缺少有效服务端地址或设备令牌，请重新配置并启动"
                )
            }
            stopGracefully()
            return START_NOT_STICKY
        }

        PushRuntimeState.update { state ->
            state.copy(
                serviceRunning = true,
                serverUrl = config.serverUrl
            )
        }

        val reason = intent?.getStringExtra(EXTRA_START_REASON) ?: "sticky_restart"
        Log.i(
            TAG,
            "Starting CompanionPushService (reason=$reason, server=${config.serverUrl}, token=${PushProtocol.maskTokenTail(config.token)})"
        )
        executor.execute {
            if (isDestroyed) return@execute
            val configChanged = activeConfig != config
            activeConfig = config
            if (configChanged || activeWebSocket == null) {
                reconnectAttempt = 0
                connectLocked(isReconnect = false)
            }
        }
        return START_STICKY
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        // WebView task swiped away from recents: keep remoteMessaging FGS alive independently.
        Log.i(TAG, "App UI task removed; CompanionPushService remains active in background")
        super.onTaskRemoved(rootIntent)
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onDestroy() {
        isDestroyed = true
        unregisterNetworkCallback()
        try {
            executor.execute {
                cancelTimersLocked()
                activeWebSocket?.close(1000, "service_stopped")
                activeWebSocket = null
            }
            executor.shutdownNow()
        } catch (_: Exception) {
            // ignore shutdown race
        }
        try {
            okHttpClient.dispatcher.executorService.shutdown()
            okHttpClient.connectionPool.evictAll()
        } catch (_: Exception) {
            // ignore cleanup error
        }
        PushRuntimeState.update { state ->
            state.copy(
                serviceRunning = false,
                wsState = PushContract.WS_STATE_DISCONNECTED
            )
        }
        Log.i(TAG, "CompanionPushService destroyed")
        super.onDestroy()
    }

    private fun promoteToForeground(statusText: String) {
        val notification = buildKeepAliveNotification(statusText)
        val fgsType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_REMOTE_MESSAGING
        } else {
            0
        }
        ServiceCompat.startForeground(this, PushContract.NOTIF_ID_KEEPALIVE, notification, fgsType)
        PushRuntimeState.update { it.copy(serviceRunning = true) }
    }

    private fun stopGracefully() {
        try {
            ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        } catch (_: Exception) {
            // ignore if already stopped
        }
        stopSelf()
    }

    private fun registerNetworkCallback() {
        val cm = getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager ?: return
        connectivityManager = cm
        val callback = object : ConnectivityManager.NetworkCallback() {
            override fun onAvailable(network: Network) {
                val handle = network.networkHandle
                executor.execute {
                    if (isDestroyed) return@execute
                    networkDebounceFuture?.cancel(false)
                    networkDebounceFuture = executor.schedule({
                        if (isDestroyed) return@schedule
                        val prevHandle = activeNetworkHandle
                        activeNetworkHandle = handle
                        val switchedNetwork = prevHandle != null && prevHandle != handle
                        val needsReconnect = activeWebSocket == null ||
                            PushRuntimeState.current().wsState != PushContract.WS_STATE_CONNECTED
                        if ((switchedNetwork || needsReconnect) && activeConfig != null) {
                            Log.i(TAG, "Network available/switched (switched=$switchedNetwork); triggering WS reconnect")
                            reconnectAttempt = 0
                            connectLocked(isReconnect = true)
                        }
                    }, 500L, TimeUnit.MILLISECONDS)
                }
            }

            override fun onLost(network: Network) {
                val handle = network.networkHandle
                executor.execute {
                    if (isDestroyed) return@execute
                    if (activeNetworkHandle != null && activeNetworkHandle != handle) return@execute
                    activeNetworkHandle = null
                    Log.i(TAG, "Active network lost; closing current WS and awaiting connectivity")
                    connectionGen++
                    cancelTimersLocked()
                    activeWebSocket?.cancel()
                    activeWebSocket = null
                    PushRuntimeState.update { state ->
                        state.copy(
                            wsState = PushContract.WS_STATE_RECONNECTING,
                            lastError = "网络已断开，等待网络恢复"
                        )
                    }
                    updateKeepAliveNotification("网络已断开，等待恢复...")
                }
            }
        }
        networkCallback = callback
        try {
            cm.registerDefaultNetworkCallback(callback)
        } catch (err: Exception) {
            Log.w(TAG, "Failed to register NetworkCallback (${err.javaClass.simpleName})")
        }
    }

    private fun unregisterNetworkCallback() {
        val cm = connectivityManager
        val cb = networkCallback
        networkCallback = null
        if (cm != null && cb != null) {
            try {
                cm.unregisterNetworkCallback(cb)
            } catch (_: Exception) {
                // ignore already unregistered
            }
        }
    }

    private fun connectLocked(isReconnect: Boolean) {
        if (isDestroyed) return
        val cfg = activeConfig ?: return

        connectionGen++
        val myGen = connectionGen
        cancelTimersLocked()
        activeWebSocket?.close(1000, "reconnecting")
        activeWebSocket = null

        val targetState = if (isReconnect) {
            PushContract.WS_STATE_RECONNECTING
        } else {
            PushContract.WS_STATE_CONNECTING
        }
        PushRuntimeState.update { state ->
            state.copy(
                serviceRunning = true,
                wsState = targetState,
                serverUrl = cfg.serverUrl
            )
        }
        updateKeepAliveNotification(if (isReconnect) "正在重连推送通道..." else "正在连接推送通道...")

        val wsUrl = PushProtocol.buildWsUrl(cfg.serverUrl)
        val request = try {
            Request.Builder()
                .url(wsUrl)
                .header("Authorization", "Bearer ${cfg.token}")
                .build()
        } catch (err: Exception) {
            handleDisconnectLocked(myGen, "服务端地址无效（${err.message ?: err.javaClass.simpleName}）", false)
            return
        }

        activeWebSocket = okHttpClient.newWebSocket(request, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                executor.execute {
                    if (isDestroyed || myGen != connectionGen) {
                        webSocket.close(1000, "stale_connection")
                        return@execute
                    }
                    Log.i(TAG, "Native OkHttp WS connected to $wsUrl")
                    reconnectAttempt = 0
                    awaitingPong = false
                    PushRuntimeState.update { state ->
                        state.copy(
                            serviceRunning = true,
                            wsState = PushContract.WS_STATE_CONNECTED,
                            serverUrl = cfg.serverUrl,
                            lastError = null
                        )
                    }
                    updateKeepAliveNotification("推送长连接在线，等待角色消息")
                    sendPingLocked(myGen)
                    startHeartbeatLoopLocked(myGen)
                }
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                executor.execute {
                    if (isDestroyed || myGen != connectionGen) return@execute
                    handleTextFrameLocked(webSocket, text)
                }
            }

            override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                webSocket.close(code, reason)
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                executor.execute {
                    if (isDestroyed || myGen != connectionGen) return@execute
                    val isAuth = code == 4401
                    val msg = if (isAuth) {
                        "认证已失效（WS 4401），请重新签发设备令牌"
                    } else {
                        "连接已关闭（code=$code${if (reason.isNotBlank()) ": $reason" else ""}）"
                    }
                    handleDisconnectLocked(myGen, msg, isAuth)
                }
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                executor.execute {
                    if (isDestroyed || myGen != connectionGen) return@execute
                    val httpCode = response?.code
                    val isAuth = httpCode == 401 || httpCode == 403
                    val msg = when {
                        isAuth -> "认证失败（HTTP $httpCode），请重新签发设备令牌"
                        httpCode != null -> "连接失败（HTTP $httpCode）"
                        else -> "连接异常（${t.javaClass.simpleName}: ${t.message ?: "网络不可达"}）"
                    }
                    handleDisconnectLocked(myGen, msg, isAuth)
                }
            }
        })
    }

    private fun startHeartbeatLoopLocked(myGen: Long) {
        heartbeatFuture?.cancel(false)
        heartbeatFuture = executor.scheduleWithFixedDelay(
            {
                if (isDestroyed || myGen != connectionGen) return@scheduleWithFixedDelay
                sendPingLocked(myGen)
            },
            PushContract.HEARTBEAT_INTERVAL_MS,
            PushContract.HEARTBEAT_INTERVAL_MS,
            TimeUnit.MILLISECONDS
        )
    }

    private fun sendPingLocked(myGen: Long) {
        val ws = activeWebSocket ?: return
        if (awaitingPong) {
            Log.w(TAG, "Previous WS ping unacknowledged; recycling half-open socket")
            ws.cancel()
            handleDisconnectLocked(myGen, "心跳超时未收到服务端 pong，正在重连", false)
            return
        }
        val sent = ws.send(PushProtocol.buildPingFrame())
        if (!sent) {
            ws.cancel()
            handleDisconnectLocked(myGen, "心跳发送失败，正在重连", false)
            return
        }
        awaitingPong = true
        pongWatchdogFuture?.cancel(false)
        pongWatchdogFuture = executor.schedule({
            if (isDestroyed || myGen != connectionGen || !awaitingPong) return@schedule
            Log.w(TAG, "WS pong watchdog expired after ${PushContract.HEARTBEAT_PONG_TIMEOUT_MS}ms")
            activeWebSocket?.cancel()
            handleDisconnectLocked(myGen, "心跳响应超时（15s），正在重连", false)
        }, PushContract.HEARTBEAT_PONG_TIMEOUT_MS, TimeUnit.MILLISECONDS)
    }

    private fun handleTextFrameLocked(webSocket: WebSocket, rawText: String) {
        val root = try {
            JSONObject(rawText)
        } catch (_: Exception) {
            Log.w(TAG, "Ignored non-JSON WS frame")
            return
        }
        when (root.optString("type", "")) {
            "pong" -> {
                awaitingPong = false
                pongWatchdogFuture?.cancel(false)
                val now = System.currentTimeMillis()
                PushRuntimeState.update { state ->
                    state.copy(
                        wsState = PushContract.WS_STATE_CONNECTED,
                        lastHeartbeatAtMs = now,
                        lastError = null
                    )
                }
            }
            "proactive.push" -> {
                val msg = PushProtocol.extractPushMessage(rawText)
                if (msg == null) {
                    Log.w(TAG, "Received proactive.push without valid msg_id; skipping")
                    return
                }
                val ackFrame = PushProtocol.buildAckFrame(msg.msgId)
                val ackSent = webSocket.send(ackFrame)
                val ackTs = System.currentTimeMillis()
                Log.i(
                    TAG,
                    "Received proactive.push msg_id=${msg.msgId} char=${msg.characterId ?: "-"} ackSent=$ackSent"
                )
                if (ackSent) {
                    PushRuntimeState.update { state ->
                        state.copy(
                            lastAckMsgId = msg.msgId,
                            lastAckAtMs = ackTs,
                            lastError = null
                        )
                    }
                }
                if (rememberMsgId(msg.msgId)) {
                    postChatNotification(msg)
                }
            }
            "town.event_push" -> {
                val event = PushProtocol.extractTownEventPush(rawText)
                if (event == null) {
                    Log.w(TAG, "Received town.event_push without valid msg_id; skipping")
                    return
                }

                val ackSent = webSocket.send(PushProtocol.buildAckFrame(event.msgId))
                val ackTs = System.currentTimeMillis()
                Log.i(
                    TAG,
                    "Received town.event_push msg_id=${event.msgId} event=${event.eventType} ackSent=$ackSent"
                )
                if (ackSent) {
                    PushRuntimeState.update { state ->
                        state.copy(
                            lastAckMsgId = event.msgId,
                            lastAckAtMs = ackTs,
                            lastError = null
                        )
                    }
                } else {
                    Log.w(TAG, "Failed to send ACK for town.event_push msg_id=${event.msgId}")
                }

                if (!rememberMsgId(event.msgId)) {
                    Log.i(TAG, "Ignoring duplicate town.event_push msg_id=${event.msgId}")
                    return
                }
                if (PushProtocol.shouldPostTownEventNotification(PushRuntimeState.isAppInForeground())) {
                    postTownEventNotification(event)
                } else {
                    Log.i(TAG, "App is foreground; skipping system notification for msg_id=${event.msgId}")
                }
            }
            "error" -> {
                val errMsg = root.optString("message", "").ifBlank {
                    root.optString("code", "服务端返回 WS 错误")
                }
                Log.w(TAG, "Server WS error frame: $errMsg")
                PushRuntimeState.update { it.copy(lastError = errMsg) }
            }
            else -> {
                // Other town events (schedule.updated, character.moved, etc.) are consumed by WebView WS
            }
        }
    }

    private fun handleDisconnectLocked(myGen: Long, reason: String, isAuthError: Boolean) {
        if (isDestroyed || myGen != connectionGen) return
        cancelTimersLocked()
        activeWebSocket = null

        val jitter = (jitterRandom.nextDouble() * 0.4) - 0.2
        val delayMs = PushProtocol.computeBackoffDelayMs(reconnectAttempt, isAuthError, jitter)
        reconnectAttempt++

        Log.w(TAG, "Native WS disconnected ($reason); scheduling reconnect in ${delayMs}ms (attempt=$reconnectAttempt)")
        PushRuntimeState.update { state ->
            state.copy(
                serviceRunning = true,
                wsState = if (isAuthError) PushContract.WS_STATE_DISCONNECTED else PushContract.WS_STATE_RECONNECTING,
                lastError = reason
            )
        }
        updateKeepAliveNotification(
            if (isAuthError) "认证失效，请在保活体检页重新签发令牌" else "连接断开，${delayMs / 1000}s 后自动重连..."
        )

        reconnectFuture = executor.schedule({
            if (isDestroyed || myGen != connectionGen) return@schedule
            connectLocked(isReconnect = true)
        }, delayMs, TimeUnit.MILLISECONDS)
    }

    private fun cancelTimersLocked() {
        awaitingPong = false
        heartbeatFuture?.cancel(false)
        heartbeatFuture = null
        pongWatchdogFuture?.cancel(false)
        pongWatchdogFuture = null
        reconnectFuture?.cancel(false)
        reconnectFuture = null
    }

    private fun rememberMsgId(msgId: String): Boolean {
        if (recentMsgIds.contains(msgId)) return false
        recentMsgIds.add(msgId)
        if (recentMsgIds.size > 64) {
            val iter = recentMsgIds.iterator()
            if (iter.hasNext()) {
                iter.next()
                iter.remove()
            }
        }
        return true
    }

    private fun buildKeepAliveNotification(statusText: String): Notification {
        val openIntent = Intent(this, MainActivity::class.java).apply {
            action = Intent.ACTION_VIEW
            data = Uri.parse("rptown://keep-alive")
            putExtra(PushContract.EXTRA_DEEP_LINK_URL, "rptown://keep-alive")
            putExtra(PushContract.EXTRA_DEEP_LINK_PATH, "/keep-alive")
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_NEW_TASK
        }
        val pendingIntent = PendingIntent.getActivity(
            this,
            PushContract.NOTIF_ID_KEEPALIVE,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        return NotificationCompat.Builder(this, PushContract.CHANNEL_KEEPALIVE_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("潮汐小镇 · 后台消息保活")
            .setContentText(statusText)
            .setOngoing(true)
            .setSilent(true)
            .setOnlyAlertOnce(true)
            .setPriority(NotificationCompat.PRIORITY_MIN)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setVisibility(NotificationCompat.VISIBILITY_SECRET)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setContentIntent(pendingIntent)
            .build()
    }

    private fun updateKeepAliveNotification(statusText: String) {
        if (!SystemPushDiagnostics.isNotificationsAuthorized(this)) return
        try {
            NotificationManagerCompat.from(this)
                .notify(PushContract.NOTIF_ID_KEEPALIVE, buildKeepAliveNotification(statusText))
        } catch (err: SecurityException) {
            Log.w(TAG, "Notification permission revoked while updating keepalive notification")
        }
    }

    private fun postChatNotification(msg: IncomingPushMessage) {
        if (!SystemPushDiagnostics.isNotificationsAuthorized(this)) {
            Log.w(TAG, "Notifications not authorized; cannot show chat notification for msg_id=${msg.msgId}")
            return
        }
        val deepLink = PushProtocol.buildChatDeepLink(msg.characterId)
        val launchIntent = Intent(this, MainActivity::class.java).apply {
            action = Intent.ACTION_VIEW
            data = Uri.parse(deepLink.url)
            putExtra(PushContract.EXTRA_DEEP_LINK_URL, deepLink.url)
            putExtra(PushContract.EXTRA_DEEP_LINK_PATH, deepLink.path)
            if (deepLink.characterId != null) {
                putExtra(PushContract.EXTRA_CHARACTER_ID, deepLink.characterId)
            }
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_NEW_TASK
        }
        val notifId = PushContract.NOTIF_ID_CHAT_BASE + ((msg.msgId.hashCode() and 0x7fffffff) % 50_000)
        val pendingIntent = PendingIntent.getActivity(
            this,
            notifId,
            launchIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val notification = NotificationCompat.Builder(this, PushContract.CHANNEL_CHAT_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle(msg.characterName)
            .setContentText(msg.body)
            .setStyle(NotificationCompat.BigTextStyle().bigText(msg.body))
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setCategory(NotificationCompat.CATEGORY_MESSAGE)
            .setVisibility(NotificationCompat.VISIBILITY_PUBLIC)
            .setDefaults(NotificationCompat.DEFAULT_ALL)
            .setAutoCancel(true)
            .setContentIntent(pendingIntent)
            .build()

        try {
            NotificationManagerCompat.from(this).notify(notifId, notification)
        } catch (err: SecurityException) {
            Log.w(TAG, "SecurityException posting chat notification for msg_id=${msg.msgId}")
        }
    }

    private fun postTownEventNotification(event: IncomingTownEventPush) {
        if (!SystemPushDiagnostics.isNotificationsAuthorized(this)) {
            Log.w(TAG, "Notifications not authorized; cannot show town event msg_id=${event.msgId}")
            return
        }

        val deepLink = PushProtocol.resolveTownEventDeepLink(event.deepLinkPath, event.characterId)
        val launchIntent = Intent(this, MainActivity::class.java).apply {
            action = Intent.ACTION_VIEW
            data = Uri.parse(deepLink.url)
            putExtra(PushContract.EXTRA_DEEP_LINK_URL, deepLink.url)
            putExtra(PushContract.EXTRA_DEEP_LINK_PATH, deepLink.path)
            if (deepLink.characterId != null) {
                putExtra(PushContract.EXTRA_CHARACTER_ID, deepLink.characterId)
            }
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_NEW_TASK
        }
        val notifId = PushContract.NOTIF_ID_TOWN_EVENT_BASE +
            ((event.msgId.hashCode() and Int.MAX_VALUE) % 50_000)
        val pendingIntent = PendingIntent.getActivity(
            this,
            notifId,
            launchIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val notification = NotificationCompat.Builder(this, PushContract.CHANNEL_TOWN_EVENTS_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle(event.title)
            .setContentText(event.body)
            .setStyle(NotificationCompat.BigTextStyle().bigText(event.body))
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setCategory(NotificationCompat.CATEGORY_SOCIAL)
            .setVisibility(NotificationCompat.VISIBILITY_PUBLIC)
            .setDefaults(NotificationCompat.DEFAULT_ALL)
            .setAutoCancel(true)
            .setContentIntent(pendingIntent)
            .build()

        try {
            NotificationManagerCompat.from(this).notify(notifId, notification)
        } catch (err: SecurityException) {
            Log.w(TAG, "SecurityException posting town event notification for msg_id=${event.msgId}")
        }
    }

    companion object {
        private const val TAG = "CompanionPushService"
        const val ACTION_START = "com.rptown.app.action.START_PUSH_SERVICE"
        const val ACTION_STOP = "com.rptown.app.action.STOP_PUSH_SERVICE"
        const val EXTRA_START_REASON = "com.rptown.app.extra.START_REASON"

        fun createStartIntent(context: Context, reason: String = "manual"): Intent {
            return Intent(context, CompanionPushService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_START_REASON, reason)
            }
        }

        fun stop(context: Context) {
            val stopIntent = Intent(context, CompanionPushService::class.java).apply {
                action = ACTION_STOP
            }
            context.stopService(stopIntent)
        }
    }
}
