package com.rptown.app

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log
import androidx.core.content.ContextCompat

/**
 * Restores the `remoteMessaging` foreground push service after device reboot
 * or app package replacement when previously enabled with valid credentials.
 */
class BootReceiver : BroadcastReceiver() {

    override fun onReceive(context: Context, intent: Intent?) {
        val action = intent?.action ?: return
        if (action != Intent.ACTION_BOOT_COMPLETED && action != Intent.ACTION_MY_PACKAGE_REPLACED) {
            return
        }

        val appContext = context.applicationContext
        val store = PushConfigStore(appContext)
        val config = store.loadConfig()
        if (config == null || !config.autoStartEnabled) {
            Log.i(TAG, "Skip boot restore ($action): push service not enabled or credentials absent")
            return
        }

        try {
            NotificationChannels.ensureChannels(appContext)
            val serviceIntent = CompanionPushService.createStartIntent(appContext, reason = action)
            ContextCompat.startForegroundService(appContext, serviceIntent)
            Log.i(TAG, "Triggered CompanionPushService restore on $action")
        } catch (err: Exception) {
            val detail = "${err.javaClass.simpleName}: ${err.message ?: "unknown error"}"
            Log.w(TAG, "Failed to start CompanionPushService on $action: $detail")
            PushRuntimeState.update { state ->
                state.copy(
                    serviceRunning = false,
                    wsState = PushContract.WS_STATE_DISCONNECTED,
                    lastError = "开机自启拉起失败（$detail）"
                )
            }
        }
    }

    companion object {
        private const val TAG = "BootReceiver"
    }
}
