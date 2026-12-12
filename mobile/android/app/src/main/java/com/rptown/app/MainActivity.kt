package com.rptown.app

import android.content.Intent
import android.os.Bundle
import com.getcapacitor.BridgeActivity

/**
 * Main Capacitor 8 BridgeActivity.
 * Guards against unconfirmed/corrupted Web Bundle OTA paths before bridge initialization,
 * registers the native `CompanionPush` and `AppUpdater` plugins,
 * and forwards Deep Link intents (cold and warm start) through the bridge.
 */
class MainActivity : BridgeActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        AppUpdaterPlugin.guardBeforeBridgeCreate(applicationContext)
        registerPlugin(PushPlugin::class.java)
        registerPlugin(AppUpdaterPlugin::class.java)
        super.onCreate(savedInstanceState)
    }

    override fun onStart() {
        PushRuntimeState.setAppInForeground(true)
        super.onStart()
    }

    override fun onStop() {
        PushRuntimeState.setAppInForeground(false)
        super.onStop()
    }

    override fun onNewIntent(intent: Intent) {
        setIntent(intent)
        super.onNewIntent(intent)
    }
}
