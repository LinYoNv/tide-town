package com.rptown.app

import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.PackageInfo
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
import androidx.core.content.FileProvider
import androidx.core.content.pm.PackageInfoCompat
import com.getcapacitor.JSObject
import com.getcapacitor.Plugin
import com.getcapacitor.PluginCall
import com.getcapacitor.PluginMethod
import com.getcapacitor.annotation.CapacitorPlugin
import com.getcapacitor.plugin.WebView as CapWebView
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import java.util.zip.ZipInputStream

/**
 * Capacitor 8 native bridge plugin (`AppUpdater`) providing Android 16 in-app OTA updates:
 * - Native package version, unknown-sources permission, and active Web Bundle inspection (`getAppInfo`)
 * - Authenticated OkHttp streaming APK download + SHA-256 verification + system installer launch
 * - Zero-dependency Capacitor 8 Web Bundle OTA (`downloadAndApplyWebBundle`, `confirmWebBundleReady`,
 *   `resetWebBundle`) with strict Zip Slip / zip-bomb defense, SHA-256 verification, atomic swap,
 *   and anti-brick automatic rollback (`guardBeforeBridgeCreate`)
 */
@CapacitorPlugin(name = AppUpdaterContract.PLUGIN_NAME)
class AppUpdaterPlugin : Plugin() {

    private lateinit var okHttpClient: OkHttpClient
    private lateinit var downloadExecutor: ExecutorService
    private lateinit var prefs: SharedPreferences
    private val mainHandler = Handler(Looper.getMainLooper())

    private val activeSessionRef = AtomicReference<DownloadSession?>(null)

    @Volatile private var pendingApkPath: String? = null
    @Volatile private var pendingApkSha256: String? = null
    @Volatile private var verifiedInSessionLength: Long = -1L
    @Volatile private var verifiedInSessionLastModified: Long = -1L
    @Volatile private var awaitingInstallPermission: Boolean = false

    override fun load() {
        super.load()
        val appContext = context.applicationContext
        prefs = appContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        okHttpClient = OkHttpClient.Builder()
            .connectTimeout(AppUpdaterContract.CONNECT_TIMEOUT_SEC, TimeUnit.SECONDS)
            .readTimeout(AppUpdaterContract.READ_TIMEOUT_SEC, TimeUnit.SECONDS)
            .writeTimeout(AppUpdaterContract.WRITE_TIMEOUT_SEC, TimeUnit.SECONDS)
            .followRedirects(true)
            .followSslRedirects(true)
            .retryOnConnectionFailure(true)
            .build()
        downloadExecutor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "AppUpdaterDownload").apply { isDaemon = true }
        }
        WebBundleStore.reconcileWithCapacitor(appContext, prefs)
        restoreOrPrunePendingState(appContext)
    }

    override fun handleOnResume() {
        super.handleOnResume()
        if (!awaitingInstallPermission || activeSessionRef.get() != null) return

        val appContext = context.applicationContext
        setAwaitingInstallPermission(false)
        if (!canRequestPackageInstalls(appContext) || !hasVerifiedPendingApk(appContext)) return

        installVerifiedPendingApk(
            appContext = appContext,
            apkFile = getTargetApkFile(appContext),
            installingMessage = "已检测到安装权限，正在自动拉起系统安装器...",
            call = null
        )
    }

    override fun handleOnDestroy() {
        mainHandler.removeCallbacksAndMessages(null)
        activeSessionRef.getAndSet(null)?.cancel()
        if (::downloadExecutor.isInitialized) {
            runCatching { downloadExecutor.shutdownNow() }
        }
        if (::okHttpClient.isInitialized) {
            runCatching {
                okHttpClient.dispatcher.executorService.shutdown()
                okHttpClient.connectionPool.evictAll()
            }
        }
        super.handleOnDestroy()
    }

    @PluginMethod
    fun getAppInfo(call: PluginCall) {
        val appContext = context.applicationContext
        val pkgInfo = loadPackageInfo(appContext)
        val versionCode = pkgInfo?.let { PackageInfoCompat.getLongVersionCode(it) } ?: 0L
        val versionName = pkgInfo?.versionName?.takeIf { it.isNotBlank() } ?: "0.0.0"
        val webState = WebBundleStore.readRuntimeInfo(appContext, prefs, bridge?.serverBasePath)

        call.resolve(JSObject().apply {
            put("applicationId", appContext.packageName)
            put("versionCode", versionCode)
            put("versionName", versionName)
            put("canRequestPackageInstalls", canRequestPackageInstalls(appContext))
            put("sdkInt", Build.VERSION.SDK_INT)
            put("hasPendingApk", hasVerifiedPendingApk(appContext))
            putNullable(this, "activeWebBundleId", webState.activeBundleId)
            put("usingWebBundle", webState.usingWebBundle)
            putNullable(this, "lastRollbackBundleId", webState.lastRollbackBundleId)
        })
    }

    @PluginMethod
    fun openInstallPermissionSettings(call: PluginCall) {
        val appContext = context.applicationContext
        val pkg = appContext.packageName
        if (hasVerifiedPendingApk(appContext)) {
            setAwaitingInstallPermission(true)
        }

        val intents = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            arrayOf(
                Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:$pkg")),
                Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", pkg, null))
            )
        } else {
            arrayOf(
                Intent(Settings.ACTION_SECURITY_SETTINGS),
                Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", pkg, null))
            )
        }

        if (launchActivityWithFallback(*intents)) {
            resolveAction(call, true, null, "已打开「允许安装未知来源应用」设置页面")
        } else {
            resolveAction(call, false, AppUpdaterContract.CODE_SETTINGS_OPEN_FAILED, "无法打开系统安装权限设置，请在系统设置中手动开启")
        }
    }

    @PluginMethod
    fun downloadAndInstall(call: PluginCall) {
        val normalizedUrl = AppUpdaterContract.normalizeDownloadUrl(call.getString("downloadUrl"))
        if (normalizedUrl == null) {
            resolveAction(call, false, AppUpdaterContract.CODE_INVALID_DOWNLOAD_URL, "更新包下载地址无效，仅支持 http:// 或 https:// 完整地址")
            return
        }

        val normalizedExpectedSha256 = AppUpdaterContract.normalizeSha256(call.getString("expectedSha256"))
        if (normalizedExpectedSha256 == null) {
            resolveAction(call, false, AppUpdaterContract.CODE_INVALID_SHA256, "缺少有效的 64 位 SHA-256 校验值，已拒绝下载")
            return
        }

        val session = DownloadSession()
        if (!activeSessionRef.compareAndSet(null, session)) {
            resolveAction(call, false, AppUpdaterContract.CODE_DOWNLOAD_IN_PROGRESS, "更新包正在下载中，请稍候")
            return
        }

        // Clear previous staged metadata so a failed new download can never install a stale APK.
        clearPendingApkState()

        val appContext = context.applicationContext
        val explicitToken = call.getString("token")
        val versionName = call.getString("versionName")?.trim()?.takeIf { it.isNotEmpty() }
        val versionCode = call.data?.optLong("versionCode", -1L)?.takeIf { it > 0L }

        try {
            downloadExecutor.execute {
                executeDownloadAndInstall(
                    call = call,
                    session = session,
                    appContext = appContext,
                    normalizedUrl = normalizedUrl,
                    explicitToken = explicitToken,
                    expectedSha256 = normalizedExpectedSha256,
                    versionName = versionName,
                    versionCode = versionCode
                )
            }
        } catch (_: RejectedExecutionException) {
            activeSessionRef.compareAndSet(session, null)
            resolveAction(call, false, AppUpdaterContract.CODE_DOWNLOAD_FAILED, "更新服务已停止，请重试")
        }
    }

    @PluginMethod
    fun installDownloadedApk(call: PluginCall) {
        if (activeSessionRef.get() != null) {
            resolveAction(call, false, AppUpdaterContract.CODE_DOWNLOAD_IN_PROGRESS, "更新包正在下载中，请稍候")
            return
        }

        val appContext = context.applicationContext
        if (!hasVerifiedPendingApk(appContext)) {
            resolveAction(call, false, AppUpdaterContract.CODE_NO_PENDING_APK, "本地暂无已校验的安装包，请先重新下载")
            return
        }

        val apkFile = getTargetApkFile(appContext)
        val fileSize = apkFile.length()
        if (!canRequestPackageInstalls(appContext)) {
            setAwaitingInstallPermission(true)
            emitProgress(AppUpdaterContract.PHASE_PERMISSION_REQUIRED, fileSize, fileSize, 100, PERMISSION_REQUIRED_MESSAGE)
            call.resolve(permissionRequiredResult())
            return
        }

        setAwaitingInstallPermission(false)
        installVerifiedPendingApk(
            appContext = appContext,
            apkFile = apkFile,
            installingMessage = "安装包校验通过，正在拉起系统安装器...",
            call = call
        )
    }

    @PluginMethod
    fun cancelDownload(call: PluginCall) {
        val session = activeSessionRef.get()
        if (session != null) {
            session.cancel()
            resolveAction(call, true, null, "已请求取消更新包下载")
            return
        }

        val appContext = context.applicationContext
        val strayPart = getPartApkFile(appContext)
        if (strayPart.exists()) {
            strayPart.delete()
        }
        cleanupStaleWebPartFiles(appContext)
        resolveAction(call, true, null, "当前没有进行中的下载任务")
    }

    @PluginMethod
    fun downloadAndApplyWebBundle(call: PluginCall) {
        val normalizedUrl = AppUpdaterContract.normalizeDownloadUrl(call.getString("downloadUrl"))
        if (normalizedUrl == null) {
            resolveAction(call, false, AppUpdaterContract.CODE_INVALID_DOWNLOAD_URL, "热更新包下载地址无效，仅支持 http:// 或 https:// 完整地址")
            return
        }

        val normalizedExpectedSha256 = AppUpdaterContract.normalizeSha256(call.getString("expectedSha256"))
        if (normalizedExpectedSha256 == null) {
            resolveAction(call, false, AppUpdaterContract.CODE_INVALID_SHA256, "缺少有效的 64 位 SHA-256 校验值，已拒绝热更新")
            return
        }

        val normalizedBundleId = AppUpdaterContract.normalizeBundleId(call.getString("bundleId"))
        if (normalizedBundleId == null) {
            resolveAction(call, false, AppUpdaterContract.CODE_INVALID_BUNDLE_ID, "热更新包标识格式无效，已拒绝热更新")
            return
        }

        val rawEntryScript = call.getString("entryScript")?.trim()
        val normalizedEntryScript = if (!rawEntryScript.isNullOrEmpty()) {
            AppUpdaterContract.normalizeEntryScript(rawEntryScript) ?: run {
                resolveAction(call, false, AppUpdaterContract.CODE_INVALID_ENTRY_SCRIPT, "热更新包入口脚本名格式无效，已拒绝热更新")
                return
            }
        } else {
            null
        }

        if (bridge == null) {
            resolveAction(call, false, AppUpdaterContract.CODE_BRIDGE_UNAVAILABLE, "WebView 桥接尚未就绪，请稍后重试")
            return
        }

        val session = DownloadSession()
        if (!activeSessionRef.compareAndSet(null, session)) {
            resolveAction(call, false, AppUpdaterContract.CODE_DOWNLOAD_IN_PROGRESS, "更新包正在下载中，请稍候")
            return
        }

        val appContext = context.applicationContext
        val explicitToken = call.getString("token")

        try {
            downloadExecutor.execute {
                executeDownloadAndApplyWebBundle(
                    call = call,
                    session = session,
                    appContext = appContext,
                    normalizedUrl = normalizedUrl,
                    explicitToken = explicitToken,
                    expectedSha256 = normalizedExpectedSha256,
                    bundleId = normalizedBundleId,
                    entryScript = normalizedEntryScript
                )
            }
        } catch (_: RejectedExecutionException) {
            activeSessionRef.compareAndSet(session, null)
            resolveAction(call, false, AppUpdaterContract.CODE_DOWNLOAD_FAILED, "更新服务已停止，请重试")
        }
    }

    @PluginMethod
    fun confirmWebBundleReady(call: PluginCall) {
        val appContext = context.applicationContext
        val state = WebBundleStore.confirmReady(appContext, prefs, bridge?.serverBasePath)
        call.resolve(JSObject().apply {
            put("ok", true)
            putNullable(this, "activeWebBundleId", state.activeBundleId)
            put("usingWebBundle", state.usingWebBundle)
        })
    }

    @PluginMethod
    fun resetWebBundle(call: PluginCall) {
        if (activeSessionRef.get() != null) {
            resolveAction(call, false, AppUpdaterContract.CODE_DOWNLOAD_IN_PROGRESS, "更新包正在下载中，请稍候")
            return
        }

        val appContext = context.applicationContext
        WebBundleStore.resetToBuiltIn(appContext, prefs)
        Log.i(TAG, "Reset web bundle preference to built-in APK assets; scheduling WebView reload")

        call.resolve(JSObject().apply {
            put("ok", true)
            put("reloading", true)
            put("message", "已恢复内置网页版本，正在刷新界面...")
        })

        mainHandler.postDelayed({
            try {
                val liveBridge = bridge
                if (liveBridge != null) {
                    liveBridge.setServerAssetPath(CAPACITOR_ASSET_PATH)
                } else {
                    Log.w(TAG, "Bridge unavailable during resetWebBundle reload; built-in assets will load on next start")
                }
            } catch (err: Exception) {
                Log.e(TAG, "Failed to reload built-in APK assets in resetWebBundle", err)
            }
        }, AppUpdaterContract.WEB_BUNDLE_RELOAD_DELAY_MS)
    }

    private fun executeDownloadAndInstall(
        call: PluginCall,
        session: DownloadSession,
        appContext: Context,
        normalizedUrl: String,
        explicitToken: String?,
        expectedSha256: String,
        versionName: String?,
        versionCode: Long?
    ) {
        val updatesDir = getUpdatesDir(appContext)
        val partFile = File(updatesDir, AppUpdaterContract.PART_FILE_NAME)
        val targetFile = File(updatesDir, AppUpdaterContract.APK_FILE_NAME)
        val versionLabel = versionName?.let { "v$it" }
        var downloadedBytes = 0L
        var totalBytes = -1L

        try {
            if (!updatesDir.exists() && !updatesDir.mkdirs()) {
                throw IOException("无法创建更新缓存目录")
            }
            if (partFile.exists() && !partFile.delete()) {
                throw IOException("无法清理旧的临时下载文件")
            }

            val resolvedToken = resolveDownloadToken(appContext, explicitToken)
            val requestBuilder = Request.Builder()
                .url(normalizedUrl)
                .header("Accept", "${AppUpdaterContract.APK_MIME_TYPE}, application/octet-stream, */*")
                .header("Cache-Control", "no-cache")
            if (resolvedToken != null) {
                requestBuilder.header("Authorization", "Bearer $resolvedToken")
            }

            Log.i(
                TAG,
                "Starting APK download (url=${AppUpdaterContract.redactUrlForLog(normalizedUrl)}, " +
                    "version=${versionName ?: "-"}#${versionCode ?: -1L}, " +
                    "auth=${if (resolvedToken != null) PushProtocol.maskTokenTail(resolvedToken) else "none"})"
            )

            emitProgress(
                AppUpdaterContract.PHASE_DOWNLOADING,
                0L,
                -1L,
                -1,
                versionLabel?.let { "正在连接并下载 $it..." } ?: "正在连接并下载更新包..."
            )

            val newCall = okHttpClient.newCall(requestBuilder.build())
            session.callRef.set(newCall)
            if (session.cancelled.get()) {
                newCall.cancel()
                throw DownloadCancelledException()
            }

            newCall.execute().use { response ->
                if (!response.isSuccessful) {
                    val code = response.code
                    val msg = when (code) {
                        401, 403 -> "下载认证失败（HTTP $code），请重新登录后重试"
                        404 -> "服务端暂未发布可下载的安装包（HTTP 404）"
                        else -> "下载更新包失败（HTTP $code），请稍后重试"
                    }
                    Log.w(TAG, "APK download failed with HTTP $code")
                    emitProgress(AppUpdaterContract.PHASE_ERROR, 0L, -1L, -1, msg)
                    call.resolve(JSObject().apply {
                        put("ok", false)
                        put("code", AppUpdaterContract.CODE_HTTP_ERROR)
                        put("httpStatus", code)
                        put("message", msg)
                    })
                    return
                }

                val body = response.body ?: throw IOException("服务端返回空安装包内容")
                totalBytes = body.contentLength()
                val digest = MessageDigest.getInstance("SHA-256")
                var lastEmitAt = SystemClock.elapsedRealtime()

                emitProgress(
                    AppUpdaterContract.PHASE_DOWNLOADING,
                    0L,
                    totalBytes,
                    AppUpdaterContract.computeProgressPercent(0L, totalBytes),
                    versionLabel?.let { "正在下载 $it..." } ?: "正在下载更新包..."
                )

                FileOutputStream(partFile).use { fos ->
                    body.byteStream().use { input ->
                        val buffer = ByteArray(STREAM_BUFFER_SIZE)
                        while (true) {
                            if (session.isCancelled()) throw DownloadCancelledException()
                            val read = input.read(buffer)
                            if (read == -1) break
                            fos.write(buffer, 0, read)
                            digest.update(buffer, 0, read)
                            downloadedBytes += read

                            val now = SystemClock.elapsedRealtime()
                            if (now - lastEmitAt >= AppUpdaterContract.PROGRESS_THROTTLE_MS) {
                                lastEmitAt = now
                                val pct = AppUpdaterContract.computeProgressPercent(downloadedBytes, totalBytes)
                                emitProgress(
                                    AppUpdaterContract.PHASE_DOWNLOADING,
                                    downloadedBytes,
                                    totalBytes,
                                    pct,
                                    if (pct >= 0) "正在下载更新包（$pct%）" else "正在下载更新包..."
                                )
                            }
                        }
                        fos.flush()
                        runCatching { fos.fd.sync() }
                    }
                }

                if (session.isCancelled()) throw DownloadCancelledException()
                if (downloadedBytes <= 0L) {
                    partFile.delete()
                    emitErrorAndResolve(call, AppUpdaterContract.CODE_DOWNLOAD_FAILED, "下载的安装包为空，请稍后重试", 0L, totalBytes, 0)
                    return
                }

                val effectiveTotal = if (totalBytes > 0L) totalBytes else downloadedBytes
                emitProgress(AppUpdaterContract.PHASE_VERIFYING, downloadedBytes, effectiveTotal, 100, "正在校验安装包 SHA-256 完整性...")

                val actualSha256 = AppUpdaterContract.bytesToHexLower(digest.digest())
                if (!AppUpdaterContract.isSha256Match(actualSha256, expectedSha256)) {
                    partFile.delete()
                    Log.w(TAG, "APK SHA-256 mismatch: expected=${expectedSha256.take(12)}..., actual=${actualSha256.take(12)}...")
                    emitErrorAndResolve(call, AppUpdaterContract.CODE_SHA256_MISMATCH, SHA256_MISMATCH_MESSAGE, downloadedBytes, effectiveTotal, 100)
                    return
                }

                if (session.isCancelled()) throw DownloadCancelledException()
                if (!replaceAtomically(partFile, targetFile)) {
                    throw IOException("保存已校验的安装包失败")
                }
                cleanupStaleUpdateFiles(updatesDir, keepFile = targetFile)

                val installedCode = loadPackageInfo(appContext)?.let { PackageInfoCompat.getLongVersionCode(it) } ?: 0L
                recordPendingApkState(targetFile, actualSha256, installedCode)
                Log.i(TAG, "APK verified and staged (${targetFile.length()} bytes, sha256=${actualSha256.take(12)}...)")

                if (!canRequestPackageInstalls(appContext)) {
                    setAwaitingInstallPermission(true)
                    emitProgress(AppUpdaterContract.PHASE_PERMISSION_REQUIRED, downloadedBytes, effectiveTotal, 100, PERMISSION_REQUIRED_MESSAGE)
                    call.resolve(permissionRequiredResult())
                    return
                }

                setAwaitingInstallPermission(false)
                launchInstallerAndResolve(appContext, targetFile, effectiveTotal, "安装包校验通过，正在拉起系统安装器...", call)
            }
        } catch (_: DownloadCancelledException) {
            partFile.delete()
            Log.i(TAG, "APK download cancelled by user")
            emitCancelledAndResolve(call, downloadedBytes, totalBytes)
        } catch (err: IOException) {
            partFile.delete()
            if (session.isCancelled()) {
                Log.i(TAG, "APK download cancelled during I/O")
                emitCancelledAndResolve(call, downloadedBytes, totalBytes)
            } else {
                val detail = err.message?.takeIf { it.isNotBlank() } ?: err.javaClass.simpleName
                Log.w(TAG, "APK download I/O error: $detail")
                emitErrorAndResolve(call, AppUpdaterContract.CODE_DOWNLOAD_FAILED, "下载更新包中断：$detail", downloadedBytes, totalBytes)
            }
        } catch (err: Exception) {
            partFile.delete()
            val detail = err.message?.takeIf { it.isNotBlank() } ?: err.javaClass.simpleName
            Log.e(TAG, "Unexpected APK download error", err)
            emitErrorAndResolve(call, AppUpdaterContract.CODE_DOWNLOAD_FAILED, "下载更新包失败：$detail", downloadedBytes, totalBytes)
        } finally {
            session.callRef.set(null)
            activeSessionRef.compareAndSet(session, null)
        }
    }

    private fun executeDownloadAndApplyWebBundle(
        call: PluginCall,
        session: DownloadSession,
        appContext: Context,
        normalizedUrl: String,
        explicitToken: String?,
        expectedSha256: String,
        bundleId: String,
        entryScript: String?
    ) {
        val webUpdatesDir = WebBundleStore.getWebUpdatesDir(appContext)
        val bundlesRoot = WebBundleStore.getWebBundlesDir(appContext)
        val partFile = File(webUpdatesDir, "$bundleId.zip.part")
        val stagingDir = File(bundlesRoot, ".staging-$bundleId")
        val targetDir = File(bundlesRoot, bundleId)
        var downloadedBytes = 0L
        var totalBytes = -1L

        try {
            if (!webUpdatesDir.exists() && !webUpdatesDir.mkdirs()) {
                throw IOException("无法创建热更新缓存目录")
            }
            if (!bundlesRoot.exists() && !bundlesRoot.mkdirs()) {
                throw IOException("无法创建热更新包存储目录")
            }
            if (partFile.exists() && !partFile.delete()) {
                throw IOException("无法清理旧的热更新临时文件")
            }

            val resolvedToken = resolveDownloadToken(appContext, explicitToken)
            val requestBuilder = Request.Builder()
                .url(normalizedUrl)
                .header("Accept", "${AppUpdaterContract.ZIP_MIME_TYPE}, application/octet-stream, */*")
                .header("Cache-Control", "no-cache")
            if (resolvedToken != null) {
                requestBuilder.header("Authorization", "Bearer $resolvedToken")
            }

            Log.i(
                TAG,
                "Starting Web Bundle download (bundleId=$bundleId, url=${AppUpdaterContract.redactUrlForLog(normalizedUrl)}, " +
                    "entry=${entryScript ?: "-"}, auth=${if (resolvedToken != null) PushProtocol.maskTokenTail(resolvedToken) else "none"})"
            )

            emitProgress(
                AppUpdaterContract.PHASE_DOWNLOADING,
                0L,
                -1L,
                -1,
                "正在连接并下载界面热更新包..."
            )

            val newCall = okHttpClient.newCall(requestBuilder.build())
            session.callRef.set(newCall)
            if (session.cancelled.get()) {
                newCall.cancel()
                throw DownloadCancelledException()
            }

            newCall.execute().use { response ->
                if (!response.isSuccessful) {
                    val code = response.code
                    val msg = when (code) {
                        401, 403 -> "下载认证失败（HTTP $code），请重新登录后重试"
                        404 -> "服务端暂未发布可下载的前端热更新包（HTTP 404）"
                        else -> "下载热更新包失败（HTTP $code），请稍后重试"
                    }
                    Log.w(TAG, "Web Bundle download failed with HTTP $code (bundleId=$bundleId)")
                    emitProgress(AppUpdaterContract.PHASE_ERROR, 0L, -1L, -1, msg)
                    call.resolve(JSObject().apply {
                        put("ok", false)
                        put("code", AppUpdaterContract.CODE_HTTP_ERROR)
                        put("httpStatus", code)
                        put("message", msg)
                    })
                    return
                }

                val body = response.body ?: throw IOException("服务端返回空热更新包内容")
                totalBytes = body.contentLength()
                if (totalBytes > AppUpdaterContract.WEB_BUNDLE_MAX_UNCOMPRESSED_BYTES) {
                    throw ZipLimitExceededException("热更新包体积超过 50 MB 安全上限，已中止下载")
                }

                val digest = MessageDigest.getInstance("SHA-256")
                var lastEmitAt = SystemClock.elapsedRealtime()

                emitProgress(
                    AppUpdaterContract.PHASE_DOWNLOADING,
                    0L,
                    totalBytes,
                    AppUpdaterContract.computeProgressPercent(0L, totalBytes),
                    "正在下载界面热更新包..."
                )

                FileOutputStream(partFile).use { fos ->
                    body.byteStream().use { input ->
                        val buffer = ByteArray(STREAM_BUFFER_SIZE)
                        while (true) {
                            if (session.isCancelled()) throw DownloadCancelledException()
                            val read = input.read(buffer)
                            if (read == -1) break
                            downloadedBytes += read
                            if (downloadedBytes > AppUpdaterContract.WEB_BUNDLE_MAX_UNCOMPRESSED_BYTES) {
                                throw ZipLimitExceededException("热更新包下载体积超过 50 MB 安全上限，已中止")
                            }
                            fos.write(buffer, 0, read)
                            digest.update(buffer, 0, read)

                            val now = SystemClock.elapsedRealtime()
                            if (now - lastEmitAt >= AppUpdaterContract.PROGRESS_THROTTLE_MS) {
                                lastEmitAt = now
                                val pct = AppUpdaterContract.computeProgressPercent(downloadedBytes, totalBytes)
                                emitProgress(
                                    AppUpdaterContract.PHASE_DOWNLOADING,
                                    downloadedBytes,
                                    totalBytes,
                                    pct,
                                    if (pct >= 0) "正在下载界面热更新包（$pct%）" else "正在下载界面热更新包..."
                                )
                            }
                        }
                        fos.flush()
                        runCatching { fos.fd.sync() }
                    }
                }

                if (session.isCancelled()) throw DownloadCancelledException()
                if (downloadedBytes <= 0L) {
                    partFile.delete()
                    emitErrorAndResolve(call, AppUpdaterContract.CODE_DOWNLOAD_FAILED, "下载的热更新包为空，请稍后重试", 0L, totalBytes, 0)
                    return
                }

                val effectiveTotal = if (totalBytes > 0L) totalBytes else downloadedBytes
                emitProgress(AppUpdaterContract.PHASE_VERIFYING, downloadedBytes, effectiveTotal, 100, "正在校验热更新包 SHA-256 完整性...")

                val actualSha256 = AppUpdaterContract.bytesToHexLower(digest.digest())
                if (!AppUpdaterContract.isSha256Match(actualSha256, expectedSha256)) {
                    partFile.delete()
                    Log.w(TAG, "Web Bundle SHA-256 mismatch: expected=${expectedSha256.take(12)}..., actual=${actualSha256.take(12)}...")
                    emitErrorAndResolve(call, AppUpdaterContract.CODE_SHA256_MISMATCH, WEB_SHA256_MISMATCH_MESSAGE, downloadedBytes, effectiveTotal, 100)
                    return
                }

                if (session.isCancelled()) throw DownloadCancelledException()
                emitProgress(AppUpdaterContract.PHASE_EXTRACTING, downloadedBytes, effectiveTotal, 100, "正在安全解压界面热更新包...")
                extractWebBundleSafely(partFile, stagingDir, session)
                partFile.delete()

                val validationError = validateExtractedWebBundle(stagingDir, entryScript)
                if (validationError != null) {
                    deleteRecursively(stagingDir)
                    Log.w(TAG, "Web Bundle validation failed for '$bundleId': $validationError")
                    emitErrorAndResolve(call, AppUpdaterContract.CODE_INVALID_WEB_BUNDLE, validationError, downloadedBytes, effectiveTotal, 100)
                    return
                }

                if (session.isCancelled()) throw DownloadCancelledException()
                if (bridge == null) {
                    deleteRecursively(stagingDir)
                    emitErrorAndResolve(call, AppUpdaterContract.CODE_BRIDGE_UNAVAILABLE, "WebView 桥接不可用，无法应用热更新", downloadedBytes, effectiveTotal, 100)
                    return
                }

                if (!replaceDirectoryAtomically(stagingDir, targetDir, bundlesRoot)) {
                    deleteRecursively(stagingDir)
                    throw IOException("原子替换热更新包目录失败")
                }

                val currentNativeCode = loadPackageInfo(appContext)?.let { PackageInfoCompat.getLongVersionCode(it) } ?: 0L
                val persisted = WebBundleStore.activateBundle(appContext, prefs, bundleId, targetDir, currentNativeCode)
                if (!persisted) {
                    throw IOException("持久化热更新配置失败")
                }

                WebBundleStore.pruneOldBundles(bundlesRoot, keepDir = targetDir)
                Log.i(TAG, "Web Bundle '$bundleId' verified, extracted, and persisted (${targetDir.absolutePath})")

                emitProgress(AppUpdaterContract.PHASE_RELOADING, downloadedBytes, effectiveTotal, 100, "界面热更新已就绪，正在刷新页面...")
                call.resolve(JSObject().apply {
                    put("ok", true)
                    put("bundleId", bundleId)
                    put("reloading", true)
                    put("message", "界面热更新已就绪，正在无缝刷新...")
                })

                mainHandler.postDelayed({
                    try {
                        val liveBridge = bridge
                        if (liveBridge != null) {
                            Log.i(TAG, "Reloading WebView from Web Bundle '$bundleId'")
                            liveBridge.setServerBasePath(targetDir.absolutePath)
                        } else {
                            Log.w(TAG, "Bridge unavailable during delayed reload for '$bundleId'; will load on next start")
                        }
                    } catch (err: Exception) {
                        Log.e(TAG, "Failed to switch Capacitor server base path for '$bundleId'", err)
                    }
                }, AppUpdaterContract.WEB_BUNDLE_RELOAD_DELAY_MS)
            }
        } catch (_: DownloadCancelledException) {
            partFile.delete()
            deleteRecursively(stagingDir)
            Log.i(TAG, "Web Bundle download cancelled by user (bundleId=$bundleId)")
            emitCancelledAndResolve(call, downloadedBytes, totalBytes)
        } catch (err: UnsafeZipEntryException) {
            partFile.delete()
            deleteRecursively(stagingDir)
            Log.w(TAG, "Rejected unsafe zip entry in Web Bundle '$bundleId': ${err.entryName}")
            emitErrorAndResolve(call, AppUpdaterContract.CODE_UNSAFE_ZIP_ENTRY, "热更新包包含非法路径，已拒绝解压", downloadedBytes, totalBytes)
        } catch (err: ZipLimitExceededException) {
            partFile.delete()
            deleteRecursively(stagingDir)
            val msg = err.message ?: "热更新包体积超过安全限制，已拒绝解压"
            Log.w(TAG, "Web Bundle '$bundleId' rejected by size/entry limit: $msg")
            emitErrorAndResolve(call, AppUpdaterContract.CODE_ZIP_TOO_LARGE, msg, downloadedBytes, totalBytes)
        } catch (err: IOException) {
            partFile.delete()
            deleteRecursively(stagingDir)
            if (session.isCancelled()) {
                Log.i(TAG, "Web Bundle download cancelled during I/O (bundleId=$bundleId)")
                emitCancelledAndResolve(call, downloadedBytes, totalBytes)
            } else {
                val detail = err.message?.takeIf { it.isNotBlank() } ?: err.javaClass.simpleName
                Log.w(TAG, "Web Bundle download/extract I/O error: $detail")
                emitErrorAndResolve(call, AppUpdaterContract.CODE_DOWNLOAD_FAILED, "热更新失败：$detail", downloadedBytes, totalBytes)
            }
        } catch (err: Exception) {
            partFile.delete()
            deleteRecursively(stagingDir)
            val detail = err.message?.takeIf { it.isNotBlank() } ?: err.javaClass.simpleName
            Log.e(TAG, "Unexpected Web Bundle OTA error", err)
            emitErrorAndResolve(call, AppUpdaterContract.CODE_EXTRACT_FAILED, "应用热更新失败：$detail", downloadedBytes, totalBytes)
        } finally {
            session.callRef.set(null)
            activeSessionRef.compareAndSet(session, null)
        }
    }

    private fun extractWebBundleSafely(zipFile: File, stagingDir: File, session: DownloadSession) {
        if (stagingDir.exists()) {
            deleteRecursively(stagingDir)
        }
        if (!stagingDir.mkdirs()) {
            throw IOException("无法创建热更新解压临时目录")
        }

        val stagingCanonical = stagingDir.canonicalPath
        val stagingPrefix = stagingCanonical + File.separator
        var entryCount = 0
        var totalUncompressedBytes = 0L
        val buffer = ByteArray(STREAM_BUFFER_SIZE)

        ZipInputStream(BufferedInputStream(FileInputStream(zipFile))).use { zis ->
            var entry = zis.nextEntry
            while (entry != null) {
                if (session.isCancelled()) throw DownloadCancelledException()
                entryCount++
                if (entryCount > AppUpdaterContract.WEB_BUNDLE_MAX_ENTRIES) {
                    throw ZipLimitExceededException("热更新包文件数超过安全上限（${AppUpdaterContract.WEB_BUNDLE_MAX_ENTRIES}）")
                }

                val entryName = entry.name
                if (!AppUpdaterContract.isSafeZipEntryName(entryName)) {
                    throw UnsafeZipEntryException(entryName)
                }
                val declaredSize = entry.size
                if (declaredSize > AppUpdaterContract.WEB_BUNDLE_MAX_UNCOMPRESSED_BYTES) {
                    throw ZipLimitExceededException("热更新包单文件体积超过 50 MB 安全上限")
                }

                val outFile = File(stagingDir, entryName)
                val outCanonical = outFile.canonicalPath
                if (!outCanonical.startsWith(stagingPrefix)) {
                    throw UnsafeZipEntryException(entryName)
                }

                if (entry.isDirectory) {
                    if (!outFile.exists() && !outFile.mkdirs()) {
                        throw IOException("无法创建解压子目录")
                    }
                } else {
                    val parent = outFile.parentFile
                    if (parent != null && !parent.exists() && !parent.mkdirs()) {
                        throw IOException("无法创建解压目标父目录")
                    }
                    FileOutputStream(outFile).use { fos ->
                        while (true) {
                            if (session.isCancelled()) throw DownloadCancelledException()
                            val read = zis.read(buffer)
                            if (read == -1) break
                            totalUncompressedBytes += read
                            if (totalUncompressedBytes > AppUpdaterContract.WEB_BUNDLE_MAX_UNCOMPRESSED_BYTES) {
                                throw ZipLimitExceededException("热更新包解压总大小超过 50 MB 安全上限")
                            }
                            fos.write(buffer, 0, read)
                        }
                        fos.flush()
                    }
                }
                zis.closeEntry()
                entry = zis.nextEntry
            }
        }

        if (entryCount == 0) {
            throw IOException("热更新压缩包内无任何文件")
        }
    }

    private fun validateExtractedWebBundle(stagingDir: File, expectedEntryScript: String?): String? {
        val indexFile = File(stagingDir, "index.html")
        if (!indexFile.isFile || indexFile.length() <= 0L) {
            return "热更新包缺少有效的 index.html，已中止应用"
        }
        if (expectedEntryScript != null) {
            val scriptInAssets = File(File(stagingDir, "assets"), expectedEntryScript)
            val scriptInRoot = File(stagingDir, expectedEntryScript)
            val hasScriptFile = (scriptInAssets.isFile && scriptInAssets.length() > 0L) ||
                (scriptInRoot.isFile && scriptInRoot.length() > 0L)
            val indexText = readSmallUtf8File(indexFile, MAX_INDEX_HTML_BYTES)
            val referencedInIndex = indexText?.contains(expectedEntryScript) == true
            if (!hasScriptFile || !referencedInIndex) {
                return "热更新包入口脚本校验失败（缺少 $expectedEntryScript），已中止应用"
            }
        }
        return null
    }

    private fun replaceDirectoryAtomically(stagingDir: File, targetDir: File, bundlesRoot: File): Boolean {
        if (!targetDir.exists()) {
            return stagingDir.renameTo(targetDir)
        }
        val backupDir = File(bundlesRoot, ".old-${targetDir.name}-${System.currentTimeMillis()}")
        if (backupDir.exists()) {
            deleteRecursively(backupDir)
        }
        if (!targetDir.renameTo(backupDir)) {
            return false
        }
        if (stagingDir.renameTo(targetDir)) {
            deleteRecursively(backupDir)
            return true
        }
        // Best-effort restore on rename failure so active bundle stays intact.
        backupDir.renameTo(targetDir)
        return false
    }

    private fun cleanupStaleWebPartFiles(appContext: Context) {
        val webUpdatesDir = WebBundleStore.getWebUpdatesDir(appContext)
        val children = webUpdatesDir.listFiles() ?: return
        for (child in children) {
            if (child.isFile && child.name.endsWith(".part")) {
                child.delete()
            }
        }
    }

    private fun readSmallUtf8File(file: File, maxBytes: Long): String? {
        if (!file.isFile || file.length() <= 0L || file.length() > maxBytes) return null
        return try {
            FileInputStream(file).use { fis ->
                String(fis.readBytes(), StandardCharsets.UTF_8)
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun installVerifiedPendingApk(
        appContext: Context,
        apkFile: File,
        installingMessage: String,
        call: PluginCall?
    ) {
        val fileSize = apkFile.length()
        if (isVerifiedInCurrentSession(apkFile)) {
            launchInstallerAndResolve(appContext, apkFile, fileSize, installingMessage, call)
            return
        }

        val expectedSha = pendingApkSha256
        if (expectedSha == null) {
            clearPendingApkState()
            if (call != null) {
                resolveAction(call, false, AppUpdaterContract.CODE_NO_PENDING_APK, "本地安装包校验信息已失效，请重新下载")
            }
            return
        }

        try {
            downloadExecutor.execute {
                if (activeSessionRef.get() != null) {
                    if (call != null) {
                        resolveAction(call, false, AppUpdaterContract.CODE_DOWNLOAD_IN_PROGRESS, "更新包正在下载中，请稍候")
                    }
                    return@execute
                }
                emitProgress(AppUpdaterContract.PHASE_VERIFYING, fileSize, fileSize, 100, "正在复核安装包完整性...")
                val actualSha = computeFileSha256(apkFile)
                if (!AppUpdaterContract.isSha256Match(actualSha, expectedSha)) {
                    apkFile.delete()
                    clearPendingApkState()
                    if (call != null) {
                        emitErrorAndResolve(call, AppUpdaterContract.CODE_SHA256_MISMATCH, SHA256_MISMATCH_MESSAGE, fileSize, fileSize, 100)
                    } else {
                        emitProgress(AppUpdaterContract.PHASE_ERROR, fileSize, fileSize, 100, "缓存的安装包完整性校验失效，请重新下载")
                    }
                    return@execute
                }
                markVerifiedInCurrentSession(apkFile)
                launchInstallerAndResolve(appContext, apkFile, fileSize, installingMessage, call)
            }
        } catch (_: RejectedExecutionException) {
            if (call != null) {
                resolveAction(call, false, AppUpdaterContract.CODE_INSTALL_LAUNCH_FAILED, "安装调度失败，请重试")
            }
        }
    }

    private fun launchInstallerAndResolve(
        appContext: Context,
        apkFile: File,
        totalBytes: Long,
        installingMessage: String,
        call: PluginCall?
    ) {
        val fileLen = apkFile.length()
        val effectiveTotal = if (totalBytes > 0L) totalBytes else fileLen
        emitProgress(AppUpdaterContract.PHASE_INSTALLING, fileLen, effectiveTotal, 100, installingMessage)
        try {
            val apkUri = FileProvider.getUriForFile(appContext, "${appContext.packageName}.fileprovider", apkFile)
            val installIntent = Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(apkUri, AppUpdaterContract.APK_MIME_TYPE)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            (activity ?: appContext).startActivity(installIntent)
            call?.resolve(JSObject().apply {
                put("ok", true)
                put("installing", true)
                put("message", "已拉起系统安装器，请按系统提示完成更新")
            })
        } catch (err: Exception) {
            val detail = err.message?.takeIf { it.isNotBlank() } ?: err.javaClass.simpleName
            val msg = "拉起系统安装器失败：$detail"
            Log.e(TAG, "Failed to launch system installer", err)
            if (call != null) {
                emitErrorAndResolve(call, AppUpdaterContract.CODE_INSTALL_LAUNCH_FAILED, msg, fileLen, effectiveTotal, 100)
            } else {
                emitProgress(AppUpdaterContract.PHASE_ERROR, fileLen, effectiveTotal, 100, msg)
            }
        }
    }

    private fun resolveDownloadToken(appContext: Context, rawExplicitToken: String?): String? {
        val explicit = AppUpdaterContract.resolveAuthToken(rawExplicitToken, null)
        if (explicit != null) return explicit
        val fallback = try {
            PushConfigStore(appContext).loadConfig()?.token
        } catch (err: Exception) {
            Log.w(TAG, "Unable to read fallback token from PushConfigStore (${err.javaClass.simpleName})")
            null
        }
        return AppUpdaterContract.resolveAuthToken(null, fallback)
    }

    private fun restoreOrPrunePendingState(appContext: Context) {
        val targetFile = getTargetApkFile(appContext)
        val storedSha = AppUpdaterContract.normalizeSha256(prefs.getString(KEY_PENDING_SHA256, null))
        val downloadedFromCode = prefs.getLong(KEY_DOWNLOADED_FROM_CODE, -1L)
        val currentCode = loadPackageInfo(appContext)?.let { PackageInfoCompat.getLongVersionCode(it) } ?: 0L

        if (downloadedFromCode > 0L && currentCode > downloadedFromCode) {
            if (targetFile.exists()) targetFile.delete()
            clearPendingApkState()
            return
        }

        if (storedSha != null && targetFile.isFile && targetFile.length() > 0L) {
            pendingApkPath = targetFile.absolutePath
            pendingApkSha256 = storedSha
            awaitingInstallPermission = prefs.getBoolean(KEY_AWAITING_INSTALL_PERMISSION, false)
        } else {
            clearPendingApkState()
        }
    }

    private fun recordPendingApkState(apkFile: File, sha256: String, installedCode: Long) {
        pendingApkPath = apkFile.absolutePath
        pendingApkSha256 = sha256
        markVerifiedInCurrentSession(apkFile)
        prefs.edit()
            .putString(KEY_PENDING_SHA256, sha256)
            .putLong(KEY_DOWNLOADED_FROM_CODE, installedCode)
            .apply()
    }

    private fun clearPendingApkState() {
        pendingApkPath = null
        pendingApkSha256 = null
        verifiedInSessionLength = -1L
        verifiedInSessionLastModified = -1L
        awaitingInstallPermission = false
        if (::prefs.isInitialized) {
            prefs.edit()
                .remove(KEY_PENDING_SHA256)
                .remove(KEY_DOWNLOADED_FROM_CODE)
                .putBoolean(KEY_AWAITING_INSTALL_PERMISSION, false)
                .apply()
        }
    }

    private fun setAwaitingInstallPermission(awaiting: Boolean) {
        awaitingInstallPermission = awaiting
        if (::prefs.isInitialized) {
            prefs.edit().putBoolean(KEY_AWAITING_INSTALL_PERMISSION, awaiting).apply()
        }
    }

    private fun markVerifiedInCurrentSession(apkFile: File) {
        verifiedInSessionLength = apkFile.length()
        verifiedInSessionLastModified = apkFile.lastModified()
    }

    private fun isVerifiedInCurrentSession(apkFile: File): Boolean {
        return verifiedInSessionLength > 0L &&
            apkFile.isFile &&
            apkFile.length() == verifiedInSessionLength &&
            apkFile.lastModified() == verifiedInSessionLastModified
    }

    private fun hasVerifiedPendingApk(appContext: Context): Boolean {
        val sha = pendingApkSha256 ?: return false
        val path = pendingApkPath ?: return false
        val targetFile = getTargetApkFile(appContext)
        return sha.isNotEmpty() && path == targetFile.absolutePath && targetFile.isFile && targetFile.length() > 0L
    }

    private fun replaceAtomically(partFile: File, targetFile: File): Boolean {
        if (partFile.renameTo(targetFile)) return true
        if (targetFile.exists() && !targetFile.delete()) return false
        return partFile.renameTo(targetFile)
    }

    private fun cleanupStaleUpdateFiles(updatesDir: File, keepFile: File) {
        val children = updatesDir.listFiles() ?: return
        for (child in children) {
            if (child.isFile && child.absolutePath != keepFile.absolutePath) {
                child.delete()
            }
        }
    }

    private fun computeFileSha256(file: File): String? {
        return try {
            val digest = MessageDigest.getInstance("SHA-256")
            FileInputStream(file).use { fis ->
                val buffer = ByteArray(STREAM_BUFFER_SIZE)
                while (true) {
                    val read = fis.read(buffer)
                    if (read == -1) break
                    digest.update(buffer, 0, read)
                }
            }
            AppUpdaterContract.bytesToHexLower(digest.digest())
        } catch (err: Exception) {
            Log.w(TAG, "Failed to compute SHA-256 for pending APK (${err.javaClass.simpleName})")
            null
        }
    }

    private fun getUpdatesDir(appContext: Context): File =
        File(appContext.cacheDir, AppUpdaterContract.UPDATE_DIR_NAME)

    private fun getTargetApkFile(appContext: Context): File =
        File(getUpdatesDir(appContext), AppUpdaterContract.APK_FILE_NAME)

    private fun getPartApkFile(appContext: Context): File =
        File(getUpdatesDir(appContext), AppUpdaterContract.PART_FILE_NAME)

    private fun loadPackageInfo(appContext: Context): PackageInfo? {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                appContext.packageManager.getPackageInfo(
                    appContext.packageName,
                    PackageManager.PackageInfoFlags.of(0)
                )
            } else {
                @Suppress("DEPRECATION")
                appContext.packageManager.getPackageInfo(appContext.packageName, 0)
            }
        } catch (err: Exception) {
            Log.w(TAG, "Failed to load PackageInfo (${err.javaClass.simpleName})")
            null
        }
    }

    private fun canRequestPackageInstalls(appContext: Context): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            appContext.packageManager.canRequestPackageInstalls()
        } else {
            true
        }
    }

    private fun launchActivityWithFallback(vararg intents: Intent): Boolean {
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

    private fun emitProgress(
        phase: String,
        downloadedBytes: Long,
        totalBytes: Long,
        percent: Int,
        message: String
    ) {
        if (!hasListeners(AppUpdaterContract.EVENT_PROGRESS)) return
        notifyListeners(
            AppUpdaterContract.EVENT_PROGRESS,
            JSObject().apply {
                put("phase", phase)
                put("downloadedBytes", downloadedBytes)
                put("totalBytes", totalBytes)
                put("percent", percent)
                put("message", message)
            }
        )
    }

    private fun emitErrorAndResolve(
        call: PluginCall,
        code: String,
        message: String,
        downloadedBytes: Long = 0L,
        totalBytes: Long = -1L,
        percent: Int = AppUpdaterContract.computeProgressPercent(downloadedBytes, totalBytes)
    ) {
        emitProgress(AppUpdaterContract.PHASE_ERROR, downloadedBytes, totalBytes, percent, message)
        resolveAction(call, false, code, message)
    }

    private fun emitCancelledAndResolve(call: PluginCall, downloadedBytes: Long, totalBytes: Long) {
        val msg = "已取消更新包下载"
        val pct = AppUpdaterContract.computeProgressPercent(downloadedBytes, totalBytes)
        emitProgress(AppUpdaterContract.PHASE_CANCELLED, downloadedBytes, totalBytes, pct, msg)
        resolveAction(call, false, AppUpdaterContract.CODE_DOWNLOAD_CANCELLED, msg)
    }

    private fun permissionRequiredResult(): JSObject {
        return JSObject().apply {
            put("ok", false)
            put("code", AppUpdaterContract.CODE_INSTALL_PERMISSION_REQUIRED)
            put("pendingInstall", true)
            put("message", PERMISSION_REQUIRED_MESSAGE)
        }
    }

    private fun resolveAction(call: PluginCall, ok: Boolean, code: String?, message: String) {
        call.resolve(JSObject().apply {
            put("ok", ok)
            if (code != null) put("code", code)
            put("message", message)
        })
    }

    private fun putNullable(obj: JSObject, key: String, value: Any?) {
        if (value == null) {
            obj.put(key, JSONObject.NULL)
        } else {
            obj.put(key, value)
        }
    }

    private class DownloadSession {
        val cancelled = AtomicBoolean(false)
        val callRef = AtomicReference<Call?>(null)

        fun cancel() {
            cancelled.set(true)
            callRef.getAndSet(null)?.cancel()
        }

        fun isCancelled(): Boolean = cancelled.get() || callRef.get()?.isCanceled() == true
    }

    private class DownloadCancelledException : Exception()

    private class UnsafeZipEntryException(val entryName: String?) : Exception("Unsafe zip entry")

    private class ZipLimitExceededException(message: String) : Exception(message)

    companion object {
        private const val TAG = "AppUpdaterPlugin"
        internal const val PREFS_NAME = "app_updater_prefs"
        internal const val CAPACITOR_ASSET_PATH = "public"
        private const val KEY_PENDING_SHA256 = "pending_apk_sha256"
        private const val KEY_DOWNLOADED_FROM_CODE = "downloaded_from_version_code"
        private const val KEY_AWAITING_INSTALL_PERMISSION = "awaiting_install_permission"
        private const val STREAM_BUFFER_SIZE = 16 * 1024
        private const val MAX_INDEX_HTML_BYTES = 512L * 1024L
        private const val SHA256_MISMATCH_MESSAGE = "安装包完整性校验失败，请重试"
        private const val WEB_SHA256_MISMATCH_MESSAGE = "热更新包完整性校验失败，请重试"
        private const val PERMISSION_REQUIRED_MESSAGE =
            "请先开启「允许安装未知来源应用」权限，返回后将自动继续安装"

        /**
         * Must be invoked in `MainActivity.onCreate()` BEFORE `super.onCreate(savedInstanceState)`
         * so Capacitor's Bridge never boots into a missing, corrupted, or unconfirmed white-screen Web Bundle.
         */
        @JvmStatic
        fun guardBeforeBridgeCreate(appContext: Context) {
            WebBundleStore.guardBeforeBridgeCreate(appContext)
        }

        internal fun deleteRecursively(target: File) {
            if (!target.exists()) return
            if (target.isDirectory) {
                target.listFiles()?.forEach { child ->
                    deleteRecursively(child)
                }
            }
            target.delete()
        }
    }
}

internal data class WebBundleRuntimeInfo(
    val activeBundleId: String?,
    val usingWebBundle: Boolean,
    val lastRollbackBundleId: String?
)

/**
 * Persisted Web Bundle OTA metadata & anti-brick boot guard aligned with Capacitor 8
 * `WebView.WEBVIEW_PREFS_NAME` / `WebView.CAP_SERVER_PATH`.
 */
internal object WebBundleStore {
    private const val TAG = "WebBundleStore"
    private const val KEY_ACTIVE_BUNDLE_ID = "web_active_bundle_id"
    private const val KEY_ACTIVE_BUNDLE_PATH = "web_active_bundle_path"
    private const val KEY_ACTIVE_NATIVE_CODE = "web_active_native_code"
    private const val KEY_PENDING_BUNDLE_ID = "web_pending_bundle_id"
    private const val KEY_PENDING_BOOT_ATTEMPTS = "web_pending_boot_attempts"
    private const val KEY_LAST_ROLLBACK_BUNDLE_ID = "web_last_rollback_bundle_id"

    fun getWebUpdatesDir(appContext: Context): File =
        File(appContext.cacheDir, AppUpdaterContract.WEB_UPDATES_DIR_NAME)

    fun getWebBundlesDir(appContext: Context): File =
        File(appContext.filesDir, AppUpdaterContract.WEB_BUNDLES_DIR_NAME)

    fun guardBeforeBridgeCreate(appContext: Context) {
        val ctx = appContext.applicationContext
        try {
            val prefs = ctx.getSharedPreferences(AppUpdaterPlugin.PREFS_NAME, Context.MODE_PRIVATE)
            val capPrefs = ctx.getSharedPreferences(CapWebView.WEBVIEW_PREFS_NAME, Context.MODE_PRIVATE)

            val capPath = capPrefs.getString(CapWebView.CAP_SERVER_PATH, null)?.trim().orEmpty()
            val activeBundleId = AppUpdaterContract.normalizeBundleId(prefs.getString(KEY_ACTIVE_BUNDLE_ID, null))
            val activeBundlePath = prefs.getString(KEY_ACTIVE_BUNDLE_PATH, null)?.trim()?.takeIf { it.isNotEmpty() }
            val activeNativeCode = prefs.getLong(KEY_ACTIVE_NATIVE_CODE, -1L)
            val pendingBundleId = AppUpdaterContract.normalizeBundleId(prefs.getString(KEY_PENDING_BUNDLE_ID, null))
            val pendingBootAttempts = prefs.getInt(KEY_PENDING_BOOT_ATTEMPTS, 0)
            val currentNativeCode = readInstalledVersionCode(ctx)

            // 1. Native APK version changed: cleanly revert to built-in assets without marking a rollback.
            if (activeNativeCode > 0L && currentNativeCode > 0L && currentNativeCode != activeNativeCode) {
                clearCapServerPath(capPrefs)
                clearWebBundleKeys(prefs, clearRollback = true)
                Log.i(TAG, "Native binary changed ($activeNativeCode -> $currentNativeCode); reset Web Bundle to built-in assets")
                return
            }

            // 2. No Capacitor custom path configured: ensure local metadata stays clean.
            if (capPath.isEmpty()) {
                if (activeBundleId != null || activeBundlePath != null || pendingBundleId != null || pendingBootAttempts != 0) {
                    clearWebBundleKeys(prefs, clearRollback = false)
                }
                return
            }

            // 3. CAP_SERVER_PATH points to a missing, escaped, or incomplete bundle directory.
            val pathValid = isValidBundleDirectory(ctx, capPath)
            val metadataConsistent = activeBundleId != null && (activeBundlePath == null || activeBundlePath == capPath)
            if (!pathValid || !metadataConsistent) {
                Log.w(
                    TAG,
                    "CAP_SERVER_PATH invalid or missing index.html (path=$capPath, activeId=$activeBundleId); falling back to built-in assets"
                )
                clearCapServerPath(capPrefs)
                val rollbackId = if (pendingBundleId != null && pendingBundleId == activeBundleId) pendingBundleId else null
                clearWebBundleKeys(prefs, clearRollback = false, recordRollbackId = rollbackId)
                return
            }

            // 4. Anti-brick rollback guard for unconfirmed hot-updated bundles.
            if (pendingBundleId != null && pendingBundleId == activeBundleId) {
                if (AppUpdaterContract.shouldRollbackUnconfirmedBundle(pendingBundleId, activeBundleId, pendingBootAttempts)) {
                    Log.w(
                        TAG,
                        "Web bundle '$pendingBundleId' was not confirmed ready after $pendingBootAttempts boot attempt(s); rolling back to built-in assets"
                    )
                    clearCapServerPath(capPrefs)
                    clearWebBundleKeys(prefs, clearRollback = false, recordRollbackId = pendingBundleId)
                    safeDeleteBundleDir(ctx, File(capPath))
                } else {
                    val nextAttempts = pendingBootAttempts + 1
                    prefs.edit().putInt(KEY_PENDING_BOOT_ATTEMPTS, nextAttempts).commit()
                    Log.i(TAG, "Web bundle '$pendingBundleId' awaiting readiness confirmation (bootAttempts=$nextAttempts)")
                }
            } else if (pendingBundleId != null) {
                prefs.edit()
                    .remove(KEY_PENDING_BUNDLE_ID)
                    .remove(KEY_PENDING_BOOT_ATTEMPTS)
                    .commit()
            }
        } catch (err: Exception) {
            Log.e(TAG, "WebBundle boot guard encountered unexpected error; reverting to built-in assets", err)
            runCatching {
                clearCapServerPath(ctx.getSharedPreferences(CapWebView.WEBVIEW_PREFS_NAME, Context.MODE_PRIVATE))
            }
        }
    }

    fun reconcileWithCapacitor(appContext: Context, prefs: SharedPreferences) {
        val capPrefs = appContext.getSharedPreferences(CapWebView.WEBVIEW_PREFS_NAME, Context.MODE_PRIVATE)
        val capPath = capPrefs.getString(CapWebView.CAP_SERVER_PATH, null)?.trim().orEmpty()
        if (capPath.isEmpty()) {
            val hasStale = prefs.contains(KEY_ACTIVE_BUNDLE_ID) || prefs.contains(KEY_PENDING_BUNDLE_ID)
            if (hasStale) {
                clearWebBundleKeys(prefs, clearRollback = false)
                Log.i(TAG, "Capacitor server path is empty; synced Web Bundle state to built-in assets")
            }
        }
    }

    fun readRuntimeInfo(
        appContext: Context,
        prefs: SharedPreferences,
        bridgeServerBasePath: String?
    ): WebBundleRuntimeInfo {
        val capPrefs = appContext.getSharedPreferences(CapWebView.WEBVIEW_PREFS_NAME, Context.MODE_PRIVATE)
        val capPath = capPrefs.getString(CapWebView.CAP_SERVER_PATH, null)?.trim().orEmpty()
        val activeBundleId = AppUpdaterContract.normalizeBundleId(prefs.getString(KEY_ACTIVE_BUNDLE_ID, null))
        val activeBundlePath = prefs.getString(KEY_ACTIVE_BUNDLE_PATH, null)?.trim()?.takeIf { it.isNotEmpty() }
        val lastRollbackBundleId = AppUpdaterContract.normalizeBundleId(prefs.getString(KEY_LAST_ROLLBACK_BUNDLE_ID, null))

        val isBridgeOnAssets = bridgeServerBasePath == AppUpdaterPlugin.CAPACITOR_ASSET_PATH
        val usingWebBundle = !isBridgeOnAssets &&
            activeBundleId != null &&
            activeBundlePath != null &&
            capPath == activeBundlePath &&
            isValidBundleDirectory(appContext, activeBundlePath)

        return WebBundleRuntimeInfo(
            activeBundleId = if (usingWebBundle) activeBundleId else null,
            usingWebBundle = usingWebBundle,
            lastRollbackBundleId = lastRollbackBundleId
        )
    }

    fun activateBundle(
        appContext: Context,
        prefs: SharedPreferences,
        bundleId: String,
        targetDir: File,
        nativeVersionCode: Long
    ): Boolean {
        val capPrefs = appContext.getSharedPreferences(CapWebView.WEBVIEW_PREFS_NAME, Context.MODE_PRIVATE)
        val metaSaved = prefs.edit()
            .putString(KEY_ACTIVE_BUNDLE_ID, bundleId)
            .putString(KEY_ACTIVE_BUNDLE_PATH, targetDir.absolutePath)
            .putLong(KEY_ACTIVE_NATIVE_CODE, nativeVersionCode)
            .putString(KEY_PENDING_BUNDLE_ID, bundleId)
            .putInt(KEY_PENDING_BOOT_ATTEMPTS, 0)
            .remove(KEY_LAST_ROLLBACK_BUNDLE_ID)
            .commit()
        if (!metaSaved) return false
        return capPrefs.edit()
            .putString(CapWebView.CAP_SERVER_PATH, targetDir.absolutePath)
            .commit()
    }

    fun confirmReady(
        appContext: Context,
        prefs: SharedPreferences,
        bridgeServerBasePath: String?
    ): WebBundleRuntimeInfo {
        val prevPending = prefs.getString(KEY_PENDING_BUNDLE_ID, null)
        if (prefs.contains(KEY_PENDING_BUNDLE_ID) || prefs.contains(KEY_PENDING_BOOT_ATTEMPTS)) {
            prefs.edit()
                .remove(KEY_PENDING_BUNDLE_ID)
                .remove(KEY_PENDING_BOOT_ATTEMPTS)
                .commit()
            if (!prevPending.isNullOrBlank()) {
                Log.i(TAG, "Confirmed Web Bundle '$prevPending' healthy and ready")
            }
        }
        return readRuntimeInfo(appContext, prefs, bridgeServerBasePath)
    }

    fun resetToBuiltIn(appContext: Context, prefs: SharedPreferences) {
        val capPrefs = appContext.getSharedPreferences(CapWebView.WEBVIEW_PREFS_NAME, Context.MODE_PRIVATE)
        clearCapServerPath(capPrefs)
        clearWebBundleKeys(prefs, clearRollback = true)
    }

    fun pruneOldBundles(bundlesRoot: File, keepDir: File) {
        val children = bundlesRoot.listFiles() ?: return
        val oldDirs = mutableListOf<File>()
        for (child in children) {
            if (child.absolutePath == keepDir.absolutePath) continue
            if (child.name.startsWith(".")) {
                AppUpdaterPlugin.deleteRecursively(child)
            } else if (child.isDirectory) {
                oldDirs.add(child)
            } else {
                child.delete()
            }
        }
        oldDirs.sortWith(compareByDescending<File> { it.lastModified() }.thenByDescending { it.name })
        for (stale in oldDirs.drop(AppUpdaterContract.WEB_BUNDLE_KEEP_OLD_COUNT)) {
            AppUpdaterPlugin.deleteRecursively(stale)
            Log.i(TAG, "Pruned old web bundle directory: ${stale.name}")
        }
    }

    private fun isValidBundleDirectory(appContext: Context, path: String): Boolean {
        return try {
            val bundlesRoot = getWebBundlesDir(appContext)
            val dir = File(path)
            if (!dir.isDirectory) return false
            val rootCanonical = bundlesRoot.canonicalPath
            val dirCanonical = dir.canonicalPath
            if (!dirCanonical.startsWith(rootCanonical + File.separator)) return false
            val indexFile = File(dir, "index.html")
            indexFile.isFile && indexFile.length() > 0L
        } catch (_: Exception) {
            false
        }
    }

    private fun safeDeleteBundleDir(appContext: Context, dir: File) {
        try {
            val rootCanonical = getWebBundlesDir(appContext).canonicalPath
            val dirCanonical = dir.canonicalPath
            if (dirCanonical.startsWith(rootCanonical + File.separator)) {
                AppUpdaterPlugin.deleteRecursively(dir)
            }
        } catch (_: Exception) {
            // ignore cleanup failure
        }
    }

    private fun clearCapServerPath(capPrefs: SharedPreferences) {
        capPrefs.edit().remove(CapWebView.CAP_SERVER_PATH).commit()
    }

    private fun clearWebBundleKeys(
        prefs: SharedPreferences,
        clearRollback: Boolean,
        recordRollbackId: String? = null
    ) {
        val editor = prefs.edit()
            .remove(KEY_ACTIVE_BUNDLE_ID)
            .remove(KEY_ACTIVE_BUNDLE_PATH)
            .remove(KEY_ACTIVE_NATIVE_CODE)
            .remove(KEY_PENDING_BUNDLE_ID)
            .remove(KEY_PENDING_BOOT_ATTEMPTS)
        if (clearRollback) {
            editor.remove(KEY_LAST_ROLLBACK_BUNDLE_ID)
        } else if (recordRollbackId != null) {
            editor.putString(KEY_LAST_ROLLBACK_BUNDLE_ID, recordRollbackId)
        }
        editor.commit()
    }

    private fun readInstalledVersionCode(appContext: Context): Long {
        return try {
            val info = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                appContext.packageManager.getPackageInfo(
                    appContext.packageName,
                    PackageManager.PackageInfoFlags.of(0)
                )
            } else {
                @Suppress("DEPRECATION")
                appContext.packageManager.getPackageInfo(appContext.packageName, 0)
            }
            PackageInfoCompat.getLongVersionCode(info)
        } catch (_: Exception) {
            0L
        }
    }
}
