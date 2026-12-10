package com.rptown.app

import java.net.URI
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.util.Locale

/**
 * Pure JVM-testable contract and validation helpers for the native `AppUpdater` Capacitor plugin.
 *
 * Intentionally free of Android framework dependencies so all URL, SHA-256, version,
 * and progress boundary rules are verified directly under standard JUnit4.
 */
object AppUpdaterContract {
    const val PLUGIN_NAME = "AppUpdater"
    const val EVENT_PROGRESS = "updateProgress"

    const val PHASE_DOWNLOADING = "downloading"
    const val PHASE_VERIFYING = "verifying"
    const val PHASE_EXTRACTING = "extracting"
    const val PHASE_RELOADING = "reloading"
    const val PHASE_DONE = "done"
    const val PHASE_INSTALLING = "installing"
    const val PHASE_PERMISSION_REQUIRED = "permission_required"
    const val PHASE_CANCELLED = "cancelled"
    const val PHASE_ERROR = "error"

    const val CODE_DOWNLOAD_IN_PROGRESS = "DOWNLOAD_IN_PROGRESS"
    const val CODE_INVALID_DOWNLOAD_URL = "INVALID_DOWNLOAD_URL"
    const val CODE_INVALID_SHA256 = "INVALID_SHA256"
    const val CODE_SHA256_MISMATCH = "SHA256_MISMATCH"
    const val CODE_INSTALL_PERMISSION_REQUIRED = "INSTALL_PERMISSION_REQUIRED"
    const val CODE_NO_PENDING_APK = "NO_PENDING_APK"
    const val CODE_DOWNLOAD_CANCELLED = "DOWNLOAD_CANCELLED"
    const val CODE_HTTP_ERROR = "HTTP_ERROR"
    const val CODE_DOWNLOAD_FAILED = "DOWNLOAD_FAILED"
    const val CODE_INSTALL_LAUNCH_FAILED = "INSTALL_LAUNCH_FAILED"
    const val CODE_SETTINGS_OPEN_FAILED = "SETTINGS_OPEN_FAILED"
    const val CODE_INVALID_BUNDLE_ID = "INVALID_BUNDLE_ID"
    const val CODE_INVALID_ENTRY_SCRIPT = "INVALID_ENTRY_SCRIPT"
    const val CODE_UNSAFE_ZIP_ENTRY = "UNSAFE_ZIP_ENTRY"
    const val CODE_ZIP_TOO_LARGE = "ZIP_TOO_LARGE"
    const val CODE_EXTRACT_FAILED = "EXTRACT_FAILED"
    const val CODE_INVALID_WEB_BUNDLE = "INVALID_WEB_BUNDLE"
    const val CODE_BRIDGE_UNAVAILABLE = "BRIDGE_UNAVAILABLE"

    const val UPDATE_DIR_NAME = "updates"
    const val WEB_UPDATES_DIR_NAME = "web-updates"
    const val WEB_BUNDLES_DIR_NAME = "web-bundles"
    const val APK_FILE_NAME = "tide-town-update.apk"
    const val PART_FILE_NAME = "tide-town-update.apk.part"
    const val APK_MIME_TYPE = "application/vnd.android.package-archive"
    const val ZIP_MIME_TYPE = "application/zip"

    const val PROGRESS_THROTTLE_MS = 150L
    const val CONNECT_TIMEOUT_SEC = 20L
    const val READ_TIMEOUT_SEC = 60L
    const val WRITE_TIMEOUT_SEC = 30L
    const val WEB_BUNDLE_MAX_UNCOMPRESSED_BYTES = 50L * 1024L * 1024L
    const val WEB_BUNDLE_MAX_ENTRIES = 2048
    const val WEB_BUNDLE_RELOAD_DELAY_MS = 120L
    const val WEB_BUNDLE_KEEP_OLD_COUNT = 1

    private val SHA256_HEX_RE = Regex("^[0-9a-fA-F]{64}\\z")
    private val BUNDLE_ID_RE = Regex("^[A-Za-z0-9][A-Za-z0-9._-]{2,64}\\z")
    private val ENTRY_SCRIPT_RE = Regex("^index-[A-Za-z0-9_-]{1,64}\\.js\\z")
    private val HEX_CHARS = "0123456789abcdef".toCharArray()

    /**
     * Validates and normalizes an APK download URL.
     * Only `http://` and `https://` absolute URLs with a non-empty host and no embedded credentials
     * are accepted. Path and query parameters are preserved; fragments are stripped.
     */
    fun normalizeDownloadUrl(raw: String?): String? {
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty() || trimmed.any { it.isWhitespace() }) return null
        return try {
            val uri = URI(trimmed)
            val scheme = uri.scheme?.lowercase(Locale.ROOT) ?: return null
            if (scheme != "http" && scheme != "https") return null
            if (uri.rawUserInfo != null) return null
            val authority = uri.rawAuthority?.takeIf { it.isNotBlank() } ?: return null
            if (authority.endsWith(":")) return null
            val host = uri.host?.takeIf { it.isNotBlank() } ?: return null
            val port = uri.port
            if (port == 0 || port > 65535) return null
            val portPart = if (port > 0) ":$port" else ""
            val rawPath = uri.rawPath.orEmpty()
            val queryPart = uri.rawQuery?.let { "?$it" }.orEmpty()
            "$scheme://${host.lowercase(Locale.ROOT)}$portPart$rawPath$queryPart"
        } catch (_: Exception) {
            null
        }
    }

    /**
     * Strips query and fragment portions from a URL before writing to logs so query tokens
     * are never exposed in logcat.
     */
    fun redactUrlForLog(normalizedUrl: String): String {
        val qIdx = normalizedUrl.indexOf('?')
        val hIdx = normalizedUrl.indexOf('#')
        val cut = listOf(qIdx, hIdx).filter { it >= 0 }.minOrNull() ?: return normalizedUrl
        return normalizedUrl.substring(0, cut)
    }

    /**
     * Validates a strict 64-character hexadecimal SHA-256 digest and returns it in lowercase.
     */
    fun normalizeSha256(raw: String?): String? {
        val trimmed = raw?.trim().orEmpty()
        if (!SHA256_HEX_RE.matches(trimmed)) return null
        return trimmed.lowercase(Locale.ROOT)
    }

    /**
     * Returns true when [latestCode] is strictly newer than [installedCode] and both are valid.
     */
    fun isNewerVersion(installedCode: Long, latestCode: Long): Boolean {
        if (installedCode < 0L || latestCode <= 0L) return false
        return latestCode > installedCode
    }

    /**
     * Computes integer download progress in `0..100`, or `-1` when [total] is unknown (`<= 0`).
     * Overflow values (`downloaded > total`) are clamped to `100`; negative `downloaded` clamps to `0`.
     */
    fun computeProgressPercent(downloaded: Long, total: Long): Int {
        if (total <= 0L) return -1
        if (downloaded <= 0L) return 0
        if (downloaded >= total) return 100
        val pct = if (downloaded <= Long.MAX_VALUE / 100L) {
            ((downloaded * 100L) / total).toInt()
        } else {
            ((downloaded.toDouble() / total.toDouble()) * 100.0).toInt()
        }
        return pct.coerceIn(0, 100)
    }

    /**
     * Constant-time, case-insensitive SHA-256 digest comparison.
     * Returns `false` if either input fails strict 64-hex validation.
     */
    fun isSha256Match(actualHex: String?, expectedHex: String?): Boolean {
        val normActual = normalizeSha256(actualHex) ?: return false
        val normExpected = normalizeSha256(expectedHex) ?: return false
        return MessageDigest.isEqual(
            normActual.toByteArray(StandardCharsets.US_ASCII),
            normExpected.toByteArray(StandardCharsets.US_ASCII)
        )
    }

    /**
     * Encodes raw digest bytes as lowercase hexadecimal characters.
     */
    fun bytesToHexLower(bytes: ByteArray): String {
        val out = CharArray(bytes.size * 2)
        for (i in bytes.indices) {
            val v = bytes[i].toInt() and 0xFF
            out[i * 2] = HEX_CHARS[v ushr 4]
            out[i * 2 + 1] = HEX_CHARS[v and 0x0F]
        }
        return String(out)
    }

    /**
     * Resolves the effective Bearer token, preferring an explicit non-blank caller token
     * and falling back to a persisted token when absent.
     */
    fun resolveAuthToken(explicitToken: String?, fallbackToken: String?): String? {
        val explicit = explicitToken?.trim()?.takeIf { it.isNotEmpty() }
        if (explicit != null) return explicit
        return fallbackToken?.trim()?.takeIf { it.isNotEmpty() }
    }

    /**
     * Validates and normalizes a Web Bundle OTA identifier (`^[A-Za-z0-9][A-Za-z0-9._-]{2,64}$`).
     */
    fun normalizeBundleId(raw: String?): String? {
        val trimmed = raw?.trim().orEmpty()
        if (!BUNDLE_ID_RE.matches(trimmed)) return null
        return trimmed
    }

    /**
     * Validates and normalizes a Vite main entry script filename (`^index-[A-Za-z0-9_-]{1,64}\.js$`).
     */
    fun normalizeEntryScript(raw: String?): String? {
        val trimmed = raw?.trim().orEmpty()
        if (!ENTRY_SCRIPT_RE.matches(trimmed)) return null
        return trimmed
    }

    /**
     * Strict Zip Slip defense for Web Bundle zip entries.
     * Rejects empty names, leading `/` or `\`, drive/colon prefixes, `..` or `.` path segments,
     * backslashes, empty path segments (`//`), and ASCII/ISO control characters.
     */
    fun isSafeZipEntryName(entryName: String?): Boolean {
        if (entryName.isNullOrEmpty() || entryName.length > 512) return false
        for (ch in entryName) {
            if (ch.code < 0x20 || ch.code == 0x7F || Character.isISOControl(ch)) return false
        }
        if (entryName.contains('\\') || entryName.startsWith('/') || entryName.contains(':')) {
            return false
        }
        val normalized = if (entryName.endsWith('/')) entryName.dropLast(1) else entryName
        if (normalized.isEmpty()) return false
        val segments = normalized.split('/')
        for (seg in segments) {
            if (seg.isEmpty() || seg == "." || seg == "..") return false
        }
        return true
    }

    /**
     * Determines whether a Web Bundle OTA update should be offered to the current native shell.
     * Requires `installedNativeCode >= minNativeCode` and a valid [latestBundleId] & [latestEntryScript],
     * comparing entry scripts when [currentEntryScript] is known, or falling back to bundle IDs.
     */
    fun isWebBundleUpdateAvailable(
        latestBundleId: String?,
        latestEntryScript: String?,
        currentEntryScript: String?,
        activeBundleId: String?,
        minNativeCode: Long,
        installedNativeCode: Long
    ): Boolean {
        val normLatestBundleId = normalizeBundleId(latestBundleId) ?: return false
        val normLatestEntry = normalizeEntryScript(latestEntryScript) ?: return false
        if (minNativeCode <= 0L || installedNativeCode <= 0L) return false
        if (installedNativeCode < minNativeCode) return false

        val normCurrentEntry = normalizeEntryScript(currentEntryScript)
        return if (normCurrentEntry != null) {
            normLatestEntry != normCurrentEntry
        } else {
            val normActiveBundleId = normalizeBundleId(activeBundleId)
            normLatestBundleId != normActiveBundleId
        }
    }

    /**
     * Anti-brick rollback predicate for unconfirmed Web Bundle OTA launches.
     * Returns `true` when the currently active bundle is still unconfirmed (`pending == active`)
     * and has already consumed at least one boot attempt (`bootAttempts >= 1`).
     */
    fun shouldRollbackUnconfirmedBundle(
        pendingBundleId: String?,
        activeBundleId: String?,
        bootAttempts: Int
    ): Boolean {
        val normPending = normalizeBundleId(pendingBundleId) ?: return false
        val normActive = normalizeBundleId(activeBundleId) ?: return false
        return normPending == normActive && bootAttempts >= 1
    }
}
