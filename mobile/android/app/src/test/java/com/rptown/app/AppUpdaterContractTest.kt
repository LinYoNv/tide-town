package com.rptown.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.charset.StandardCharsets
import java.security.MessageDigest

class AppUpdaterContractTest {

    @Test
    fun normalizeDownloadUrlAcceptsValidHttpAndHttps() {
        assertEquals(
            "https://town.example.com:8411/api/app/android/download",
            AppUpdaterContract.normalizeDownloadUrl("  HTTPS://Town.Example.COM:8411/api/app/android/download  ")
        )
        assertEquals(
            "http://203.0.113.10:18411/api/app/android/download?v=11&token=abc_123",
            AppUpdaterContract.normalizeDownloadUrl("http://203.0.113.10:18411/api/app/android/download?v=11&token=abc_123#frag")
        )
        assertEquals(
            "http://[::1]:8410/api/app/android/download",
            AppUpdaterContract.normalizeDownloadUrl("http://[::1]:8410/api/app/android/download")
        )
        assertEquals(
            "http://203.0.113.10:18411/api/app/android/download",
            AppUpdaterContract.redactUrlForLog("http://203.0.113.10:18411/api/app/android/download?token=secret_value")
        )
    }

    @Test
    fun normalizeDownloadUrlRejectsUnsafeAndMalformedInputs() {
        assertNull(AppUpdaterContract.normalizeDownloadUrl(null))
        assertNull(AppUpdaterContract.normalizeDownloadUrl(""))
        assertNull(AppUpdaterContract.normalizeDownloadUrl("   "))
        assertNull(AppUpdaterContract.normalizeDownloadUrl("ftp://town.example.com/app.apk"))
        assertNull(AppUpdaterContract.normalizeDownloadUrl("file:///sdcard/app.apk"))
        assertNull(AppUpdaterContract.normalizeDownloadUrl("content://com.rptown.app.fileprovider/app.apk"))
        assertNull(AppUpdaterContract.normalizeDownloadUrl("javascript:alert(1)"))
        assertNull(AppUpdaterContract.normalizeDownloadUrl("/api/app/android/download"))
        assertNull(AppUpdaterContract.normalizeDownloadUrl("https://user:pass@town.example.com/app.apk"))
        assertNull(AppUpdaterContract.normalizeDownloadUrl("https://town.example.com/has space.apk"))
        assertNull(AppUpdaterContract.normalizeDownloadUrl("https:///no-host/app.apk"))
        assertNull(AppUpdaterContract.normalizeDownloadUrl("http://town.example.com:0/app.apk"))
        assertNull(AppUpdaterContract.normalizeDownloadUrl("http://town.example.com:/app.apk"))
    }

    @Test
    fun normalizeSha256EnforcesStrict64HexLowercase() {
        val upper = "A1B2C3D4E5F60718293A4B5C6D7E8F90A1B2C3D4E5F60718293A4B5C6D7E8F90"
        val lower = upper.lowercase()

        assertEquals(lower, AppUpdaterContract.normalizeSha256("  $upper  "))
        assertEquals(lower, AppUpdaterContract.normalizeSha256(lower))

        assertNull(AppUpdaterContract.normalizeSha256(null))
        assertNull(AppUpdaterContract.normalizeSha256(""))
        assertNull(AppUpdaterContract.normalizeSha256(lower.dropLast(1)))
        assertNull(AppUpdaterContract.normalizeSha256("${lower}a"))
        assertNull(AppUpdaterContract.normalizeSha256("g" + lower.drop(1)))
        assertNull(AppUpdaterContract.normalizeSha256(lower.replaceRange(10, 11, "-")))
        assertNull(AppUpdaterContract.normalizeSha256(lower.replaceRange(10, 11, " ")))
    }

    @Test
    fun sha256MatchIsCaseInsensitiveAndRejectsMismatchOrInvalid() {
        val digestBytes = MessageDigest.getInstance("SHA-256")
            .digest("tide-town-ota-check".toByteArray(StandardCharsets.UTF_8))
        val computedHex = AppUpdaterContract.bytesToHexLower(digestBytes)
        val expectedUpper = computedHex.uppercase()
        val tamperedHex = computedHex.dropLast(1) + if (computedHex.last() == '0') '1' else '0'

        assertEquals(64, computedHex.length)
        assertTrue(AppUpdaterContract.isSha256Match(computedHex, expectedUpper))
        assertTrue(AppUpdaterContract.isSha256Match(" $computedHex ", "\n$expectedUpper\t"))
        assertFalse(AppUpdaterContract.isSha256Match(computedHex, tamperedHex))
        assertFalse(AppUpdaterContract.isSha256Match(computedHex, null))
        assertFalse(AppUpdaterContract.isSha256Match(null, computedHex))
        assertFalse(AppUpdaterContract.isSha256Match("not-a-sha", "not-a-sha"))
        assertFalse(AppUpdaterContract.isSha256Match("", ""))
    }

    @Test
    fun isNewerVersionComparesVersionCodesSafely() {
        assertTrue(AppUpdaterContract.isNewerVersion(10L, 11L))
        assertTrue(AppUpdaterContract.isNewerVersion(0L, 1L))
        assertTrue(AppUpdaterContract.isNewerVersion(10_000_000_000L, 10_000_000_001L))

        assertFalse(AppUpdaterContract.isNewerVersion(11L, 11L))
        assertFalse(AppUpdaterContract.isNewerVersion(12L, 11L))
        assertFalse(AppUpdaterContract.isNewerVersion(11L, 0L))
        assertFalse(AppUpdaterContract.isNewerVersion(11L, -1L))
        assertFalse(AppUpdaterContract.isNewerVersion(-1L, 11L))
    }

    @Test
    fun computeProgressPercentHandlesBoundariesUnknownTotalAndClamp() {
        assertEquals(0, AppUpdaterContract.computeProgressPercent(0L, 100L))
        assertEquals(50, AppUpdaterContract.computeProgressPercent(50L, 100L))
        assertEquals(99, AppUpdaterContract.computeProgressPercent(999_999L, 1_000_000L))
        assertEquals(100, AppUpdaterContract.computeProgressPercent(100L, 100L))

        // Unknown or non-positive total
        assertEquals(-1, AppUpdaterContract.computeProgressPercent(0L, -1L))
        assertEquals(-1, AppUpdaterContract.computeProgressPercent(2048L, -1L))
        assertEquals(-1, AppUpdaterContract.computeProgressPercent(50L, 0L))

        // Negative downloaded & overflow clamping
        assertEquals(0, AppUpdaterContract.computeProgressPercent(-10L, 100L))
        assertEquals(100, AppUpdaterContract.computeProgressPercent(150L, 100L))
        assertEquals(50, AppUpdaterContract.computeProgressPercent(Long.MAX_VALUE / 2L, Long.MAX_VALUE))
    }

    @Test
    fun resolveAuthTokenPrefersExplicitAndFallsBack() {
        assertEquals("explicit-tok", AppUpdaterContract.resolveAuthToken(" explicit-tok ", "fallback-tok"))
        assertEquals("fallback-tok", AppUpdaterContract.resolveAuthToken("   ", " fallback-tok "))
        assertEquals("fallback-tok", AppUpdaterContract.resolveAuthToken(null, "fallback-tok"))
        assertNull(AppUpdaterContract.resolveAuthToken(null, "  "))
    }

    @Test
    fun contractConstantsMatchCrossModuleSpec() {
        assertEquals("AppUpdater", AppUpdaterContract.PLUGIN_NAME)
        assertEquals("updateProgress", AppUpdaterContract.EVENT_PROGRESS)
        assertEquals("downloading", AppUpdaterContract.PHASE_DOWNLOADING)
        assertEquals("verifying", AppUpdaterContract.PHASE_VERIFYING)
        assertEquals("extracting", AppUpdaterContract.PHASE_EXTRACTING)
        assertEquals("reloading", AppUpdaterContract.PHASE_RELOADING)
        assertEquals("done", AppUpdaterContract.PHASE_DONE)
        assertEquals("installing", AppUpdaterContract.PHASE_INSTALLING)
        assertEquals("permission_required", AppUpdaterContract.PHASE_PERMISSION_REQUIRED)
        assertEquals("cancelled", AppUpdaterContract.PHASE_CANCELLED)
        assertEquals("error", AppUpdaterContract.PHASE_ERROR)
    }

    @Test
    fun normalizeBundleIdEnforcesSafePatternAndLength() {
        assertEquals("web-20261208-9b41d260", AppUpdaterContract.normalizeBundleId("  web-20261208-9b41d260  "))
        assertEquals("web-20261208-abcdef123456", AppUpdaterContract.normalizeBundleId("web-20261208-abcdef123456"))
        assertEquals("abc", AppUpdaterContract.normalizeBundleId("abc"))
        assertEquals("A0._-123", AppUpdaterContract.normalizeBundleId("A0._-123"))
        val maxLenId = "a" + "b".repeat(64)
        assertEquals(65, maxLenId.length)
        assertEquals(maxLenId, AppUpdaterContract.normalizeBundleId(maxLenId))

        assertNull(AppUpdaterContract.normalizeBundleId(null))
        assertNull(AppUpdaterContract.normalizeBundleId(""))
        assertNull(AppUpdaterContract.normalizeBundleId("   "))
        assertNull(AppUpdaterContract.normalizeBundleId("ab"))
        assertNull(AppUpdaterContract.normalizeBundleId("a" + "b".repeat(65)))
        assertNull(AppUpdaterContract.normalizeBundleId("-leading-dash"))
        assertNull(AppUpdaterContract.normalizeBundleId(".leading-dot"))
        assertNull(AppUpdaterContract.normalizeBundleId("_leading-under"))
        assertNull(AppUpdaterContract.normalizeBundleId("../evil"))
        assertNull(AppUpdaterContract.normalizeBundleId("web/20261208"))
        assertNull(AppUpdaterContract.normalizeBundleId("web 20261208"))
        assertNull(AppUpdaterContract.normalizeBundleId("web*20261208"))
        assertNull(AppUpdaterContract.normalizeBundleId("web-123\n456"))
    }

    @Test
    fun normalizeEntryScriptEnforcesViteMainIndexPattern() {
        assertEquals("index-BkymxA86.js", AppUpdaterContract.normalizeEntryScript("  index-BkymxA86.js  "))
        assertEquals("index-D7z_5iRx.js", AppUpdaterContract.normalizeEntryScript("index-D7z_5iRx.js"))
        assertEquals("index-a.js", AppUpdaterContract.normalizeEntryScript("index-a.js"))
        val maxLenScript = "index-" + "A".repeat(64) + ".js"
        assertEquals(maxLenScript, AppUpdaterContract.normalizeEntryScript(maxLenScript))

        assertNull(AppUpdaterContract.normalizeEntryScript(null))
        assertNull(AppUpdaterContract.normalizeEntryScript(""))
        assertNull(AppUpdaterContract.normalizeEntryScript("index-.js"))
        assertNull(AppUpdaterContract.normalizeEntryScript("index-" + "a".repeat(65) + ".js"))
        assertNull(AppUpdaterContract.normalizeEntryScript("assets/index-BkymxA86.js"))
        assertNull(AppUpdaterContract.normalizeEntryScript("../index-BkymxA86.js"))
        assertNull(AppUpdaterContract.normalizeEntryScript("main-BkymxA86.js"))
        assertNull(AppUpdaterContract.normalizeEntryScript("index-BkymxA86.mjs"))
        assertNull(AppUpdaterContract.normalizeEntryScript("index-BkymxA86.js?v=1"))
        assertNull(AppUpdaterContract.normalizeEntryScript("index-BkymxA86.js.map"))
        assertNull(AppUpdaterContract.normalizeEntryScript("index-BkymxA86.css"))
    }

    @Test
    fun isSafeZipEntryNameBlocksZipSlipAndControlCharacters() {
        assertTrue(AppUpdaterContract.isSafeZipEntryName("index.html"))
        assertTrue(AppUpdaterContract.isSafeZipEntryName("assets/"))
        assertTrue(AppUpdaterContract.isSafeZipEntryName("assets/index-BkymxA86.js"))
        assertTrue(AppUpdaterContract.isSafeZipEntryName("assets/icons/logo-192.png"))
        assertTrue(AppUpdaterContract.isSafeZipEntryName("nested/deep/manifest.v1.json"))

        assertFalse(AppUpdaterContract.isSafeZipEntryName(null))
        assertFalse(AppUpdaterContract.isSafeZipEntryName(""))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("/"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("/etc/passwd"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("\\evil.txt"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("assets\\index-abc.js"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName(".."))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("../evil.txt"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("assets/../index.html"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("assets/../../evil.txt"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("./index.html"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("assets/./index.js"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("assets//index.js"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("C:/evil.txt"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("C:evil.txt"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("d:/a/b.txt"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("index.html\u0000.txt"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("assets/index.js\n"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("assets/\tindex.js"))
        assertFalse(AppUpdaterContract.isSafeZipEntryName("assets/bad\u007f.js"))
    }

    @Test
    fun isWebBundleUpdateAvailableEnforcesNativeFloorAndEntryScriptDiff() {
        // Newer entry script with compatible native code (exact floor & higher)
        assertTrue(
            AppUpdaterContract.isWebBundleUpdateAvailable(
                latestBundleId = "web-20261208-abcdef123456",
                latestEntryScript = "index-NEW12345.js",
                currentEntryScript = "index-OLD12345.js",
                activeBundleId = null,
                minNativeCode = 13L,
                installedNativeCode = 13L
            )
        )
        assertTrue(
            AppUpdaterContract.isWebBundleUpdateAvailable(
                latestBundleId = "web-20261208-abcdef123456",
                latestEntryScript = "index-NEW12345.js",
                currentEntryScript = "index-OLD12345.js",
                activeBundleId = "web-20261208-abcdef123456",
                minNativeCode = 13L,
                installedNativeCode = 15L
            )
        )

        // Same entry script -> no false prompt even if activeBundleId is null (running matching built-in APK)
        assertFalse(
            AppUpdaterContract.isWebBundleUpdateAvailable(
                latestBundleId = "web-20261208-abcdef123456",
                latestEntryScript = "index-SAME1234.js",
                currentEntryScript = "index-SAME1234.js",
                activeBundleId = null,
                minNativeCode = 13L,
                installedNativeCode = 13L
            )
        )

        // Fallback to bundleId comparison when currentEntryScript is unavailable
        assertTrue(
            AppUpdaterContract.isWebBundleUpdateAvailable(
                latestBundleId = "web-20261208-new111111111",
                latestEntryScript = "index-NEW12345.js",
                currentEntryScript = null,
                activeBundleId = "web-20261208-old000000000",
                minNativeCode = 13L,
                installedNativeCode = 13L
            )
        )
        assertFalse(
            AppUpdaterContract.isWebBundleUpdateAvailable(
                latestBundleId = "web-20261208-same11111111",
                latestEntryScript = "index-NEW12345.js",
                currentEntryScript = null,
                activeBundleId = "web-20261208-same11111111",
                minNativeCode = 13L,
                installedNativeCode = 13L
            )
        )

        // Native shell too old -> blocked
        assertFalse(
            AppUpdaterContract.isWebBundleUpdateAvailable(
                latestBundleId = "web-20261208-abcdef123456",
                latestEntryScript = "index-NEW12345.js",
                currentEntryScript = "index-OLD12345.js",
                activeBundleId = null,
                minNativeCode = 14L,
                installedNativeCode = 13L
            )
        )

        // Invalid metadata or version codes -> blocked
        assertFalse(
            AppUpdaterContract.isWebBundleUpdateAvailable(
                latestBundleId = "../bad",
                latestEntryScript = "index-NEW12345.js",
                currentEntryScript = "index-OLD12345.js",
                activeBundleId = null,
                minNativeCode = 13L,
                installedNativeCode = 13L
            )
        )
        assertFalse(
            AppUpdaterContract.isWebBundleUpdateAvailable(
                latestBundleId = "web-20261208-abcdef123456",
                latestEntryScript = "evil.js",
                currentEntryScript = "index-OLD12345.js",
                activeBundleId = null,
                minNativeCode = 13L,
                installedNativeCode = 13L
            )
        )
        assertFalse(
            AppUpdaterContract.isWebBundleUpdateAvailable(
                latestBundleId = "web-20261208-abcdef123456",
                latestEntryScript = "index-NEW12345.js",
                currentEntryScript = "index-OLD12345.js",
                activeBundleId = null,
                minNativeCode = 0L,
                installedNativeCode = 13L
            )
        )
    }

    @Test
    fun shouldRollbackUnconfirmedBundleFollowsAntiBrickStateMachine() {
        val bundleA = "web-20261208-aaaa11112222"
        val bundleB = "web-20261208-bbbb33334444"

        // Unconfirmed bundle after >= 1 failed boot -> must rollback
        assertTrue(AppUpdaterContract.shouldRollbackUnconfirmedBundle(bundleA, bundleA, 1))
        assertTrue(AppUpdaterContract.shouldRollbackUnconfirmedBundle(bundleA, bundleA, 3))

        // First launch (0 attempts) or negative -> allow one clean boot attempt
        assertFalse(AppUpdaterContract.shouldRollbackUnconfirmedBundle(bundleA, bundleA, 0))
        assertFalse(AppUpdaterContract.shouldRollbackUnconfirmedBundle(bundleA, bundleA, -1))

        // Confirmed bundle (pending cleared) -> never rollback
        assertFalse(AppUpdaterContract.shouldRollbackUnconfirmedBundle(null, bundleA, 1))
        assertFalse(AppUpdaterContract.shouldRollbackUnconfirmedBundle(null, bundleA, 5))

        // Mismatched or invalid IDs -> never falsely rollback
        assertFalse(AppUpdaterContract.shouldRollbackUnconfirmedBundle(bundleA, bundleB, 2))
        assertFalse(AppUpdaterContract.shouldRollbackUnconfirmedBundle(bundleA, null, 2))
        assertFalse(AppUpdaterContract.shouldRollbackUnconfirmedBundle("", "", 2))
    }
}
