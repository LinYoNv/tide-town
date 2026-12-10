package com.rptown.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PushContractTest {

    @Test
    fun normalizeServerUrlAndBuildWsUrl() {
        val httpsUrl = PushProtocol.normalizeServerUrl("  https://town.example.com:8411/// ")
        assertEquals("https://town.example.com:8411", httpsUrl)
        assertEquals(
            "wss://town.example.com:8411/api/ws?client=android_apk",
            PushProtocol.buildWsUrl(httpsUrl!!)
        )

        val httpUrl = PushProtocol.normalizeServerUrl("http://198.51.100.20:8411/sub/")
        assertEquals("http://198.51.100.20:8411/sub", httpUrl)
        assertEquals(
            "ws://198.51.100.20:8411/sub/api/ws?client=android_apk",
            PushProtocol.buildWsUrl(httpUrl!!)
        )

        assertNull(PushProtocol.normalizeServerUrl("ftp://town.example.com"))
        assertNull(PushProtocol.normalizeServerUrl("not a url"))
        assertNull(PushProtocol.normalizeServerUrl("https://user:pass@town.example.com"))
    }

    @Test
    fun base64UrlTokenRejectsPureHex() {
        assertTrue(PushProtocol.isValidBase64UrlToken("AbCdEfGhIjKlMnOpQrStUvWxYz012345_-"))
        assertFalse(PushProtocol.isValidBase64UrlToken("0123456789abcdef0123456789abcdef"))
        assertFalse(PushProtocol.isValidBase64UrlToken("short"))
        assertFalse(PushProtocol.isValidBase64UrlToken("has space token 123456"))
        assertEquals("••••2345", PushProtocol.maskTokenTail("AbCdEfGhIjKlMnOp012345"))
    }

    @Test
    fun parseDeepLinkAcceptsValidAndRejectsTraversal() {
        val chat = PushProtocol.parseDeepLink("rptown://phone/char_a")
        assertNotNull(chat)
        assertEquals("/phone/char_a", chat!!.path)
        assertEquals("char_a", chat.characterId)

        val httpsLink = PushProtocol.parseDeepLink("https://town.example.com:8411/phone/char_b")
        assertNotNull(httpsLink)
        assertEquals("/phone/char_b", httpsLink!!.path)
        assertEquals("char_b", httpsLink.characterId)

        val keepAlive = PushProtocol.parseDeepLink("rptown://keep-alive")
        assertNotNull(keepAlive)
        assertEquals("/keep-alive", keepAlive!!.path)
        assertNull(keepAlive.characterId)

        assertNull(PushProtocol.parseDeepLink("//evil.example.com/phone/char_a"))
        assertNull(PushProtocol.parseDeepLink("/phone/../secret"))
        assertNull(PushProtocol.parseDeepLink("rptown://phone/%2e%2e"))
        assertNull(PushProtocol.parseDeepLink("javascript:alert(1)"))
    }

    @Test
    fun extractPushMessageAndBuildAckFrame() {
        val flatFrame = """
            {"type":"proactive.push","msg_id":"42","character_id":"char_a","character_name":"星野","body":"要不要一起吃夜宵？"}
        """.trimIndent()
        val parsedFlat = PushProtocol.extractPushMessage(flatFrame)
        assertNotNull(parsedFlat)
        assertEquals("42", parsedFlat!!.msgId)
        assertEquals("char_a", parsedFlat.characterId)
        assertEquals("星野", parsedFlat.characterName)
        assertEquals("要不要一起吃夜宵？", parsedFlat.body)

        val nestedFrame = """
            {"type":"proactive.push","payload":{"record_id":7,"character_id":"char_b","character_name":"铃兰","content":"今天画了新画！"}}
        """.trimIndent()
        val parsedNested = PushProtocol.extractPushMessage(nestedFrame)
        assertNotNull(parsedNested)
        assertEquals("7", parsedNested!!.msgId)
        assertEquals("char_b", parsedNested.characterId)
        assertEquals("今天画了新画！", parsedNested.body)

        val ackObj = JSONObject(PushProtocol.buildAckFrame("proactive:99"))
        assertEquals("ack", ackObj.getString("type"))
        assertEquals("proactive:99", ackObj.getString("msg_id"))
    }

    @Test
    fun backoffDelaysGrowExponentiallyAndCap() {
        assertEquals(1_000L, PushProtocol.computeBackoffDelayMs(0, isAuthError = false, jitterRatio = 0.0))
        assertEquals(2_000L, PushProtocol.computeBackoffDelayMs(1, isAuthError = false, jitterRatio = 0.0))
        assertEquals(16_000L, PushProtocol.computeBackoffDelayMs(4, isAuthError = false, jitterRatio = 0.0))
        assertEquals(30_000L, PushProtocol.computeBackoffDelayMs(10, isAuthError = false, jitterRatio = 0.0))
        assertEquals(60_000L, PushProtocol.computeBackoffDelayMs(0, isAuthError = true, jitterRatio = 0.0))
        assertEquals(240_000L, PushProtocol.computeBackoffDelayMs(2, isAuthError = true, jitterRatio = 0.0))
    }
}
