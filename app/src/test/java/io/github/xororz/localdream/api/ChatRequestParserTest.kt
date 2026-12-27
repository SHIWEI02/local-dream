package io.github.xororz.localdream.api

import io.github.xororz.localdream.data.ChatHistoryPolicy
import java.io.File
import java.nio.file.Files
import java.util.Base64
import java.util.Calendar
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ChatRequestParserTest {
    private fun parseFails(body: String): ChatRequestException {
        try {
            ChatRequestParser.parse(body)
        } catch (e: ChatRequestException) {
            return e
        }
        throw AssertionError("expected ChatRequestException for: $body")
    }

    private fun tinyBase64(): String =
        Base64.getEncoder().encodeToString(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 1, 2, 3))

    @Test
    fun plainTextMultiTurnParses() {
        val parsed = ChatRequestParser.parse(
            """{"model":"m","messages":[{"role":"developer","content":"be brief"},{"role":"user","content":"hi"}]}""",
        )
        assertEquals(2, parsed.messages.size)
        assertEquals("system", parsed.messages[0].role)
        assertEquals("be brief", parsed.messages[0].contentWithPlaceholders)
        assertTrue(parsed.imagePayloads.isEmpty())
        assertEquals(ChatRequestParser.DEFAULT_MAX_TOKENS, parsed.maxTokens)
    }

    @Test
    fun rejectsMissingOrEmptyMessagesAndStream() {
        assertEquals(400, parseFails("""{"messages":[]}""").status)
        assertEquals(400, parseFails("""{}""").status)
        assertEquals(400, parseFails("not-json").status)
        val streamErr = parseFails("""{"stream":true,"messages":[{"role":"user","content":"a"}]}""")
        assertEquals(400, streamErr.status)
        assertEquals("stream_not_supported", streamErr.code)
    }

    @Test
    fun imagePartsKeepOrderAndPlaceholderPosition() {
        val b64 = tinyBase64()
        val body = """
            {"messages":[{"role":"user","content":[
              {"type":"text","text":"left:"},
              {"type":"image_url","image_url":{"url":"data:image/png;base64,$b64"}},
              {"type":"text","text":" right:"},
              {"type":"image_url","image_url":{"url":"$b64"}}
            ]}]}
        """.trimIndent()
        val parsed = ChatRequestParser.parse(body)
        assertEquals(2, parsed.imagePayloads.size)
        assertEquals("left:<img>img0</img> right:<img>img1</img>", parsed.messages[0].contentWithPlaceholders)
        val history = parsed.historyPromptText()
        assertTrue(history.contains("[图片]"))
        assertFalse(history.contains("img0"))
        assertFalse(history.contains(b64))
    }

    @Test
    fun imageOnlyUserMessageIsAllowed() {
        val body = """{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"${tinyBase64()}"}}]}]}"""
        val parsed = ChatRequestParser.parse(body)
        assertEquals(1, parsed.imagePayloads.size)
        assertEquals("<img>img0</img>", parsed.messages[0].contentWithPlaceholders)
    }

    @Test
    fun rejectsRemoteUrlsNonImageDataUrlsAndBadBase64() {
        val remote = parseFails(
            """{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}""",
        )
        assertEquals("invalid_image_url", remote.code)

        assertEquals(
            "invalid_image_url",
            parseFails(
                """{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:text/plain;base64,QQ=="}}]}]}""",
            ).code,
        )
        assertEquals(
            "invalid_base64_image",
            parseFails(
                """{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,!!!notbase64!!!"}}]}]}""",
            ).code,
        )
    }

    @Test
    fun localFilePathAndFileUriAreSupported() {
        val dir = Files.createTempDirectory("ld_img_test").toFile()
        try {
            val bytes = byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 1, 2, 3)
            val img = File(dir, "demo image.png").apply { writeBytes(bytes) }

            val byPath = ChatRequestParser.parse(
                """{"messages":[{"role":"user","content":[{"type":"text","text":"看图"},{"type":"image_url","image_url":{"url":${JSONObject.quote(img.absolutePath)}}}]}]}""",
            )
            assertEquals(1, byPath.imagePayloads.size)
            assertTrue(byPath.imagePayloads[0].contentEquals(bytes))

            val fileUri = img.toURI().toString()
            val byUri = ChatRequestParser.parse(
                """{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":${JSONObject.quote(fileUri)}}}]}]}""",
            )
            assertEquals(1, byUri.imagePayloads.size)
            assertTrue(byUri.imagePayloads[0].contentEquals(bytes))

            val missing = File(dir, "missing.png").absolutePath
            val err = parseFails(
                """{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":${JSONObject.quote(missing)}}}]}]}""",
            )
            assertEquals("image_file_not_found", err.code)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun rejectsImagesInSystemRoleAndBlankMessages() {
        assertEquals(
            400,
            parseFails(
                """{"messages":[{"role":"system","content":[{"type":"image_url","image_url":{"url":"${tinyBase64()}"}}]}]}""",
            ).status,
        )
        assertEquals(400, parseFails("""{"messages":[{"role":"user","content":"   "}]}""").status)
    }

    @Test
    fun maxTokensValidationAndSamplingClamps() {
        assertEquals(
            400,
            parseFails("""{"max_tokens":0,"messages":[{"role":"user","content":"hi"}]}""").status,
        )
        val parsed = ChatRequestParser.parse(
            """{"max_tokens":99999,"temperature":9.0,"top_p":0.0,"messages":[{"role":"user","content":"hi"}]}""",
        )
        assertEquals(2048, parsed.maxTokens)
        assertEquals(2.0, parsed.temperature!!, 0.0001)
        assertEquals(0.01, parsed.topP!!, 0.0001)
    }

    @Test
    fun chatCompletionShapeIsOpenAiCompatible() {
        val obj = ChatResponseBuilder.build("qwen25_vl_3b", "hello world", 12, 8)
        assertEquals("chat.completion", obj.getString("object"))
        assertEquals("qwen25_vl_3b", obj.getString("model"))
        assertNotNull(obj.optString("id"))
        val choice = obj.getJSONArray("choices").getJSONObject(0)
        assertEquals(0, choice.getInt("index"))
        assertEquals("stop", choice.getString("finish_reason"))
        assertEquals("assistant", choice.getJSONObject("message").getString("role"))
        assertEquals("hello world", choice.getJSONObject("message").getString("content"))
        val usage = obj.getJSONObject("usage")
        assertEquals(20, usage.getInt("total_tokens"))
    }

    @Test
    fun todayStartBoundarySeparatesYesterdayAndToday() {
        val noon = Calendar.getInstance().apply {
            set(2026, Calendar.DECEMBER, 27, 12, 30, 0)
            set(Calendar.MILLISECOND, 0)
        }.timeInMillis
        val start = ChatHistoryPolicy.todayStartMs(noon)
        assertEquals(0, Calendar.getInstance().apply { timeInMillis = start }.get(Calendar.HOUR_OF_DAY))
        assertFalse(ChatHistoryPolicy.shouldPrune(100))
        assertTrue(ChatHistoryPolicy.shouldPrune(101))
        assertTrue(start - 1 < start && noon >= start)
    }
}
