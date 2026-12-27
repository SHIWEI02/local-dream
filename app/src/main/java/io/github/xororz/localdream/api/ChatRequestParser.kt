package io.github.xororz.localdream.api

import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Base64
import java.util.UUID
import org.json.JSONArray
import org.json.JSONObject

class ChatRequestException(
    val status: Int,
    override val message: String,
    val code: String? = null,
    val errorType: String = "invalid_request_error",
) : Exception(message)

/** A normalized multimodal message: images are referenced as <img>imgK</img>. */
data class NormalizedMessage(val role: String, val contentWithPlaceholders: String)

data class ParsedChatRequest(
    val requestedModel: String,
    val messages: List<NormalizedMessage>,
    val imagePayloads: List<ByteArray>,
    val maxTokens: Int,
    val temperature: Double?,
    val topP: Double?,
) {
    /** Human-readable prompt for text-only chat_history (never stores image bytes). */
    fun historyPromptText(): String {
        val combined = messages.joinToString("\n") { m ->
            val label = when (m.role) {
                "system" -> "system"
                "assistant" -> "assistant"
                else -> "user"
            }
            val text = m.contentWithPlaceholders
                .replace(Regex("<img>img\\d+</img>"), "[图片]")
                .trim()
            if (text.isEmpty()) "" else "$label: $text"
        }.trim()
        return combined.take(MAX_HISTORY_PROMPT_CHARS)
    }

    companion object {
        const val MAX_HISTORY_PROMPT_CHARS = 4000
    }
}

/**
 * Pure-JSON validation of OpenAI /v1/chat/completions payloads (base64 images
 * only, non-streaming). Contains no Android framework calls so it runs directly
 * in local JVM unit tests.
 */
object ChatRequestParser {
    const val MAX_IMAGE_BYTES = 20 * 1024 * 1024
    const val MAX_TOTAL_IMAGE_BYTES = 40 * 1024 * 1024
    const val MAX_IMAGES = 8
    const val DEFAULT_MAX_TOKENS = 512
    const val MAX_NEW_TOKENS_CAP = 2048

    fun parse(rawBody: String): ParsedChatRequest {
        val request = try {
            JSONObject(rawBody)
        } catch (e: Exception) {
            throw ChatRequestException(400, "invalid JSON body: ${e.message}")
        }

        if (request.optBoolean("stream", false)) {
            throw ChatRequestException(
                400,
                "stream=true is not supported yet; send stream=false",
                code = "stream_not_supported",
            )
        }

        val messagesJson = request.optJSONArray("messages")
        if (messagesJson == null || messagesJson.length() == 0) {
            throw ChatRequestException(400, "'messages' is required and must be a non-empty array")
        }

        val normalized = mutableListOf<NormalizedMessage>()
        val images = mutableListOf<ByteArray>()
        var totalImageBytes = 0L

        for (i in 0 until messagesJson.length()) {
            val m = messagesJson.optJSONObject(i)
                ?: throw ChatRequestException(400, "messages[$i] must be a JSON object")
            var role = m.optString("role").trim()
            if (role == "developer") role = "system"
            if (role !in setOf("system", "user", "assistant")) {
                throw ChatRequestException(400, "unsupported role '$role' in messages[$i]")
            }
            val content = m.opt("content")
            if (content == null || content == JSONObject.NULL) {
                throw ChatRequestException(400, "messages[$i].content is required")
            }

            val textBuilder = StringBuilder()
            when (content) {
                is String -> textBuilder.append(content)
                is JSONArray -> {
                    for (j in 0 until content.length()) {
                        val partObj = content.optJSONObject(j)
                        if (partObj == null) {
                            val rawText = content.optString(j, "")
                            if (rawText.isNotEmpty()) textBuilder.append(rawText)
                            continue
                        }
                        when (val type = partObj.optString("type")) {
                            "text" -> textBuilder.append(partObj.optString("text", ""))
                            "image_url" -> {
                                if (role != "user") {
                                    throw ChatRequestException(
                                        400,
                                        "image content is only supported in user messages (messages[$i])",
                                    )
                                }
                                if (images.size >= MAX_IMAGES) {
                                    throw ChatRequestException(
                                        400,
                                        "at most $MAX_IMAGES images per request are supported",
                                    )
                                }
                                val imageUrlField = partObj.opt("image_url")
                                val url = when (imageUrlField) {
                                    is JSONObject -> imageUrlField.optString("url", "")
                                    is String -> imageUrlField
                                    else -> ""
                                }
                                val bytes = decodeDataUrlBase64(url, i)
                                totalImageBytes += bytes.size
                                if (totalImageBytes > MAX_TOTAL_IMAGE_BYTES) {
                                    throw ChatRequestException(
                                        400,
                                        "decoded images exceed the $MAX_TOTAL_IMAGE_BYTES-byte request budget",
                                    )
                                }
                                val idx = images.size
                                images.add(bytes)
                                textBuilder.append("<img>img$idx</img>")
                            }
                            else -> throw ChatRequestException(
                                400,
                                "unsupported content part type '$type' in messages[$i]",
                            )
                        }
                    }
                }
                else -> throw ChatRequestException(400, "messages[$i].content must be a string or array")
            }
            normalized.add(NormalizedMessage(role, textBuilder.toString()))
        }

        val allTextBlank = normalized.all { it.contentWithPlaceholders.isBlank() }
        if (allTextBlank && images.isEmpty()) {
            throw ChatRequestException(400, "messages content must not be empty")
        }

        val maxTokensRaw = when {
            request.has("max_tokens") && !request.isNull("max_tokens") -> request.optInt("max_tokens", -1)
            request.has("max_completion_tokens") && !request.isNull("max_completion_tokens") ->
                request.optInt("max_completion_tokens", -1)
            else -> DEFAULT_MAX_TOKENS
        }
        if (maxTokensRaw <= 0) {
            throw ChatRequestException(400, "max_tokens must be a positive integer")
        }
        val maxTokens = maxTokensRaw.coerceIn(1, MAX_NEW_TOKENS_CAP)

        val temperature = optionalDouble(request, "temperature")?.coerceIn(0.0, 2.0)
        val topP = optionalDouble(request, "top_p")?.coerceIn(0.01, 1.0)

        return ParsedChatRequest(
            request.optString("model", "").trim(),
            normalized,
            images,
            maxTokens,
            temperature,
            topP,
        )
    }

    private fun optionalDouble(obj: JSONObject, key: String): Double? {
        if (!obj.has(key) || obj.isNull(key)) return null
        val value = obj.optDouble(key, Double.NaN)
        if (value.isNaN() || !value.isFinite()) {
            throw ChatRequestException(400, "'$key' must be a finite number")
        }
        return value
    }

    private fun decodeDataUrlBase64(url: String, messageIndex: Int): ByteArray {
        val trimmedUrl = url.trim()
        if (trimmedUrl.isEmpty()) {
            throw ChatRequestException(
                400,
                "image_url url must not be empty (messages[$messageIndex])",
                code = "invalid_image_url",
            )
        }
        // ScarletKcKC 对接：支持本机路径（/sdcard/...）和 file:// URI，同时保留原有 base64 方式。
        if (trimmedUrl.startsWith("file:", ignoreCase = true)) {
            val path = decodePercentEncoding(fileUriToPath(trimmedUrl))
            return readLocalImageFile(File(path), messageIndex)
        }
        if (trimmedUrl.startsWith("/")) {
            val candidate = File(trimmedUrl)
            // Raw base64 (e.g. JPEG "/9j/...") can start with '/'; only treat as a path
            // when the file exists or the string clearly is not base64 (path/extension chars).
            val looksLikeBase64 = !candidate.isFile && trimmedUrl.matches(Regex("^[A-Za-z0-9+/=\\s]+$"))
            if (!looksLikeBase64) {
                return readLocalImageFile(candidate, messageIndex)
            }
        }
        if (trimmedUrl.startsWith("http://", ignoreCase = true) ||
            trimmedUrl.startsWith("https://", ignoreCase = true)
        ) {
            throw ChatRequestException(
                400,
                "remote image URLs are not supported; send a local path (/sdcard/...) or data:image/...;base64,... (messages[$messageIndex])",
                code = "invalid_image_url",
            )
        }
        val base64Part = if (trimmedUrl.startsWith("data:")) {
            val marker = trimmedUrl.indexOf(";base64,")
            if (marker < 0 || !trimmedUrl.substringBefore(';').startsWith("data:image/", ignoreCase = true)) {
                throw ChatRequestException(
                    400,
                    "data URL must be an image with base64 encoding: data:image/...;base64,...",
                    code = "invalid_image_url",
                )
            }
            trimmedUrl.substring(marker + ";base64,".length)
        } else {
            trimmedUrl
        }
        val cleaned = base64Part.filter { !it.isWhitespace() }
        val bytes = try {
            Base64.getDecoder().decode(cleaned)
        } catch (e: IllegalArgumentException) {
            throw ChatRequestException(
                400,
                "invalid base64 image data in messages[$messageIndex]",
                code = "invalid_base64_image",
            )
        }
        if (bytes.isEmpty() || bytes.size > MAX_IMAGE_BYTES) {
            throw ChatRequestException(400, "decoded image is empty or exceeds $MAX_IMAGE_BYTES bytes")
        }
        return bytes
    }

    private fun fileUriToPath(uri: String): String {
        var path = uri.substringAfter(":")
        if (path.startsWith("//")) {
            path = path.substring(2)
            if (path.startsWith("localhost/", ignoreCase = true)) {
                path = path.substring("localhost".length)
            }
        }
        return if (path.startsWith("/")) path else "/$path"
    }

    private fun decodePercentEncoding(path: String): String {
        if (!path.contains('%')) return path
        val out = ByteArrayOutputStream()
        var i = 0
        while (i < path.length) {
            val ch = path[i]
            if (ch == '%' && i + 2 < path.length) {
                val hi = Character.digit(path[i + 1], 16)
                val lo = Character.digit(path[i + 2], 16)
                if (hi >= 0 && lo >= 0) {
                    out.write((hi shl 4) or lo)
                    i += 3
                    continue
                }
            }
            val raw = ch.toString().toByteArray(Charsets.UTF_8)
            out.write(raw, 0, raw.size)
            i++
        }
        return out.toString(Charsets.UTF_8)
    }

    private fun readLocalImageFile(file: File, messageIndex: Int): ByteArray {
        if (!file.isFile) {
            throw ChatRequestException(
                400,
                "local image file not found: ${file.path}; check path and grant All files access permission (messages[$messageIndex])",
                code = "image_file_not_found",
            )
        }
        val declaredSize = file.length()
        if (declaredSize <= 0L || declaredSize > MAX_IMAGE_BYTES) {
            throw ChatRequestException(
                400,
                "local image file is empty or exceeds $MAX_IMAGE_BYTES bytes: ${file.path}",
                code = "invalid_image_size",
            )
        }
        val bytes = try {
            file.readBytes()
        } catch (e: Exception) {
            throw ChatRequestException(
                400,
                "cannot read local image file ${file.path}: ${e.message}; grant All files access permission (messages[$messageIndex])",
                code = "image_file_unreadable",
            )
        }
        if (bytes.isEmpty() || bytes.size > MAX_IMAGE_BYTES) {
            throw ChatRequestException(400, "local image file is empty or exceeds $MAX_IMAGE_BYTES bytes")
        }
        return bytes
    }
}

/** Builds the OpenAI non-streaming chat.completion JSON object. */
object ChatResponseBuilder {
    fun build(
        modelId: String,
        content: String,
        promptTokens: Int,
        completionTokens: Int,
        finishReason: String = "stop",
    ): JSONObject {
        val message = JSONObject()
            .put("role", "assistant")
            .put("content", content)
        val choice = JSONObject()
            .put("index", 0)
            .put("message", message)
            .put("finish_reason", finishReason)
        return JSONObject()
            .put("id", "chatcmpl-" + UUID.randomUUID().toString().replace("-", "").take(24))
            .put("object", "chat.completion")
            .put("created", System.currentTimeMillis() / 1000)
            .put("model", modelId)
            .put("choices", JSONArray().put(choice))
            .put(
                "usage",
                JSONObject()
                    .put("prompt_tokens", promptTokens)
                    .put("completion_tokens", completionTokens)
                    .put("total_tokens", (promptTokens + completionTokens).coerceAtLeast(0)),
            )
    }
}
