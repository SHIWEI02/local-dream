package io.github.xororz.localdream.api

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import io.github.xororz.localdream.data.GenerationMode
import io.github.xororz.localdream.data.HistoryManager
import io.github.xororz.localdream.data.Model
import io.github.xororz.localdream.data.ModelRepository
import io.github.xororz.localdream.data.db.AppDatabase
import io.github.xororz.localdream.data.db.ChatHistoryEntity
import io.github.xororz.localdream.ui.screens.GenerationParameters
import io.github.xororz.localdream.utils.LocalNetworkPermission
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.util.Base64
import java.io.InputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.runBlocking
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject

/**
 * Minimal OpenAI-compatible HTTP gateway in front of the on-device backend.
 *
 * Why a gateway instead of serving from the native process: the backend serves
 * exactly one model per process and only while it is running. Clients need a
 * port that stays open, that can select a model, and that can *load* the model
 * on demand — i.e. process lifecycle control, which only the Kotlin side has.
 *
 * Deliberately a subset of the OpenAI surface:
 *  - `model` selects among the downloaded models (switching restarts the process)
 *  - single concurrency: while a generation is running, other calls get 429
 *  - `n` is fixed to 1, `response_format` is always `b64_json`
 *  - the requested `size` is snapped to what the backend format supports
 */
class ApiHttpServer(
    private val context: Context,
    private val prefs: ApiPrefs,
    private val backend: ApiBackend,
    private val scope: CoroutineScope,
) {
    private var serverSocket: ServerSocket? = null
    private var acceptThread: Thread? = null
    @Volatile
    private var running = false

    private val workers = Executors.newCachedThreadPool()

    // Serializes requests end-to-end (load + generate). `inferring` lets a new
    // request tell "another one is actually generating" (429) from "one is
    // merely loading the model" (queue up and wait).
    private val gate = Any()

    @Volatile
    private var inferring = false

    private val client = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        // Generation has no upper bound on read: a DiT package can take
        // minutes on the first run, and cutting the socket off mid-way would
        // leave the backend busy with nobody to deliver to.
        .readTimeout(0, TimeUnit.MILLISECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .build()

    /** The address the socket actually bound to, for the UI to display. */
    var boundAddress: String = ""
        private set

    /**
     * Binds and starts accepting. Returns null on success or an error message.
     *
     * Auth rule: with no API key the server is loopback-only, no matter what
     * the LAN toggle says. An unauthenticated port on the LAN would let anyone
     * in the subnet burn the NPU.
     */
    fun start(): String? {
        if (running) return null
        val lanAllowed =
            prefs.apiKey.isNotBlank() && LocalNetworkPermission.isGranted(context)
        val host = if (lanAllowed) "0.0.0.0" else "127.0.0.1"
        val port = prefs.port
        return try {
            val socket = ServerSocket()
            socket.reuseAddress = true
            socket.bind(InetSocketAddress(InetAddress.getByName(host), port), 16)
            serverSocket = socket
            running = true
            boundAddress = if (lanAllowed) "http://0.0.0.0:$port" else "http://127.0.0.1:$port"
            acceptThread = Thread({ acceptLoop(socket) }, "api-accept").apply {
                isDaemon = true
                start()
            }
            Log.i(TAG, "API server listening on $host:$port")
            null
        } catch (e: Exception) {
            running = false
            serverSocket = null
            Log.e(TAG, "bind $host:$port failed", e)
            "cannot bind port $port: ${e.message}"
        }
    }

    fun stop() {
        running = false
        runCatching { serverSocket?.close() }
        serverSocket = null
        acceptThread = null
        workers.shutdownNow()
    }

    private fun acceptLoop(socket: ServerSocket) {
        while (running) {
            val incoming = try {
                socket.accept()
            } catch (e: IOException) {
                if (running) Log.w(TAG, "accept failed", e)
                break
            }
            workers.execute {
                try {
                    handle(incoming)
                } catch (e: Exception) {
                    Log.w(TAG, "request failed", e)
                } finally {
                    runCatching { incoming.close() }
                }
            }
        }
    }

    private fun handle(socket: Socket) {
        socket.soTimeout = SOCKET_TIMEOUT_MS
        val input = BufferedInputStream(socket.getInputStream())
        val output = BufferedOutputStream(socket.getOutputStream())

        val requestLine = readLine(input) ?: return
        val parts = requestLine.split(' ')
        if (parts.size < 2) return respondError(output, 400, "malformed request line")
        val method = parts[0].uppercase()
        val target = parts[1]
        val path = target.substringBefore('?')

        val headers = mutableMapOf<String, String>()
        while (true) {
            val line = readLine(input) ?: break
            if (line.isEmpty()) break
            val colon = line.indexOf(':')
            if (colon > 0) {
                headers[line.substring(0, colon).trim().lowercase()] =
                    line.substring(colon + 1).trim()
            }
        }

        val bodyLength = headers["content-length"]?.toLongOrNull() ?: 0L
        if (bodyLength > MAX_BODY_BYTES) {
            return respondError(
                output,
                413,
                "request body too large (limit $MAX_BODY_BYTES bytes)",
                code = "request_too_large",
            )
        }
        val body = if (bodyLength > 0) {
            val buffer = ByteArray(bodyLength.toInt())
            if (!readFully(input, buffer)) {
                return respondError(output, 400, "incomplete request body")
            }
            String(buffer, Charsets.UTF_8)
        } else {
            ""
        }

        if (method == "OPTIONS") {
            return respondEmpty(output, 204)
        }

        // Health is unauthenticated so a client can tell "port open" from
        // "wrong key" instead of just seeing 401.
        if (path == "/health" || path == "/v1/health") {
            return respondJson(
                output,
                200,
                JSONObject().put("status", "ok").put("inferring", inferring),
            )
        }

        if (!authorized(headers)) {
            return respondError(
                output,
                401,
                "invalid api key",
                type = "invalid_request_error",
                code = "invalid_api_key",
            )
        }

        when {
            method == "GET" && (path == "/v1/models" || path == "/models") ->
                respondJson(output, 200, listModels())
            method == "POST" && (path == "/v1/models" || path == "/models") ->
                respondJson(output, 200, listModels())
            method == "POST" && (path == "/v1/images/generations" || path == "/images/generations") ->
                handleGeneration(output, body)
            method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions") ->
                handleChatCompletion(output, body)
            else -> respondError(output, 404, "unknown endpoint: $method $path")
        }
    }

    // ---------------------------------------------------------------- models

    private fun installedModels(): List<Model> {
        val repository = ModelRepository.getInstance(context)
        runBlocking { repository.ensureLoaded() }
        return repository.models.filter { it.isDownloaded }
    }

    /**
     * Capability tags reported by GET /v1/models. Tags are derived from the model's
     * actual engine type, never from stale user toggles: VLM models are "vision",
     * diffusion image models are "image" (legacy user-added "vision" tags on image
     * models are ignored and cleaned out here).
     */
    private fun tagsFor(model: Model): List<String> {
        if (model.isVlm) return listOf("vision")
        val custom = prefs.tagsOf(model.id, ApiPrefs.DEFAULT_TAG).filter { it != "vision" }
        return custom.ifEmpty { listOf(ApiPrefs.DEFAULT_TAG) }
    }

    /** Only local VLM models run on libvlm_core.so; tags never grant vision capability. */
    private fun isVisionCapable(model: Model): Boolean = model.isVlm

    private fun listModels(): JSONObject {
        val data = JSONArray()
        val created = System.currentTimeMillis() / 1000
        for (model in installedModels()) {
            val tags = tagsFor(model)
            data.put(
                JSONObject()
                    .put("id", model.id)
                    .put("object", "model")
                    .put("created", created)
                    .put("owned_by", "localdream")
                    .put("tags", JSONArray(tags))
                    .put("kind", if (isVisionCapable(model)) "vision" else "image"),
            )
        }
        return JSONObject().put("object", "list").put("data", data)
    }

    // ------------------------------------------------------------ generation

    private fun handleGeneration(output: OutputStream, body: String) {
        val request = try {
            JSONObject(body)
        } catch (e: Exception) {
            return respondError(output, 400, "invalid JSON body: ${e.message}")
        }

        val prompt = request.optString("prompt")
        if (prompt.isBlank()) return respondError(output, 400, "'prompt' is required")

        val requestedModel = request.optString("model")
        val models = installedModels()
        if (models.isEmpty()) {
            return respondError(output, 404, "no model is downloaded on this device")
        }
        val model: Model = when {
            requestedModel.isBlank() -> models.firstOrNull { !it.isVlm && it.id == prefs.defaultModelId }
                ?: models.firstOrNull { !it.isVlm }
                ?: models.first()
            else -> models.firstOrNull { it.id == requestedModel }
                ?: return respondError(
                    output,
                    404,
                    "model '$requestedModel' is not downloaded; see GET /v1/models",
                    code = "model_not_found",
                )
        }
        // VLM models cannot render diffusion images; reject cleanly with 400.
        if (model.isVlm) {
            return respondError(
                output,
                400,
                "model '${model.id}' is a vision model; use /v1/chat/completions",
                code = "model_not_image",
            )
        }

        val (width, height) = parseSize(request.optString("size", "1024x1024"))
        val steps = request.optInt("steps", model.defaults.steps.toInt()).coerceIn(1, 100)
        val cfg = request.optDouble("cfg", model.defaults.cfg.toDouble()).toFloat()

        if (inferring) {
            return respondArrayBusy(output)
        }

        // Blocks until any in-flight *load* completes; a second generation can
        // never overlap because `inferring` covers the whole native call.
        synchronized(gate) {
            val loadingError = runBlocking { backend.ensure(model, width, height) }
            if (loadingError != null) {
                return respondError(output, 503, loadingError, type = "server_error")
            }
            val payload = JSONObject().apply {
                put("prompt", prompt)
                put(
                    "negative_prompt",
                    request.optString("negative_prompt", model.defaults.negativePrompt),
                )
                put("steps", steps)
                put("cfg", cfg)
                put("width", width)
                put("height", height)
                put("scheduler", request.optString("scheduler", model.defaults.scheduler))
                // PNG is the only wire format the gateway decodes into
                // base64_json; raw RGB would need re-encoding here anyway.
                put("output_format", "png")
                put("preview_format", "raw")
                if (request.has("seed")) put("seed", request.optLong("seed"))
            }
            val started = System.currentTimeMillis()
            val encoded = try {
                inferring = true
                generateBlocking(payload)
            } catch (e: Exception) {
                Log.e(TAG, "generation failed", e)
                return respondError(output, 500, e.message ?: "generation failed", type = "server_error")
            } finally {
                inferring = false
            }
            if (encoded == null) {
                return respondError(output, 500, "backend returned no image", type = "server_error")
            }
            backend.touch()
            recordHistory(model, encoded, prompt, steps, cfg, width, height)
            Log.i(TAG, "generated ${model.id} in ${System.currentTimeMillis() - started}ms")
            respondJson(
                output,
                200,
                JSONObject()
                    .put("created", System.currentTimeMillis() / 1000)
                    .put("model", model.id)
                    .put(
                        "data",
                        JSONArray().put(
                            JSONObject()
                                .put("b64_json", encoded)
                                .put("revised_prompt", prompt),
                        ),
                    ),
            )
        }
    }

    /** POSTs /generate and returns the base64 of the final image. */
    private fun generateBlocking(payload: JSONObject): String? {
        val request = Request.Builder()
            .url("http://127.0.0.1:$BACKEND_PORT/generate")
            .post(payload.toString().toRequestBody("application/json".toMediaTypeOrNull()))
            .build()

        client.newCall(request).execute().use { response ->
            if (!response.isSuccessful) {
                throw IOException("backend refused the request: HTTP ${response.code}")
            }
            val source = response.body?.source() ?: throw IOException("empty backend response")
            while (true) {
                val line = source.readUtf8Line() ?: break
                if (!line.startsWith("data: ")) continue
                val data = line.substring(6).trim()
                if (data == "[DONE]") break
                val event = JSONObject(data)
                if (event.optString("type") == "complete") {
                    return event.optString("image").takeIf { it.isNotEmpty() }
                }
                if (event.optString("type") == "error") {
                    throw IOException(event.optString("message", "backend error"))
                }
            }
            return null
        }
    }

    /**
     * Mirrors a UI generation into the normal history list, so images made over
     * the API are visible and re-usable in the app. Failures here must never
     * fail the request — the client already has its image.
     */
    private fun recordHistory(
        model: Model,
        encoded: String,
        prompt: String,
        steps: Int,
        cfg: Float,
        width: Int,
        height: Int,
    ) {
        runCatching {
            val bytes = android.util.Base64.decode(encoded, android.util.Base64.DEFAULT)
            val bitmap = android.graphics.BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                ?: return
            runBlocking {
                HistoryManager(context).saveGeneratedImage(
                    modelId = model.id,
                    bitmap = bitmap,
                    params = GenerationParameters(
                        steps = steps,
                        cfg = cfg,
                        seed = null,
                        prompt = prompt,
                        negativePrompt = model.defaults.negativePrompt,
                        generationTime = null,
                        width = width,
                        height = height,
                        runOnCpu = false,
                        denoiseStrength = 0f,
                        useOpenCL = false,
                        scheduler = model.defaults.scheduler,
                        mode = GenerationMode.TXT2IMG,
                    ),
                    mode = GenerationMode.TXT2IMG,
                )
            }
        }.onFailure { Log.w(TAG, "history write failed", it) }
    }

    // ------------------------------------------------------------------ chat

    private fun handleChatCompletion(output: OutputStream, body: String) {
        val parsed = try {
            ChatRequestParser.parse(body)
        } catch (e: ChatRequestException) {
            return respondError(
                output,
                e.status,
                e.message ?: "invalid chat request",
                type = e.errorType,
                code = e.code,
            )
        }

        val models = installedModels()
        if (models.isEmpty()) {
            return respondError(
                output,
                404,
                "no model is downloaded on this device",
                code = "model_not_found",
            )
        }
        val model: Model = when {
            parsed.requestedModel.isBlank() -> {
                models.firstOrNull { it.id == prefs.defaultModelId && isVisionCapable(it) }
                    ?: models.firstOrNull { isVisionCapable(it) }
                    ?: return respondError(
                        output,
                        404,
                        "no vision-capable model is downloaded on this device",
                        code = "no_vision_model",
                    )
            }
            else -> {
                val found = models.firstOrNull { it.id == parsed.requestedModel }
                    ?: return respondError(
                        output,
                        404,
                        "model '${parsed.requestedModel}' is not downloaded; see GET /v1/models",
                        code = "model_not_found",
                    )
                if (!isVisionCapable(found)) {
                    return respondError(
                        output,
                        400,
                        "model '${found.id}' is for image generation; use /v1/images/generations",
                        code = "model_not_vision",
                    )
                }
                found
            }
        }

        // Decode and downscale images BEFORE loading the multi-GB VLM so bad
        // image payloads fail fast with 400 instead of a slow backend start.
        val imageEntries = JSONArray()
        parsed.imagePayloads.forEachIndexed { index, rawBytes ->
            val jpegB64 = reencodeImageJpegBase64(rawBytes)
            if (jpegB64 == null) {
                return respondError(
                    output,
                    400,
                    "corrupt or unsupported image bytes in messages",
                    code = "invalid_image_bytes",
                )
            }
            imageEntries.put(JSONObject().put("id", "img$index").put("b64", jpegB64))
        }

        if (inferring) {
            return respondArrayBusy(output)
        }

        synchronized(gate) {
            val loadingError = runBlocking { backend.ensure(model, 0, 0) }
            if (loadingError != null) {
                return respondError(output, 503, loadingError, type = "server_error")
            }
            val messagesJson = JSONArray()
            for (m in parsed.messages) {
                messagesJson.put(
                    JSONObject()
                        .put("role", m.role)
                        .put("content", m.contentWithPlaceholders),
                )
            }
            val payload = JSONObject()
                .put("messages", messagesJson)
                .put("images", imageEntries)
                .put("max_tokens", parsed.maxTokens)
            parsed.temperature?.let { payload.put("temperature", it) }
            parsed.topP?.let { payload.put("top_p", it) }

            val started = System.currentTimeMillis()
            val result = try {
                inferring = true
                chatBlocking(payload)
            } catch (e: Exception) {
                Log.e(TAG, "chat completion failed", e)
                val status = if (e is java.net.ConnectException || e is java.net.SocketTimeoutException) 503 else 500
                return respondError(
                    output,
                    status,
                    e.message ?: "vision backend chat failed",
                    type = "server_error",
                )
            } finally {
                inferring = false
            }
            backend.touch()
            val latencyMs = System.currentTimeMillis() - started
            val content = result.optString("content", "")
            val promptTokens = result.optInt("prompt_tokens", 0).coerceAtLeast(0)
            val completionTokens = result.optInt("completion_tokens", 0).coerceAtLeast(0)
            recordChatHistory(
                model,
                parsed.historyPromptText(),
                content,
                parsed.imagePayloads.size,
                promptTokens,
                completionTokens,
                latencyMs,
            )
            Log.i(TAG, "chat completed ${model.id} in ${latencyMs}ms")
            respondJson(
                output,
                200,
                ChatResponseBuilder.build(model.id, content, promptTokens, completionTokens),
            )
        }
    }

    private fun chatBlocking(payload: JSONObject): JSONObject {
        val request = Request.Builder()
            .url("http://127.0.0.1:$BACKEND_PORT/chat")
            .post(payload.toString().toRequestBody("application/json".toMediaTypeOrNull()))
            .build()

        client.newCall(request).execute().use { response ->
            val bodyText = response.body?.string() ?: ""
            if (!response.isSuccessful) {
                throw IOException("vision backend refused the request: HTTP ${response.code} $bodyText")
            }
            return JSONObject(bodyText)
        }
    }

    /**
     * Prepares image bytes for native stb_image decoding, returning base64 or null.
     *
     * - Small JPEG/PNG (long edge <= MAX_IMAGE_SIDE, <=8MB): verified decodable, then
     *   passed straight through without JPEG re-compression (saves CPU and avoids
     *   lossy JPEG artifacts on text/screenshots; stb_image decodes PNG natively).
     * - Oversized or other-format images: decoded with power-of-2 inSampleSize so
     *   high-MP photos never allocate a huge full-res ARGB bitmap, then scaled down
     *   to long edge <= MAX_IMAGE_SIDE and encoded once as JPEG 90.
     */
    private fun reencodeImageJpegBase64(rawBytes: ByteArray): String? = runCatching {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, bounds)
        val srcLongEdge = maxOf(bounds.outWidth, bounds.outHeight)
        if (srcLongEdge <= 0) return null

        if (srcLongEdge <= MAX_IMAGE_SIDE && rawBytes.size <= MAX_PASSTHROUGH_BYTES && isJpegOrPng(rawBytes)) {
            val check = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size) ?: return null
            check.recycle()
            return Base64.getEncoder().encodeToString(rawBytes)
        }

        val opts = BitmapFactory.Options()
        var sample = 1
        while (srcLongEdge / (sample * 2) >= MAX_IMAGE_SIDE) sample *= 2
        opts.inSampleSize = sample
        val src = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, opts) ?: return null
        val longEdge = maxOf(src.width, src.height)
        val scaled = if (longEdge > MAX_IMAGE_SIDE) {
            val factor = MAX_IMAGE_SIDE.toFloat() / longEdge.toFloat()
            val w = (src.width * factor).toInt().coerceAtLeast(28)
            val h = (src.height * factor).toInt().coerceAtLeast(28)
            Bitmap.createScaledBitmap(src, w, h, true).also {
                if (it !== src) src.recycle()
            }
        } else {
            src
        }
        val out = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, 90, out)
        scaled.recycle()
        Base64.getEncoder().encodeToString(out.toByteArray())
    }.getOrNull()

    private fun isJpegOrPng(bytes: ByteArray): Boolean {
        if (bytes.size < 8) return false
        val isJpeg = bytes[0] == 0xFF.toByte() && bytes[1] == 0xD8.toByte()
        val isPng = bytes[0] == 0x89.toByte() && bytes[1] == 'P'.code.toByte() &&
            bytes[2] == 'N'.code.toByte() && bytes[3] == 'G'.code.toByte()
        return isJpeg || isPng
    }

    private fun recordChatHistory(
        model: Model,
        promptText: String,
        outputText: String,
        imageCount: Int,
        promptTokens: Int,
        completionTokens: Int,
        latencyMs: Long,
    ) {
        runCatching {
            runBlocking {
                AppDatabase.get(context).chatHistoryDao().insert(
                    ChatHistoryEntity(
                        modelId = model.id,
                        timestamp = System.currentTimeMillis(),
                        prompt = promptText,
                        outputText = outputText,
                        imageCount = imageCount,
                        promptTokens = promptTokens,
                        completionTokens = completionTokens,
                        latencyMs = latencyMs,
                    ),
                )
            }
        }.onFailure { Log.w(TAG, "chat history write failed", it) }
    }

    // -------------------------------------------------------------- plumbing

    private fun authorized(headers: Map<String, String>): Boolean {
        val key = prefs.apiKey
        if (key.isBlank()) return true
        val bearer = headers["authorization"]?.removePrefix("Bearer ")?.trim()
        return bearer == key || headers["x-api-key"] == key
    }

    /** "1024x1024", "1024", or "1024 x 768" -> clamped, 64-aligned pair. */
    private fun parseSize(raw: String): Pair<Int, Int> {
        val cleaned = raw.lowercase().replace(" ", "")
        val parts = cleaned.split('x')
        val w = parts.getOrNull(0)?.toIntOrNull() ?: 1024
        val h = parts.getOrNull(1)?.toIntOrNull() ?: w
        fun snap(value: Int): Int = ((value.coerceIn(256, 2048) + 32) / 64) * 64
        return snap(w) to snap(h)
    }

    private fun respondArrayBusy(output: OutputStream) {
        val body = JSONObject().put(
            "error",
            JSONObject()
                .put("message", "model busy: another generation is already running on this " +
                    "device; retry when it finishes")
                .put("type", "rate_limit_error")
                .put("code", "model_busy"),
        )
        val bytes = body.toString().toByteArray()
        val header = buildString {
            append("HTTP/1.1 429 Too Many Requests\r\n")
            append("Content-Type: application/json; charset=utf-8\r\n")
            append("Retry-After: 5\r\n")
            append("Content-Length: ${bytes.size}\r\n")
            append("Access-Control-Allow-Origin: *\r\n")
            append("Connection: close\r\n\r\n")
        }
        output.write(header.toByteArray())
        output.write(bytes)
        output.flush()
    }

    private fun respondError(
        output: OutputStream,
        status: Int,
        message: String,
        type: String = "invalid_request_error",
        code: String? = null,
    ) {
        val error = JSONObject().put("message", message).put("type", type)
        if (code != null) error.put("code", code)
        respondJson(output, status, JSONObject().put("error", error))
    }

    private fun respondJson(output: OutputStream, status: Int, body: JSONObject) {
        respondBytes(output, status, "application/json; charset=utf-8", body.toString().toByteArray())
    }

    private fun respondEmpty(output: OutputStream, status: Int) {
        respondBytes(output, status, "text/plain", ByteArray(0))
    }

    private fun respondBytes(output: OutputStream, status: Int, contentType: String, body: ByteArray) {
        val header = buildString {
            append("HTTP/1.1 $status ${reason(status)}\r\n")
            append("Content-Type: $contentType\r\n")
            append("Content-Length: ${body.size}\r\n")
            append("Access-Control-Allow-Origin: *\r\n")
            append("Access-Control-Allow-Headers: authorization, content-type, x-api-key\r\n")
            append("Connection: close\r\n\r\n")
        }
        output.write(header.toByteArray())
        if (body.isNotEmpty()) output.write(body)
        output.flush()
    }

    private fun reason(status: Int): String = when (status) {
        200 -> "OK"
        204 -> "No Content"
        400 -> "Bad Request"
        401 -> "Unauthorized"
        404 -> "Not Found"
        413 -> "Payload Too Large"
        429 -> "Too Many Requests"
        500 -> "Internal Server Error"
        501 -> "Not Implemented"
        503 -> "Service Unavailable"
        else -> "Error"
    }

    private fun readLine(input: InputStream): String? {
        val builder = StringBuilder()
        while (true) {
            val byte = input.read()
            if (byte == -1) return if (builder.isEmpty()) null else builder.toString()
            if (byte == '\n'.code) return builder.toString().trimEnd('\r')
            builder.append(byte.toChar())
            if (builder.length > MAX_LINE_BYTES) return builder.toString()
        }
    }

    private fun readFully(input: InputStream, buffer: ByteArray): Boolean {
        var offset = 0
        while (offset < buffer.size) {
            val read = input.read(buffer, offset, buffer.size - offset)
            if (read <= 0) break
            offset += read
        }
        return offset == buffer.size
    }

    companion object {
        private const val TAG = "ApiHttpServer"

        /** Fixed native port owned by BackendService. */
        const val BACKEND_PORT = 8081

        private const val SOCKET_TIMEOUT_MS = 30_000
        private const val MAX_LINE_BYTES = 16 * 1024

        // Allows up to 40MB of decoded base64 images plus JSON overhead.
        private const val MAX_BODY_BYTES = 64L * 1024 * 1024
        private const val MAX_IMAGE_SIDE = 1024
        private const val MAX_PASSTHROUGH_BYTES = 8 * 1024 * 1024
    }
}
