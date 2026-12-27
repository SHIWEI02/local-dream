package io.github.xororz.localdream.ui.screens

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.navigation.NavController
import io.github.xororz.localdream.api.ApiPrefs
import io.github.xororz.localdream.navigation.popBackStackIfResumed
import io.github.xororz.localdream.service.ApiServerService
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject

private data class VlmUiTurn(val role: String, val text: String)

/**
 * Lightweight on-device VLM playground. Talks to the app's own OpenAI-compatible
 * gateway so it exercises the exact same path as external clients (including
 * model load, concurrency lock and chat_history persistence).
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun VlmChatScreen(navController: NavController, modelId: String) {
    val context = LocalContext.current
    val prefs = remember { ApiPrefs(context) }
    val scope = rememberCoroutineScope()

    val turns = remember { mutableStateListOf<VlmUiTurn>() }
    var inputText by rememberSaveable { mutableStateOf("") }
    var pendingImages by remember { mutableStateOf<List<String>>(emptyList()) }
    var busy by remember { mutableStateOf(false) }
    var statusText by remember { mutableStateOf("") }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        scope.launch {
            val encoded = withContext(Dispatchers.IO) {
                uris.take(4).mapNotNull { uri ->
                    runCatching {
                        val stream = context.contentResolver.openInputStream(uri) ?: return@runCatching null
                        val bytes = stream.use { it.readBytes() }
                        val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return@runCatching null
                        val maxSide = maxOf(bmp.width, bmp.height)
                        val scaled = if (maxSide > 1024) {
                            val ratio = 1024f / maxSide.toFloat()
                            Bitmap.createScaledBitmap(
                                bmp,
                                (bmp.width * ratio).toInt().coerceAtLeast(28),
                                (bmp.height * ratio).toInt().coerceAtLeast(28),
                                true,
                            )
                        } else {
                            bmp
                        }
                        val out = ByteArrayOutputStream()
                        scaled.compress(Bitmap.CompressFormat.JPEG, 88, out)
                        Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
                    }.getOrNull()
                }
            }
            pendingImages = (pendingImages + encoded).take(4)
        }
    }

    fun send() {
        if (busy) return
        val text = inputText.trim()
        val images = pendingImages
        if (text.isEmpty() && images.isEmpty()) return

        val userDisplay = buildString {
            if (images.isNotEmpty()) append("[图片×${images.size}] ")
            append(text)
        }
        turns.add(VlmUiTurn("user", userDisplay))
        inputText = ""
        pendingImages = emptyList()
        busy = true
        statusText = "正在加载识图模型并推理（首次加载 3B 权重可能需要数十秒）…"

        val priorTurns = turns.dropLast(1).takeLast(8)
        val historySnapshot = priorTurns.toList()

        scope.launch {
            try {
                val reply = withContext(Dispatchers.IO) {
                    if (!ApiServerService.isRunning.value) {
                        ApiServerService.start(context)
                    }
                    val baseUrl = "http://127.0.0.1:${prefs.port}"
                    val ready = awaitGateway(baseUrl)
                    if (!ready) throw java.io.IOException("本地 API 网关未启动（请检查「本地 API 服务」页面是否有端口占用错误）")

                    val messagesJson = JSONArray()
                    for (t in historySnapshot) {
                        messagesJson.put(JSONObject().put("role", t.role).put("content", t.text))
                    }
                    val userContent = JSONArray()
                    if (text.isNotEmpty()) {
                        userContent.put(JSONObject().put("type", "text").put("text", text))
                    }
                    for (b64 in images) {
                        userContent.put(
                            JSONObject().put("type", "image_url").put(
                                "image_url",
                                JSONObject().put("url", "data:image/jpeg;base64,$b64"),
                            ),
                        )
                    }
                    messagesJson.put(JSONObject().put("role", "user").put("content", userContent))

                    val bodyJson = JSONObject()
                        .put("model", modelId)
                        .put("messages", messagesJson)
                        .put("max_tokens", 512)
                        .put("stream", false)
                        .toString()
                        .toRequestBody("application/json".toMediaTypeOrNull())

                    val reqBuilder = Request.Builder()
                        .url("$baseUrl/v1/chat/completions")
                        .post(bodyJson)
                    if (prefs.apiKey.isNotBlank()) {
                        reqBuilder.header("Authorization", "Bearer ${prefs.apiKey}")
                    }
                    val httpClient = OkHttpClient.Builder()
                        .connectTimeout(10, TimeUnit.SECONDS)
                        .readTimeout(300, TimeUnit.SECONDS)
                        .writeTimeout(60, TimeUnit.SECONDS)
                        .build()
                    httpClient.newCall(reqBuilder.build()).execute().use { resp ->
                        val respText = resp.body?.string() ?: ""
                        if (!resp.isSuccessful) {
                            val errMsg = runCatching {
                                JSONObject(respText).getJSONObject("error").optString("message")
                            }.getOrDefault(respText.take(300))
                            throw java.io.IOException("HTTP ${resp.code}: $errMsg")
                        }
                        val root = JSONObject(respText)
                        root.getJSONArray("choices").getJSONObject(0)
                            .getJSONObject("message").optString("content", "")
                    }
                }
                turns.add(VlmUiTurn("assistant", reply))
                statusText = ""
            } catch (e: Exception) {
                statusText = "调用失败：${e.message}"
            } finally {
                busy = false
            }
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("识图对话 · $modelId", maxLines = 1, overflow = TextOverflow.Ellipsis) },
                navigationIcon = {
                    IconButton(onClick = { navController.popBackStackIfResumed() }) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = null)
                    }
                },
            )
        },
        modifier = Modifier.imePadding(),
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = 12.dp),
        ) {
            LazyColumn(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                if (turns.isEmpty()) {
                    item {
                        Text(
                            "在下方选择图片并输入问题，或直接去外部客户端调用 /v1/chat/completions。",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
                items(turns) { turn ->
                    val isUser = turn.role == "user"
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start,
                    ) {
                        Card(
                            colors = CardDefaults.cardColors(
                                containerColor = if (isUser) {
                                    MaterialTheme.colorScheme.primaryContainer
                                } else {
                                    MaterialTheme.colorScheme.surfaceVariant
                                },
                            ),
                        ) {
                            Column(Modifier.padding(10.dp)) {
                                Text(
                                    if (isUser) "我" else "模型",
                                    style = MaterialTheme.typography.labelSmall,
                                    fontWeight = FontWeight.Bold,
                                )
                                Text(turn.text, style = MaterialTheme.typography.bodyMedium)
                            }
                        }
                    }
                }
            }

            if (statusText.isNotEmpty()) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
                ) {
                    if (busy) CircularProgressIndicator(modifier = Modifier.width(16.dp).height(16.dp))
                    if (busy) Spacer(Modifier.width(8.dp))
                    Text(statusText, style = MaterialTheme.typography.bodySmall)
                }
            }

            OutlinedTextField(
                value = inputText,
                onValueChange = { inputText = it },
                label = { Text(if (pendingImages.isEmpty()) "输入问题" else "已选 ${pendingImages.size} 张图，输入问题") },
                modifier = Modifier.fillMaxWidth(),
                maxLines = 3,
            )
            Row(
                modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp),
                horizontalArrangement = Arrangement.End,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                TextButton(onClick = { picker.launch("image/*") }, enabled = !busy) {
                    Text("选择图片")
                }
                Spacer(Modifier.width(8.dp))
                Button(onClick = { send() }, enabled = !busy) {
                    Text("发送")
                }
            }
        }
    }
}

private suspend fun awaitGateway(baseUrl: String): Boolean = withContext(Dispatchers.IO) {
    val deadline = System.currentTimeMillis() + 20_000L
    while (System.currentTimeMillis() < deadline) {
        var conn: HttpURLConnection? = null
        try {
            conn = URL("$baseUrl/health").openConnection() as HttpURLConnection
            conn.connectTimeout = 1000
            conn.readTimeout = 1000
            if (conn.responseCode == HttpURLConnection.HTTP_OK) return@withContext true
        } catch (_: Exception) {
            // Not up yet.
        } finally {
            conn?.disconnect()
        }
        delay(500)
    }
    false
}
