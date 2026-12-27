package io.github.xororz.localdream.ui.screens

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.AssistChip
import androidx.compose.material3.AssistChipDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.navigation.NavController
import io.github.xororz.localdream.api.ApiPrefs
import io.github.xororz.localdream.data.ModelRepository
import io.github.xororz.localdream.data.ModelStorage
import io.github.xororz.localdream.navigation.popBackStackIfResumed
import io.github.xororz.localdream.service.ApiServerService

/**
 * Entry point for the local OpenAI-compatible API.
 *
 * Everything here is a live binding of [ApiPrefs]: the master switch starts or
 * stops [ApiServerService], while port and API key take effect through a
 * restart so a stale socket never keeps answering on the old settings.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ApiServerScreen(navController: NavController) {
    val context = LocalContext.current
    val prefs = remember { ApiPrefs(context) }
    val running by ApiServerService.isRunning.collectAsState()
    val address by ApiServerService.address.collectAsState()
    val lastError by ApiServerService.lastError.collectAsState()

    var portText by rememberSaveable { mutableStateOf(prefs.port.toString()) }
    var keyText by rememberSaveable { mutableStateOf(prefs.apiKey) }
    var idleText by rememberSaveable { mutableStateOf(prefs.idleSeconds.toString()) }
    var defaultModel by rememberSaveable { mutableStateOf(prefs.defaultModelId) }
    // Bumped whenever a chip writes tags so every visible chip re-reads prefs
    // and its click closure captures the fresh isVision value.

    val lanGranted = rememberLocalNetworkGranted()
    val requestLanPermission = rememberLocalNetworkRequest {}

    var allFilesAccess by remember { mutableStateOf(ModelStorage.hasAllFilesAccess()) }
    val lifecycleOwner = LocalLifecycleOwner.current
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                allFilesAccess = ModelStorage.hasAllFilesAccess()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }
    val allFilesLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { }

    val repository = remember { ModelRepository.getInstance(context) }
    LaunchedEffect(Unit) { repository.ensureLoaded() }
    val installed = repository.models.filter { it.isDownloaded }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("本地 API 服务") },
                navigationIcon = {
                    IconButton(onClick = { navController.popBackStackIfResumed() }) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = null)
                    }
                },
            )
        },
    ) { padding ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            item {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(Modifier.weight(1f)) {
                        Text("启用 API 服务", style = MaterialTheme.typography.titleMedium)
                        Text(
                            if (running) {
                                "运行中 $address"
                            } else {
                                "未运行。开启后客户端可用 OpenAI 兼容接口调用本机模型"
                            },
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Switch(
                        checked = running,
                        onCheckedChange = { on ->
                            if (on) ApiServerService.start(context) else ApiServerService.stop(context)
                        },
                    )
                }
                lastError?.let {
                    Text(
                        "启动失败：$it",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error,
                    )
                }
            }

            item {
                OutlinedTextField(
                    value = portText,
                    onValueChange = { input ->
                        portText = input.filter { it.isDigit() }.take(5)
                    },
                    label = { Text("端口（8081 已被生图后端占用）") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
            }

            item {
                OutlinedTextField(
                    value = keyText,
                    onValueChange = { keyText = it },
                    label = { Text("API Key（留空则只监听 127.0.0.1）") },
                    singleLine = true,
                    visualTransformation = PasswordVisualTransformation(),
                    modifier = Modifier.fillMaxWidth(),
                )
            }

            if (keyText.isNotBlank() && !lanGranted) {
                item {
                    Card(
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.errorContainer,
                        ),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text(
                                "未授予「本地网络」权限：系统当前只允许监听 127.0.0.1，局域网设备无法访问。",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onErrorContainer,
                            )
                            androidx.compose.material3.Button(
                                onClick = { requestLanPermission() },
                            ) { Text("授予本地网络权限") }
                            Text(
                                "授权后请点下方「保存并重启服务」切换为局域网监听。",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onErrorContainer,
                            )
                        }
                    }
                }
            }

            if (!allFilesAccess) {
                item {
                    Card(
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.secondaryContainer,
                        ),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text(
                                "本机路径识图：未授予「所有文件访问」权限",
                                style = MaterialTheme.typography.bodySmall,
                                fontWeight = FontWeight.Medium,
                                color = MaterialTheme.colorScheme.onSecondaryContainer,
                            )
                            Text(
                                "客户端直接传 /sdcard/Download/xxx.png 路径识图需要此权限（base64 传图不受影响）。授权后返回本页即可生效，无需重启服务。",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSecondaryContainer,
                            )
                            androidx.compose.material3.Button(
                                onClick = {
                                    ModelStorage.allFilesAccessIntents(context).any { intent ->
                                        runCatching { allFilesLauncher.launch(intent) }.isSuccess
                                    }
                                },
                            ) { Text("授予所有文件访问权限") }
                        }
                    }
                }
            }

            item {
                OutlinedTextField(
                    value = idleText,
                    onValueChange = { input -> idleText = input.filter { it.isDigit() }.take(4) },
                    label = { Text("空闲卸载秒数（默认 60）") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
            }

            item {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    androidx.compose.material3.Button(
                        onClick = {
                            prefs.port = portText.toIntOrNull() ?: ApiPrefs.DEFAULT_PORT
                            prefs.apiKey = keyText
                            prefs.idleSeconds = idleText.toIntOrNull() ?: ApiPrefs.DEFAULT_IDLE_SECONDS
                            prefs.defaultModelId = defaultModel
                            ApiServerService.restart(context)
                        },
                    ) { Text("保存并重启服务") }
                }
            }

            item {
                HorizontalDivider()
                Text(
                    "已下载模型与标签",
                    style = MaterialTheme.typography.titleMedium,
                    modifier = Modifier.padding(top = 8.dp),
                )
                Text(
                    "能力标签由模型类型自动决定：识图模型固定 vision（kind=vision），生图模型固定 image（kind=image），与手动标签无关，避免生图模型被误当作识图模型。",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            items(installed, key = { it.id }) { model ->
                Card(
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.surfaceVariant,
                    ),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(Modifier.padding(12.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Column(Modifier.weight(1f)) {
                                Text(model.name, fontWeight = FontWeight.Medium)
                                Text(
                                    model.id,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            AssistChip(
                                onClick = { },
                                enabled = false,
                                label = {
                                    Text(if (model.isVlm) "vision" else "image")
                                },
                                colors = AssistChipDefaults.assistChipColors(
                                    disabledLabelColor = MaterialTheme.colorScheme.primary,
                                ),
                            )
                        }
                        Spacer(Modifier.height(4.dp))
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text(
                                "设为默认生图模型",
                                style = MaterialTheme.typography.bodySmall,
                                modifier = Modifier.weight(1f),
                            )
                            Switch(
                                checked = defaultModel == model.id,
                                onCheckedChange = { on ->
                                    defaultModel = if (on) model.id else ""
                                    prefs.defaultModelId = defaultModel
                                },
                            )
                        }
                    }
                }
            }

            item {
                Spacer(Modifier.height(24.dp))
                Text(
                    "用法：POST /v1/images/generations（model、prompt、size、steps、cfg）；" +
                        "GET /v1/models；POST /v1/chat/completions（image_url.url 支持 /sdcard/... 本机路径或 base64）；" +
                        "GET /health。也兼容无前缀 /models、/images/generations、/chat/completions。当前构建为单并发，正在出图时新请求返回 429。",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(48.dp))
            }
        }
    }
}
