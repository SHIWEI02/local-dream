package io.github.xororz.localdream.api

import android.content.Context
import android.content.Intent
import android.util.Log
import io.github.xororz.localdream.data.Model
import io.github.xororz.localdream.service.BackendService
import io.github.xororz.localdream.service.BackendService.BackendState
import java.net.HttpURLConnection
import java.net.URL
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

/**
 * Owns the native generation/VLM backend on behalf of the HTTP gateway.
 *
 * The backend is a child process serving exactly one model, so "unload after
 * N seconds idle" is simply "stop the process". Everything here is
 * process-level: [ensure] converges the backend to the requested model and
 * resolution, [touch] (re)arms the idle teardown after a finished request.
 *
 * The native port is fixed at 8081 by BackendService, and the process only
 * binds loopback unless the user enabled LAN access for the app itself — the
 * gateway is the thing clients talk to, never this port.
 */
class ApiBackend(
    private val context: Context,
    private val scope: CoroutineScope,
    private val prefs: ApiPrefs,
) {
    private var idleJob: Job? = null

    /**
     * Makes sure [model] is loaded and serving [width]x[height] (VLM ignores
     * canvas size and uses 0x0).
     *
     * @return null when the backend is ready, or a human-readable reason.
     */
    suspend fun ensure(model: Model, width: Int, height: Int): String? {
        // A new request inside the idle window keeps the loaded model alive.
        cancelIdle()

        val alreadyServing =
            BackendService.backendState.value is BackendState.Running &&
                BackendService.servingModelId.value == model.id &&
                (model.isVlm || BackendService.servingResolution.value == Pair(width, height))
        if (alreadyServing) {
            if (!model.isVlm) return null
            if (isVlmEngineHealthy()) return null
        }

        val intent = Intent(context, BackendService::class.java).apply {
            putExtra("modelId", model.id)
            putExtra("backendType", model.backendType)
            putExtra("width", if (model.isVlm) 0 else width)
            putExtra("height", if (model.isVlm) 0 else height)
        }
        // The API service is started while the app is in the foreground and
        // has already promoted BackendService to a foreground service via
        // ACTION_STANDBY, so a plain startService is allowed here even when
        // the request itself arrives from the network later on.
        val started = runCatching { context.startService(intent) }
            .onFailure { Log.e(TAG, "startService failed", it) }
            .isSuccess
        if (!started) return "failed to start backend for model '${model.id}'"

        if (model.isVlm) return awaitVlmReady(model.id)

        val settled = withTimeoutOrNull(START_TIMEOUT_MS) {
            BackendService.backendState.first { state ->
                (state is BackendState.Running &&
                    BackendService.servingModelId.value == model.id) ||
                    (state is BackendState.Error && state.modelId == model.id)
            }
        }
        return when (settled) {
            null -> "backend did not become ready within ${START_TIMEOUT_MS / 1000}s"
            is BackendState.Error -> settled.message
            else -> null
        }
    }

    /**
     * BackendService marks a forked child process Running immediately, while a
     * 3B VLM still takes tens of seconds to read weights and init operators.
     * libvlm_core.so only binds /health after Llm::load() succeeds, so polling
     * it is an exact readiness signal.
     */
    private suspend fun awaitVlmReady(modelId: String): String? {
        val deadline = System.currentTimeMillis() + START_TIMEOUT_MS
        val startMs = System.currentTimeMillis()
        while (System.currentTimeMillis() < deadline) {
            val state = BackendService.backendState.value
            if (state is BackendState.Running && BackendService.servingModelId.value == modelId &&
                isVlmEngineHealthy()
            ) {
                return null
            }
            // Ignore stale Error states from a prior attempt for the first 3s.
            if (state is BackendState.Error && state.modelId == modelId &&
                (BackendService.servingModelId.value == modelId || System.currentTimeMillis() - startMs > 3000L)
            ) {
                return state.message ?: "vision backend start failed"
            }
            delay(HEALTH_POLL_INTERVAL_MS)
        }
        return "vision backend did not become ready within ${START_TIMEOUT_MS / 1000}s"
    }

    private suspend fun isVlmEngineHealthy(): Boolean = withContext(Dispatchers.IO) {
        var conn: HttpURLConnection? = null
        try {
            conn = URL("http://127.0.0.1:${ApiHttpServer.BACKEND_PORT}/health").openConnection()
                as HttpURLConnection
            conn.connectTimeout = 1000
            conn.readTimeout = 1500
            conn.requestMethod = "GET"
            conn.responseCode == HttpURLConnection.HTTP_OK
        } catch (e: Exception) {
            false
        } finally {
            conn?.disconnect()
        }
    }

    /** Starts the idle countdown that unloads the model once it expires. */
    fun touch() {
        cancelIdle()
        val seconds = prefs.idleSeconds
        idleJob = scope.launch {
            delay(seconds * 1000L)
            Log.i(TAG, "idle for ${seconds}s, unloading backend")
            stop()
        }
    }

    fun stop() {
        cancelIdle()
        runCatching {
            context.startService(
                Intent(context, BackendService::class.java)
                    .setAction(BackendService.ACTION_STOP),
            )
        }.onFailure { Log.w(TAG, "stop command failed", it) }
    }

    fun shutdown() {
        cancelIdle()
        stop()
    }

    private fun cancelIdle() {
        idleJob?.cancel()
        idleJob = null
    }

    companion object {
        private const val TAG = "ApiBackend"

        // DiT / 3B VLM packages re-read multi-GB weights from disk, so allow a
        // generous window before declaring failure.
        private const val START_TIMEOUT_MS = 240_000L
        private const val HEALTH_POLL_INTERVAL_MS = 500L
    }
}
