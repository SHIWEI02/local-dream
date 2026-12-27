package io.github.xororz.localdream.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat
import io.github.xororz.localdream.R
import io.github.xororz.localdream.api.ApiBackend
import io.github.xororz.localdream.api.ApiHttpServer
import io.github.xororz.localdream.api.ApiPrefs
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/**
 * Keeps the local OpenAI-compatible API alive independently of any screen.
 *
 * Two processes are involved and this service owns both:
 *  - the native generation backend (through [BackendService], started on
 *    demand per request and unloaded after the idle window)
 *  - the HTTP gateway ([ApiHttpServer]) which must stay bound so a request can
 *    arrive when nothing is loaded yet — that is the whole point of "load on
 *    use"
 *
 * The service is started while the app is in the foreground, which is what lets
 * it promote [BackendService] to a foreground service up front; after that,
 * network arrivals can deliver plain `startService` commands to it, avoiding
 * Android 12+'s background-FGS restrictions on the actual model start.
 */
class ApiServerService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    private lateinit var prefs: ApiPrefs
    private lateinit var backend: ApiBackend
    private var server: ApiHttpServer? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        prefs = ApiPrefs(this)
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        startForeground(NOTIFICATION_ID, buildNotification("Starting…"))
        when (intent?.action) {
            ACTION_STOP -> {
                prefs.enabled = false
                _lastError.value = null
                shutdown()
                stopSelfResult(startId)
                return START_NOT_STICKY
            }

            ACTION_RESTART -> {
                // Same command path as a fresh start, but the old socket must go
                // first so a changed port is actually rebound.
                shutdown()
                _lastError.value = null
                val error = ensureServer()
                if (error != null) {
                    _lastError.value = error
                    prefs.enabled = false
                    stopSelfResult(startId)
                    return START_NOT_STICKY
                }
                prefs.enabled = true
                _isRunning.value = true
            }

            else -> {
                _lastError.value = null
                val error = ensureServer()
                if (error != null) {
                    _lastError.value = error
                    prefs.enabled = false
                    shutdown()
                    stopSelfResult(startId)
                    return START_NOT_STICKY
                }
                prefs.enabled = true
                _isRunning.value = true
            }
        }
        return START_STICKY
    }

    /**
     * Binds the gateway if it is not already up. Returns null on success or a
     * user-facing error string.
     */
    private fun ensureServer(): String? {
        val existing = server
        if (existing != null && isRunning.value) {
            updateNotification(existing.boundAddress)
            return null
        }

        // Promote the backend service to a foreground service while we are
        // still in a foreground start, then keep it alive between requests.
        BackendService.apiKeepAlive.value = true
        runCatching {
            startForegroundService(
                Intent(this, BackendService::class.java)
                    .setAction(BackendService.ACTION_STANDBY),
            )
        }.onFailure { Log.w(TAG, "backend standby failed", it) }

        backend = ApiBackend(this, scope, prefs)
        val created = ApiHttpServer(this, prefs, backend, scope)
        val error = created.start()
        if (error != null) {
            _lastError.value = error
            BackendService.apiKeepAlive.value = false
            return error
        }
        server = created
        _address.value = created.boundAddress
        updateNotification(created.boundAddress)
        return null
    }

    private fun shutdown() {
        server?.stop()
        server = null
        if (::backend.isInitialized) backend.shutdown()
        BackendService.apiKeepAlive.value = false
        _isRunning.value = false
        _address.value = ""
        stopForeground(STOP_FOREGROUND_REMOVE)
    }

    override fun onDestroy() {
        shutdown()
        scope.cancel()
        super.onDestroy()
    }

    // ----------------------------------------------------------- notification

    private fun createNotificationChannel() {
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Local API Server",
            NotificationManager.IMPORTANCE_LOW,
        )
        (getSystemService(NOTIFICATION_SERVICE) as NotificationManager)
            .createNotificationChannel(channel)
    }

    private fun buildNotification(text: String): Notification {
        val openApp = packageManager.getLaunchIntentForPackage(packageName)?.apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_NEW_TASK
        }
        val pendingIntent = openApp?.let {
            PendingIntent.getActivity(this, 0, it, PendingIntent.FLAG_IMMUTABLE)
        }
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle(getString(R.string.api_notification_title))
            .setContentText(text)
            .setSmallIcon(R.drawable.ic_launcher_monochrome)
            .apply { if (pendingIntent != null) setContentIntent(pendingIntent) }
            .setOngoing(true)
            .build()
    }

    private fun updateNotification(text: String) {
        runCatching {
            (getSystemService(NOTIFICATION_SERVICE) as NotificationManager)
                .notify(NOTIFICATION_ID, buildNotification(text))
        }
    }

    companion object {
        private const val TAG = "ApiServerService"
        private const val CHANNEL_ID = "api_server_channel"
        private const val NOTIFICATION_ID = 3

        const val ACTION_START = "io.github.xororz.localdream.API_START"
        const val ACTION_STOP = "io.github.xororz.localdream.API_STOP"
        const val ACTION_RESTART = "io.github.xororz.localdream.API_RESTART"

        private val _isRunning = MutableStateFlow(false)
        val isRunning: StateFlow<Boolean> = _isRunning

        private val _address = MutableStateFlow("")
        val address: StateFlow<String> = _address

        private val _lastError = MutableStateFlow<String?>(null)
        val lastError: StateFlow<String?> = _lastError

        fun start(context: Context) {
            _lastError.value = null
            context.startForegroundService(
                Intent(context, ApiServerService::class.java).setAction(ACTION_START),
            )
        }

        fun stop(context: Context) {
            _lastError.value = null
            context.startService(
                Intent(context, ApiServerService::class.java).setAction(ACTION_STOP),
            )
        }

        /** Rebinds the gateway so a changed port or key takes effect at once. */
        fun restart(context: Context) {
            _lastError.value = null
            context.startForegroundService(
                Intent(context, ApiServerService::class.java).setAction(ACTION_RESTART),
            )
        }
    }
}
