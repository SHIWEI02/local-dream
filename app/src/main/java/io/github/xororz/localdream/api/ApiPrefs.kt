package io.github.xororz.localdream.api

import android.content.Context

/**
 * Persisted configuration for the local OpenAI-compatible API server.
 *
 * Kept in its own SharedPreferences file (committed synchronously, so the value
 * survives an immediate process death right after the user toggles the switch)
 * instead of the DataStore used for generation params, whose writes are async
 * and flow-based — the HTTP layer needs plain blocking reads on worker threads.
 */
class ApiPrefs(context: Context) {
    private val prefs =
        context.applicationContext.getSharedPreferences(NAME, Context.MODE_PRIVATE)

    /** Master switch. When false the server is not bound and no port is open. */
    var enabled: Boolean
        get() = prefs.getBoolean(KEY_ENABLED, false)
        set(value) { prefs.edit().putBoolean(KEY_ENABLED, value).commit() }

    /** TCP port the gateway listens on. 8080 keeps clear of the backend's 8081. */
    var port: Int
        get() = prefs.getInt(KEY_PORT, DEFAULT_PORT).coerceIn(1024, 65535)
        set(value) { prefs.edit().putInt(KEY_PORT, value.coerceIn(1024, 65535)).commit() }

    /**
     * Bearer token clients must present. Empty means "no authentication", which
     * is only sensible on loopback; the LAN bind warns in the UI instead.
     */
    var apiKey: String
        get() = prefs.getString(KEY_API_KEY, "") ?: ""
        set(value) { prefs.edit().putString(KEY_API_KEY, value.trim()).commit() }

    /**
     * How long a model stays resident after its last completed call. A new
     * request inside this window reuses the already-loaded model; past it the
     * backend process is torn down and the NPU memory released.
     */
    var idleSeconds: Int
        get() = prefs.getInt(KEY_IDLE_SECONDS, DEFAULT_IDLE_SECONDS).coerceIn(1, 3600)
        set(value) { prefs.edit().putInt(KEY_IDLE_SECONDS, value.coerceIn(1, 3600)).commit() }

    /**
     * Upstream OpenAI-compatible VLM endpoint for /v1/chat/completions. This
     * build's image models are text-to-image only (Qwen-Image is a DiT, its
     * vision tower is only used to encode reference images for editing), so
     * image understanding has to come from a real VLM. Empty disables the
     * route with an explanatory error instead of a silent failure.
     */
    var visionBaseUrl: String
        get() = prefs.getString(KEY_VISION_BASE_URL, "") ?: ""
        set(value) { prefs.edit().putString(KEY_VISION_BASE_URL, value.trim()).commit() }

    var visionApiKey: String
        get() = prefs.getString(KEY_VISION_API_KEY, "") ?: ""
        set(value) { prefs.edit().putString(KEY_VISION_API_KEY, value.trim()).commit() }

    /** Model used when a request omits "model"; blank means "first installed". */
    var defaultModelId: String
        get() = prefs.getString(KEY_DEFAULT_MODEL, "") ?: ""
        set(value) { prefs.edit().putString(KEY_DEFAULT_MODEL, value.trim()).commit() }

    /**
     * Per-model tags shown by GET /v1/models, e.g. ["image"] or ["vision"].
     * Stored as one JSON object so the whole table is written atomically.
     */
    fun tagsOf(modelId: String, defaultTag: String = DEFAULT_TAG): List<String> {
        val raw = prefs.getString(KEY_MODEL_TAGS, null) ?: return listOf(defaultTag)
        return runCatching {
            val entry = org.json.JSONObject(raw).optJSONArray(modelId) ?: return listOf(defaultTag)
            (0 until entry.length()).map { entry.optString(it) }.filter { it.isNotBlank() }
        }.getOrDefault(listOf(defaultTag))
    }

    fun setTags(modelId: String, tags: List<String>) {
        val raw = prefs.getString(KEY_MODEL_TAGS, null)
        val table = runCatching { org.json.JSONObject(raw ?: "{}") }.getOrDefault(org.json.JSONObject())
        table.put(modelId, org.json.JSONArray(tags))
        prefs.edit().putString(KEY_MODEL_TAGS, table.toString()).commit()
    }

    fun aliasOf(modelId: String): String =
        prefs.getString("$KEY_MODEL_ALIAS$modelId", "") ?: ""

    fun setAlias(modelId: String, alias: String) {
        prefs.edit().putString("$KEY_MODEL_ALIAS$modelId", alias.trim()).commit()
    }

    companion object {
        const val NAME = "api_server_prefs"
        const val DEFAULT_PORT = 8080

        /** Default tag for an untagged model: it renders images. */
        const val DEFAULT_TAG = "image"
        // Unloading costs a full process cold start (the NPU weights are re-read
        // and re-uploaded), so a one-minute tail is the sweet spot: it covers
        // "generate another one" without keeping the model resident all day.
        const val DEFAULT_IDLE_SECONDS = 60

        private const val KEY_ENABLED = "api_enabled"
        private const val KEY_PORT = "api_port"
        private const val KEY_API_KEY = "api_key"
        private const val KEY_IDLE_SECONDS = "api_idle_seconds"
        private const val KEY_VISION_BASE_URL = "api_vision_base_url"
        private const val KEY_VISION_API_KEY = "api_vision_api_key"
        private const val KEY_DEFAULT_MODEL = "api_default_model"
        private const val KEY_MODEL_TAGS = "api_model_tags"
        private const val KEY_MODEL_ALIAS = "api_model_alias_"
    }
}
