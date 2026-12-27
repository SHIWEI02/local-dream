package io.github.xororz.localdream.navigation

import androidx.lifecycle.Lifecycle
import androidx.navigation.NavController

// Ignores pops while a pop transition is already running (current entry not RESUMED),
// so rapid back-button taps cannot pop the start destination and blank the NavHost.
fun NavController.popBackStackIfResumed(): Boolean {
    if (currentBackStackEntry?.lifecycle?.currentState != Lifecycle.State.RESUMED) {
        return false
    }
    return popBackStack()
}

sealed class Screen(val route: String) {
    object ModelList : Screen("model_list")
    object ModelRun : Screen("model_run/{modelId}?remote={remote}") {
        fun createRoute(modelId: String, remote: Boolean = false) = "model_run/$modelId?remote=$remote"
    }

    object Upscale : Screen("upscale")

    object History : Screen("history")

    object RemoteLink : Screen("remote_link")

    // Local OpenAI-compatible API server. Sibling of RemoteLink on purpose:
    // device interconnection and the API service are two ways to reach this
    // phone from outside, so they sit at the same level of the menu.
    object ApiServer : Screen("api_server")

    object VlmChat : Screen("vlm_chat/{modelId}") {
        fun createRoute(modelId: String) = "vlm_chat/$modelId"
    }
}
