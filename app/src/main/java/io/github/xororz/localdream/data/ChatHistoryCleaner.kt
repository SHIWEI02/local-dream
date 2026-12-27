package io.github.xororz.localdream.data

import android.content.Context
import android.util.Log
import io.github.xororz.localdream.data.db.AppDatabase
import java.util.Calendar

/** Pure policy helpers (no Android framework calls, JVM unit-testable). */
object ChatHistoryPolicy {
    const val MAX_RETAINED = 100

    /** Local midnight (00:00:00.000) of [nowMs] in the device's default time zone. */
    fun todayStartMs(nowMs: Long): Long {
        val cal = Calendar.getInstance()
        cal.timeInMillis = nowMs
        cal.set(Calendar.HOUR_OF_DAY, 0)
        cal.set(Calendar.MINUTE, 0)
        cal.set(Calendar.SECOND, 0)
        cal.set(Calendar.MILLISECOND, 0)
        return cal.timeInMillis
    }

    fun shouldPrune(totalCount: Int): Boolean = totalCount > MAX_RETAINED
}

/**
 * Startup cleanup for text-only vision chat history ("chat_history").
 * Touches ONLY chat_history — never generation_history.
 */
object ChatHistoryCleaner {
    private const val TAG = "ChatHistoryCleaner"

    suspend fun cleanupOnStartup(context: Context) {
        try {
            val dao = AppDatabase.get(context).chatHistoryDao()
            val total = dao.count()
            if (ChatHistoryPolicy.shouldPrune(total)) {
                val deleted = dao.deleteOverflowBefore(
                    ChatHistoryPolicy.todayStartMs(System.currentTimeMillis()),
                    ChatHistoryPolicy.MAX_RETAINED,
                )
                Log.i(TAG, "chat_history cleanup: total=$total deletedNonTodayOverflow=$deleted")
            }
        } catch (e: Throwable) {
            Log.w(TAG, "chat_history cleanup failed", e)
        }
    }
}
