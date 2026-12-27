package io.github.xororz.localdream.data.db

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
abstract class ChatHistoryDao {
    @Insert
    abstract suspend fun insert(entity: ChatHistoryEntity): Long

    @Query("SELECT * FROM chat_history ORDER BY timestamp DESC, id DESC")
    abstract fun observeAll(): Flow<List<ChatHistoryEntity>>

    @Query("SELECT * FROM chat_history WHERE modelId = :modelId ORDER BY timestamp DESC, id DESC LIMIT :limit")
    abstract suspend fun recentForModel(modelId: String, limit: Int): List<ChatHistoryEntity>

    @Query("SELECT COUNT(*) FROM chat_history")
    abstract suspend fun count(): Int

    /**
     * Deletes non-today rows that fall outside the newest [keepLimit] rows.
     * Only ever called on the chat_history table; today's rows are never removed.
     */
    @Query(
        "DELETE FROM chat_history WHERE timestamp < :todayStartMs " +
            "AND id NOT IN (SELECT id FROM chat_history ORDER BY timestamp DESC, id DESC LIMIT :keepLimit)",
    )
    abstract suspend fun deleteOverflowBefore(todayStartMs: Long, keepLimit: Int): Int
}
