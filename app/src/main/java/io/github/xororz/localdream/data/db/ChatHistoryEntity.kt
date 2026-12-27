package io.github.xororz.localdream.data.db

import androidx.room.Entity
import androidx.room.Index
import androidx.room.PrimaryKey

/**
 * Text-only vision chat history. Input images are deliberately NEVER written
 * to disk or referenced here (privacy and storage bound). Kept separate from
 * generation_history so the image-grid history UI is untouched.
 */
@Entity(
    tableName = "chat_history",
    indices = [Index(value = ["timestamp"])],
)
data class ChatHistoryEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val modelId: String,
    val timestamp: Long,
    val prompt: String,
    val outputText: String,
    val imageCount: Int,
    val promptTokens: Int,
    val completionTokens: Int,
    val latencyMs: Long,
)
