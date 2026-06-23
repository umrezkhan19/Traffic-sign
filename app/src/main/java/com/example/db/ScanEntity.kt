package com.example.db

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "traffic_scans")
data class ScanEntity(
    @PrimaryKey(autoGenerate = true) val id: Int = 0,
    val signName: String,
    val confidence: Float,
    val timestamp: Long = System.currentTimeMillis(),
    val augmentations: String,
    val modelExplanation: String,
    val imageType: String // "catalog" or "upload"
)
