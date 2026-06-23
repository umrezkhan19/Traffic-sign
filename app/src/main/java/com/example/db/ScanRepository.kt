package com.example.db

import kotlinx.coroutines.flow.Flow

class ScanRepository(private val scanDao: ScanDao) {
    val allScans: Flow<List<ScanEntity>> = scanDao.getAllScans()

    suspend fun insert(scan: ScanEntity) {
        scanDao.insertScan(scan)
    }

    suspend fun deleteById(id: Int) {
        scanDao.deleteScanById(id)
    }

    suspend fun clearAll() {
        scanDao.clearAllScans()
    }
}
