package com.example.viewmodel

import android.graphics.Bitmap
import android.util.Base64
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.example.cnn.CnnEngine
import com.example.db.ScanEntity
import com.example.db.ScanRepository
import com.example.gemini.GeminiClient
import com.example.gemini.SignAnalysisResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

// --- UI States for Gemini Inference ---
sealed interface AnalysisState {
    object Idle : AnalysisState
    object Loading : AnalysisState
    data class Success(val result: SignAnalysisResult) : AnalysisState
    data class Error(val message: String) : AnalysisState
}

// --- Predefined Catalog Traffic Signs ---
data class CatalogSign(
    val id: String,
    val name: String,
    val category: String,
    val description: String
)

class MainViewModel(private val repository: ScanRepository) : ViewModel() {

    // --- Static Catalog ---
    val catalog = listOf(
        CatalogSign("stop", "Stop Sign", "Regulatory", "Requires all vehicles to stop completely."),
        CatalogSign("yield", "Yield Sign", "Regulatory", "Slow down and give right of way to merging traffic."),
        CatalogSign("speed_50", "Speed Limit 50", "Regulatory", "Maximum permitted travel speed of 50 km/h."),
        CatalogSign("no_entry", "No Entry", "Regulatory", "Strictly forbids vehicular entry into a roadway."),
        CatalogSign("warning_slippery", "Slippery Road", "Warning", "Road may become slick in frozen or wet weather."),
        CatalogSign("pedestrian", "Pedestrian Crossing", "Warning", "Approach with caution; yield to pedestrians.")
    )

    // --- Observable Screen State Flows ---

    private val _selectedSignId = MutableStateFlow("stop")
    val selectedSignId: StateFlow<String> = _selectedSignId.asStateFlow()

    // Augmentations State
    private val _rotation = MutableStateFlow(0f)
    val rotation: StateFlow<Float> = _rotation.asStateFlow()

    private val _brightness = MutableStateFlow(0f)
    val brightness: StateFlow<Float> = _brightness.asStateFlow()

    private val _contrast = MutableStateFlow(1f)
    val contrast: StateFlow<Float> = _contrast.asStateFlow()

    private val _noise = MutableStateFlow(0f)
    val noise: StateFlow<Float> = _noise.asStateFlow()

    private val _blur = MutableStateFlow(false)
    val blur: StateFlow<Boolean> = _blur.asStateFlow()

    // CNN Kernel Selection State
    private val _selectedKernelName = MutableStateFlow("Vertical Edge (Sobel)")
    val selectedKernelName: StateFlow<String> = _selectedKernelName.asStateFlow()

    // Matrices (Simulated CNN Layers Output)
    private val _inputMatrix = MutableStateFlow(Array(32) { FloatArray(32) })
    val inputMatrix: StateFlow<Array<FloatArray>> = _inputMatrix.asStateFlow()

    private val _convolvedMatrix = MutableStateFlow(Array(32) { FloatArray(32) })
    val convolvedMatrix: StateFlow<Array<FloatArray>> = _convolvedMatrix.asStateFlow()

    private val _pooledMatrix = MutableStateFlow(Array(16) { FloatArray(16) })
    val pooledMatrix: StateFlow<Array<FloatArray>> = _pooledMatrix.asStateFlow()

    // Gemini API State
    private val _analysisState = MutableStateFlow<AnalysisState>(AnalysisState.Idle)
    val analysisState: StateFlow<AnalysisState> = _analysisState.asStateFlow()

    // Database Scan Logs History Flow
    val scanHistory: StateFlow<List<ScanEntity>> = repository.allScans
        .stateIn(
            scope = viewModelScope,
            started = SharingStarted.WhileSubscribed(5000),
            initialValue = emptyList()
        )

    init {
        // Initial compute load
        refreshCnnProcessing()
    }

    // --- Action Handlers ---

    fun selectSign(id: String) {
        _selectedSignId.value = id
        refreshCnnProcessing()
        // Reset Gemini state when context changes to make a fresh trigger obvious
        _analysisState.value = AnalysisState.Idle
    }

    fun updateRotation(value: Float) {
        _rotation.value = value
        refreshCnnProcessing()
    }

    fun updateBrightness(value: Float) {
        _brightness.value = value
        refreshCnnProcessing()
    }

    fun updateContrast(value: Float) {
        _contrast.value = value
        refreshCnnProcessing()
    }

    fun updateNoise(value: Float) {
        _noise.value = value
        refreshCnnProcessing()
    }

    fun toggleBlur(enabled: Boolean) {
        _blur.value = enabled
        refreshCnnProcessing()
    }

    fun selectKernel(kernelName: String) {
        _selectedKernelName.value = kernelName
        refreshCnnProcessing()
    }

    /**
     * Compute image processing offline with low latency inside coroutine block
     */
    private fun refreshCnnProcessing() {
        viewModelScope.launch(Dispatchers.Default) {
            val base = CnnEngine.generateBaseMatrix(_selectedSignId.value)
            val augmented = CnnEngine.applyAugmentations(
                base = base,
                rotationDegrees = _rotation.value,
                brightnessShift = _brightness.value,
                contrastScale = _contrast.value,
                noiseAmount = _noise.value,
                blurEnabled = _blur.value
            )

            val kernel = CnnEngine.KERNELS[_selectedKernelName.value] ?: CnnEngine.KERNEL_VERTICAL_SOBEL
            val convolved = CnnEngine.convolve(augmented, kernel)
            val pooled = CnnEngine.maxPool(convolved)

            // Update on Main thread safely
            _inputMatrix.value = augmented
            _convolvedMatrix.value = convolved
            _pooledMatrix.value = pooled
        }
    }

    /**
     * Trigger deep classification with Gemini API and log the run to SQL Room DB
     */
    fun runDeepInference(customBitmap: Bitmap? = null) {
        _analysisState.value = AnalysisState.Loading
        viewModelScope.launch {
            try {
                // Read base64 if a custom image was uploaded, otherwise pass text fallback name
                var base64Bytes: String? = null
                val activeSign = catalog.firstOrNull { it.id == _selectedSignId.value }
                val fallbackName = activeSign?.name ?: "Stop Sign"

                if (customBitmap != null) {
                    base64Bytes = withContext(Dispatchers.Default) {
                        val stream = ByteArrayOutputStream()
                        customBitmap.compress(Bitmap.CompressFormat.JPEG, 70, stream)
                        Base64.encodeToString(stream.toByteArray(), Base64.NO_WRAP)
                    }
                }

                // Query API
                val result = GeminiClient.analyzeSign(base64Bytes, _selectedSignId.value)
                
                if (result != null) {
                    _analysisState.value = AnalysisState.Success(result)

                    // Write log into SQLite entity
                    val augSummary = "Rot: ${String.format("%.1f", _rotation.value)}°, " +
                            "Bright: ${String.format("%.2f", _brightness.value)}, " +
                            "Contrast: ${String.format("%.2f", _contrast.value)}" +
                            (if (_blur.value) " [Blurred]" else "")

                    val newScan = ScanEntity(
                        signName = result.name,
                        confidence = result.confidence.toFloat(),
                        augmentations = augSummary,
                        modelExplanation = result.standardLegalDescription + " | CNN Hint: " + result.cnnFeatureFocus,
                        imageType = if (customBitmap != null) "upload" else "catalog"
                    )
                    repository.insert(newScan)
                } else {
                    _analysisState.value = AnalysisState.Error("Failed to parse visual result.")
                }
            } catch (e: Exception) {
                _analysisState.value = AnalysisState.Error(e.message ?: "An unexpected error occurred.")
            }
        }
    }

    /**
     * Clear all historical logs from database
     */
    fun clearHistory() {
        viewModelScope.launch {
            repository.clearAll()
        }
    }

    /**
     * Deletes a specific log entry
     */
    fun deleteLog(id: Int) {
        viewModelScope.launch {
            repository.deleteById(id)
        }
    }
}

// --- Factory Provider ---
class MainViewModelFactory(private val repository: ScanRepository) : ViewModelProvider.Factory {
    override fun <T : ViewModel> create(modelClass: Class<T>): T {
        if (modelClass.isAssignableFrom(MainViewModel::class.java)) {
            @Suppress("UNCHECKED_CAST")
            return MainViewModel(repository) as T
        }
        throw IllegalArgumentException("Unknown ViewModel class")
    }
}
