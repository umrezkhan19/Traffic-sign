package com.example.ui.screens

import android.graphics.Bitmap
import androidx.compose.animation.*
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowForward
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.cnn.CnnEngine
import com.example.db.ScanEntity
import com.example.gemini.SignAnalysisResult
import com.example.viewmodel.AnalysisState
import com.example.viewmodel.CatalogSign
import com.example.viewmodel.MainViewModel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

// --- Color Tokens for the Dark-Tech Studio --
val SpaceBackground = Color(0xFF0F131A)
val CardSlate = Color(0xFF181F2E)
val BorderSlate = Color(0xFF2C394E)
val TechBlue = Color(0xFF00E5FF)
val TechGreen = Color(0xFF10B981)
val TechOrange = Color(0xFFF59E0B)
val TechPurple = Color(0xFF8B5CF6)
val SoftGray = Color(0xFF94A3B8)

@Composable
fun DashboardScreen(
    viewModel: MainViewModel,
    modifier: Modifier = Modifier
) {
    val selectedSignId by viewModel.selectedSignId.collectAsStateWithLifecycle()
    val rotation by viewModel.rotation.collectAsStateWithLifecycle()
    val brightness by viewModel.brightness.collectAsStateWithLifecycle()
    val contrast by viewModel.contrast.collectAsStateWithLifecycle()
    val noise by viewModel.noise.collectAsStateWithLifecycle()
    val blur by viewModel.blur.collectAsStateWithLifecycle()
    val selectedKernelName by viewModel.selectedKernelName.collectAsStateWithLifecycle()

    val inputMatrix by viewModel.inputMatrix.collectAsStateWithLifecycle()
    val convolvedMatrix by viewModel.convolvedMatrix.collectAsStateWithLifecycle()
    val pooledMatrix by viewModel.pooledMatrix.collectAsStateWithLifecycle()

    val analysisState by viewModel.analysisState.collectAsStateWithLifecycle()
    val scanHistory by viewModel.scanHistory.collectAsStateWithLifecycle()

    val currentCatalogSign = viewModel.catalog.find { it.id == selectedSignId }

    // Use BoxWithConstraints to easily adapt between vertical mobile and side-by-side tablet grids
    BoxWithConstraints(
        modifier = modifier
            .fillMaxSize()
            .background(SpaceBackground)
    ) {
        val isWide = maxWidth >= 720.dp

        Scaffold(
            topBar = { StudioHeader() },
            containerColor = Color.Transparent
        ) { innerPadding ->
            if (isWide) {
                // Side-by-side Layout on expanded screens
                Row(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(innerPadding)
                        .padding(horizontal = 16.dp),
                    horizontalArrangement = Arrangement.spacedBy(16.dp)
                ) {
                    // Left Column (Controls & Presets) Scrollable
                    Column(
                        modifier = Modifier
                            .weight(1.1f)
                            .fillMaxHeight()
                            .verticalScroll(rememberScrollState()),
                        verticalArrangement = Arrangement.spacedBy(16.dp)
                    ) {
                        CatalogCarousel(
                            catalog = viewModel.catalog,
                            selectedId = selectedSignId,
                            onSelect = { viewModel.selectSign(it) }
                        )

                        AugmentationSandbox(
                            rotation = rotation,
                            brightness = brightness,
                            contrast = contrast,
                            noise = noise,
                            blur = blur,
                            onRotation = { viewModel.updateRotation(it) },
                            onBrightness = { viewModel.updateBrightness(it) },
                            onContrast = { viewModel.updateContrast(it) },
                            onNoise = { viewModel.updateNoise(it) },
                            onBlur = { viewModel.toggleBlur(it) },
                            onApplyPreset = { preset ->
                                when (preset) {
                                    "reset" -> {
                                        viewModel.updateRotation(0f)
                                        viewModel.updateBrightness(0f)
                                        viewModel.updateContrast(1f)
                                        viewModel.updateNoise(0f)
                                        viewModel.toggleBlur(false)
                                    }
                                    "fog" -> {
                                        viewModel.updateRotation(-5f)
                                        viewModel.updateBrightness(-0.25f)
                                        viewModel.updateContrast(0.7f)
                                        viewModel.updateNoise(0.12f)
                                        viewModel.toggleBlur(true)
                                    }
                                    "glare" -> {
                                        viewModel.updateRotation(15f)
                                        viewModel.updateBrightness(0.3f)
                                        viewModel.updateContrast(1.4f)
                                        viewModel.updateNoise(0.05f)
                                        viewModel.toggleBlur(false)
                                    }
                                    "adversarial" -> {
                                        viewModel.updateRotation(0f)
                                        viewModel.updateBrightness(0.1f)
                                        viewModel.updateContrast(1.0f)
                                        viewModel.updateNoise(0.38f)
                                        viewModel.toggleBlur(false)
                                    }
                                }
                            }
                        )

                        DeepModelTrigger(
                            activeSign = currentCatalogSign,
                            analysisState = analysisState,
                            onTrigger = { viewModel.runDeepInference() }
                        )
                    }

                    // Right Column (CNN Flow & History Database Logs) Scrollable
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxHeight()
                            .verticalScroll(rememberScrollState()),
                        verticalArrangement = Arrangement.spacedBy(16.dp)
                    ) {
                        ConvNetVisualizer(
                            inputMatrix = inputMatrix,
                            convolvedMatrix = convolvedMatrix,
                            pooledMatrix = pooledMatrix,
                            selectedKernel = selectedKernelName,
                            onSelectKernel = { viewModel.selectKernel(it) }
                        )

                        AnalysisReportPanel(analysisState = analysisState)

                        HistoryLogsPanel(
                            logs = scanHistory,
                            onDelete = { viewModel.deleteLog(it) },
                            onClearAll = { viewModel.clearHistory() }
                        )
                    }
                }
            } else {
                // Mobile Scrolling Single Column Layout
                LazyColumn(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(innerPadding)
                        .padding(horizontal = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                    contentPadding = PaddingValues(bottom = 24.dp)
                ) {
                    item {
                        CatalogCarousel(
                            catalog = viewModel.catalog,
                            selectedId = selectedSignId,
                            onSelect = { viewModel.selectSign(it) }
                        )
                    }

                    item {
                        AugmentationSandbox(
                            rotation = rotation,
                            brightness = brightness,
                            contrast = contrast,
                            noise = noise,
                            blur = blur,
                            onRotation = { viewModel.updateRotation(it) },
                            onBrightness = { viewModel.updateBrightness(it) },
                            onContrast = { viewModel.updateContrast(it) },
                            onNoise = { viewModel.updateNoise(it) },
                            onBlur = { viewModel.toggleBlur(it) },
                            onApplyPreset = { preset ->
                                when (preset) {
                                    "reset" -> {
                                        viewModel.updateRotation(0f)
                                        viewModel.updateBrightness(0f)
                                        viewModel.updateContrast(1f)
                                        viewModel.updateNoise(0f)
                                        viewModel.toggleBlur(false)
                                    }
                                    "fog" -> {
                                        viewModel.updateRotation(-5f)
                                        viewModel.updateBrightness(-0.2f)
                                        viewModel.updateContrast(0.75f)
                                        viewModel.updateNoise(0.10f)
                                        viewModel.toggleBlur(true)
                                    }
                                    "glare" -> {
                                        viewModel.updateRotation(15f)
                                        viewModel.updateBrightness(0.25f)
                                        viewModel.updateContrast(1.3f)
                                        viewModel.updateNoise(0.05f)
                                        viewModel.toggleBlur(false)
                                    }
                                    "adversarial" -> {
                                        viewModel.updateRotation(0f)
                                        viewModel.updateBrightness(0.1f)
                                        viewModel.updateContrast(1.0f)
                                        viewModel.updateNoise(0.35f)
                                        viewModel.toggleBlur(false)
                                    }
                                }
                            }
                        )
                    }

                    item {
                        ConvNetVisualizer(
                            inputMatrix = inputMatrix,
                            convolvedMatrix = convolvedMatrix,
                            pooledMatrix = pooledMatrix,
                            selectedKernel = selectedKernelName,
                            onSelectKernel = { viewModel.selectKernel(it) }
                        )
                    }

                    item {
                        DeepModelTrigger(
                            activeSign = currentCatalogSign,
                            analysisState = analysisState,
                            onTrigger = { viewModel.runDeepInference() }
                        )
                    }

                    item {
                        AnalysisReportPanel(analysisState = analysisState)
                    }

                    item {
                        HistoryLogsPanel(
                            logs = scanHistory,
                            onDelete = { viewModel.deleteLog(it) },
                            onClearAll = { viewModel.clearHistory() }
                        )
                    }
                }
            }
        }
    }
}

// --- Header Studio Composable ---

@Composable
fun StudioHeader() {
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .statusBarsPadding()
            .padding(horizontal = 16.dp, vertical = 12.dp)
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(40.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(Brush.linearGradient(listOf(TechBlue, TechPurple))),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    Icons.Default.SettingsAccessibility,
                    contentDescription = null,
                    tint = SpaceBackground,
                    modifier = Modifier.size(24.dp)
                )
            }
            Column {
                Text(
                    text = "CONVNET SIGN STUDIO",
                    fontSize = 18.sp,
                    fontWeight = FontWeight.Black,
                    color = Color.White,
                    letterSpacing = 1.sp,
                    fontFamily = FontFamily.Monospace
                )
                Text(
                    text = "DEEP LEARNING WORKSPACE",
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    color = TechBlue,
                    letterSpacing = 1.5.sp,
                    fontFamily = FontFamily.Monospace
                )
            }
        }
    }
}

// --- Vector Traffic Signs Rendering Engine ---

@Composable
fun TrafficSignVector(
    signId: String,
    modifier: Modifier = Modifier,
    scaleFactor: Float = 1.0f
) {
    Box(
        modifier = modifier,
        contentAlignment = Alignment.Center
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val sizeMin = minOf(size.width, size.height) * scaleFactor
            val cx = size.width / 2
            val cy = size.height / 2

            when (signId.lowercase()) {
                "stop" -> {
                    // Draw outer Red Octagon
                    val path = Path().apply {
                        val r = sizeMin * 0.46f
                        for (i in 0 until 8) {
                            val angle = Math.toRadians((22.5 + i * 45).toDouble())
                            val px = (cx + r * Math.cos(angle)).toFloat()
                            val py = (cy + r * Math.sin(angle)).toFloat()
                            if (i == 0) moveTo(px, py) else lineTo(px, py)
                        }
                        close()
                    }
                    drawPath(path, color = Color(0xFFDC2626))

                    // Draw inner white border
                    val borderPath = Path().apply {
                        val r = sizeMin * 0.41f
                        for (i in 0 until 8) {
                            val angle = Math.toRadians((22.5 + i * 45).toDouble())
                            val px = (cx + r * Math.cos(angle)).toFloat()
                            val py = (cy + r * Math.sin(angle)).toFloat()
                            if (i == 0) moveTo(px, py) else lineTo(px, py)
                        }
                        close()
                    }
                    drawPath(
                        borderPath,
                        color = Color.White,
                        style = Stroke(width = sizeMin * 0.04f, cap = StrokeCap.Round)
                    )
                }
                "yield" -> {
                    // Inverted equilateral triangle
                    val path = Path().apply {
                        val r = sizeMin * 0.48f
                        moveTo(cx, cy + r * 0.8f) // bottom tip
                        lineTo(cx - r, cy - r * 0.8f) // top left
                        lineTo(cx + r, cy - r * 0.8f) // top right
                        close()
                    }
                    drawPath(path, color = Color.White)
                    drawPath(
                        path,
                        color = Color(0xFFDC2626),
                        style = Stroke(width = sizeMin * 0.11f)
                    )
                }
                "speed_50" -> {
                    // Circle path
                    drawCircle(color = Color.White, radius = sizeMin * 0.44f)
                    drawCircle(
                        color = Color(0xFFDC2626),
                        radius = sizeMin * 0.44f,
                        style = Stroke(width = sizeMin * 0.10f)
                    )
                }
                "no_entry" -> {
                    drawCircle(color = Color(0xFFDC2626), radius = sizeMin * 0.44f)
                    // White horizontal beam
                    drawRect(
                        color = Color.White,
                        topLeft = Offset(cx - sizeMin * 0.35f, cy - sizeMin * 0.09f),
                        size = Size(sizeMin * 0.70f, sizeMin * 0.18f)
                    )
                }
                "warning_slippery" -> {
                    // Diamond (yellow)
                    val path = Path().apply {
                        val r = sizeMin * 0.46f
                        moveTo(cx, cy - r) // Top
                        lineTo(cx + r, cy) // Right
                        lineTo(cx, cy + r) // Bottom
                        lineTo(cx - r, cy) // Left
                        close()
                    }
                    drawPath(path, color = Color(0xFFF59E0B))
                    drawPath(
                        path,
                        color = Color.Black,
                        style = Stroke(width = sizeMin * 0.06f)
                    )
                }
                "pedestrian" -> {
                    // Blue Square / Round Corners
                    val r = sizeMin * 0.46f
                    drawRect(
                        color = Color(0xFF1D4ED8),
                        topLeft = Offset(cx - r, cy - r),
                        size = Size(r * 2f, r * 2f)
                    )
                    // White inner triangle border
                    val path = Path().apply {
                        moveTo(cx, cy - r * 0.7f)
                        lineTo(cx - r * 0.7f, cy + r * 0.7f)
                        lineTo(cx + r * 0.7f, cy + r * 0.7f)
                        close()
                    }
                    drawPath(path, color = Color.White, style = Stroke(width = sizeMin * 0.05f))
                }
            }
        }

        // Overlay text labels/icons where appropriate for extreme vector resolution
        when (signId.lowercase()) {
            "stop" -> {
                Text(
                    text = "STOP",
                    color = Color.White,
                    fontWeight = FontWeight.Black,
                    fontSize = 13.sp,
                    letterSpacing = 0.5.sp,
                    fontFamily = FontFamily.SansSerif
                )
            }
            "speed_50" -> {
                Text(
                    text = "50",
                    color = Color.Black,
                    fontWeight = FontWeight.Black,
                    fontSize = 15.sp,
                    fontFamily = FontFamily.SansSerif
                )
            }
            "warning_slippery" -> {
                Icon(
                    imageVector = Icons.Default.PriorityHigh,
                    contentDescription = null,
                    tint = Color.Black,
                    modifier = Modifier.size(18.dp)
                )
            }
            "pedestrian" -> {
                Icon(
                    imageVector = Icons.Default.DirectionsWalk,
                    contentDescription = null,
                    tint = Color.White,
                    modifier = Modifier.size(18.dp)
                )
            }
        }
    }
}

// --- Carousel Component for Catalog Selection ---

@Composable
fun CatalogCarousel(
    catalog: List<CatalogSign>,
    selectedId: String,
    onSelect: (String) -> Unit
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = CardSlate),
        border = BorderStroke(1.dp, BorderSlate)
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Text(
                text = "1. SELECT TRAFFIC SIGN",
                fontSize = 12.sp,
                color = TechBlue,
                fontWeight = FontWeight.Black,
                fontFamily = FontFamily.Monospace,
                modifier = Modifier.padding(bottom = 8.dp)
            )

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                catalog.forEach { sign ->
                    val isSelected = sign.id == selectedId
                    Card(
                        modifier = Modifier
                            .width(105.dp)
                            .height(115.dp)
                            .clickable { onSelect(sign.id) }
                            .testTag("catalog_item_${sign.id}"),
                        colors = CardDefaults.cardColors(
                            containerColor = if (isSelected) SpaceBackground else CardSlate
                        ),
                        border = BorderStroke(
                            width = if (isSelected) 2.dp else 1.dp,
                            color = if (isSelected) TechBlue else BorderSlate
                        )
                    ) {
                        Column(
                            modifier = Modifier
                                .fillMaxSize()
                                .padding(8.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.SpaceBetween
                        ) {
                            TrafficSignVector(signId = sign.id, modifier = Modifier.size(45.dp))
                            Text(
                                text = sign.name,
                                color = if (isSelected) Color.White else SoftGray,
                                fontSize = 10.sp,
                                fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Normal,
                                textAlign = TextAlign.Center,
                                maxLines = 2,
                                lineHeight = 11.sp
                            )
                        }
                    }
                }
            }
        }
    }
}

// --- Image Augmentation Controls & Slider Sandboxes ---

@Composable
fun AugmentationSandbox(
    rotation: Float,
    brightness: Float,
    contrast: Float,
    noise: Float,
    blur: Boolean,
    onRotation: (Float) -> Unit,
    onBrightness: (Float) -> Unit,
    onContrast: (Float) -> Unit,
    onNoise: (Float) -> Unit,
    onBlur: (Boolean) -> Unit,
    onApplyPreset: (String) -> Unit
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = CardSlate),
        border = BorderStroke(1.dp, BorderSlate)
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Text(
                text = "2. DISTORTION & AUGMENTATION SHIELD",
                fontSize = 12.sp,
                color = TechBlue,
                fontWeight = FontWeight.Black,
                fontFamily = FontFamily.Monospace,
                modifier = Modifier.padding(bottom = 12.dp)
            )

            // Dynamic Preset Controls
            Text(
                text = "ENVIRONMENT SIMULATION PRESETS",
                fontSize = 9.sp,
                fontWeight = FontWeight.Bold,
                color = SoftGray,
                modifier = Modifier.padding(bottom = 6.dp)
            )
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(bottom = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                PresetButton("Daylight", "reset") { onApplyPreset("reset") }
                PresetButton("Dense Fog / Rain", "fog") { onApplyPreset("fog") }
                PresetButton("Camera Glare", "glare") { onApplyPreset("glare") }
                PresetButton("Adversarial Attack", "adversarial") { onApplyPreset("adversarial") }
            }

            Divider(color = BorderSlate, thickness = 1.dp, modifier = Modifier.padding(vertical = 8.dp))

            // Sliders list
            DistortionSlider(
                title = "Camera Pitch/Rotation",
                value = rotation,
                valueRange = -45f..45f,
                displayStr = "${String.format("%.1f", rotation)}°",
                onValueChange = onRotation
            )

            Spacer(modifier = Modifier.height(10.dp))

            DistortionSlider(
                title = "Ambient Lighting (Brightness)",
                value = brightness,
                valueRange = -0.5f..0.5f,
                displayStr = (if (brightness >= 0) "+" else "") + String.format("%.2f", brightness),
                onValueChange = onBrightness
            )

            Spacer(modifier = Modifier.height(10.dp))

            DistortionSlider(
                title = "Lens Fog Ratio (Contrast)",
                value = contrast,
                valueRange = 0.4f..1.6f,
                displayStr = "${String.format("%.2f", contrast)}x",
                onValueChange = onContrast
            )

            Spacer(modifier = Modifier.height(10.dp))

            DistortionSlider(
                title = "Sensor Dust / White Noise",
                value = noise,
                valueRange = 0f..0.45f,
                displayStr = "${String.format("%.1f", noise * 100)}%",
                onValueChange = onNoise
            )

            Spacer(modifier = Modifier.height(12.dp))

            // Gaussian spatial blur toggle
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(8.dp))
                    .background(SpaceBackground)
                    .padding(horizontal = 12.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Icon(
                        imageVector = Icons.Default.BlurOn,
                        contentDescription = null,
                        tint = TechBlue,
                        modifier = Modifier.size(18.dp)
                    )
                    Text(
                        text = "Spatial Blur / Rain Fog filter",
                        fontSize = 11.sp,
                        color = Color.White,
                        fontWeight = FontWeight.Bold
                    )
                }
                Switch(
                    checked = blur,
                    onCheckedChange = onBlur,
                    modifier = Modifier.testTag("blur_switch"),
                    colors = SwitchDefaults.colors(
                        checkedThumbColor = TechBlue,
                        checkedTrackColor = TechBlue.copy(alpha = 0.35f),
                        uncheckedThumbColor = SoftGray,
                        uncheckedTrackColor = SpaceBackground
                    )
                )
            }
        }
    }
}

@Composable
fun PresetButton(
    title: String,
    testTag: String,
    onClick: () -> Unit
) {
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(6.dp))
            .border(1.dp, BorderSlate, RoundedCornerShape(6.dp))
            .clickable { onClick() }
            .background(SpaceBackground)
            .padding(horizontal = 10.dp, vertical = 6.dp)
            .testTag("preset_$testTag"),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text = title,
            color = Color.White,
            fontSize = 9.sp,
            fontWeight = FontWeight.Black,
            fontFamily = FontFamily.Monospace
        )
    }
}

@Composable
fun DistortionSlider(
    title: String,
    value: Float,
    valueRange: ClosedFloatingPointRange<Float>,
    displayStr: String,
    onValueChange: (Float) -> Unit
) {
    Column {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = title.uppercase(),
                fontSize = 10.sp,
                color = SoftGray,
                fontWeight = FontWeight.Bold
            )
            Text(
                text = displayStr,
                fontSize = 10.sp,
                color = TechBlue,
                fontWeight = FontWeight.Black,
                fontFamily = FontFamily.Monospace
            )
        }
        Slider(
            value = value,
            onValueChange = onValueChange,
            valueRange = valueRange,
            colors = SliderDefaults.colors(
                thumbColor = TechBlue,
                activeTrackColor = TechBlue,
                inactiveTrackColor = BorderSlate
            )
        )
    }
}

// --- Live CNN Convolution Tensors Visualization Composable ---

@Composable
fun ConvNetVisualizer(
    inputMatrix: Array<FloatArray>,
    convolvedMatrix: Array<FloatArray>,
    pooledMatrix: Array<FloatArray>,
    selectedKernel: String,
    onSelectKernel: (String) -> Unit
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = CardSlate),
        border = BorderStroke(1.dp, BorderSlate)
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Text(
                text = "3. CONVOLUTIONAL MATRIX FLOW (LIVE)",
                fontSize = 12.sp,
                color = TechBlue,
                fontWeight = FontWeight.Black,
                fontFamily = FontFamily.Monospace,
                modifier = Modifier.padding(bottom = 12.dp)
            )

            // Filter Selector Dropdown
            Text(
                text = "ACTIVE CONVOLUTION FILTER KERNEL",
                fontSize = 9.sp,
                fontWeight = FontWeight.Bold,
                color = SoftGray,
                modifier = Modifier.padding(bottom = 4.dp)
            )

            var expanded by remember { mutableStateOf(false) }
            Box(modifier = Modifier.fillMaxWidth()) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .border(1.dp, BorderSlate, RoundedCornerShape(8.dp))
                        .clickable { expanded = true }
                        .background(SpaceBackground)
                        .padding(horizontal = 12.dp, vertical = 10.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = selectedKernel,
                            color = TechGreen,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                            fontFamily = FontFamily.Monospace
                        )
                        Icon(
                            imageVector = Icons.Default.ArrowDropDown,
                            contentDescription = null,
                            tint = TechGreen
                        )
                    }
                }
                DropdownMenu(
                    expanded = expanded,
                    onDismissRequest = { expanded = false },
                    modifier = Modifier
                        .fillMaxWidth(0.9f)
                        .background(CardSlate)
                        .border(1.dp, BorderSlate)
                ) {
                    CnnEngine.KERNELS.keys.forEach { name ->
                        DropdownMenuItem(
                            text = {
                                Text(
                                    name,
                                    color = Color.White,
                                    fontSize = 11.sp,
                                    fontFamily = FontFamily.Monospace
                                )
                            },
                            onClick = {
                                onSelectKernel(name)
                                expanded = false
                            }
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(16.dp))

            // Side-by-side matrices flow
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                // Input Image Tensor
                TensorGridColumn(
                    label = "INPUT [32x32]",
                    sizeDp = 88.dp,
                    matrix = inputMatrix,
                    colorScale = { v ->
                        // Standard grayscale matching the sign pixels
                        Color(v, v, v)
                    }
                )

                Icon(
                    imageVector = Icons.AutoMirrored.Filled.ArrowForward,
                    contentDescription = null,
                    tint = BorderSlate,
                    modifier = Modifier.size(16.dp)
                )

                // Feature Map Tensor
                TensorGridColumn(
                    label = "CONV2D [32x32]",
                    sizeDp = 88.dp,
                    matrix = convolvedMatrix,
                    colorScale = { v ->
                        // Cyberpunk Neon Cyan Heatmap representation
                        Color(0f, 0.93f, 0.81f).copy(alpha = v)
                    }
                )

                Icon(
                    imageVector = Icons.AutoMirrored.Filled.ArrowForward,
                    contentDescription = null,
                    tint = BorderSlate,
                    modifier = Modifier.size(16.dp)
                )

                // Pooled Tensor
                TensorGridColumn(
                    label = "MAXPOOL [16x16]",
                    sizeDp = 88.dp,
                    matrix = pooledMatrix,
                    colorScale = { v ->
                        // Neon Purple/Yellow hotspot scale representation
                        Color(0.55f, 0.36f, 0.96f).copy(alpha = v)
                    }
                )
            }
        }
    }
}

@Composable
fun TensorGridColumn(
    label: String,
    sizeDp: androidx.compose.ui.unit.Dp,
    matrix: Array<FloatArray>,
    colorScale: (Float) -> Color
) {
    Column(horizontalAlignment = Alignment.CenterHorizontally) {
        Box(
            modifier = Modifier
                .size(sizeDp)
                .border(1.dp, BorderSlate, RoundedCornerShape(4.dp))
                .clip(RoundedCornerShape(4.dp))
                .background(Color.Black)
        ) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val rows = matrix.size
                val cols = matrix[0].size
                val w = size.width / cols
                val h = size.height / rows
                for (y in 0 until rows) {
                    for (x in 0 until cols) {
                        val v = matrix[y][x]
                        drawRect(
                            color = colorScale(v),
                            topLeft = Offset(x * w, y * h),
                            size = Size(w + 0.3f, h + 0.3f)
                        )
                    }
                }
            }
        }
        Spacer(modifier = Modifier.height(6.dp))
        Text(
            text = label,
            fontSize = 9.sp,
            color = SoftGray,
            fontWeight = FontWeight.Black,
            fontFamily = FontFamily.Monospace
        )
    }
}

// --- Deep Heuristics & Gemini Analysis Composable Panels ---

@Composable
fun DeepModelTrigger(
    activeSign: CatalogSign?,
    analysisState: AnalysisState,
    onTrigger: () -> Unit
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = CardSlate),
        border = BorderStroke(1.dp, BorderSlate)
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Column {
                    Text(
                        text = "4. MODEL INFERENCE ACTION",
                        fontSize = 12.sp,
                        color = TechBlue,
                        fontWeight = FontWeight.Black,
                        fontFamily = FontFamily.Monospace
                    )
                    Text(
                        text = "Querying model alias gemini-3.5-flash",
                        fontSize = 10.sp,
                        color = SoftGray
                    )
                }
                Box(
                    modifier = Modifier
                        .clip(RoundedCornerShape(4.dp))
                        .background(TechOrange.copy(alpha = 0.15f))
                        .padding(horizontal = 6.dp, vertical = 2.dp)
                ) {
                    Text(
                        text = "ACTIVE",
                        fontSize = 8.sp,
                        color = TechOrange,
                        fontWeight = FontWeight.Black,
                        fontFamily = FontFamily.Monospace
                    )
                }
            }

            Spacer(modifier = Modifier.height(14.dp))

            Button(
                onClick = onTrigger,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .testTag("run_inference_button"),
                colors = ButtonDefaults.buttonColors(
                    containerColor = TechGreen,
                    contentColor = SpaceBackground
                ),
                shape = RoundedCornerShape(8.dp),
                enabled = analysisState !is AnalysisState.Loading
            ) {
                if (analysisState is AnalysisState.Loading) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(24.dp),
                        color = SpaceBackground,
                        strokeWidth = 2.5.dp
                    )
                } else {
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(Icons.Default.CloudSync, contentDescription = null)
                        Text(
                            text = "RUN DEEP INFERENCE ENGINE",
                            fontWeight = FontWeight.Black,
                            fontFamily = FontFamily.Monospace,
                            fontSize = 12.sp
                        )
                    }
                }
            }
        }
    }
}

@Composable
fun AnalysisReportPanel(analysisState: AnalysisState) {
    AnimatedVisibility(
        visible = analysisState !is AnalysisState.Idle,
        enter = expandVertically() + fadeIn(),
        exit = shrinkVertically() + fadeOut()
    ) {
        Card(
            modifier = Modifier
                .fillMaxWidth()
                .padding(vertical = 4.dp),
            colors = CardDefaults.cardColors(containerColor = CardSlate),
            border = BorderStroke(1.dp, TechGreen)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .drawBehind {
                        // decorative top glow
                        drawRect(
                            brush = Brush.verticalGradient(
                                colors = listOf(TechGreen.copy(alpha = 0.08f), Color.Transparent)
                            ),
                            size = size
                        )
                    }
                    .padding(14.dp)
            ) {
                when (analysisState) {
                    is AnalysisState.Loading -> {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 24.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            CircularProgressIndicator(color = TechGreen)
                            Text(
                                "Analyzing layers & activating weight matrices...",
                                color = SoftGray,
                                fontSize = 11.sp,
                                fontFamily = FontFamily.Monospace
                            )
                        }
                    }
                    is AnalysisState.Error -> {
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Icon(Icons.Default.Error, contentDescription = null, tint = Color.Red)
                            Column {
                                Text("Inference Failed", color = Color.White, fontWeight = FontWeight.Bold, fontSize = 13.sp)
                                Text(analysisState.message, color = SoftGray, fontSize = 11.sp)
                            }
                        }
                    }
                    is AnalysisState.Success -> {
                        val sign = analysisState.result
                        Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    Icon(
                                        imageVector = Icons.Default.Analytics,
                                        contentDescription = null,
                                        tint = TechGreen
                                    )
                                    Text(
                                        text = sign.name.uppercase(),
                                        color = Color.White,
                                        fontSize = 15.sp,
                                        fontWeight = FontWeight.Black,
                                        fontFamily = FontFamily.Monospace
                                    )
                                }
                                Box(
                                    modifier = Modifier
                                        .clip(RoundedCornerShape(4.dp))
                                        .background(TechGreen.copy(alpha = 0.15f))
                                        .padding(horizontal = 6.dp, vertical = 2.dp)
                                ) {
                                    Text(
                                        text = "CONF: ${String.format("%.1f", sign.confidence * 100)}%",
                                        fontSize = 9.sp,
                                        color = TechGreen,
                                        fontWeight = FontWeight.Black,
                                        fontFamily = FontFamily.Monospace
                                    )
                                }
                            }

                            ReportSection(title = "Sign Category", desc = sign.category, tint = TechBlue)
                            ReportSection(title = "Physical & Visual Properties", desc = sign.visualProperties, tint = TechOrange)
                            ReportSection(title = "Standard Legal Policy & Meaning", desc = sign.standardLegalDescription, tint = Color.White)
                            ReportSection(title = "Associated Penalty Rules", desc = sign.associatedRules, tint = Color.Red.copy(alpha = 0.8f))
                            ReportSection(title = "CONVNET Feature Mapping Focus", desc = sign.cnnFeatureFocus, tint = TechPurple)
                        }
                    }
                    else -> {}
                }
            }
        }
    }
}

@Composable
fun ReportSection(title: String, desc: String, tint: Color) {
    Column {
        Text(
            text = title.uppercase(),
            fontSize = 9.sp,
            fontWeight = FontWeight.Black,
            color = tint,
            letterSpacing = 0.5.sp,
            fontFamily = FontFamily.Monospace
        )
        Spacer(modifier = Modifier.height(2.dp))
        Text(
            text = desc,
            color = Color.White.copy(alpha = 0.9f),
            fontSize = 11.sp,
            lineHeight = 15.sp
        )
    }
}

// --- Historical SQL Scan Logs Database Panel ---

@Composable
fun HistoryLogsPanel(
    logs: List<ScanEntity>,
    onDelete: (Int) -> Unit,
    onClearAll: () -> Unit
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = CardSlate),
        border = BorderStroke(1.dp, BorderSlate)
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "5. COGNITIVE CLASSIFICATION LOGS",
                    fontSize = 12.sp,
                    color = TechBlue,
                    fontWeight = FontWeight.Black,
                    fontFamily = FontFamily.Monospace
                )
                if (logs.isNotEmpty()) {
                    TextButton(
                        onClick = onClearAll,
                        modifier = Modifier.testTag("clear_history_log_button")
                    ) {
                        Text("CLEAR", color = Color.Red, fontSize = 10.sp, fontWeight = FontWeight.Bold)
                    }
                }
            }

            Spacer(modifier = Modifier.height(8.dp))

            if (logs.isEmpty()) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 24.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Default.FolderOpen,
                            contentDescription = null,
                            tint = BorderSlate,
                            modifier = Modifier.size(32.dp)
                        )
                        Text(
                            text = "No scanning logs resolved. Run inference to save.",
                            color = SoftGray,
                            fontSize = 11.sp
                        )
                    }
                }
            } else {
                Spacer(modifier = Modifier.height(4.dp))
                logs.forEach { log ->
                    LogCard(log = log, onDelete = { onDelete(log.id) })
                    Spacer(modifier = Modifier.height(8.dp))
                }
            }
        }
    }
}

@Composable
fun LogCard(log: ScanEntity, onDelete: () -> Unit) {
    val formatter = remember { SimpleDateFormat("MM-dd HH:mm:ss", Locale.getDefault()) }
    val timeStr = formatter.format(Date(log.timestamp))

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(SpaceBackground)
            .border(1.dp, BorderSlate, RoundedCornerShape(8.dp))
            .padding(10.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.weight(1f)
            ) {
                // Vector icon of the logged sign
                Box(
                    modifier = Modifier
                        .size(36.dp)
                        .clip(CircleShape)
                        .background(CardSlate),
                    contentAlignment = Alignment.Center
                ) {
                    val fallbackId = when (log.signName.lowercase()) {
                        "stop sign" -> "stop"
                        "yield sign" -> "yield"
                        "speed limit 50" -> "speed_50"
                        "no entry" -> "no_entry"
                        "slippery road" -> "warning_slippery"
                        "pedestrian crossing" -> "pedestrian"
                        else -> "stop"
                    }
                    TrafficSignVector(signId = fallbackId, modifier = Modifier.size(24.dp))
                }

                Column(modifier = Modifier.weight(1f)) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text = log.signName.uppercase(),
                            color = Color.White,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Black,
                            fontFamily = FontFamily.Monospace
                        )
                        Text(
                            text = timeStr,
                            color = SoftGray,
                            fontSize = 9.sp,
                            fontFamily = FontFamily.Monospace
                        )
                    }
                    Spacer(modifier = Modifier.height(2.dp))
                    Text(
                        text = "Applied: ${log.augmentations}",
                        color = TechBlue,
                        fontSize = 9.sp,
                        fontFamily = FontFamily.Monospace
                    )
                    Spacer(modifier = Modifier.height(2.dp))
                    Text(
                        text = log.modelExplanation.substringBefore(" | "),
                        color = Color.White.copy(alpha = 0.8f),
                        fontSize = 10.sp,
                        maxLines = 2,
                        lineHeight = 13.sp
                    )
                }
            }

            IconButton(
                onClick = onDelete,
                modifier = Modifier
                    .size(28.dp)
                    .testTag("delete_log_${log.id}")
            ) {
                Icon(
                    imageVector = Icons.Default.DeleteSweep,
                    contentDescription = "Delete run",
                    tint = Color.Red.copy(alpha = 0.7f),
                    modifier = Modifier.size(16.dp)
                )
            }
        }
    }
}
