package com.example.cnn

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.hypot
import kotlin.random.Random

/**
 * Technical implementation of client-side 2D Convolution layers, Max Pooling, and
 * image augmentations on 32x32 traffic sign pixel arrays. Operates purely in memory
 * for instant user interactions.
 */
object CnnEngine {

    // --- Supported Convolutional Kernels ---

    val KERNEL_VERTICAL_SOBEL = arrayOf(
        floatArrayOf(-1f, 0f, 1f),
        floatArrayOf(-2f, 0f, 2f),
        floatArrayOf(-1f, 0f, 1f)
    )

    val KERNEL_HORIZONTAL_SOBEL = arrayOf(
        floatArrayOf(-1f, -2f, -1f),
        floatArrayOf( 0f,  0f,  0f),
        floatArrayOf( 1f,  2f,  1f)
    )

    val KERNEL_RIDGE_DETECTION = arrayOf(
        floatArrayOf(-1f, -1f, -1f),
        floatArrayOf(-1f,  8f, -1f),
        floatArrayOf(-1f, -1f, -1f)
    )

    val KERNEL_EMBOSS_SHARPEN = arrayOf(
        floatArrayOf(-2f, -1f, 0f),
        floatArrayOf(-1f,  1f, 1f),
        floatArrayOf( 0f,  1f, 2f)
    )

    val KERNELS = mapOf(
        "Vertical Edge (Sobel)" to KERNEL_VERTICAL_SOBEL,
        "Horizontal Edge (Sobel)" to KERNEL_HORIZONTAL_SOBEL,
        "Ridge Outline" to KERNEL_RIDGE_DETECTION,
        "Emboss / Sharpen" to KERNEL_EMBOSS_SHARPEN
    )

    // --- Analytical Generation of 32x32 Grayscale Reference Matrices ---

    fun generateBaseMatrix(id: String): Array<FloatArray> {
        val matrix = Array(32) { FloatArray(32) { 0f } }
        for (y in 0 until 32) {
            for (x in 0 until 32) {
                val dx = x - 15.5f
                val dy = y - 15.5f
                matrix[y][x] = when (id.lowercase()) {
                    "stop" -> {
                        if (abs(dx) <= 13.5f && abs(dy) <= 13.5f && abs(dx) + abs(dy) <= 19.5f) {
                            val insideText = when {
                                // S
                                (x in 7..9 && (y == 13 || y == 15 || y == 18)) ||
                                (x == 7 && y in 13..15) || (x == 9 && y in 15..18) -> true
                                // T
                                (y == 13 && x in 11..15) || (x == 13 && y in 13..18) -> true
                                // O
                                ((x == 17 || x == 20) && y in 13..18) || ((y == 13 || y == 18) && x in 17..20) -> true
                                // P
                                (x == 23 && y in 13..18) || (x == 25 && y in 13..15) || ((y == 13 || y == 15) && x in 23..25) -> true
                                else -> false
                            }
                            if (insideText) 0.1f else 0.9f
                        } else 0.0f
                    }
                    "yield" -> {
                        val yf = y.toFloat()
                        val xf = x.toFloat()
                        val topY = 4f
                        val botY = 27f
                        val margin = (yf - topY) * 0.5f
                        if (yf in topY..botY && xf >= 4f + margin && xf <= 27f - margin) {
                            val innerMargin = (yf - 8f) * 0.5f
                            if (yf in 8f..24f && xf >= 7f + innerMargin && xf <= 24f - innerMargin) {
                                0.1f
                            } else {
                                0.9f
                            }
                        } else 0.0f
                    }
                    "speed_50" -> {
                        val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                        if (dist <= 13.5f) {
                            if (dist in 11.5f..13.5f) {
                                0.9f
                            } else {
                                val insideDigits = when {
                                    // 5
                                    (y == 12 && x in 10..14) ||
                                    (y == 15 && x in 10..14) ||
                                    (y == 18 && x in 10..14) ||
                                    (x == 10 && y in 12..15) ||
                                    (x == 14 && y in 15..18) -> true
                                    // 0
                                    (x == 17 && y in 12..18) ||
                                    (x == 21 && y in 12..18) ||
                                    (y == 12 && x in 17..21) ||
                                    (y == 18 && x in 17..21) -> true
                                    else -> false
                                }
                                if (insideDigits) 0.1f else 0.8f
                            }
                        } else 0.0f
                    }
                    "no_entry" -> {
                        val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                        if (dist <= 13.5f) {
                            if (y in 13..18 && x in 5..26) {
                                0.1f
                            } else {
                                0.9f
                            }
                        } else 0.0f
                    }
                    "warning_slippery" -> {
                        val adx = abs(dx)
                        val ady = abs(dy)
                        if (adx + ady <= 13.5f) {
                            val insideSymbol = (x == 15 && y in 9..13) || (x == 15 && y == 16)
                            if (insideSymbol) 0.1f else 0.9f
                        } else 0.0f
                    }
                    "pedestrian" -> {
                        if (x in 4..27 && y in 4..27) {
                            val insideSymbol = when {
                                (hypot((x - 15.5), (y - 10.0)) <= 2.2) -> true
                                (x == 15 && y in 12..19) -> true
                                (y == 13 && x in 12..18) -> true
                                (y == 20 && (x == 13 || x == 17)) || (y == 21 && (x == 12 || x == 18)) -> true
                                (y == 24 && x in 6..25 && x % 4 != 0) -> true
                                else -> false
                            }
                            if (insideSymbol) 0.1f else 0.8f
                        } else 0.0f
                    }
                    else -> {
                        // Custom fallback geometric circle
                        val dist = hypot(dx.toDouble(), dy.toDouble()).toFloat()
                        if (dist <= 10f) 0.8f else 0.0f
                    }
                }
            }
        }
        return matrix
    }

    // --- Image Augmentation Implementations ---

    fun applyAugmentations(
        base: Array<FloatArray>,
        rotationDegrees: Float,
        brightnessShift: Float,
        contrastScale: Float,
        noiseAmount: Float,
        blurEnabled: Boolean
    ): Array<FloatArray> {
        var result = base

        // 1. Rotate
        if (abs(rotationDegrees) > 0.1f) {
            result = rotateMatrix(result, rotationDegrees)
        }

        // 2. Grayscale values adjustments: brightness & contrast & noise recursively
        val finalMatrix = Array(32) { FloatArray(32) }
        val random = Random(42) // deterministic random state per run

        for (y in 0 until 32) {
            for (x in 0 until 32) {
                var v = result[y][x]

                // Brightness adjustment
                v += brightnessShift

                // Contrast adjustment: around 0.5f midpoint
                v = (v - 0.5f) * contrastScale + 0.5f

                // Salt-and-Pepper / Gaussian Noise additions
                if (noiseAmount > 0f) {
                    v += random.nextFloat() * noiseAmount - (noiseAmount / 2f)
                }

                // Clamping safely
                finalMatrix[y][x] = v.coerceIn(0f, 1f)
            }
        }

        // 3. Optional Spatial Blur filter
        return if (blurEnabled) applySpatialBlur(finalMatrix) else finalMatrix
    }

    private fun rotateMatrix(input: Array<FloatArray>, angleDegrees: Float): Array<FloatArray> {
        val radians = Math.toRadians(angleDegrees.toDouble())
        val cosV = cos(radians).toFloat()
        val sinV = sin(radians).toFloat()
        val cx = 15.5f
        val cy = 15.5f
        val output = Array(32) { FloatArray(32) { 0f } }

        for (y in 0 until 32) {
            for (x in 0 until 32) {
                val dx = x - cx
                val dy = y - cy
                val rx = (dx * cosV + dy * sinV) + cx
                val ry = (-dx * sinV + dy * cosV) + cy
                output[y][x] = bilinearInterpolate(input, rx, ry)
            }
        }
        return output
    }

    private fun bilinearInterpolate(input: Array<FloatArray>, x: Float, y: Float): Float {
        val x0 = kotlin.math.floor(x.toDouble()).toInt()
        val x1 = x0 + 1
        val y0 = kotlin.math.floor(y.toDouble()).toInt()
        val y1 = y0 + 1

        if (x0 < 0 || x1 >= 32 || y0 < 0 || y1 >= 32) return 0f

        val wx = x - x0
        val wy = y - y0

        val val00 = input[y0][x0]
        val val10 = input[y0][x1]
        val val01 = input[y1][x0]
        val val11 = input[y1][x1]

        val top = val00 * (1f - wx) + val10 * wx
        val bottom = val01 * (1f - wx) + val11 * wx
        return top * (1f - wy) + bottom * wy
    }

    private fun applySpatialBlur(input: Array<FloatArray>): Array<FloatArray> {
        val output = Array(32) { FloatArray(32) }
        for (y in 0 until 32) {
            for (x in 0 until 32) {
                var sum = 0f
                var count = 0
                for (dy in -1..1) {
                    for (dx in -1..1) {
                        val ny = y + dy
                        val nx = x + dx
                        if (ny in 0..31 && nx in 0..31) {
                            sum += input[ny][nx]
                            count++
                        }
                    }
                }
                output[y][x] = sum / count
            }
        }
        return output
    }

    // --- Core 2D Convolution Core ---

    fun convolve(input: Array<FloatArray>, kernel: Array<FloatArray>): Array<FloatArray> {
        val size = 32
        val kSize = kernel.size // usually 3
        val pad = kSize / 2
        val output = Array(size) { FloatArray(size) { 0f } }

        for (y in 0 until size) {
            for (x in 0 until size) {
                var sum = 0f
                for (ky in 0 until kSize) {
                    for (kx in 0 until kSize) {
                        val py = y + ky - pad
                        val px = x + kx - pad
                        // Zero-padding boundary treatment
                        val pixelVal = if (py in 0 until size && px in 0 until size) {
                            input[py][px]
                        } else {
                            0f
                        }
                        sum += pixelVal * kernel[ky][kx]
                    }
                }
                output[y][x] = sum
            }
        }
        return normalizeMatrix(output)
    }

    // --- Max Pooling Core (32x32 down to 16x16) ---

    fun maxPool(input: Array<FloatArray>): Array<FloatArray> {
        val outSize = 16
        val output = Array(outSize) { FloatArray(outSize) }

        for (y in 0 until outSize) {
            for (x in 0 until outSize) {
                var maxVal = -Float.MAX_VALUE
                for (dy in 0..1) {
                    for (dx in 0..1) {
                        val py = (y * 2 + dy).coerceIn(0, 31)
                        val px = (x * 2 + dx).coerceIn(0, 31)
                        val v = input[py][px]
                        if (v > maxVal) maxVal = v
                    }
                }
                output[y][x] = maxVal
            }
        }
        return output
    }

    // --- Normalization helper to map convolutions beautifully with high contrast ---

    private fun normalizeMatrix(matrix: Array<FloatArray>): Array<FloatArray> {
        var min = Float.MAX_VALUE
        var max = -Float.MAX_VALUE
        for (row in matrix) {
            for (v in row) {
                if (v < min) min = v
                if (v > max) max = v
            }
        }
        val range = max - min
        val norm = Array(matrix.size) { FloatArray(matrix[0].size) }
        for (y in matrix.indices) {
            for (x in matrix[y].indices) {
                norm[y][x] = if (range > 0.0001f) {
                    (matrix[y][x] - min) / range
                } else {
                    0.5f
                }
            }
        }
        return norm
    }
}
