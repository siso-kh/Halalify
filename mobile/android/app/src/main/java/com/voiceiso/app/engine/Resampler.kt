package com.voiceiso.app.engine

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.sin

/**
 * Band-limited resampler: Hann-windowed sinc, 16 taps each side. This replaces
 * torchaudio.functional.resample in the on-device engine. It is linear phase and normalised for
 * unity DC gain, so 48 kHz -> 44.1 kHz -> 48 kHz keeps the level and the timing.
 */
object Resampler {
    private const val HALF_TAPS = 16

    fun outputLength(inputLength: Int, from: Int, to: Int): Int =
        if (inputLength <= 0) 0 else Math.round(inputLength.toDouble() * to / from).toInt()

    fun resample(input: FloatArray, from: Int, to: Int): FloatArray {
        require(from > 0 && to > 0) { "sample rates must be positive" }
        if (from == to || input.isEmpty()) return input.copyOf()
        val outLen = outputLength(input.size, from, to)
        val out = FloatArray(outLen)
        // anti-alias cutoff when downsampling
        val cutoff = if (to < from) to.toDouble() / from.toDouble() else 1.0
        for (n in 0 until outLen) {
            val center = n.toDouble() * from / to
            val first = floor(center).toInt() - HALF_TAPS + 1
            var acc = 0.0
            var weightSum = 0.0
            var k = first
            val last = first + 2 * HALF_TAPS
            while (k < last) {
                if (k >= 0 && k < input.size) {
                    val x = center - k // distance from the output point to this input sample
                    val arg = x * cutoff
                    val sinc = if (Math.abs(arg) < 1e-9) 1.0 else sin(PI * arg) / (PI * arg)
                    val w = 0.5 * (1.0 + cos(PI * x / HALF_TAPS)) // Hann, zero at |x| >= HALF_TAPS
                    val weight = sinc * w
                    acc += input[k] * weight
                    weightSum += weight
                }
                k++
            }
            out[n] = if (weightSum != 0.0) (acc / weightSum).toFloat() else 0f
        }
        return out
    }
}
