package com.voiceiso.app.engine

import kotlin.math.min
import kotlin.math.pow

/**
 * Port of voiceiso/loudness.py — ITU-R BS.1770-4 integrated loudness and the match that keeps the
 * delivered level close to the input's (D-029: boost at most 6 dB, cut at most 24 dB).
 *
 * The K-weighting here runs as time-domain biquads with the standard's 48 kHz coefficients
 * (the Python reference multiplies the same biquad response in the frequency domain; the result
 * is the same filter), so memory stays O(1) in the audio length.
 */
object Loudness {
    const val PRODUCT_RATE = 48_000
    const val MAX_MATCH_BOOST_DB = 6.0
    const val DEFAULT_LIMIT_DB = 24.0

    private const val BLOCK_MS = 400.0
    private const val HOP_MS = 100.0
    private const val ABSOLUTE_GATE_LUFS = -70.0
    private const val RELATIVE_GATE_LU = -10.0
    private const val CHANNEL_OFFSET = -0.691

    // BS.1770-4 published coefficients at 48 kHz (b, a)
    private val SHELF_B = doubleArrayOf(1.53512485958697, -2.69169618940638, 1.19839281085285)
    private val SHELF_A = doubleArrayOf(1.0, -1.69065929318241, 0.73248077421585)
    private val HP_B = doubleArrayOf(1.0, -2.0, 1.0)
    private val HP_A = doubleArrayOf(1.0, -1.99004745483398, 0.99007225036621)

    private class Biquad(b: DoubleArray, a: DoubleArray) {
        private val b0 = b[0]; private val b1 = b[1]; private val b2 = b[2]
        private val a1 = a[1]; private val a2 = a[2]
        private var x1 = 0.0; private var x2 = 0.0; private var y1 = 0.0; private var y2 = 0.0
        fun process(x0: Double): Double {
            val y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            x2 = x1; x1 = x0; y2 = y1; y1 = y0
            return y0
        }
    }

    /** Integrated loudness in LUFS, or -inf for silence / near-silence. */
    fun integratedLufs(audio: FloatArray, sampleRate: Int = PRODUCT_RATE): Double {
        require(sampleRate == PRODUCT_RATE) { "loudness is measured at 48000 Hz, got $sampleRate" }
        val n = audio.size
        if (n == 0) return Double.NEGATIVE_INFINITY
        val block = Math.round(sampleRate * BLOCK_MS / 1000.0).toInt()   // 19200
        val hop = Math.round(sampleRate * HOP_MS / 1000.0).toInt()       // 4800

        val shelf = Biquad(SHELF_B, SHELF_A)
        val hp = Biquad(HP_B, HP_A)
        val powers: DoubleArray
        if (n < block) {
            var sum = 0.0
            for (i in 0 until n) {
                val z = hp.process(shelf.process(audio[i].toDouble()))
                sum += z * z
            }
            powers = doubleArrayOf(sum / n)
        } else {
            val blocks = (n - block) / hop + 1
            val sums = DoubleArray(blocks)
            for (i in 0 until n) {
                val z = hp.process(shelf.process(audio[i].toDouble()))
                val z2 = z * z
                val firstK = maxOf(0, (i - block + 1 + hop - 1) / hop)
                val lastK = min(blocks - 1, i / hop)
                for (k in firstK..lastK) sums[k] += z2
            }
            powers = DoubleArray(blocks) { sums[it] / block }
        }

        var aboveSum = 0.0
        var aboveCount = 0
        for (p in powers) {
            val loudness = CHANNEL_OFFSET + 10.0 * kotlin.math.log10(maxOf(p, 1e-30))
            if (loudness > ABSOLUTE_GATE_LUFS) {
                aboveSum += p
                aboveCount++
            }
        }
        if (aboveCount == 0) return Double.NEGATIVE_INFINITY
        val relativeGate = CHANNEL_OFFSET + 10.0 * kotlin.math.log10(aboveSum / aboveCount) + RELATIVE_GATE_LU
        var keepSum = 0.0
        var keepCount = 0
        for (p in powers) {
            val loudness = CHANNEL_OFFSET + 10.0 * kotlin.math.log10(maxOf(p, 1e-30))
            if (loudness > ABSOLUTE_GATE_LUFS && loudness > relativeGate) {
                keepSum += p
                keepCount++
            }
        }
        if (keepCount == 0) return Double.NEGATIVE_INFINITY
        return CHANNEL_OFFSET + 10.0 * kotlin.math.log10(keepSum / keepCount)
    }

    /** dB to add to [audio] to reach [reference]'s loudness, or 0.0 when either is unmeasurable. */
    fun matchGainDb(
        reference: FloatArray,
        audio: FloatArray,
        sampleRate: Int = PRODUCT_RATE,
        limitDb: Double = DEFAULT_LIMIT_DB,
        boostLimitDb: Double = MAX_MATCH_BOOST_DB,
    ): Double {
        val target = integratedLufs(reference, sampleRate)
        val current = integratedLufs(audio, sampleRate)
        if (!target.isFinite() || !current.isFinite()) return 0.0
        var delta = target - current
        delta = delta.coerceIn(-Math.abs(limitDb), Math.abs(limitDb))
        delta = min(delta, Math.abs(boostLimitDb))
        return delta
    }

    fun gainFactor(db: Double): Float = 10.0.pow(db / 20.0).toFloat()
}
