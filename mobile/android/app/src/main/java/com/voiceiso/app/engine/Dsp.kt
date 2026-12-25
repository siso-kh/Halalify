package com.voiceiso.app.engine

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.pow

/**
 * Port of voiceiso/models/dsp.py — the C0 DSP baseline: spectral gating of the stationary part
 * of the mix (per-bin minimum statistics over a 3 s history of power spectra).
 *
 * Same tunables as the Python class, same three-step frame loop, same history rule.
 */
class DspBaseline(
    val window: Int = 1024,
    val hop: Int = 256,
    val historyS: Double = 3.0,
    val percentile: Double = 10.0,
    val overSubtraction: Double = 2.0,
    val floorDb: Double = -20.0,
) {
    private val bins = window / 2 + 1
    private val floorGain = 10.0.pow(floorDb / 20.0)
    private val win = FloatArray(window) { (0.5 - 0.5 * cos(2.0 * PI * it / window)).toFloat() }
    private val winSq = FloatArray(window) { win[it] * win[it] }
    private val history = ArrayDeque<FloatArray>()

    init {
        require(window > 0 && hop > 0 && hop <= window) { "window and hop must be positive, with hop <= window" }
        require(percentile > 0.0 && percentile <= 100.0) { "percentile must be in (0, 100]" }
        require(floorDb <= 0.0) { "floor_db must be <= 0 dB" }
    }

    fun reset() {
        history.clear()
    }

    private fun historyLimit(sampleRate: Int): Int = max(1, Math.round(historyS * sampleRate / hop).toInt())

    fun separate(chunk: FloatArray, sampleRate: Int): FloatArray {
        val n = chunk.size
        if (n == 0) return FloatArray(0)

        val pad = window - hop
        val covered = pad + n + pad
        val paddedLength = window + max(0, (covered - window + hop - 1) / hop) * hop
        val padded = FloatArray(paddedLength)
        System.arraycopy(chunk, 0, padded, pad, n)
        val frames = 1 + (paddedLength - window) / hop

        val re = DoubleArray(frames * bins)
        val im = DoubleArray(frames * bins)
        val fr = DoubleArray(window)
        val fi = DoubleArray(window)
        for (f in 0 until frames) {
            val start = f * hop
            for (i in 0 until window) {
                fr[i] = (padded[start + i] * win[i]).toDouble()
                fi[i] = 0.0
            }
            Fft.transform(fr, fi, false)
            val base = f * bins
            for (b in 0 until bins) {
                re[base + b] = fr[b]
                im[base + b] = fi[b]
            }
        }

        val power = Array(frames) { f ->
            val base = f * bins
            FloatArray(bins) { b ->
                val r = re[base + b]
                val i = im[base + b]
                (r * r + i * i).toFloat()
            }
        }
        for (row in power) history.addLast(row)
        val limit = historyLimit(sampleRate)
        while (history.size > limit) history.removeFirst()

        // percentile over history, per bin
        val estimate = FloatArray(bins)
        val m = history.size
        val tmp = DoubleArray(m)
        val rank = percentile / 100.0 * (m - 1)
        val lo = Math.floor(rank).toInt()
        val hi = Math.ceil(rank).toInt()
        val frac = rank - lo
        for (b in 0 until bins) {
            var idx = 0
            for (row in history) tmp[idx++] = row[b].toDouble()
            java.util.Arrays.sort(tmp)
            estimate[b] = (if (lo == hi) tmp[lo] else tmp[lo] + (tmp[hi] - tmp[lo]) * frac).toFloat()
        }

        val output = FloatArray(paddedLength)
        val norm = FloatArray(paddedLength)
        for (f in 0 until frames) {
            val start = f * hop
            val base = f * bins
            for (b in 0 until bins) {
                val p = power[f][b].toDouble()
                val ratio = overSubtraction * estimate[b] / max(p, 1e-12)
                val g = max(floorGain, 1.0 - ratio)
                fr[b] = re[base + b] * g
                fi[b] = im[base + b] * g
            }
            // Hermitian mirror of the half spectrum before the inverse transform
            for (k in 1 until bins - 1) {
                fr[window - k] = fr[k]
                fi[window - k] = -fi[k]
            }
            Fft.transform(fr, fi, true)
            for (i in 0 until window) {
                output[start + i] += fr[i].toFloat() * win[i]
                norm[start + i] += winSq[i]
            }
        }

        val result = FloatArray(n)
        for (i in 0 until n) {
            val ws = norm[pad + i]
            result[i] = output[pad + i] / (if (ws > 1e-8f) ws else 1f)
        }
        return result
    }
}
