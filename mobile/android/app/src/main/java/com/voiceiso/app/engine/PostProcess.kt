package com.voiceiso.app.engine

import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Port of voiceiso/postprocess.py: the residual-music gate (downward expander with a floor and
 * a speed limit), then the zero-phase 2nd-order Butterworth high-pass.
 */
object PostProcess {
    const val GATE_FRAME_MS = 20.0
    const val GATE_HOP_MS = 5.0
    const val MAX_GAIN_SLOPE_DB_PER_MS = 0.2
    const val CLOSE_MS = 8.0
    const val OPEN_MS = 40.0
    const val FLOOR_DBFS = -120.0
    const val MAX_ATTENUATION_DB = 60.0

    private class GateResult(val gains: DoubleArray, val centres: IntArray)

    private fun gateCurve(
        audio: FloatArray,
        sampleRate: Int,
        thresholdDb: Double,
        floorDb: Double,
    ): GateResult {
        require(floorDb <= 0.0) { "floor_db is an attenuation (<= 0), got $floorDb" }
        val frame = max(1, Math.round(sampleRate * GATE_FRAME_MS / 1000.0).toInt())
        val hop = max(1, Math.round(sampleRate * GATE_HOP_MS / 1000.0).toInt())
        val size = audio.size

        val starts: IntArray
        val stops: IntArray
        if (size <= frame) {
            starts = intArrayOf(0)
            stops = intArrayOf(size)
        } else {
            val list = ArrayList<Int>()
            var s = 0
            while (s + frame <= size) {
                list.add(s)
                s += hop
            }
            if (list[list.size - 1] + frame < size) list.add(size - frame)
            starts = IntArray(list.size) { list[it] }
            stops = IntArray(list.size) { list[it] + frame }
        }
        val count = starts.size

        // prefix sums of squares (float samples, double sums like numpy float64)
        val sq = DoubleArray(size + 1)
        for (i in 0 until size) {
            val v = audio[i].toDouble()
            sq[i + 1] = sq[i] + v * v
        }
        val floorPower = 10.0.pow(FLOOR_DBFS / 10.0)
        val levels = DoubleArray(count)
        val centres = IntArray(count)
        for (i in 0 until count) {
            val n = max(stops[i] - starts[i], 1)
            val meanPower = (sq[stops[i]] - sq[starts[i]]) / n
            levels[i] = 10.0 * log10(max(meanPower, floorPower))
            centres[i] = (starts[i] + stops[i]) / 2
        }

        val target = DoubleArray(count) { i ->
            if (levels[i] >= thresholdDb) 0.0 else max(floorDb, -MAX_ATTENUATION_DB)
        }
        val gains = DoubleArray(count)
        val closeAlpha = 1.0 - exp(-GATE_HOP_MS / CLOSE_MS)
        val openAlpha = 1.0 - exp(-GATE_HOP_MS / OPEN_MS)
        val maxStep = MAX_GAIN_SLOPE_DB_PER_MS * GATE_HOP_MS
        var current = target[0]
        gains[0] = current
        for (i in 1 until count) {
            val wanted = target[i]
            val alpha = if (wanted < current) closeAlpha else openAlpha
            val moved = current + alpha * (wanted - current)
            val step = Math.max(-maxStep, Math.min(maxStep, moved - current))
            current += step
            gains[i] = current
        }
        return GateResult(gains, centres)
    }

    /** Duck everything below [thresholdDb] toward [floorDb], smoothly. Length never changes. */
    fun applyGate(
        audio: FloatArray,
        sampleRate: Int,
        thresholdDb: Double,
        floorDb: Double,
    ): FloatArray {
        if (audio.isEmpty()) return audio.copyOf()
        var any = false
        for (v in audio) {
            if (v != 0f) {
                any = true
                break
            }
        }
        // silence in, silence out: bit-exact zeros
        if (!any) return audio.copyOf()

        val gate = gateCurve(audio, sampleRate, thresholdDb, floorDb)
        val gains = gate.gains
        val centres = gate.centres
        val n = audio.size
        val out = FloatArray(n)
        if (centres.size == 1) {
            val curve = 10.0.pow(gains[0] / 20.0).toFloat()
            for (i in 0 until n) out[i] = audio[i] * curve
            return out
        }
        var seg = 0
        val lastCentre = centres[centres.size - 1]
        for (i in 0 until n) {
            val db: Double
            if (i <= centres[0]) {
                db = gains[0]
            } else if (i >= lastCentre) {
                db = gains[gains.size - 1]
            } else {
                while (seg + 1 < centres.size && centres[seg + 1] < i) seg++
                val x0 = centres[seg].toDouble()
                val x1 = centres[seg + 1].toDouble()
                val f = (i - x0) / (x1 - x0)
                db = gains[seg] + (gains[seg + 1] - gains[seg]) * f
            }
            out[i] = audio[i] * 10.0.pow(db / 20.0).toFloat()
        }
        return out
    }

    /**
     * Zero-phase 2nd-order Butterworth high-pass, applied in the frequency domain.
     * |H(f)|^2 = 1 / (1 + (fc/f)^4). The FFT is zero-padded to the next power of two, so the
     * result is linear convolution (the Python engine uses the exact length; both approximate
     * the same filter).
     */
    fun highpass(audio: FloatArray, sampleRate: Int, cutoffHz: Double): FloatArray {
        if (audio.isEmpty() || cutoffHz <= 0.0) return audio.copyOf()
        var any = false
        for (v in audio) {
            if (v != 0f) {
                any = true
                break
            }
        }
        if (!any) return audio.copyOf()

        val n = audio.size
        val size = Fft.nextPow2(n)
        val re = DoubleArray(size)
        val im = DoubleArray(size)
        for (i in 0 until n) re[i] = audio[i].toDouble()
        Fft.transform(re, im, false)
        val half = size / 2
        for (k in 0..half) {
            val f = k.toDouble() * sampleRate / size
            val mag = if (f <= 0.0) 0.0 else {
                val ratio = cutoffHz / f
                sqrt(1.0 / (1.0 + ratio * ratio * ratio * ratio))
            }
            re[k] *= mag
            im[k] *= mag
        }
        for (k in 1 until half) {
            re[size - k] = re[k]
            im[size - k] = -im[k]
        }
        Fft.transform(re, im, true)
        return FloatArray(n) { re[it].toFloat() }
    }

    /** The whole post-processing chain for one level: gate, then the preset's high-pass. */
    fun postprocess(audio: FloatArray, sampleRate: Int, preset: Preset): FloatArray {
        val gated = applyGate(audio, sampleRate, preset.gateThresholdDb, preset.minGainDb)
        return highpass(gated, sampleRate, preset.highpassHz)
    }
}
