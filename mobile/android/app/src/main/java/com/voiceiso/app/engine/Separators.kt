package com.voiceiso.app.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.min

class CancelledException(message: String = "cancelled") : Exception(message)

interface Separator {
    /** Model chunk size: the DSP baseline uses the 480 ms product chunk; htdemucs sees the file. */
    val chunkMs: Double
    var isCancelled: () -> Boolean
    var onProgress: (Float) -> Unit
    fun reset()
    fun separate(chunk: FloatArray, sampleRate: Int): FloatArray
}

/** The always-redistributable fallback: spectral gate over minimum statistics (DSP baseline). */
class DspSeparator(private val baseline: DspBaseline = DspBaseline()) : Separator {
    override val chunkMs: Double = 480.0
    override var isCancelled: () -> Boolean = { false }
    override var onProgress: (Float) -> Unit = {}
    override fun reset() = baseline.reset()
    override fun separate(chunk: FloatArray, sampleRate: Int): FloatArray {
        if (isCancelled()) throw CancelledException()
        return baseline.separate(chunk, sampleRate)
    }
}

/**
 * Port of voiceiso/models/onnx_backend.py + docs/mobile-model-contract.md.
 * Audio in: mono float32 at any sample rate. Audio out: mono float32, same length.
 *
 * Research-only weights: htdemucs (D-002). Not for redistribution.
 */
class OnnxHtdemucsSeparator(modelPath: String) : Separator, AutoCloseable {
    companion object {
        const val MODEL_RATE = 44_100
        const val SEGMENT_SAMPLES = 343_980        // 7.8 s at 44.1 kHz
        const val OVERLAP = 0.25
        const val STRIDE = 257_985                 // (1 - 0.25) * 343980
        const val VOCALS_INDEX = 3

        // triangular weight: 1..N/2, then N/2..1, normalised by the peak
        private val WEIGHT: FloatArray = FloatArray(SEGMENT_SAMPLES) { i ->
            val peak = SEGMENT_SAMPLES / 2
            (if (i < peak) i + 1 else SEGMENT_SAMPLES - i).toFloat() / peak
        }
    }

    // Like the web server, neural models get the whole file (capped at 300 s) and do their own OLA.
    override val chunkMs: Double = 300_000.0
    override var isCancelled: () -> Boolean = { false }
    override var onProgress: (Float) -> Unit = {}

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val outputName: String

    init {
        val file = File(modelPath)
        if (!file.isFile) throw IllegalStateException("The htdemucs model is missing from this build.")
        val opts = OrtSession.SessionOptions()
        // Same safe settings as the Python backend: no graph optimizer pass, no CPU arena.
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT)
        opts.setCPUArenaAllocator(false)
        opts.setMemoryPatternOptimization(false)
        opts.setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(1, 4))
        session = env.createSession(file.absolutePath, opts)
        inputName = session.inputNames.first()
        outputName = session.outputNames.first()
    }

    override fun reset() {}

    override fun close() {
        try { session.close() } catch (_: Exception) {}
    }

    override fun separate(chunk: FloatArray, sampleRate: Int): FloatArray {
        if (chunk.isEmpty()) return FloatArray(0)
        val mono44 = if (sampleRate == MODEL_RATE) chunk.copyOf() else Resampler.resample(chunk, sampleRate, MODEL_RATE)
        val vocals44 = runOla(mono44)
        val vocals = if (sampleRate == MODEL_RATE) vocals44 else Resampler.resample(vocals44, MODEL_RATE, sampleRate)
        if (vocals.size == chunk.size) return vocals
        val fit = FloatArray(chunk.size)
        System.arraycopy(vocals, 0, fit, 0, min(vocals.size, chunk.size))
        return fit
    }

    /** Overlap-add exactly as the contract says: N = 343980, stride 257985, triangle window. */
    private fun runOla(mono: FloatArray): FloatArray {
        val length = mono.size
        if (length == 0) return FloatArray(0)
        val out = FloatArray(length)
        val weights = FloatArray(length)
        val segments = (length - 1) / STRIDE + 1
        val input = FloatArray(2 * SEGMENT_SAMPLES)
        var done = 0
        var offset = 0
        while (offset < length) {
            if (isCancelled()) throw CancelledException()
            val chunkLen = min(length - offset, SEGMENT_SAMPLES)
            val delta = SEGMENT_SAMPLES - chunkLen
            // demucs TensorChunk.padded(): asymmetric padding, reproduced from the contract
            val start = offset - delta / 2
            val correctStart = maxOf(0, start)
            val correctEnd = min(length, start + SEGMENT_SAMPLES)
            val padLeft = correctStart - start
            java.util.Arrays.fill(input, 0f)
            System.arraycopy(mono, correctStart, input, padLeft, correctEnd - correctStart)
            // mono -> stereo: both channels carry the same samples
            System.arraycopy(input, 0, input, SEGMENT_SAMPLES, SEGMENT_SAMPLES)

            val stems = infer(input)   // flat [1, 4, 2, N]
            val trimLeft = delta / 2
            val baseL = (VOCALS_INDEX * 2) * SEGMENT_SAMPLES
            val baseR = baseL + SEGMENT_SAMPLES
            for (t in 0 until chunkLen) {
                val idx = trimLeft + t
                val w = WEIGHT[t]
                out[offset + t] += (stems[baseL + idx] + stems[baseR + idx]) * 0.5f * w
                weights[offset + t] += w
            }
            done++
            onProgress(done.toFloat() / segments)
            offset += STRIDE
        }
        for (i in 0 until length) {
            val ws = weights[i]
            out[i] = if (ws > 1e-8f) out[i] / ws else 0f
        }
        return out
    }

    private fun infer(mix: FloatArray): FloatArray {
        val shape = longArrayOf(1, 2, SEGMENT_SAMPLES.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(mix), shape).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { results ->
                val out = results.get(0) as OnnxTensor
                val buf = out.floatBuffer
                val arr = FloatArray(buf.remaining())
                buf.get(arr)
                return arr
            }
        }
    }
}
