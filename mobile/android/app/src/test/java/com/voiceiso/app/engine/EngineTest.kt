package com.voiceiso.app.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.log10
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Host JVM tests for the on-device engine port: pure DSP units, the whole chain against Python
 * reference vectors (scripts/gen_engine_goldens.py), and the fp16 ONNX separator through ONNX
 * Runtime for the host (the same API as onnxruntime-android).
 */
class EngineTest {
    private val gap = 48_000

    private fun sine(freq: Double, seconds: Double, amp: Double, rate: Int = 48_000): FloatArray {
        val n = (seconds * rate).toInt()
        return FloatArray(n) { (amp * sin(2 * PI * freq * it / rate)).toFloat() }
    }

    private fun rms(a: FloatArray): Double {
        var s = 0.0
        for (v in a) s += v.toDouble() * v
        return sqrt(s / maxOf(1, a.size))
    }

    private fun correlation(a: FloatArray, b: FloatArray): Double {
        val n = minOf(a.size, b.size)
        var sa = 0.0; var sb = 0.0; var saa = 0.0; var sbb = 0.0; var sab = 0.0
        for (i in 0 until n) {
            val x = a[i].toDouble(); val y = b[i].toDouble()
            sa += x; sb += y; saa += x * x; sbb += y * y; sab += x * y
        }
        val cov = sab - sa * sb / n
        val va = saa - sa * sa / n
        val vb = sbb - sb * sb / n
        return cov / sqrt(maxOf(1e-30, va * vb))
    }

    // ---------------------------------------------------------------- resources

    private fun golden(name: String): FloatArray {
        val bytes = javaClass.getResourceAsStream("/goldens/$name")?.readBytes()
            ?: error("missing golden resource $name — run scripts/gen_engine_goldens.py")
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val out = FloatArray(bytes.size / 4)
        bb.asFloatBuffer().get(out)
        return out
    }

    private fun goldensMeta(): Map<String, Any> {
        val text = javaClass.getResourceAsStream("/goldens/meta.json")?.readBytes()?.toString(Charsets.UTF_8)
            ?: error("missing goldens/meta.json")
        // chain block comes first in meta.json, so the first match of each key is the chain value
        fun num(key: String): Double =
            Regex("\"$key\"\\s*:\\s*(-?[0-9.eE+]+)").find(text)?.groupValues?.get(1)?.toDouble()
                ?: error("missing $key in goldens/meta.json")
        val chain: Map<String, Any> = mapOf(
            "sample_rate" to num("sample_rate").toInt(),
            "samples" to num("samples").toInt(),
            "chunks" to num("chunks").toInt(),
            "applied_gain_db" to num("applied_gain_db"),
            "input_lufs" to num("input_lufs"),
            "output_lufs" to num("output_lufs"),
        )
        return mapOf("chain" to chain)
    }

    private fun findModel(): File? {
        var dir: File? = File("").absoluteFile
        repeat(7) {
            val f = File(dir, "models/htdemucs_fp16.onnx")
            if (f.isFile) return f
            dir = dir?.parentFile
        }
        return null
    }

    // ---------------------------------------------------------------- units

    @Test
    fun resamplerKeepsLengthLevelAndTiming() {
        assertEquals(88_200, Resampler.outputLength(96_000, 48_000, 44_100))
        val a = sine(1000.0, 0.5, 0.5, 48_000)
        val down = Resampler.resample(a, 48_000, 44_100)
        val up = Resampler.resample(down, 44_100, 48_000)
        assertEquals(22_050, down.size)
        assertEquals(24_000, up.size)
        assertEquals(0.5 * sqrt(0.5), rms(up), 0.01)
        assertTrue("round-trip correlation ${correlation(a, up)}", correlation(a, up) > 0.999)
        assertArrayEqualsFloat(a, Resampler.resample(a, 48_000, 48_000), 0f)
    }

    @Test
    fun fftRoundTrip() {
        val n = 1024
        val re = DoubleArray(n) { sin(2 * PI * 7 * it / n) + 0.25 * sin(2 * PI * 91 * it / n) }
        val orig = re.copyOf()
        val im = DoubleArray(n)
        Fft.transform(re, im, false)
        Fft.transform(re, im, true)
        for (i in 0 until n) assertEquals(orig[i], re[i], 1e-9)
    }

    @Test
    fun chunkerAndStitcherPassThroughExactly() {
        val total = 48_000 * 25 + 1234
        val src = FloatArray(total) { (sin(it * 0.001) * 0.4).toFloat() }
        val chunker = StreamChunker(48_000, 10_000.0, 1_000.0)
        val stitcher = Stitcher(total)
        for ((s, e, piece) in chunker.feed(src)) stitcher.add(s, e, piece)
        for ((s, e, piece) in chunker.finish()) stitcher.add(s, e, piece)
        val out = stitcher.finish()
        assertEquals(total, out.size)
        assertEquals(3, 1 + (total - 1) / (48_000 * 9)) // 9 s hop -> 3 windows for 25.02 s
        var maxDiff = 0f
        for (i in 0 until total) maxDiff = maxOf(maxDiff, abs(out[i] - src[i]))
        assertTrue("passthrough diff $maxDiff", maxDiff < 1e-6f)
    }

    @Test
    fun dspBaselineSilenceStaysSilentAndStationaryToneIsDucked() {
        val dsp = DspBaseline()
        val silent = FloatArray(24_000)
        val outSilent = dsp.separate(silent, 48_000)
        assertEquals(24_000, outSilent.size)
        for (v in outSilent) assertEquals(0f, v, 0f)

        // a steady 1 kHz sine fills the 3 s history of the same bins -> the floor approaches the
        // tone power and the gate should duck it towards the -20 dB floor
        val steady = sine(1000.0, 4.0, 0.5)
        val out = dsp.separate(steady, 48_000)
        assertEquals(steady.size, out.size)
        val db = 20 * log10(maxOf(1e-12, rms(out) / rms(steady)))
        assertTrue("steady tone attenuation $db dB should be <= -10 dB", db <= -10.0)
    }

    @Test
    fun gateDucksQuietPassagesAndKeepsSilenceBitExact() {
        val zeros = FloatArray(4800)
        val zeroOut = PostProcess.applyGate(zeros, 48_000, -35.0, -12.0)
        for (v in zeroOut) assertEquals(0f, v, 0f)

        // 0.5 s loud (0.3) then 1.0 s quiet (0.02) at 300 Hz
        val n = 72_000
        val x = FloatArray(n) { i ->
            val amp = if (i < 24_000) 0.3 else 0.02
            (amp * sin(2 * PI * 300 * i / 48_000)).toFloat()
        }
        val y = PostProcess.applyGate(x, 48_000, -35.0, -12.0)
        val loudRatio = rms(y.copyOfRange(2_000, 20_000)) / rms(x.copyOfRange(2_000, 20_000))
        val quietRatio = rms(y.copyOfRange(60_000, 70_000)) / rms(x.copyOfRange(60_000, 70_000))
        assertTrue("loud part stays (${20 * log10(loudRatio)} dB)", 20 * log10(loudRatio) > -0.5)
        assertTrue("quiet part ducked (${20 * log10(quietRatio)} dB)", 20 * log10(quietRatio) < -6.0)
    }

    @Test
    fun highpassRemovesRumbleAndKeepsSpeechBand() {
        val low = sine(40.0, 1.0, 0.5)
        val high = sine(1000.0, 1.0, 0.5)
        val mix = FloatArray(low.size) { low[it] + high[it] }
        val out = PostProcess.highpass(mix, 48_000, 80.0)
        // mid-section avoids the padded-FFT edges
        val lowBefore = rms(mix.copyOfRange(4800, 43_200))
        val lowOut = PostProcess.highpass(low, 48_000, 80.0)
        val atten = 20 * log10(rms(lowOut.copyOfRange(4800, 43_200)) / rms(low.copyOfRange(4800, 43_200)))
        // 2nd-order high-pass at 80 Hz: one octave below is about -12 dB
        assertTrue("40 Hz attenuation $atten dB should be < -9 dB", atten < -9.0)
        val toneOut = PostProcess.highpass(high, 48_000, 80.0)
        val keep = 20 * log10(rms(toneOut.copyOfRange(4800, 43_200)) / rms(high.copyOfRange(4800, 43_200)))
        assertTrue("1 kHz kept ($keep dB)", keep > -0.2)
        assertEquals(mix.size, out.size)
        assertTrue(lowBefore > 0)
    }

    @Test
    fun wavWriterAndReaderAgree() {
        val dir = Files.createTempDirectory("wavtest").toFile()
        val file = File(dir, "out.wav")
        val samples = sine(440.0, 0.05, 0.8, 48_000)
        Wav.writeMono16(file, samples, 48_000)
        assertTrue(file.isFile)
        assertEquals(44 + samples.size * 2L, file.length())
        val (rate, back) = Wav.readMono(file.readBytes())
        assertEquals(48_000, rate)
        assertEquals(samples.size, back.size)
        var maxDiff = 0f
        for (i in samples.indices) maxDiff = maxOf(maxDiff, abs(samples[i] - back[i]))
        assertTrue("16-bit round trip max diff $maxDiff", maxDiff < 1.0f / 32767f * 1.5f)
        assertTrue(!File(dir, "out.wav.part").exists())
        dir.deleteRecursively()
    }

    // ---------------------------------------------------------------- Python parity

    @Test
    fun gateAndHighpassMatchPythonReference() {
        val x = golden("chain_input.f32")
        val gateRef = golden("gate_only.f32")
        val postRef = golden("gate_highpass.f32")
        val preset = Presets.BALANCED
        val gate = PostProcess.applyGate(x, 48_000, preset.gateThresholdDb, preset.minGainDb)
        val post = PostProcess.postprocess(x, 48_000, preset)
        assertEquals(gateRef.size, gate.size)
        assertTrue("gate correlation ${correlation(gate, gateRef)}", correlation(gate, gateRef) > 0.999)
        assertTrue("post correlation ${correlation(post, postRef)}", correlation(post, postRef) > 0.995)
        var maxDiff = 0f
        for (i in gate.indices) maxDiff = maxOf(maxDiff, abs(gate[i] - gateRef[i]))
        assertTrue("gate max diff $maxDiff", maxDiff < 0.005f)
    }

    @Test
    fun loudnessMatchesPythonReference() {
        @Suppress("UNCHECKED_CAST")
        val chain = goldensMeta()["chain"] as Map<String, Any>
        val input = golden("chain_input.f32")
        val prematch = golden("dsp_balanced_prematch.f32")
        val output = golden("dsp_balanced.f32")
        val lufsIn = Loudness.integratedLufs(input)
        val lufsOut = Loudness.integratedLufs(output)
        assertEquals(chain["input_lufs"] as Double, lufsIn, 0.05)
        assertEquals(chain["output_lufs"] as Double, lufsOut, 0.05)
        // the match is computed on the stitched signal before the gain is applied
        val gain = Loudness.matchGainDb(input, prematch)
        assertEquals(chain["applied_gain_db"] as Double, gain, 0.05)
        // once matched, a second match adds nothing
        assertEquals(0.0, Loudness.matchGainDb(input, output), 0.02)
    }

    @Test
    fun wholeChainDspBaselineMatchesPythonReference() {
        @Suppress("UNCHECKED_CAST")
        val chain = goldensMeta()["chain"] as Map<String, Any>
        val x = golden("chain_input.f32")
        val ref = golden("dsp_balanced.f32")
        var lastProgress = -1f
        val result = Engine.processChain(x, 48_000, DspSeparator(), Presets.BALANCED, onProgress = { lastProgress = it })
        assertEquals(ref.size, result.samples.size)
        assertEquals(chain["chunks"] as Int, result.chunks)
        assertEquals(1f, lastProgress, 0f)
        val corr = correlation(result.samples, ref)
        var maxDiff = 0f
        var sumSq = 0.0
        var refSq = 0.0
        for (i in ref.indices) {
            val d = result.samples[i] - ref[i]
            maxDiff = maxOf(maxDiff, abs(d))
            sumSq += d.toDouble() * d
            refSq += ref[i].toDouble() * ref[i]
        }
        val relRms = sqrt(sumSq / maxOf(1e-30, refSq))
        println("DSP chain parity: corr=$corr maxDiff=$maxDiff relRms=$relRms gain=${result.appliedGainDb}")
        assertTrue("correlation $corr", corr > 0.995)
        assertTrue("relative RMS error $relRms", relRms < 0.08)
        assertEquals(chain["applied_gain_db"] as Double, result.appliedGainDb, 0.15)
    }

    @Test
    fun onnxSeparatorMatchesPythonReference() {
        val model = findModel()
        assumeTrue("fp16 ONNX model not in workspace; ONNX parity test skipped", model != null)
        val refFile = javaClass.getResourceAsStream("/goldens/onnx_vocals_ref.f32")
        assumeTrue("ONNX goldens missing; run scripts/gen_engine_goldens.py", refFile != null)
        val x = golden("onnx_input.f32")
        val ref = golden("onnx_vocals_ref.f32")

        OnnxHtdemucsSeparator(model!!.absolutePath).use { sep ->
            val out = sep.separate(x, 48_000)
            assertEquals(x.size, out.size)
            val corr = correlation(out, ref)
            var maxDiff = 0f
            for (i in out.indices) maxDiff = maxOf(maxDiff, abs(out[i] - ref[i]))
            val rmsRef = rms(ref)
            println("ONNX parity: corr=$corr maxDiff=$maxDiff rmsOut=${rms(out)} rmsRef=$rmsRef")
            assertTrue("ONNX correlation $corr", corr > 0.99)
            assertTrue("ONNX rms out ${rms(out)} vs ref $rmsRef", abs(rms(out) - rmsRef) < 0.01 + 0.05 * rmsRef)
        }
    }

    private fun assertArrayEqualsFloat(expected: FloatArray, actual: FloatArray, tol: Float) {
        assertEquals(expected.size, actual.size)
        for (i in expected.indices) assertEquals(expected[i], actual[i], tol)
    }
}
