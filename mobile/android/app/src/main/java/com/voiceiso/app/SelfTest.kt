package com.voiceiso.app

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.core.content.FileProvider
import com.getcapacitor.JSArray
import com.getcapacitor.JSObject
import com.voiceiso.app.engine.DspSeparator
import com.voiceiso.app.engine.Engine
import com.voiceiso.app.engine.OnnxHtdemucsSeparator
import com.voiceiso.app.engine.Presets
import com.voiceiso.app.engine.Wav
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.Random

/**
 * Self-test: runs a 1.5 s synthetic clip through the same steps a real job takes, timed,
 * with PASS/FAIL per step. It runs on its own thread (not the job worker), so it still reports
 * where things stand when a real job is stuck. The log goes to logcat (tag VoiceIsoSelfTest)
 * and to files/selftest-last.log, and can be shared from the app.
 *
 * adb:
 *   adb shell am start -a android.intent.action.VIEW -d "voiceiso://selftest"
 *   adb shell am start -n com.voiceiso.app/.MainActivity --es voiceiso_cmd selftest --es voiceiso_model dsp
 *   adb logcat -s VoiceIsoSelfTest
 *   adb shell run-as com.voiceiso.app cat files/selftest-last.log   (debug build)
 */
object SelfTest {
    private const val TAG = "VoiceIsoSelfTest"
    private const val CLIP_RATE = 24_000
    private const val CLIP_SECONDS = 1.5
    private const val LOG_NAME = "selftest-last.log"

    class Step(val name: String) {
        @Volatile var status: String = "pending" // pending | running | pass | fail | skip
        @Volatile var ms: Long = 0
        @Volatile var detail: String = ""
    }

    private val lock = Any()
    private val steps = ArrayList<Step>()
    private val log = StringBuilder()
    @Volatile private var running = false
    @Volatile private var finished = false
    @Volatile private var passed: Boolean? = null
    @Volatile private var model: String = "all"
    @Volatile private var startedAt: Long = 0L
    @Volatile private var finishedAt: Long = 0L
    @Volatile private var summary: String = ""

    fun isRunning(): Boolean = running

    /** Start a self-test. model: "all" (default), "dsp" (fast, no model), or "htdemucs". */
    fun run(model: String, context: Context) {
        val mode = when (model) { "dsp", "htdemucs" -> model; else -> "all" }
        synchronized(lock) {
            if (running) return
            running = true
            finished = false
            passed = null
            this.model = mode
            summary = ""
            steps.clear()
            steps.add(Step("Create test clip (1.5 s WAV)"))
            steps.add(Step("Read file (WAV → 48 kHz mono)"))
            steps.add(Step("DSP quick clean (separate, post-process, loudness)"))
            steps.add(Step("Write WAV output and read it back"))
            if (mode != "dsp") {
                steps.add(Step("Model: copy asset to private storage"))
                steps.add(Step("Model: open htdemucs ONNX session"))
                steps.add(Step("htdemucs clean (engine chain, 1 segment)"))
            }
            log.setLength(0)
            startedAt = SystemClock.elapsedRealtime()
            finishedAt = 0L
        }
        val app = context.applicationContext
        Thread({ execute(app) }, "voiceiso-selftest").apply { isDaemon = true }.start()
    }

    // ------------------------------------------------------------------ helpers

    private fun elapsed(): Double = (SystemClock.elapsedRealtime() - startedAt) / 1000.0

    private fun logLine(line: String) {
        synchronized(lock) { log.append(line).append('\n') }
        try { Log.i(TAG, line) } catch (_: Exception) {}
    }

    private fun fmt(v: Double): String = String.format(Locale.US, "%.2f", v)

    private fun peak(samples: FloatArray): Float {
        var p = 0f
        for (s in samples) if (s > p) p = s else if (-s > p) p = -s
        return p
    }

    private fun header(app: Context): String {
        val pkg = try { app.packageManager.getPackageInfo(app.packageName, 0) } catch (_: Exception) { null }
        val rt = Runtime.getRuntime()
        val sb = StringBuilder()
        sb.appendLine("VoiceIso self-test (research build)")
        sb.appendLine("time: ${SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())}")
        sb.appendLine("app: ${pkg?.versionName ?: "?"} (${pkg?.versionCode ?: 0})")
        sb.appendLine("device: ${Build.MANUFACTURER} ${Build.MODEL} · Android ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
        sb.appendLine("ABIs: ${Build.SUPPORTED_ABIS.joinToString(", ")}")
        sb.appendLine("CPU cores: ${rt.availableProcessors()} · max heap: ${rt.maxMemory() / 1048576} MB · free heap: ${rt.freeMemory() / 1048576} MB")
        try {
            sb.appendLine("app storage free: ${app.filesDir.usableSpace / 1048576} MB")
        } catch (_: Exception) {}
        sb.appendLine("model mode: $model")
        sb.appendLine("----")
        return sb.toString().trimEnd()
    }

    private fun step(idx: Int, block: () -> String): Boolean {
        val st = synchronized(lock) { steps.getOrNull(idx) } ?: return false
        st.status = "running"
        val t0 = SystemClock.elapsedRealtime()
        try {
            val detail = block()
            st.ms = SystemClock.elapsedRealtime() - t0
            st.detail = detail
            st.status = "pass"
            logLine("[+${fmt(elapsed())}s] PASS  ${st.name} (${st.ms} ms) — $detail")
            return true
        } catch (t: Throwable) {
            st.ms = SystemClock.elapsedRealtime() - t0
            val msg = (t.message ?: "").lineSequence().firstOrNull()?.take(180) ?: ""
            st.detail = "${t.javaClass.simpleName}: $msg"
            st.status = "fail"
            logLine("[+${fmt(elapsed())}s] FAIL  ${st.name} (${st.ms} ms) — ${t.javaClass.simpleName}: $msg")
            t.stackTrace.take(6).forEach { logLine("        at $it") }
            return false
        }
    }

    private fun skip(idx: Int, why: String) {
        val st = synchronized(lock) { steps.getOrNull(idx) } ?: return
        st.status = "skip"
        st.detail = why
        logLine("[+${fmt(elapsed())}s] SKIP  ${st.name} — $why")
    }

    private fun createClip(file: File) {
        val n = (CLIP_SECONDS * CLIP_RATE).toInt()
        val rnd = Random(7)
        val samples = FloatArray(n) { i ->
            val tone = 0.35 * kotlin.math.sin(2.0 * Math.PI * 440.0 * i / CLIP_RATE)
            val noise = (rnd.nextFloat() * 2f - 1f) * 0.05f
            (tone + noise).toFloat()
        }
        Wav.writeMono16(file, samples, CLIP_RATE)
        if (!file.isFile || file.length() < 1000L) throw IllegalStateException("test clip was not written")
    }

    // ------------------------------------------------------------------ the test

    private fun execute(app: Context) {
        logLine(header(app))
        val dir = File(app.cacheDir, "selftest").apply { mkdirs() }
        val clip = File(dir, "clip.wav")
        val out = File(dir, "clip-clean.wav")
        var decoded: FloatArray? = null
        var dsp: Engine.Result? = null
        var htdemucs: OnnxHtdemucsSeparator? = null
        try {
            // 0: make the test clip
            val clipOk = step(0) {
                createClip(clip)
                "${clip.length()} bytes, ${CLIP_RATE / 1000} kHz mono 16-bit, ${CLIP_SECONDS}s"
            }
            // 1: read the file through the real decoder
            val decodeOk = if (!clipOk) { skip(1, "test clip was not created"); false } else step(1) {
                val samples = AudioDecoder.decodeToMono48k(clip)
                decoded = samples
                val expect = (CLIP_SECONDS * Engine.PRODUCT_RATE).toInt()
                if (samples.size < expect - 400 || samples.size > expect + 400) {
                    throw IllegalStateException("got ${samples.size} samples, expected about $expect")
                }
                var bad = 0
                for (s in samples) if (!s.isFinite()) bad++
                if (bad > 0) throw IllegalStateException("$bad non-finite samples")
                val pk = peak(samples)
                if (pk < 0.05f || pk > 1.5f) throw IllegalStateException("unexpected peak level ${fmt(pk.toDouble())}")
                "48 kHz mono, ${samples.size} samples, peak ${fmt(pk.toDouble())}"
            }
            // 2: DSP baseline through the whole engine chain
            val dspOk = if (!decodeOk) { skip(2, "decode step failed"); false } else step(2) {
                val s = decoded ?: throw IllegalStateException("no decoded samples")
                val r = Engine.processChain(s, Engine.PRODUCT_RATE, DspSeparator(), Presets.BALANCED)
                dsp = r
                if (r.samples.size != s.size) throw IllegalStateException("output ${r.samples.size} samples, input ${s.size}")
                val pk = peak(r.samples)
                if (pk < 0.005f) throw IllegalStateException("output is silent")
                "chunks ${r.chunks}, gain ${fmt(r.appliedGainDb)} dB, peak ${fmt(pk.toDouble())}"
            }
            // 3: write the output and read it back
            if (!dspOk) {
                skip(3, "DSP clean failed")
            } else step(3) {
                val r = dsp ?: throw IllegalStateException("no DSP result")
                Wav.writeMono16(out, r.samples, Engine.PRODUCT_RATE)
                val expectBytes = 44L + r.samples.size * 2L
                if (out.length() != expectBytes) throw IllegalStateException("file is ${out.length()} bytes, expected $expectBytes")
                val (rate, back) = Wav.readMono(out.readBytes())
                if (rate != Engine.PRODUCT_RATE) throw IllegalStateException("read back $rate Hz")
                if (back.size != r.samples.size) throw IllegalStateException("read back ${back.size} samples, expected ${r.samples.size}")
                "wrote ${out.length()} bytes, read back ${back.size} frames at 48 kHz"
            }

            // htdemucs steps (skipped for model=dsp)
            if (model != "dsp") {
                val copyOk = step(4) {
                    val t0 = SystemClock.elapsedRealtime()
                    val existed = EngineCore.modelFile(app).length() == EngineCore.MODEL_BYTES
                    val f = EngineCore.modelFile(app)
                    if (f.length() != EngineCore.MODEL_BYTES) {
                        throw IllegalStateException("model file is ${f.length()} bytes, expected ${EngineCore.MODEL_BYTES}")
                    }
                    val what = if (existed) "already in private storage" else "copied from assets in ${SystemClock.elapsedRealtime() - t0} ms"
                    "${f.length() / 1048576} MB, $what"
                }
                val sessionOk = if (!copyOk) { skip(5, "model file not ready"); false } else step(5) {
                    htdemucs = OnnxHtdemucsSeparator(EngineCore.modelFile(app).absolutePath)
                    "ONNX session opened"
                }
                if (!sessionOk) {
                    skip(6, "no htdemucs session")
                } else if (!decodeOk) {
                    skip(6, "decode step failed")
                } else step(6) {
                    val s = decoded ?: throw IllegalStateException("no decoded samples")
                    val sep = htdemucs ?: throw IllegalStateException("no htdemucs session")
                    val r = Engine.processChain(s, Engine.PRODUCT_RATE, sep, Presets.BALANCED)
                    if (r.samples.size != s.size) throw IllegalStateException("output ${r.samples.size} samples, input ${s.size}")
                    val pk = peak(r.samples)
                    if (pk < 0.005f) throw IllegalStateException("output is silent")
                    val secs = (SystemClock.elapsedRealtime() - startedAt) / 1000.0
                    "chunks ${r.chunks}, gain ${fmt(r.appliedGainDb)} dB, peak ${fmt(pk.toDouble())}, test time so far ${fmt(secs)} s"
                }
            }
        } catch (t: Throwable) {
            logLine("SELF-TEST CRASHED — ${t.javaClass.simpleName}: ${t.message}")
            t.stackTrace.take(6).forEach { logLine("        at $it") }
        } finally {
            try { htdemucs?.close() } catch (_: Exception) {}
            try { clip.delete() } catch (_: Exception) {}
            try { out.delete() } catch (_: Exception) {}
            finish(app)
        }
    }

    private fun finish(app: Context) {
        val allPass = synchronized(lock) {
            running = false
            finished = true
            finishedAt = SystemClock.elapsedRealtime()
            val ok = steps.isNotEmpty() && steps.none { it.status != "pass" }
            passed = ok
            summary = if (ok) "SELF-TEST PASSED" else "SELF-TEST FAILED"
            ok
        }
        logLine("----")
        logLine("$summary in ${fmt(elapsed())} s (model mode $model)")
        if (!allPass) {
            logLine("failed or skipped: " + synchronized(lock) {
                steps.filter { it.status != "pass" }.joinToString("; ") { "${it.name} [${it.status}] ${it.detail}" }
            })
        }
        try {
            val text = logText()
            File(app.filesDir, LOG_NAME).writeText(text)
            File(app.cacheDir, LOG_NAME).writeText(text)
        } catch (_: Exception) {}
    }

    // ------------------------------------------------------------------ JS / sharing

    fun logText(): String = synchronized(lock) { log.toString() }

    fun snapshot(): JSObject {
        synchronized(lock) {
            val o = JSObject()
            val end = if (running) SystemClock.elapsedRealtime() else finishedAt
            o.put("running", running)
            o.put("finished", finished)
            o.put("passed", passed ?: JSONObject.NULL)
            o.put("model", model)
            o.put("elapsed_s", if (startedAt == 0L) 0.0 else Math.round((end - startedAt) / 100.0) / 10.0)
            o.put("summary", summary)
            o.put("log_available", log.isNotEmpty())
            val arr = JSArray()
            for (s in steps) {
                arr.put(JSObject().apply {
                    put("name", s.name)
                    put("status", s.status)
                    put("ms", s.ms)
                    put("detail", s.detail)
                })
            }
            o.put("steps", arr)
            return o
        }
    }

    fun shareLog(context: Context) {
        val app = context.applicationContext
        val text = logText()
        if (text.isBlank()) throw IllegalStateException("Run the self-test first. There is no log yet.")
        val file = File(app.cacheDir, LOG_NAME)
        file.writeText(text)
        val uri = FileProvider.getUriForFile(app, app.packageName + ".fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "VoiceIso self-test log")
            putExtra(Intent.EXTRA_TEXT, text.take(60_000))
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val chooser = Intent.createChooser(intent, "Share self-test log").apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        app.startActivity(chooser)
    }
}
