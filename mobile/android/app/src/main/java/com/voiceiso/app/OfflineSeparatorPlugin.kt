package com.voiceiso.app

import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.result.ActivityResult
import com.getcapacitor.JSArray
import com.getcapacitor.JSObject
import com.getcapacitor.Plugin
import com.getcapacitor.PluginCall
import com.getcapacitor.PluginMethod
import com.getcapacitor.annotation.ActivityCallback
import com.getcapacitor.annotation.CapacitorPlugin
import com.voiceiso.app.engine.Presets
import org.json.JSONObject
import java.io.FileOutputStream

/**
 * OfflineSeparator — Capacitor plugin behind webapp/api-native.js.
 * All processing runs on this device; there is no network code in this file.
 * Job state and the worker live in EngineCore, kept alive by EngineService.
 */
@CapacitorPlugin(name = "OfflineSeparator")
class OfflineSeparatorPlugin : Plugin() {

    companion object {
        const val MAX_FILE_BYTES = EngineCore.MAX_FILE_BYTES
    }

    @Volatile private var pendingOpenJob: String? = null
    @Volatile private var pendingShowSelfTest: Boolean = false

    override fun load() {
        EngineCore.init(context)
        // Cold start: read the launch intent here; the bridge also delivers it to handleOnNewIntent.
        try { parseIntent(getActivity()?.intent) } catch (_: Exception) {}
    }

    // Capacitor calls this on launch and for every new intent (adb command, notification tap).
    override fun handleOnNewIntent(intent: Intent?) {
        super.handleOnNewIntent(intent)
        parseIntent(intent)
    }

    private fun parseIntent(intent: Intent?) {
        val i = intent ?: return
        val data = i.data
        val cmd = i.getStringExtra("voiceiso_cmd")
        if (data != null && data.scheme == "voiceiso") {
            when (data.host) {
                "selftest" -> {
                    val model = data.getQueryParameter("model") ?: i.getStringExtra("voiceiso_model") ?: "all"
                    pendingShowSelfTest = true
                    SelfTest.run(model, context)
                }
                "job" -> pendingOpenJob = data.lastPathSegment
            }
        } else if (cmd == "selftest") {
            val model = i.getStringExtra("voiceiso_model") ?: "all"
            pendingShowSelfTest = true
            SelfTest.run(model, context)
        }
    }

    // Capacitor's getLong() accepts only Long, but org.json gives Integer for small
    // numbers from JS. Accept every Number so size/offset/trim values are never lost.
    private fun PluginCall.num(name: String): Double? {
        val data = getData()
        if (data == null || !data.has(name) || data.isNull(name)) return null
        return when (val v = data.opt(name)) {
            is Number -> v.toDouble()
            is String -> v.toDoubleOrNull()
            else -> null
        }
    }

    // ------------------------------------------------------------------ picker

    /**
     * Native file picker (SAF). The chosen file is copied into app cache right away and
     * returned as an uploadId, so the job never depends on the WebView after this call.
     * Result: { files: [{ uploadId, name, size, path }] } (empty when the user cancels).
     */
    @PluginMethod
    fun pickFiles(call: PluginCall) {
        val multiple = call.getBoolean("multiple", false) ?: false
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("audio/*", "video/*"))
            putExtra(Intent.EXTRA_ALLOW_MULTIPLE, multiple)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        try {
            startActivityForResult(call, intent, "pickResult")
        } catch (_: Exception) {
            call.reject("Could not open the file picker.")
        }
    }

    @ActivityCallback
    private fun pickResult(call: PluginCall?, result: ActivityResult) {
        if (call == null) return
        val data = result.data
        val uris = ArrayList<Uri>()
        if (result.resultCode == android.app.Activity.RESULT_OK && data != null) {
            val clip = data.clipData
            if (clip != null) {
                for (i in 0 until clip.itemCount) clip.getItemAt(i)?.uri?.let { uris.add(it) }
            } else {
                data.data?.let { uris.add(it) }
            }
        }
        if (uris.isEmpty()) {
            val ret = JSObject()
            ret.put("files", JSArray())
            call.resolve(ret)
            return
        }
        val app = context.applicationContext
        // Copy off the main thread: a 60 MB file takes a moment from cloud storage.
        Thread({
            try {
                val rows = JSArray()
                for (uri in uris) rows.put(copyPicked(app, uri))
                val ret = JSObject()
                ret.put("files", rows)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject(e.message ?: "Could not read the chosen file.")
            }
        }, "voiceiso-pick").start()
    }

    private fun copyPicked(app: android.content.Context, uri: Uri): JSObject {
        val resolver = app.contentResolver
        var name = "audio"
        var declared = -1L
        try {
            resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)?.use { c ->
                if (c.moveToFirst()) {
                    val ni = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (ni >= 0 && !c.isNull(ni)) {
                        val n = c.getString(ni)?.trim()
                        if (!n.isNullOrEmpty()) name = n
                    }
                    val si = c.getColumnIndex(OpenableColumns.SIZE)
                    if (si >= 0 && !c.isNull(si)) declared = c.getLong(si)
                }
            }
        } catch (_: Exception) {}
        if (declared > MAX_FILE_BYTES) throw IllegalStateException("This file is larger than 60 MB.")
        val (id, part) = EngineCore.createUploadPart()
        var total = 0L
        try {
            val input = resolver.openInputStream(uri) ?: throw IllegalStateException("Could not read the chosen file.")
            input.use { ins ->
                FileOutputStream(part).use { out ->
                    val buf = ByteArray(256 * 1024)
                    while (true) {
                        val n = ins.read(buf)
                        if (n < 0) break
                        total += n
                        if (total > MAX_FILE_BYTES) throw IllegalStateException("This file is larger than 60 MB.")
                        out.write(buf, 0, n)
                    }
                }
            }
        } catch (e: Exception) {
            EngineCore.dropUpload(id)
            throw e
        }
        if (total <= 0L) {
            EngineCore.dropUpload(id)
            throw IllegalStateException("The selected file is empty.")
        }
        val ret = JSObject()
        ret.put("uploadId", id)
        ret.put("name", name)
        ret.put("size", total)
        ret.put("path", part.absolutePath)
        return ret
    }

    // ------------------------------------------------------------------ upload (fallback for JS blobs)

    @PluginMethod
    fun beginUpload(call: PluginCall) {
        val size = call.num("size")?.toLong() ?: 0L
        if (size <= 0L) {
            call.reject("The selected file is empty.")
            return
        }
        if (size > MAX_FILE_BYTES) {
            call.reject("This file is larger than 60 MB.")
            return
        }
        val (id, _) = EngineCore.createUploadPart()
        val ret = JSObject()
        ret.put("uploadId", id)
        call.resolve(ret)
    }

    @PluginMethod
    fun uploadChunk(call: PluginCall) {
        val uploadId = call.getString("uploadId") ?: return call.reject("Missing upload id.")
        val offset = call.num("offset")?.toLong() ?: return call.reject("Missing offset.")
        val data = call.getString("data") ?: return call.reject("Missing data.")
        val file = EngineCore.uploadFile(uploadId) ?: return call.reject("Upload not found.")
        try {
            val bytes = android.util.Base64.decode(data, android.util.Base64.DEFAULT)
            EngineCore.writeUploadChunk(file, offset, bytes)
            val ret = JSObject()
            ret.put("received", offset + bytes.size)
            call.resolve(ret)
        } catch (_: Exception) {
            call.reject("Could not store the file on this device.")
        }
    }

    // ------------------------------------------------------------------ models

    @PluginMethod
    fun getModels(call: PluginCall) {
        val rows = JSArray()
        rows.put(JSObject().apply {
            put("id", "dsp-baseline")
            put("name", EngineCore.DSP_NAME)
            put("kind", "dsp")
            put("version", "1")
            put("available", true)
            put("unavailable_reason", JSONObject.NULL)
            put("license", "redistributable")
            put("weights_bytes", JSONObject.NULL)
        })
        val hasModel = EngineCore.assetExists(EngineCore.MODEL_ASSET)
        rows.put(JSObject().apply {
            put("id", "htdemucs")
            put("name", EngineCore.HTDEMUCS_NAME)
            put("kind", "neural")
            put("version", "4.0.1")
            put("available", hasModel)
            put("unavailable_reason", if (hasModel) JSONObject.NULL else "model is not packed in this build")
            put("license", "research-only")
            put("weights_bytes", EngineCore.MODEL_BYTES)
        })
        val ret = JSObject()
        ret.put("models", rows)
        call.resolve(ret)
    }

    // ------------------------------------------------------------------ jobs

    @PluginMethod
    fun startJob(call: PluginCall) {
        val uploadId = call.getString("uploadId")
        val url = call.getString("url")
        if (uploadId == null) {
            call.reject(
                if (!url.isNullOrBlank()) "Links need a network connection. Choose a file on this device instead."
                else "Choose a file first."
            )
            return
        }
        val fileName = call.getString("fileName") ?: "audio"
        val presetName = call.getString("preset") ?: "balanced"
        val model = call.getString("model") ?: "htdemucs"
        val format = call.getString("format") ?: "wav"
        if (presetName !in Presets.ORDER) {
            call.reject("Unknown sensitivity level: $presetName")
            return
        }
        if (model != "dsp-baseline" && model != "htdemucs") {
            call.reject("This separator is not available in the app.")
            return
        }
        if (format != "wav") {
            call.reject("MP3 output is not available offline yet. Choose WAV.")
            return
        }
        if (model == "htdemucs" && !EngineCore.assetExists(EngineCore.MODEL_ASSET)) {
            call.reject("The htdemucs model is missing from this build.")
            return
        }
        val trimStart = call.num("trimStart")
        val trimEnd = call.num("trimEnd")
        val job = try {
            EngineCore.createJob(uploadId, fileName, presetName, model, trimStart, trimEnd)
        } catch (e: Exception) {
            call.reject(e.message ?: "Could not prepare the file for processing.")
            return
        }
        call.resolve(EngineCore.snapshot(job))
        EngineCore.submit(job)
    }

    @PluginMethod
    fun getJob(call: PluginCall) {
        val id = call.getString("id")
        val job = if (id != null) EngineCore.getJob(id) else null
        if (job == null) {
            call.reject("Job not found.")
            return
        }
        call.resolve(EngineCore.snapshot(job))
    }

    @PluginMethod
    fun cancelJob(call: PluginCall) {
        val id = call.getString("id") ?: return call.reject("Missing job id.")
        EngineCore.cancel(id)
        call.resolve()
    }

    @PluginMethod
    fun deleteJob(call: PluginCall) {
        val id = call.getString("id") ?: return call.reject("Missing job id.")
        EngineCore.delete(id)
        call.resolve()
    }

    // ------------------------------------------------------------------ output

    @PluginMethod
    fun saveOutput(call: PluginCall) {
        val id = call.getString("id") ?: return call.reject("The result is not ready yet.")
        try {
            val ret = JSObject()
            ret.put("path", EngineCore.saveOutput(id))
            call.resolve(ret)
        } catch (e: Exception) {
            call.reject(e.message ?: "Could not save the result.")
        }
    }

    @PluginMethod
    fun shareOutput(call: PluginCall) {
        val id = call.getString("id") ?: return call.reject("The result is not ready yet.")
        try {
            EngineCore.shareOutput(id)
            call.resolve()
        } catch (_: Exception) {
            call.reject("No app on this device can share the file.")
        }
    }

    @PluginMethod
    fun saveZip(call: PluginCall) {
        val arr = call.getArray("jobIds")
        if (arr == null) {
            call.reject("Missing job ids.")
            return
        }
        try {
            val ids = ArrayList<String>()
            for (i in 0 until arr.length()) ids.add(arr.optString(i, ""))
            val ret = JSObject()
            ret.put("path", EngineCore.saveZip(ids))
            call.resolve(ret)
        } catch (e: Exception) {
            call.reject(e.message ?: "Could not save the ZIP.")
        }
    }

    // ------------------------------------------------------------------ self-test / launch command

    @PluginMethod
    fun runSelfTest(call: PluginCall) {
        val model = call.getString("model") ?: "all"
        SelfTest.run(model, context)
        call.resolve(SelfTest.snapshot())
    }

    @PluginMethod
    fun getSelfTest(call: PluginCall) {
        call.resolve(SelfTest.snapshot())
    }

    @PluginMethod
    fun shareSelfTest(call: PluginCall) {
        try {
            SelfTest.shareLog(context)
            call.resolve()
        } catch (e: Exception) {
            call.reject(e.message ?: "Could not share the log.")
        }
    }

    /** Command that launched the app (or the latest intent): open a job, show the self-test. */
    @PluginMethod
    fun getLaunchCommand(call: PluginCall) {
        val o = JSObject()
        val job = pendingOpenJob
        pendingOpenJob = null
        o.put("open_job", job ?: JSONObject.NULL)
        val st = pendingShowSelfTest
        pendingShowSelfTest = false
        o.put("self_test", st)
        call.resolve(o)
    }

    override fun handleOnDestroy() {
        // Jobs keep running in EngineCore + EngineService; the WebView can go away safely.
        super.handleOnDestroy()
    }
}
