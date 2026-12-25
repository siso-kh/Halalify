package com.voiceiso.app

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.SystemClock
import android.provider.MediaStore
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.getcapacitor.JSObject
import com.voiceiso.app.engine.CancelledException
import com.voiceiso.app.engine.DspSeparator
import com.voiceiso.app.engine.Engine
import com.voiceiso.app.engine.OnnxHtdemucsSeparator
import com.voiceiso.app.engine.Preset
import com.voiceiso.app.engine.Presets
import com.voiceiso.app.engine.Separator
import com.voiceiso.app.engine.Wav
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * EngineCore — the on-device engine state shared by the plugin and EngineService.
 *
 * It lives in the app process, not in the WebView: a job keeps running after the activity
 * is closed or swiped away. EngineService holds the process in the foreground and shows one
 * progress notification per job. All processing runs on this device; there is no network code.
 */
object EngineCore {
    const val MODEL_ASSET = "models/htdemucs_fp16.onnx"
    const val MODEL_BYTES = 165_612_636L
    const val MAX_FILE_BYTES = 60L * 1024 * 1024
    const val MIN_FREE_MARGIN = 64L * 1024 * 1024
    const val PRODUCT_RATE = 48_000
    const val DSP_NAME = "DSP spectral gate (C0)"
    const val HTDEMUCS_NAME = "Demucs v4 htdemucs, vocals stem (C1)"
    const val CHANNEL_ID = "voiceiso_jobs"

    class Job(
        val id: String,
        val sourceName: String,
        val preset: String,
        val model: String,
        val format: String,
        val inputFile: File,
        val outputFile: File,
        val outputName: String,
        val trimStart: Double?,
        val trimEnd: Double?,
        val notifId: Int,
        val createdAt: Long = System.currentTimeMillis(),
    ) {
        @Volatile var state: String = "queued"
        @Volatile var stage: String = "waiting for the engine"
        @Volatile var percent: Double = 0.0
        @Volatile var processedS: Double = 0.0
        @Volatile var durationS: Double = 0.0
        @Volatile var message: String? = null
        @Volatile var chunks: Int = 0
        @Volatile var rtf: Double = 0.0
        @Volatile var elapsedS: Double = 0.0
        @Volatile var outputBytes: Long = 0
        @Volatile var appliedGainDb: Double = 0.0
        @Volatile var deleted: Boolean = false
        // Notification throttle (worker thread only).
        @Volatile var lastPct: Int = -1
        @Volatile var lastState: String = ""
        @Volatile var lastNotifyAt: Long = 0L
    }

    @Volatile private var appRef: Context? = null
    private val uploads = ConcurrentHashMap<String, File>()
    private val jobs = ConcurrentHashMap<String, Job>()
    private val cancelledIds = ConcurrentHashMap.newKeySet<String>()
    @Volatile private var worker: ExecutorService = newWorker()
    @Volatile var activeJob: Job? = null
        private set
    private val sessionLock = Any()
    private var session: OnnxHtdemucsSeparator? = null
    private val notifSeq = AtomicInteger(2000)

    private fun appContext(): Context =
        appRef ?: throw IllegalStateException("The engine is not ready.")

    fun init(context: Context) {
        val c = context.applicationContext
        if (appRef == null) {
            appRef = c
            cleanupOldUploads(c)
        }
        createChannel(c)
    }

    private fun newWorker(): ExecutorService =
        Executors.newSingleThreadExecutor { r -> Thread(r, "voiceiso-worker").apply { isDaemon = true } }

    private fun newId(): String = UUID.randomUUID().toString().replace("-", "").substring(0, 12)

    // ------------------------------------------------------------------ uploads

    /** Create an empty upload slot; the picker or uploadChunk fills the part file. */
    fun createUploadPart(): Pair<String, File> {
        val id = newId()
        val dir = File(appContext().cacheDir, "uploads").apply { mkdirs() }
        val f = File(dir, "$id.part")
        uploads[id] = f
        return Pair(id, f)
    }

    fun uploadFile(id: String): File? = uploads[id]?.takeIf { it.isFile }

    fun dropUpload(id: String) {
        uploads.remove(id)?.delete()
    }

    /** Upload parts are copies kept in cache so one picked file can start several runs. */
    private fun cleanupOldUploads(c: Context) {
        try {
            val cutoff = System.currentTimeMillis() - 24L * 3600_000L
            File(c.cacheDir, "uploads").listFiles()?.forEach { f ->
                if (f.lastModified() < cutoff) f.delete()
            }
        } catch (_: Exception) {}
    }

    // ------------------------------------------------------------------ models

    fun assetExists(path: String): Boolean = try {
        val c = appRef ?: return false
        c.assets.open(path).close()
        true
    } catch (_: Exception) {
        false
    }

    fun modelFile(): File = modelFile(appContext())

    fun modelFile(c: Context): File {
        val target = File(File(c.filesDir, "models"), "htdemucs_fp16.onnx")
        if (target.isFile && target.length() == MODEL_BYTES) return target
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile, target.name + ".part")
        c.assets.open(MODEL_ASSET).use { input ->
            FileOutputStream(tmp).use { out -> input.copyTo(out, 1 shl 20) }
        }
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        return target
    }

    @Synchronized
    private fun ensureSession(): OnnxHtdemucsSeparator {
        session?.let { return it }
        val s = OnnxHtdemucsSeparator(modelFile().absolutePath)
        session = s
        return s
    }

    // ------------------------------------------------------------------ jobs

    private fun safeOutputName(sourceName: String): String {
        val base = sourceName.substringBeforeLast('.', "audio")
            .replace(Regex("[^A-Za-z0-9._ -]"), "_")
            .trim()
            .ifEmpty { "audio" }
            .take(80)
        return "${base}_clean.wav"
    }

    fun getJob(id: String): Job? = jobs[id]

    /** Copy the uploaded file into a new job directory; the upload stays usable for more runs. */
    fun createJob(
        uploadId: String,
        fileName: String,
        preset: String,
        model: String,
        trimStart: Double?,
        trimEnd: Double?,
    ): Job {
        val source = uploadFile(uploadId)
            ?: throw IllegalStateException("The chosen file is no longer here. Choose the file again.")
        val id = newId()
        val jobDir = File(File(appContext().filesDir, "jobs"), id).apply { mkdirs() }
        val ext = fileName.substringAfterLast('.', "").lowercase().filter { it.isLetterOrDigit() }.take(5).ifEmpty { "bin" }
        val input = File(jobDir, "input.$ext")
        try {
            source.copyTo(input, overwrite = true)
        } catch (e: Exception) {
            throw IllegalStateException("Could not prepare the file for processing.")
        }
        val output = File(jobDir, "output.wav")
        val job = Job(
            id, fileName, preset, model, "wav", input, output,
            safeOutputName(fileName), trimStart, trimEnd, notifSeq.incrementAndGet(),
        )
        jobs[id] = job
        return job
    }

    /** Queue a job on the single worker, post its notification and keep the service alive. */
    fun submit(job: Job) {
        job.state = "queued"
        job.stage = "waiting for the engine"
        notifyJob(job, force = true)
        if (EngineService.instance == null) EngineService.ensureRunning(appContext())
        synchronized(this) {
            try {
                if (worker.isShutdown) worker = newWorker()
                worker.execute { runJob(job) }
            } catch (e: Exception) {
                job.message = "The engine could not start (${e.javaClass.simpleName}). Tap Clean this file again."
                job.state = "error"
                job.stage = "failed"
                notifyJob(job, force = true)
                EngineService.instance?.stopIfIdle()
            }
        }
    }

    private fun isCancelled(job: Job): Boolean = cancelledIds.contains(job.id)

    private fun cleanupOutput(job: Job) {
        try { job.outputFile.delete() } catch (_: Exception) {}
        try { File(job.outputFile.parentFile, job.outputFile.name + ".part").delete() } catch (_: Exception) {}
    }

    private fun runJob(job: Job) {
        if (isCancelled(job)) {
            job.state = "error"
            job.stage = "cancelled"
            job.message = "cancelled by user"
            cancelledIds.remove(job.id)
            notifyJob(job, force = true)
            return
        }
        val started = System.currentTimeMillis()
        activeJob = job
        EngineService.instance?.promote(job)
        job.stage = "reading file"
        job.state = "running"
        job.percent = 0.0
        notifyJob(job, force = true)
        try {
            val free = job.inputFile.parentFile?.usableSpace ?: Long.MAX_VALUE
            if (free < job.inputFile.length() * 2 + MIN_FREE_MARGIN) {
                throw IllegalStateException("Not enough free storage. Free some space and try again.")
            }
            var samples = AudioDecoder.decodeToMono48k(job.inputFile) { isCancelled(job) }
            val totalS = samples.size.toDouble() / PRODUCT_RATE
            val startS = (job.trimStart ?: 0.0).coerceIn(0.0, totalS)
            val endS = (job.trimEnd ?: totalS).coerceIn(startS, totalS)
            if (startS > 0.0 || endS < totalS) {
                val s = Math.round(startS * PRODUCT_RATE).toInt().coerceIn(0, samples.size)
                val e = Math.round(endS * PRODUCT_RATE).toInt().coerceIn(s, samples.size)
                if (e - s < PRODUCT_RATE / 10) throw IllegalStateException("The trim is shorter than 0.1 seconds.")
                samples = samples.copyOfRange(s, e)
            }
            if (samples.isEmpty()) throw IllegalStateException("This file has no audio samples.")
            job.durationS = samples.size.toDouble() / PRODUCT_RATE
            val preset: Preset = Presets.byName(job.preset)
            if (job.model != "dsp-baseline") {
                job.stage = "loading model"
                notifyJob(job, force = true)
            }
            val separator: Separator = if (job.model == "dsp-baseline") DspSeparator() else ensureSession()
            if (isCancelled(job)) throw CancelledException()
            job.stage = "separating"
            notifyJob(job, force = true)
            val result = Engine.processChain(
                original = samples,
                sampleRate = PRODUCT_RATE,
                separator = separator,
                preset = preset,
                onProgress = { frac ->
                    job.percent = (frac * 100.0).coerceIn(0.0, 99.0)
                    job.processedS = frac * job.durationS
                    notifyJob(job)
                },
                isCancelled = { isCancelled(job) },
            )
            job.chunks = result.chunks
            job.appliedGainDb = result.appliedGainDb
            if (isCancelled(job)) throw CancelledException()
            job.stage = "writing output"
            notifyJob(job, force = true)
            Wav.writeMono16(job.outputFile, result.samples, PRODUCT_RATE)
            job.outputBytes = job.outputFile.length()
            job.elapsedS = (System.currentTimeMillis() - started) / 1000.0
            job.rtf = job.elapsedS / maxOf(0.001, job.durationS)
            job.percent = 100.0
            job.processedS = job.durationS
            job.stage = "done"
            job.state = "done"
        } catch (_: CancelledException) {
            cleanupOutput(job)
            job.message = "cancelled by user"
            job.stage = "cancelled"
            job.state = "error"
        } catch (e: DecodeException) {
            cleanupOutput(job)
            job.message = e.message ?: "Could not read this file."
            job.stage = "failed"
            job.state = "error"
        } catch (_: OutOfMemoryError) {
            cleanupOutput(job)
            job.message = "The device ran out of memory on this file. Try a shorter clip."
            job.stage = "failed"
            job.state = "error"
        } catch (e: Exception) {
            cleanupOutput(job)
            job.message = e.message ?: "The run failed."
            job.stage = "failed"
            job.state = "error"
        } finally {
            // Keep the input file while the job is done so Original can play; drop it otherwise.
            if (job.state != "done") {
                try { job.inputFile.delete() } catch (_: Exception) {}
            }
            cancelledIds.remove(job.id)
            if (activeJob === job) activeJob = null
            notifyJob(job, force = true)
            val next = currentForegroundJob()
            if (next != null) EngineService.instance?.promote(next)
            else EngineService.instance?.stopIfIdle()
        }
    }

    fun cancel(id: String): Boolean {
        val job = jobs[id] ?: return false
        cancelledIds.add(id)
        if (job.state == "queued") {
            job.state = "error"
            job.stage = "cancelled"
            job.message = "cancelled by user"
            notifyJob(job, force = true)
            EngineService.instance?.stopIfIdle()
        }
        return true
    }

    fun delete(id: String): Boolean {
        val job = jobs.remove(id)
        if (job != null) job.deleted = true
        cancelledIds.add(id)
        if (job != null) {
            try { job.outputFile.parentFile?.deleteRecursively() } catch (_: Exception) {}
            cancelNotification(job.notifId)
        }
        return job != null
    }

    private fun hasActiveJobs(): Boolean =
        jobs.values.any { it.state == "queued" || it.state == "running" }

    /** The job the service should hold in the foreground: the running job, else the first queued one. */
    fun currentForegroundJob(): Job? {
        activeJob?.let { return it }
        return jobs.values.firstOrNull { it.state == "queued" || it.state == "running" }
    }

    // Same field names and state values as webapp/server.py Job.snapshot().
    // input_url and output_url are absolute file paths; api-native.js turns them into WebView URLs.
    fun snapshot(job: Job): JSObject {
        val o = JSObject()
        val active = job.state == "queued" || job.state == "running"
        val elapsed = if (active) (System.currentTimeMillis() - job.createdAt) / 1000.0 else 0.0
        val ahead = if (job.state == "queued") activeJob?.takeIf { it.id != job.id } else null
        o.put("id", job.id)
        o.put("state", job.state)
        o.put("stage", job.stage)
        o.put("waiting_for", ahead?.sourceName ?: JSONObject.NULL)
        o.put("percent", Math.round(job.percent * 10.0) / 10.0)
        o.put("processed_s", Math.round(job.processedS * 100.0) / 100.0)
        o.put("duration_s", job.durationS)
        o.put("preset", job.preset)
        o.put("model", job.model)
        o.put("source_name", job.sourceName)
        o.put("has_video", false)
        o.put("message", when (job.state) {
            "error" -> job.message ?: ""
            "done" -> "done"
            "running" -> "cleaning"
            else -> ""
        })
        o.put("detail", "")
        o.put("elapsed_s", Math.round(elapsed * 10.0) / 10.0)
        o.put("input_url", job.inputFile.absolutePath)
        o.put("output_url", job.outputFile.absolutePath)
        o.put("output_name", job.outputName)
        o.put("output_bytes", if (job.state == "done") job.outputBytes else JSONObject.NULL)
        val sum = JSObject()
        if (job.state == "done") {
            sum.put("preset", job.preset)
            sum.put("preset_version", Presets.VERSION)
            sum.put("model", job.model)
            sum.put("chunks", job.chunks)
            sum.put("duration_s", job.durationS)
            sum.put("elapsed_s", Math.round(job.elapsedS * 10.0) / 10.0)
            sum.put("rtf", job.rtf)
        }
        o.put("summary", sum)
        return o
    }

    // ------------------------------------------------------------------ notifications

    fun createChannel(c: Context) {
        try {
            val nm = c.getSystemService(NotificationManager::class.java) ?: return
            if (nm.getNotificationChannel(CHANNEL_ID) != null) return
            val ch = NotificationChannel(CHANNEL_ID, "Cleaning progress", NotificationManager.IMPORTANCE_LOW)
            ch.description = "Progress for each audio file cleaned on this device"
            ch.setShowBadge(false)
            ch.enableVibration(false)
            ch.enableLights(false)
            ch.setSound(null, null)
            nm.createNotificationChannel(ch)
        } catch (_: Exception) {}
    }

    private fun canNotify(c: Context): Boolean =
        Build.VERSION.SDK_INT < 33 ||
            ContextCompat.checkSelfPermission(c, Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED

    private fun cancelNotification(id: Int) {
        try {
            appRef?.getSystemService(NotificationManager::class.java)?.cancel(id)
        } catch (_: Exception) {}
    }

    fun buildNotification(c: Context, job: Job): Notification {
        val active = job.state == "queued" || job.state == "running"
        val pct = job.percent.toInt().coerceIn(0, 100)
        val text = when (job.state) {
            "queued" -> "Queued — waiting for the engine"
            "running" -> if (pct == 0) "${job.stage}…" else "${job.stage} — $pct%"
            "done" -> "Done — cleaned audio is ready"
            else -> "Stopped — ${job.message ?: "unknown error"}"
        }
        val open = Intent(c, MainActivity::class.java).apply {
            action = Intent.ACTION_VIEW
            data = Uri.parse("voiceiso://job/${job.id}")
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val pi = PendingIntent.getActivity(
            c, job.notifId, open,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val b = NotificationCompat.Builder(c, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_voiceiso)
            .setContentTitle(job.sourceName)
            .setContentText(text)
            .setContentIntent(pi)
            .setOngoing(active)
            .setAutoCancel(!active)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setShowWhen(false)
            .setCategory(Notification.CATEGORY_PROGRESS)
        if (active) b.setProgress(100, pct, job.state == "queued") else b.setProgress(0, 0, false)
        return b.build()
    }

    fun buildIdleNotification(c: Context): Notification =
        NotificationCompat.Builder(c, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_stat_voiceiso)
            .setContentTitle("Voice Isolator")
            .setContentText("Finishing…")
            .setOngoing(true)
            .setSilent(true)
            .build()

    /** Post or update the per-job notification; throttled to about two updates a second. */
    private fun notifyJob(job: Job, force: Boolean = false) {
        if (job.deleted) {
            cancelNotification(job.notifId)
            return
        }
        val pct = job.percent.toInt().coerceIn(0, 100)
        val now = SystemClock.elapsedRealtime()
        if (!force) {
            if (pct == job.lastPct && job.state == job.lastState) return
            if (now - job.lastNotifyAt < 450L) return
        }
        job.lastPct = pct
        job.lastState = job.state
        job.lastNotifyAt = now
        val c = appRef ?: return
        try {
            if (canNotify(c)) {
                c.getSystemService(NotificationManager::class.java)?.notify(job.notifId, buildNotification(c, job))
            }
        } catch (_: Exception) {}
        if (activeJob === job) EngineService.instance?.promote(job)
    }

    // ------------------------------------------------------------------ output

    private fun saveToDownloads(source: File, displayName: String, mime: String, kind: String): String {
        val c = appContext()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val collection: Uri
            val relative: String
            if (kind == "zip") {
                collection = MediaStore.Downloads.EXTERNAL_CONTENT_URI
                relative = Environment.DIRECTORY_DOWNLOADS + "/VoiceIso"
            } else {
                collection = MediaStore.Audio.Media.EXTERNAL_CONTENT_URI
                relative = Environment.DIRECTORY_MUSIC + "/VoiceIso"
            }
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, displayName)
                put(MediaStore.MediaColumns.MIME_TYPE, mime)
                put(MediaStore.MediaColumns.RELATIVE_PATH, relative)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val resolver = c.contentResolver
            val uri = resolver.insert(collection, values) ?: throw IllegalStateException("Could not create the output file.")
            try {
                resolver.openOutputStream(uri)?.use { out ->
                    source.inputStream().use { input -> input.copyTo(out, 1 shl 20) }
                } ?: throw IllegalStateException("Could not write the output file.")
                val done = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
                resolver.update(uri, done, null, null)
            } catch (e: Exception) {
                try { resolver.delete(uri, null, null) } catch (_: Exception) {}
                throw e
            }
            return "$relative/$displayName"
        }
        // Android 8/9: app-specific external folder, no storage permission needed.
        val dir = File(c.getExternalFilesDir(Environment.DIRECTORY_MUSIC), "VoiceIso").apply { mkdirs() }
        val target = File(dir, displayName)
        source.inputStream().use { input -> target.outputStream().use { out -> input.copyTo(out, 1 shl 20) } }
        return target.absolutePath
    }

    fun saveOutput(id: String): String {
        val job = jobs[id] ?: throw IllegalStateException("The result is not ready yet.")
        if (job.state != "done" || !job.outputFile.isFile) throw IllegalStateException("The result is not ready yet.")
        return saveToDownloads(job.outputFile, job.outputName, "audio/wav", "audio")
    }

    fun shareOutput(id: String) {
        val c = appContext()
        val job = jobs[id]
        if (job == null || !job.outputFile.isFile) throw IllegalStateException("The result is not ready yet.")
        val uri = FileProvider.getUriForFile(c, c.packageName + ".fileprovider", job.outputFile)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "audio/wav"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val chooser = Intent.createChooser(intent, "Share cleaned audio").apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        c.startActivity(chooser)
    }

    fun saveZip(jobIds: List<String>): String {
        val c = appContext()
        val zipFile = File(File(c.cacheDir, "zips").apply { mkdirs() }, "batch-cleaned.zip")
        ZipOutputStream(BufferedOutputStream(FileOutputStream(zipFile))).use { zos ->
            for (jid in jobIds) {
                val job = jobs[jid] ?: continue
                if (job.state != "done" || !job.outputFile.isFile) continue
                zos.putNextEntry(ZipEntry(job.outputName))
                job.outputFile.inputStream().use { it.copyTo(zos, 1 shl 16) }
                zos.closeEntry()
            }
        }
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        return saveToDownloads(zipFile, "voiceiso-batch-$stamp.zip", "application/zip", "zip")
    }

    /** Write upload bytes at an offset (JS chunk upload fallback). */
    fun writeUploadChunk(file: File, offset: Long, bytes: ByteArray) {
        RandomAccessFile(file, "rw").use { raf ->
            raf.seek(offset)
            raf.write(bytes)
        }
    }
}
