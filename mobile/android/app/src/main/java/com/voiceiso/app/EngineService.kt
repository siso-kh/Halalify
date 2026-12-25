package com.voiceiso.app

import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.IBinder
import androidx.core.content.ContextCompat

/**
 * Foreground service that keeps the engine running while the app is closed or in the background.
 * The active job's notification is the foreground notification; other queued jobs each have
 * their own notification with progress. When no job is left the service stops itself and the
 * last "Done" / "Stopped" notification stays in the tray.
 */
class EngineService : Service() {
    companion object {
        private const val IDLE_ID = 1001
        @Volatile var instance: EngineService? = null
            private set

        fun ensureRunning(context: Context) {
            try {
                val app = context.applicationContext
                ContextCompat.startForegroundService(app, Intent(app, EngineService::class.java))
            } catch (_: Exception) {}
        }
    }

    private var foregroundId = 0

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        instance = this
        EngineCore.createChannel(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val job = EngineCore.currentForegroundJob()
        if (job != null) {
            promote(job)
        } else {
            // Started just as the last job ended: still enter foreground, then leave at once.
            try {
                startForeground(IDLE_ID, EngineCore.buildIdleNotification(this))
                stopForeground(STOP_FOREGROUND_REMOVE)
            } catch (_: Exception) {}
            stopSelf()
        }
        return START_NOT_STICKY
    }

    /** Make this job's notification the foreground notification (updates when it changes). */
    fun promote(job: EngineCore.Job) {
        if (foregroundId == job.notifId) return
        try {
            startForeground(job.notifId, EngineCore.buildNotification(this, job))
            foregroundId = job.notifId
        } catch (_: Exception) {}
    }

    /** Stop the service when no job is queued or running; leave the final notifications in place. */
    fun stopIfIdle() {
        if (EngineCore.currentForegroundJob() != null) return
        try {
            if (foregroundId != 0) stopForeground(STOP_FOREGROUND_DETACH)
        } catch (_: Exception) {}
        foregroundId = 0
        stopSelf()
    }

    override fun onDestroy() {
        if (instance === this) instance = null
        super.onDestroy()
    }
}
