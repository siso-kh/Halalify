package com.voiceiso.app.engine

import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.StandardCopyOption

class WavException(message: String) : Exception(message)

/**
 * WAV decode (PCM 8/16/24/32-bit, 32-bit float, WAVE_FORMAT_EXTENSIBLE) to mono float32, and
 * atomic 16-bit mono WAV encode — the same 16-bit mono 48 kHz output the Python engine writes.
 */
object Wav {
    fun isWav(bytes: ByteArray): Boolean =
        bytes.size >= 12 &&
            bytes[0] == 'R'.code.toByte() && bytes[1] == 'I'.code.toByte() &&
            bytes[2] == 'F'.code.toByte() && bytes[3] == 'F'.code.toByte() &&
            bytes[8] == 'W'.code.toByte() && bytes[9] == 'A'.code.toByte() &&
            bytes[10] == 'V'.code.toByte() && bytes[11] == 'E'.code.toByte()

    private class Format(
        var tag: Int = 0,
        var channels: Int = 0,
        var sampleRate: Int = 0,
        var bits: Int = 0,
    )

    /** Returns (sampleRate, mono samples); multi-channel input is averaged to mono. */
    fun readMono(bytes: ByteArray): Pair<Int, FloatArray> {
        if (!isWav(bytes)) throw WavException("This is not a WAV file.")
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val fmt = Format()
        var dataOffset = -1
        var dataSize = 0
        var pos = 12
        while (pos + 8 <= bytes.size) {
            val id = String(bytes, pos, 4, Charsets.US_ASCII)
            val size = buf.getInt(pos + 4)
            if (size < 0) break
            val body = pos + 8
            when (id) {
                "fmt " -> {
                    if (size < 16 || body + 16 > bytes.size) throw WavException("This WAV file has a broken fmt chunk.")
                    var tag = buf.getShort(body).toInt() and 0xFFFF
                    fmt.channels = buf.getShort(body + 2).toInt() and 0xFFFF
                    fmt.sampleRate = buf.getInt(body + 4)
                    fmt.bits = buf.getShort(body + 14).toInt() and 0xFFFF
                    if (tag == 0xFFFE) {
                        if (size < 40 || body + 26 > bytes.size) throw WavException("This WAV file has a broken extensible header.")
                        tag = buf.getShort(body + 24).toInt() and 0xFFFF
                    }
                    fmt.tag = tag
                }
                "data" -> {
                    dataOffset = body
                    dataSize = minOf(size, bytes.size - body)
                }
            }
            pos = body + size + (size and 1)
        }
        if (fmt.channels <= 0 || fmt.sampleRate <= 0 || fmt.bits <= 0) throw WavException("This WAV file has no format header.")
        if (dataOffset < 0) throw WavException("This WAV file has no audio data.")
        val isFloat = fmt.tag == 3
        val isPcm = fmt.tag == 1
        if (!isPcm && !isFloat) throw WavException("This WAV file uses a codec the app cannot read (format ${fmt.tag}).")
        val bytesPer = fmt.bits / 8
        if ((isPcm && fmt.bits !in intArrayOf(8, 16, 24, 32)) || (isFloat && fmt.bits != 32)) {
            throw WavException("This WAV file uses ${fmt.bits}-bit samples, which the app cannot read.")
        }
        val frameBytes = bytesPer * fmt.channels
        val frames = dataSize / frameBytes
        if (frames <= 0) throw WavException("This WAV file has no audio samples.")
        val out = FloatArray(frames)
        val invChannels = 1f / fmt.channels
        var p = dataOffset
        for (i in 0 until frames) {
            var sum = 0f
            for (c in 0 until fmt.channels) {
                sum += when {
                    isFloat -> Float.fromBits(buf.getInt(p))
                    fmt.bits == 8 -> ((buf.get(p).toInt() and 0xFF) - 128) / 128f
                    fmt.bits == 16 -> buf.getShort(p) / 32768f
                    fmt.bits == 24 -> {
                        val v = (buf.get(p).toInt() and 0xFF) or
                            ((buf.get(p + 1).toInt() and 0xFF) shl 8) or
                            (buf.get(p + 2).toInt() shl 16) // sign-extended by the top byte
                        v / 8388608f
                    }
                    else -> buf.getInt(p) / 2147483648f
                }
                p += bytesPer
            }
            out[i] = sum * invChannels
        }
        return Pair(fmt.sampleRate, out)
    }

    /** Write 16-bit mono PCM WAV atomically: `<name>.part` first, then rename into place. */
    fun writeMono16(target: File, samples: FloatArray, sampleRate: Int) {
        target.parentFile?.mkdirs()
        val part = File(target.parentFile, target.name + ".part")
        try {
            BufferedOutputStream(FileOutputStream(part), 1 shl 16).use { out ->
                val dataBytes = samples.size * 2
                val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
                header.put("RIFF".toByteArray(Charsets.US_ASCII))
                header.putInt(36 + dataBytes)
                header.put("WAVE".toByteArray(Charsets.US_ASCII))
                header.put("fmt ".toByteArray(Charsets.US_ASCII))
                header.putInt(16)
                header.putShort(1)
                header.putShort(1)
                header.putInt(sampleRate)
                header.putInt(sampleRate * 2)
                header.putShort(2)
                header.putShort(16)
                header.put("data".toByteArray(Charsets.US_ASCII))
                header.putInt(dataBytes)
                out.write(header.array())
                val buf = ByteArray(8192)
                var bi = 0
                for (s in samples) {
                    val clamped = if (s > 1f) 1f else if (s < -1f) -1f else s
                    val v = Math.round(clamped * 32767f)
                    buf[bi++] = (v and 0xFF).toByte()
                    buf[bi++] = ((v shr 8) and 0xFF).toByte()
                    if (bi == buf.size) {
                        out.write(buf)
                        bi = 0
                    }
                }
                if (bi > 0) out.write(buf, 0, bi)
            }
            try {
                Files.move(part.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
            } catch (_: Exception) {
                Files.move(part.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING)
            }
        } finally {
            if (part.exists()) part.delete()
        }
    }
}
