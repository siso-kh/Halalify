package com.voiceiso.app

import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import com.voiceiso.app.engine.CancelledException
import com.voiceiso.app.engine.Resampler
import com.voiceiso.app.engine.Wav
import com.voiceiso.app.engine.WavException
import java.io.File
import java.nio.ByteOrder

class DecodeException(message: String) : Exception(message)

/**
 * Decode a picked file to mono float32 at 48 kHz (the product rate):
 *  - WAV: own reader (PCM 8/16/24/32, float32, extensible), then band-limited resample.
 *  - everything else the device knows (MP3, M4A/AAC, OGG, FLAC, MP4/MOV/WEBM audio):
 *    MediaExtractor + MediaCodec, downmix to mono, then resample.
 */
object AudioDecoder {
    const val PRODUCT_RATE = 48_000
    private const val MAX_DECODED_SECONDS = 30 * 60

    fun decodeToMono48k(file: File, isCancelled: () -> Boolean = { false }): FloatArray {
        val header = ByteArray(minOf(12L, file.length()).toInt())
        file.inputStream().use { it.read(header) }
        if (Wav.isWav(header)) {
            val bytes = file.readBytes()
            val (rate, mono) = try {
                Wav.readMono(bytes)
            } catch (e: WavException) {
                throw DecodeException(e.message ?: "Could not read this WAV file.")
            }
            if (isCancelled()) throw CancelledException()
            return Resampler.resample(mono, rate, PRODUCT_RATE)
        }
        val (rate, mono) = decodeWithMediaCodec(file, isCancelled)
        if (isCancelled()) throw CancelledException()
        return Resampler.resample(mono, rate, PRODUCT_RATE)
    }

    private fun decodeWithMediaCodec(file: File, isCancelled: () -> Boolean): Pair<Int, FloatArray> {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            try {
                extractor.setDataSource(file.absolutePath)
            } catch (_: Exception) {
                throw DecodeException("This file type is not supported. Try MP3, WAV, M4A, FLAC, OGG, MP4, MOV or WEBM.")
            }
            var track = -1
            var format: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val f = extractor.getTrackFormat(i)
                val mime = f.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    track = i
                    format = f
                    break
                }
            }
            if (track < 0 || format == null) throw DecodeException("This file has no audio track the app can read.")
            extractor.selectTrack(track)
            val mime = format.getString(MediaFormat.KEY_MIME)!!
            val sourceRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE).let { if (it > 0) it else PRODUCT_RATE }
            var outChannels = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
            var pcmEncoding = AudioFormat.ENCODING_PCM_16BIT

            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(format, null, null, 0)
            codec.start()

            val info = MediaCodec.BufferInfo()
            val pieces = ArrayList<FloatArray>()
            var totalSamples = 0
            var inputDone = false
            var outputDone = false
            var idleLoops = 0
            val maxSamples = PRODUCT_RATE * MAX_DECODED_SECONDS

            while (!outputDone) {
                if (isCancelled()) throw CancelledException()
                if (!inputDone) {
                    val inIndex = codec.dequeueInputBuffer(10_000)
                    if (inIndex >= 0) {
                        val buf = codec.getInputBuffer(inIndex)!!
                        val sampleSize = extractor.readSampleData(buf, 0)
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(inIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            codec.queueInputBuffer(inIndex, 0, sampleSize, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }
                val outIndex = codec.dequeueOutputBuffer(info, 10_000)
                if (outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    val of = codec.outputFormat
                    if (of.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                        pcmEncoding = of.getInteger(MediaFormat.KEY_PCM_ENCODING)
                    }
                    if (of.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                        outChannels = of.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
                    }
                    idleLoops = 0
                } else if (outIndex == MediaCodec.INFO_TRY_AGAIN_LATER) {
                    idleLoops++
                    if (idleLoops > 500) throw DecodeException("The device could not decode this file.")
                } else if (outIndex >= 0) {
                    idleLoops = 0
                    val buf = codec.getOutputBuffer(outIndex)
                    if (buf != null && info.size > 0) {
                        buf.position(info.offset)
                        buf.limit(info.offset + info.size)
                        val slice = buf.slice().order(ByteOrder.LITTLE_ENDIAN)
                        val mono: FloatArray
                        if (pcmEncoding == AudioFormat.ENCODING_PCM_FLOAT) {
                            val count = slice.remaining() / 4
                            val frames = count / outChannels
                            mono = FloatArray(frames)
                            for (i in 0 until frames) {
                                var sum = 0f
                                for (c in 0 until outChannels) sum += slice.float
                                mono[i] = sum / outChannels
                            }
                        } else {
                            val count = slice.remaining() / 2
                            val frames = count / outChannels
                            mono = FloatArray(frames)
                            for (i in 0 until frames) {
                                var sum = 0f
                                for (c in 0 until outChannels) sum += slice.short / 32768f
                                mono[i] = sum / outChannels
                            }
                        }
                        if (mono.isNotEmpty()) {
                            pieces.add(mono)
                            totalSamples += mono.size
                            if (totalSamples > maxSamples) throw DecodeException("This file is longer than the app can process (30 minutes).")
                        }
                    }
                    codec.releaseOutputBuffer(outIndex, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
                }
            }

            if (totalSamples == 0) throw DecodeException("This file has no decodable audio.")
            val out = FloatArray(totalSamples)
            var at = 0
            for (piece in pieces) {
                System.arraycopy(piece, 0, out, at, piece.size)
                at += piece.size
            }
            return Pair(sourceRate, out)
        } finally {
            try { codec?.stop() } catch (_: Exception) {}
            try { codec?.release() } catch (_: Exception) {}
            try { extractor.release() } catch (_: Exception) {}
        }
    }
}
