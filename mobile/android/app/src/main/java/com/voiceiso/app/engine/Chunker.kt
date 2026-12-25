package com.voiceiso.app.engine

/** Port of voiceiso/audio/chunker.py: the 10 s / 1 s file walk and the cross-fade stitcher. */
class StreamChunker(
    sampleRate: Int = 48_000,
    chunkMs: Double = 10_000.0,
    overlapMs: Double = 1_000.0,
) {
    val frame: Int = maxOf(1, Math.round(sampleRate * chunkMs / 1000.0).toInt())
    val overlap: Int = maxOf(1, Math.round(sampleRate * overlapMs / 1000.0).toInt())
    val hop: Int = frame - overlap

    private var buf = FloatArray(0)
    private var size = 0
    private var base = 0
    private var emittedEnd = 0

    private fun append(block: FloatArray) {
        if (block.isEmpty()) return
        if (size + block.size > buf.size) {
            buf = buf.copyOf(maxOf(buf.size * 2, size + block.size))
        }
        System.arraycopy(block, 0, buf, size, block.size)
        size += block.size
    }

    /** Returns (start, stop, samples) for every window the new block completes. */
    fun feed(block: FloatArray): List<Triple<Int, Int, FloatArray>> {
        val out = ArrayList<Triple<Int, Int, FloatArray>>()
        append(block)
        while (size >= frame) {
            out.add(Triple(base, base + frame, buf.copyOfRange(0, frame)))
            emittedEnd = base + frame
            System.arraycopy(buf, hop, buf, 0, size - hop)
            size -= hop
            base += hop
        }
        return out
    }

    /** Returns the last partial window, if it carries samples the previous one did not. */
    fun finish(): List<Triple<Int, Int, FloatArray>> {
        val out = ArrayList<Triple<Int, Int, FloatArray>>()
        val stop = base + size
        if (size > 0 && stop > emittedEnd) {
            out.add(Triple(base, stop, buf.copyOfRange(0, size)))
            emittedEnd = stop
        }
        size = 0
        return out
    }
}

class Stitcher(val total: Int) {
    private val out = FloatArray(total)
    var written: Int = 0
        private set

    /**
     * Overlap-add one span. The cross-fade is written as `out += (new - out) * t` with midpoint
     * weights, so a passthrough is bit-exact and the first/last samples are never faded.
     */
    fun add(start: Int, stop: Int, block: FloatArray) {
        require(block.size == stop - start) { "span ($start,$stop) is ${stop - start} samples, block has ${block.size}" }
        require(start <= written) { "chunk starting at $start leaves a ${start - written}-sample gap" }
        require(stop <= total) { "chunk ends at $stop, past the stream's $total samples" }
        val shared = if (written > start) minOf(block.size, written - start) else 0
        for (i in 0 until shared) {
            val t = (i + 0.5f) / shared
            out[start + i] += (block[i] - out[start + i]) * t
        }
        if (block.size > shared) {
            System.arraycopy(block, shared, out, start + shared, block.size - shared)
        }
        written = maxOf(written, stop)
    }

    fun finish(pad: Boolean = false): FloatArray {
        if (written < total && !pad) {
            throw IllegalStateException("stitch is incomplete: $written of $total samples were written")
        }
        return out
    }
}
