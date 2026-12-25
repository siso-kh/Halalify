package com.voiceiso.app.engine

/**
 * Port of voiceiso/chain.py + pipeline.py for the offline app:
 *
 *   chunk (10 s / 1 s) -> separate + blend (preset) -> post-process (gate, high-pass)
 *   -> stitch -> loudness match
 *
 * The same constants as the Python engine (48 kHz product rate, 10 s / 1 s file walk,
 * preset blend, 6 dB match boost ceiling, 24 dB cut ceiling).
 */
object Engine {
    const val PRODUCT_RATE = 48_000
    const val FILE_CHUNK_MS = 10_000.0
    const val OVERLAP_MS = 1_000.0
    const val MATCH_LIMIT_DB = 24.0
    const val MAX_MATCH_BOOST_DB = 6.0

    data class Result(
        val samples: FloatArray,
        val sampleRate: Int,
        val chunks: Int,
        val durationS: Double,
        val appliedGainDb: Double,
    )

    /** `original + (isolated - original) * amount`; the ends are exact copies, like Python. */
    fun blend(original: FloatArray, isolated: FloatArray, amount: Double): FloatArray {
        require(original.size == isolated.size) { "blend needs the same length" }
        require(amount >= 0.0 && amount <= 1.0) { "blend amount must be in [0, 1], got $amount" }
        if (amount <= 0.0) return original.copyOf()
        if (amount >= 1.0) return isolated.copyOf()
        val k = amount.toFloat()
        val out = FloatArray(original.size)
        for (i in original.indices) out[i] = original[i] + (isolated[i] - original[i]) * k
        return out
    }

    /** The whole chain for one mono buffer: cleaned samples, chunk count, gain applied (dB). */
    fun processChain(
        original: FloatArray,
        sampleRate: Int,
        separator: Separator,
        preset: Preset,
        onProgress: (Float) -> Unit = {},
        isCancelled: () -> Boolean = { false },
    ): Result {
        val total = original.size
        separator.reset()
        val chunker = StreamChunker(sampleRate, FILE_CHUNK_MS, OVERLAP_MS)
        val stitcher = Stitcher(total)
        val sepChunk = maxOf(1, Math.round(sampleRate * separator.chunkMs / 1000.0).toInt())
        var chunks = 0

        fun cleanChunk(start: Int, stop: Int, piece: FloatArray) {
            if (start >= total) return
            val end = minOf(stop, total)
            if (end <= start) return
            if (isCancelled()) throw CancelledException()
            chunks++
            val mono = piece.copyOf(end - start)
            val isolated = FloatArray(mono.size)
            separator.isCancelled = isCancelled
            var pos = 0
            while (pos < mono.size) {
                if (isCancelled()) throw CancelledException()
                val e = minOf(mono.size, pos + sepChunk)
                val baseProgress = (start + pos).toFloat() / total
                val span = (e - pos).toFloat() / total
                separator.onProgress = { frac -> onProgress((baseProgress + span * frac).coerceIn(0f, 1f)) }
                val part = separator.separate(mono.copyOfRange(pos, e), sampleRate)
                if (part.size != e - pos) {
                    throw IllegalStateException("separator returned ${part.size} samples for ${e - pos}")
                }
                System.arraycopy(part, 0, isolated, pos, part.size)
                pos = e
                onProgress(((start + pos).toFloat() / total).coerceIn(0f, 1f))
            }
            val blended = blend(mono, isolated, preset.blend)
            val post = PostProcess.postprocess(blended, sampleRate, preset)
            stitcher.add(start, end, post)
            onProgress((end.toFloat() / total).coerceIn(0f, 1f))
        }

        for ((s, e, piece) in chunker.feed(original)) cleanChunk(s, e, piece)
        for ((s, e, piece) in chunker.finish()) cleanChunk(s, e, piece)
        val processed = stitcher.finish(pad = true)

        val gainDb = Loudness.matchGainDb(original, processed, sampleRate, MATCH_LIMIT_DB, MAX_MATCH_BOOST_DB)
        val factor = Loudness.gainFactor(gainDb)
        if (factor != 1f) {
            for (i in processed.indices) processed[i] *= factor
        }
        onProgress(1f)
        return Result(processed, sampleRate, chunks, total.toDouble() / sampleRate, gainDb)
    }
}
