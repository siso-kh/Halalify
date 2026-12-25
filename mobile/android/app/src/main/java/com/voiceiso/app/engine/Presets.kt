package com.voiceiso.app.engine

/** Port of voiceiso/presets.py — the same numbers, the same version. */
data class Preset(
    val name: String,
    val blend: Double,
    val gateThresholdDb: Double,
    val minGainDb: Double,
    val highpassHz: Double,
    val attenuationTargetDb: Double,
)

object Presets {
    /** Bumped whenever any number changes; printed with every run. */
    const val VERSION: Int = 1

    val GENTLE = Preset("gentle", 0.65, -25.0, -6.0, 80.0, 12.0)
    val BALANCED = Preset("balanced", 0.85, -35.0, -12.0, 80.0, 20.0)
    val STRICT = Preset("strict", 1.0, -45.0, -24.0, 120.0, 30.0)

    val ORDER: List<String> = listOf("gentle", "balanced", "strict")

    fun byName(name: String): Preset = when (name) {
        "gentle" -> GENTLE
        "balanced" -> BALANCED
        "strict" -> STRICT
        else -> throw IllegalArgumentException(
            "unknown sensitivity level '$name'; expected one of: ${ORDER.joinToString(", ")}"
        )
    }
}
