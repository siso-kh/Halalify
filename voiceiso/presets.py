"""The three sensitivity levels as numbers, in one versioned table (D-005).

"Gentle" is not a feeling: it is a set of controls a listener could, in principle, dial by hand,
and a benchmark table can print. Five controls cover the whole chain:

| field | meaning |
| --- | --- |
| `blend` | how much of the isolated voice replaces the original, 0 = untouched, 1 = fully separated |
| `gate_threshold` | residual-music gate: the level (dBFS) above which a band counts as residual music and is ducked — lower ducks more |
| `min_gain` | the quietest the gate may take a passage to; the floor that stops holes in speech (dB) |
| `post_filter` | the high-pass applied after separation (rumble, room tone, traffic) |
| `music_only_attenuation_target` | the dB of music removal this level promises on music-only clips |

The `blend` is the level's loudest control and the reason the three levels differ at all: a
perfect separator at blend 0.65 still leaves a third of the original mix in the output, which is
audible music but also speech the model may have damaged. Gentle exists for the clip where a
dropout is worse than the music; Strict accepts risk for silence.

**Versioned.** `PRESET_VERSION` is bumped whenever a number changes, and the value is printed by
the CLI and written into a run's metadata, because "Strict" in a report from last month must not
silently mean something else. T4 steps 4.4/4.5 measure against these; if a measurement forces a
change, the version moves and the task file records why.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import UnknownPreset

#: Bumped when any number below changes; reported with every run.
PRESET_VERSION = 1

#: Display/CLI order, gentle first: the least destructive level is the safest default to show.
PRESET_ORDER = ("gentle", "balanced", "strict")

#: `post_filter` names and the high-pass cutoff each one means, in Hz. `off` disables the stage.
POST_FILTER_HZ: dict[str, float] = {"off": 0.0, "hp80": 80.0, "hp120": 120.0}


@dataclass(frozen=True)
class Preset:
    """One sensitivity level, every control explicit."""

    name: str
    blend: float
    #: dBFS: bands above this are treated as residual music and ducked.
    gate_threshold: float
    #: dB: the gain floor, so the gate never cuts a passage to nothing.
    min_gain: float
    #: Key into `POST_FILTER_HZ`.
    post_filter: str
    #: dB of music removal promised on music-only clips (the §4 targets: 20 / 30 at Balanced/Strict).
    music_only_attenuation_target: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.blend <= 1.0:
            raise ValueError(f"{self.name}: blend must be in [0, 1], got {self.blend}")
        if self.post_filter not in POST_FILTER_HZ:
            raise ValueError(
                f"{self.name}: unknown post_filter {self.post_filter!r}; "
                f"expected one of {', '.join(sorted(POST_FILTER_HZ))}"
            )
        if self.min_gain > 0.0:
            raise ValueError(f"{self.name}: min_gain is a floor at or below unity, got {self.min_gain}")

    @property
    def highpass_hz(self) -> float:
        """The high-pass cutoff this level asks for (0 = no filter)."""
        return POST_FILTER_HZ[self.post_filter]


#: The table. Gentle keeps a third of the mix; Strict trusts the separator completely.
PRESETS: dict[str, Preset] = {
    "gentle": Preset(
        name="gentle",
        blend=0.65,
        gate_threshold=-25.0,
        min_gain=-6.0,
        post_filter="hp80",
        music_only_attenuation_target=12.0,
    ),
    "balanced": Preset(
        name="balanced",
        blend=0.85,
        gate_threshold=-35.0,
        min_gain=-12.0,
        post_filter="hp80",
        music_only_attenuation_target=20.0,
    ),
    "strict": Preset(
        name="strict",
        blend=1.0,
        gate_threshold=-45.0,
        min_gain=-24.0,
        post_filter="hp120",
        music_only_attenuation_target=30.0,
    ),
}

#: The default level: the §4 target set is written for Balanced.
DEFAULT_PRESET = "balanced"


def presets() -> tuple[Preset, ...]:
    """Every level, in display order."""
    return tuple(PRESETS[name] for name in PRESET_ORDER)


def get_preset(name: str) -> Preset:
    """Look a level up by name; an unknown name lists the alternatives (F7)."""
    try:
        return PRESETS[name]
    except KeyError:
        raise UnknownPreset(
            f"unknown sensitivity level {name!r}; expected one of: {', '.join(PRESET_ORDER)}"
        ) from None
