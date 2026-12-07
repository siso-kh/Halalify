"""Typed, user-facing errors.

Every failure reaches the CLI as one of these, so the user sees a message instead of a
traceback (work statement F7). Exit codes are stable and documented in the README.
"""


class VoiceIsoError(Exception):
    """Base class for every expected failure."""

    exit_code = 1


class InputNotFound(VoiceIsoError):
    exit_code = 4


class UnsupportedInput(VoiceIsoError):
    """Format, codec or layout we do not accept."""

    exit_code = 2


class CorruptInput(VoiceIsoError):
    """File exists but cannot be decoded."""

    exit_code = 3


class UnknownPreset(VoiceIsoError):
    """A sensitivity level that is not in the table."""

    exit_code = 2


class OutputExists(VoiceIsoError):
    """The destination already exists and the caller did not ask to replace it."""

    exit_code = 2


class MissingTool(VoiceIsoError):
    """ffmpeg/ffprobe (or a model runtime) is not available."""

    exit_code = 5
