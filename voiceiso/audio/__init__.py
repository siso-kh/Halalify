"""Audio input contract: what we accept, and how we fail when we cannot (F7)."""

from .ffmpeg import ffmpeg, ffprobe

__all__ = ["ffmpeg", "ffprobe"]
