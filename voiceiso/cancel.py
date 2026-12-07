"""Cooperative cancellation (T4 step 4.8).

Cancellation is *cooperative* because a run must be able to stop without leaving debris: a model
call cannot be interrupted mid-way, but the pipeline checks a token between chunks (and between the
model's own sub-chunks), so the stop lands at a place where nothing has been written to disk yet.

`Cancelled` carries exit code 130, the shell's convention for a program stopped by SIGINT, so a
caller cannot accidentally report a cancelled run as a success or as a generic failure.

`sigint_cancels` turns the first Ctrl-C into a token cancellation — the run then unwinds through its
own cleanup (`finally` blocks that remove temp files) and only exits at the CLI boundary. A second
Ctrl-C re-raises `KeyboardInterrupt`, so a user is never trapped behind a stage that ignores the
token.
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from .errors import VoiceIsoError

DEFAULT_CANCEL_REASON = "cancelled"


class Cancelled(VoiceIsoError):
    """The user (or a caller) asked the run to stop; nothing partial was kept."""

    exit_code = 130


class CancelToken:
    """A flag one thread sets and any stage can check.

    Deliberately tiny: a bool, a reason, and `check()` which raises. No events, no callbacks — a
    stage that polls it between chunks is simple to reason about and impossible to deadlock.
    """

    def __init__(self) -> None:
        self._cancelled = False
        self._reason = DEFAULT_CANCEL_REASON

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def reason(self) -> str:
        return self._reason

    def cancel(self, reason: str | None = None) -> None:
        """Ask for cancellation. Repeat calls keep the first reason: it explains the stop."""
        if not self._cancelled and reason:
            self._reason = reason
        self._cancelled = True

    def check(self) -> None:
        """Raise `Cancelled` if a cancel has been requested. Call between chunks."""
        if self._cancelled:
            raise Cancelled(self._reason)


def _raise_interrupt(signum: int, frame: object) -> None:  # pragma: no cover - signal path
    raise KeyboardInterrupt


@contextmanager
def sigint_cancels(token: CancelToken) -> Iterator[CancelToken]:
    """Route SIGINT into `token` for the duration of the block.

    Outside the main thread — or where the interpreter will not let us install a handler — this is
    a no-op, because `signal.signal` is the wrong tool there and a failed install must not stop a
    run that would otherwise work.
    """
    if threading.current_thread() is not threading.main_thread():
        yield token
        return

    previous = signal.getsignal(signal.SIGINT)

    def handler(signum: int, frame: object) -> None:
        if token.cancelled:
            previous_handler = previous
            if callable(previous_handler):
                previous_handler(signum, frame)
            else:  # pragma: no cover - default handler raises KeyboardInterrupt itself
                raise KeyboardInterrupt
        token.cancel("interrupted by the user")

    try:
        signal.signal(signal.SIGINT, handler)
    except (ValueError, OSError):  # pragma: no cover - platform without settable SIGINT
        yield token
        return

    try:
        yield token
    finally:
        try:
            signal.signal(signal.SIGINT, previous)
        except (ValueError, OSError):  # pragma: no cover
            pass
