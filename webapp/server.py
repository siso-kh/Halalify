#!/usr/bin/env python3
"""Local web front-end for manual testing — a deliberate deviation from the T4 plan.

It is **not** the product: T6 is the Android app and T5 is the mobile model. This exists so the
pipeline can be exercised by hand on real files, in a browser, today.

It adds no audio code. Every job shells out to the same `voiceiso run` command a user would type,
with `--progress json`, so what you hear in the browser is exactly what the CLI produced.

Run it:

    .venv/bin/python webapp/server.py --port 8801
"""

from __future__ import annotations

import argparse
import email.policy
import email.parser
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
WORK = HERE / "work" / "jobs"
UPLOAD_DIR = HERE / "work" / "uploads"  # chunked upload parts, deleted when a job is created
UPLOAD_ID = re.compile(r"[0-9a-f]{12}")

MAX_UPLOAD_BYTES = 60 * 1024 * 1024  # a 60 MB file is already ~30 min of MP3
JOB_TTL_S = 12 * 3600  # deleted on the next start
MAX_PARALLEL_JOBS = 1  # one model run at a time: the host has 4 vCPUs and a cold model is 84 MB

AUDIO_OUTPUTS = {".wav": "audio/wav", ".mp3": "audio/mpeg"}
VIDEO_OUTPUT = {".mp4": "video/mp4"}
INPUT_SUFFIXES = {
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".webm",
    ".mp4", ".m4v", ".mov", ".mkv", ".avi", ".3gp",
}

SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class Job:
    id: str
    directory: Path
    input_path: Path
    output_path: Path
    preset: str
    model: str
    backend: str
    source_name: str
    has_video: bool
    duration_s: float | None = None
    state: str = "queued"  # queued | running | done | error
    percent: float = 0.0
    processed_s: float = 0.0
    message: str = ""
    detail: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    started: float = field(default_factory=time.time)
    process: Any = field(default=None, repr=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            elapsed = (time.time() - self.started) if self.state in {"queued", "running"} else 0.0
            return {
                "id": self.id,
                "state": self.state,
                "percent": round(self.percent, 1),
                "processed_s": round(self.processed_s, 2),
                "duration_s": self.duration_s,
                "preset": self.preset,
                "model": self.model,
                "source_name": self.source_name,
                "has_video": self.has_video,
                "message": self.message,
                "detail": self.detail,
                "elapsed_s": round(elapsed, 1),
                "input_url": f"/api/jobs/{self.id}/file?which=input",
                "output_url": f"/api/jobs/{self.id}/file?which=output",
                "output_name": self.output_path.name,
                "output_bytes": (
                    self.output_path.stat().st_size if self.output_path.is_file() else None
                ),
                "summary": self.summary,
            }

    def update(self, **changes: Any) -> None:
        with self.lock:
            for key, value in changes.items():
                setattr(self, key, value)


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()
SLOTS = threading.Semaphore(MAX_PARALLEL_JOBS)


# --------------------------------------------------------------------------- helpers


def _models() -> list[dict[str, Any]]:
    from voiceiso.models import registry

    rows = []
    for name in registry.ENTRIES:
        info = registry.describe(name)
        rows.append(
            {
                "id": info["id"],
                "name": info["name"],
                "available": info["available"],
                "unavailable_reason": info["unavailable_reason"],
                "license": info.get("license", {}).get("verdict"),
                "weights_bytes": info.get("weights_bytes"),
            }
        )
    return rows


def _probe(path: Path) -> dict[str, Any]:
    """Ask the real CLI what this file is; raises RuntimeError with the CLI's own message."""
    proc = subprocess.run(
        [sys.executable, "-m", "voiceiso.cli", "probe", str(path), "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        message = (proc.stderr or proc.stdout).strip().splitlines()
        raise RuntimeError(message[-1] if message else f"probe failed ({proc.returncode})")
    return json.loads(proc.stdout)


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, Any]]:
    """Split a multipart/form-data body into text fields and the first uploaded file."""
    head = b"Content-Type: " + content_type.encode("latin-1") + b"\r\nMIME-Version: 1.0\r\n\r\n"
    message = email.parser.BytesParser(policy=email.policy.default).parsebytes(head + body)
    if not message.is_multipart():
        raise ValueError("expected multipart/form-data")
    fields: dict[str, str] = {}
    files: dict[str, Any] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename:
            files[name] = {"filename": filename, "data": payload}
        else:
            fields[name] = payload.decode("utf-8", "replace")
    return fields, files


def _write_job_log(job: Job, line: str) -> None:
    with job.lock:
        job.detail = (job.detail + "\n" + line)[-4000:]


def _chunk_ms_for(job: Job) -> int | None:
    """Neural models must see a whole native segment per call, not the 480 ms product chunk.

    Demucs pads every chunk up to its 7.8 s transformer window, so handing it 480 ms makes it run
    a full window ~16x more often than needed. Feed it the whole file (capped) so its own internal
    windowing does the overlap-add with no hard cuts.
    """
    from voiceiso.models import registry

    try:
        kind = registry.describe(job.model).get("kind")
    except Exception:  # noqa: BLE001 - unknown model: let the CLI report it
        return None
    if kind != "neural":
        return None
    duration_ms = int((job.duration_s or 0.0) * 1000.0) + 1000
    return max(8000, min(duration_ms, 300_000))


def _run(job: Job) -> None:
    from voiceiso.presets import PRESETS

    preset = PRESETS[job.preset]
    del preset  # only here to fail fast on a bad preset name before the subprocess starts
    with SLOTS:
        job.update(state="running", message="loading model…")
        command = [
            sys.executable,
            "-m",
            "voiceiso.cli",
            "run",
            str(job.input_path),
            "-o",
            str(job.output_path),
            "-s",
            job.preset,
            "--model",
            job.model,
            "--backend",
            job.backend,
            "--progress",
            "json",
            "--json",
            "--overwrite",
        ]
        chunk_ms = _chunk_ms_for(job)
        if chunk_ms is not None:
            command += ["--chunk-ms", str(chunk_ms)]
        started = time.time()
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        job.update(process=proc)
        assert proc.stderr is not None
        for raw in proc.stderr:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    _write_job_log(job, line)
                    continue
                if event.get("event") == "chunk":
                    job.update(
                        percent=float(event.get("percent", 0.0)),
                        processed_s=float(event.get("processed_s", 0.0)),
                        message="cleaning",
                    )
                elif event.get("event") == "done":
                    job.update(percent=100.0, message="writing output")
            else:
                _write_job_log(job, line)
        stdout, _ = proc.communicate()
        elapsed = time.time() - started

        if proc.returncode != 0:
            detail = job.detail.strip().splitlines()
            reason = detail[-1] if detail else "the run failed"
            job.update(
                state="error",
                message=reason.removeprefix("error: "),
                detail=job.detail.strip()[-2000:],
            )
            return

        try:
            summary = json.loads(stdout)
        except json.JSONDecodeError:
            summary = {}
        job.update(
            state="done",
            percent=100.0,
            message="done",
            summary={
                "sample_count": summary.get("sample_count"),
                "duration_s": summary.get("duration_s"),
                "preset": summary.get("preset"),
                "preset_version": summary.get("preset_version"),
                "model": summary.get("model"),
                "chunks": summary.get("chunks"),
                "elapsed_s": round(elapsed, 1),
                "rtf": (
                    round(elapsed / summary["duration_s"], 3)
                    if summary.get("duration_s")
                    else None
                ),
            },
        )


# --------------------------------------------------------------------------- HTTP


class Handler(BaseHTTPRequestHandler):
    server_version = "voiceiso-manual-test/1"

    def log_message(self, fmt: str, *args: Any) -> None:  # keep the console readable
        sys.stderr.write("[web] %s\n" % (fmt % args))

    # -- responses -----------------------------------------------------------------
    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json({"error": message}, status)

    def _send_file(self, path: Path, content_type: str, download: bool, cache: bool = False) -> None:
        if not path.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "that file is gone")
            return
        data = path.read_bytes()
        # Optional gzip for text-ish responses when the client accepts it.
        accept = self.headers.get("Accept-Encoding", "")
        use_gzip = "gzip" in accept and content_type.split(";")[0] in {
            "text/html", "text/css", "application/javascript", "application/json", "text/plain",
        }
        if use_gzip:
            import gzip

            data = gzip.compress(data, compresslevel=6)
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        disposition = "attachment" if download else "inline"
        self.send_header(
            "Content-Disposition", f'{disposition}; filename="{path.name}"'
        )
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Cache-Control", "public, max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(data)

    # -- routing -------------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        route = urlparse(self.path)
        path = route.path
        if path in {"/", "/index.html"}:
            self._send_file(HERE / "index.html", "text/html; charset=utf-8", download=False, cache=False)
            return
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path == "/styles.css":
            self._send_file(HERE / "styles.css", "text/css; charset=utf-8", download=False, cache=True)
            return
        if path == "/app.js":
            self._send_file(HERE / "app.js", "application/javascript; charset=utf-8", download=False, cache=True)
            return
        if path in {"/api.js", "/api-web.js", "/api-native.js"}:
            name = path.lstrip("/")
            self._send_file(HERE / name, "application/javascript; charset=utf-8", download=False, cache=True)
            return
        if path == "/designs.html":
            mockup = HERE.parent / "mockups" / "designs.html"
            if mockup.is_file():
                self._send_file(mockup, "text/html; charset=utf-8", download=False, cache=False)
                return
        if path == "/api/zip":
            ids = [i for i in parse_qs(route.query).get("jobs", [""])[0].split(",") if re.fullmatch(r"[0-9a-f]{12}", i)]
            import io, zipfile

            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for jid in ids:
                    job = _job(jid)
                    if job is None or job.state != "done":
                        continue
                    if job.output_path.is_file():
                        zf.write(job.output_path, arcname=job.output_path.name)
            data = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="batch-cleaned.zip"')
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/health":
            self._send_json({"status": "ok"})
            return
        if path == "/api/version":
            self._send_json({"version": "voiceiso-manual-test/2", "api": 1})
            return
        if path == "/api/models":
            self._send_json({"models": _models()})
            return
        match = re.fullmatch(r"/api/jobs/([0-9a-f]{12})", path)
        if match:
            job = _job(match.group(1))
            if job is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "no such job")
            else:
                self._send_json(job.snapshot())
            return
        match = re.fullmatch(r"/api/jobs/([0-9a-f]{12})/file", path)
        if match:
            job = _job(match.group(1))
            if job is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "no such job")
                return
            which = parse_qs(route.query).get("which", ["output"])[0]
            download = parse_qs(route.query).get("download", ["0"])[0] == "1"
            if which == "input":
                content_type = mimetypes.guess_type(job.input_path.name)[0] or "application/octet-stream"
                self._send_file(job.input_path, content_type, download)
            else:
                content_type = (
                    AUDIO_OUTPUTS | VIDEO_OUTPUT
                ).get(job.output_path.suffix, "application/octet-stream")
                self._send_file(job.output_path, content_type, download)
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, "not found")

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        route = urlparse(self.path)
        cancel_match = re.fullmatch(r"/api/jobs/([0-9a-f]{12})/cancel", route.path)
        if cancel_match:
            job = _job(cancel_match.group(1))
            if job is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "no such job")
                return
            proc = job.process
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:  # noqa: BLE001
                    pass
            job.update(state="error", message="cancelled by user")
            self._send_json(job.snapshot())
            return
        if route.path == "/api/uploads":
            # A big body over a tunnel often dies mid-request, so the page sends small
            # chunks to short requests and retries only the one that failed.
            upload_id = uuid.uuid4().hex[:12]
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            (UPLOAD_DIR / f"{upload_id}.part").write_bytes(b"")
            self._send_json({"upload_id": upload_id}, status=HTTPStatus.CREATED)
            return
        chunk_match = re.fullmatch(r"/api/uploads/([0-9a-f]{12})", route.path)
        if chunk_match:
            part = UPLOAD_DIR / f"{chunk_match.group(1)}.part"
            if not part.exists():
                self._send_error_json(HTTPStatus.NOT_FOUND, "no such upload")
                return
            length_header = self.headers.get("Content-Length")
            if not length_header:
                self._send_error_json(HTTPStatus.LENGTH_REQUIRED, "missing Content-Length")
                return
            size = part.stat().st_size
            try:
                offset = int(self.headers.get("X-Chunk-Offset", "-1"))
            except ValueError:
                offset = -1
            if offset != size:
                self._send_json(
                    {"error": "offset mismatch", "size": size},
                    status=HTTPStatus.CONFLICT,
                )
                return
            chunk = self.rfile.read(int(length_header))
            if size + len(chunk) > MAX_UPLOAD_BYTES:
                part.unlink(missing_ok=True)
                self._send_error_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    f"file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
                )
                return
            with part.open("ab") as handle:
                handle.write(chunk)
            self._send_json({"received": size + len(chunk)})
            return
        if route.path != "/api/jobs":
            self._send_error_json(HTTPStatus.NOT_FOUND, "not found")
            return
        length_header = self.headers.get("Content-Length")
        if not length_header:
            self._send_error_json(HTTPStatus.LENGTH_REQUIRED, "missing Content-Length")
            return
        length = int(length_header)
        if length > MAX_UPLOAD_BYTES:
            self._send_error_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
            )
            return

        body = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "")
        if not content_type.startswith("multipart/form-data"):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "expected multipart/form-data")
            return
        try:
            fields, files = _parse_multipart(content_type, body)
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return

        upload = files.get("file")
        chunked = fields.get("upload_id", "").strip()
        chunked_part = UPLOAD_DIR / f"{chunked}.part" if UPLOAD_ID.fullmatch(chunked) else None
        if (not upload or not upload["data"]) and chunked_part is not None:
            if not chunked_part.exists():
                self._send_error_json(HTTPStatus.BAD_REQUEST, "no such upload")
                return
            data = chunked_part.read_bytes()
            if not data:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "the upload is empty")
                return
            upload = {"filename": fields.get("filename", "").strip() or "upload.wav", "data": data}
        url = fields.get("url", "").strip()
        if (not upload or not upload["data"]) and url:
            # Mobile/iframe fallback: fetch the audio from a URL server-side.
            import urllib.request

            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    data = response.read(MAX_UPLOAD_BYTES + 1)
                    if len(data) > MAX_UPLOAD_BYTES:
                        raise ValueError("file is too large")
                    filename = url.rsplit("/", 1)[-1].split("?")[0] or "audio.wav"
                    upload = {"filename": filename, "data": data}
            except Exception as exc:  # noqa: BLE001
                self._send_error_json(HTTPStatus.BAD_REQUEST, f"could not fetch url: {exc}")
                return
        if not upload or not upload["data"]:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "no file in the request")
            return

        preset = fields.get("preset", "balanced").strip() or "balanced"
        model = fields.get("model", "htdemucs").strip() or "htdemucs"
        backend = fields.get("backend", "torch").strip().lower() or "torch"
        if backend not in {"torch", "onnx"}:
            backend = "torch"
        wanted = fields.get("format", "wav").strip().lower() or "wav"
        if wanted not in {"wav", "mp3"}:
            wanted = "wav"

        original = Path(upload["filename"]).name or "upload"
        suffix = Path(original).suffix.lower()
        if suffix not in INPUT_SUFFIXES:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                f"{suffix or 'that file type'} is not an audio or video file this tool reads",
            )
            return

        job_id = uuid.uuid4().hex[:12]
        directory = WORK / job_id
        directory.mkdir(parents=True, exist_ok=True)
        stem = SAFE_NAME.sub("_", Path(original).stem)[:60] or "input"
        input_path = directory / f"{stem}{suffix}"
        input_path.write_bytes(upload["data"])
        if chunked_part is not None:
            chunked_part.unlink(missing_ok=True)

        # optional drag-to-trim (audio files only)
        trim_start = fields.get("trim_start", "").strip()
        trim_end = fields.get("trim_end", "").strip()
        if trim_start or trim_end:
            try:
                import soundfile as sf

                data, sr = sf.read(str(input_path), dtype="float32", always_2d=True)
                total = len(data) / float(sr)
                start = float(trim_start) if trim_start else 0.0
                end = float(trim_end) if trim_end else total
                start = max(0.0, min(start, total))
                end = max(start + 0.01, min(end, total))
                si = int(start * sr)
                ei = int(end * sr)
                if ei > si:
                    sf.write(str(input_path), data[si:ei], sr)
            except Exception:  # noqa: BLE001 - leave original on any failure
                pass

        try:
            info = _probe(input_path)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            shutil.rmtree(directory, ignore_errors=True)
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return

        has_video = bool(info.get("has_video"))
        out_suffix = ".mp4" if has_video else f".{wanted}"
        output_path = directory / f"{stem}-clean{out_suffix}"

        job = Job(
            id=job_id,
            directory=directory,
            input_path=input_path,
            output_path=output_path,
            preset=preset,
            model=model,
            backend=backend,
            source_name=original,
            has_video=has_video,
        )
        with JOBS_LOCK:
            JOBS[job_id] = job
        try:
            job.duration_s = float(info["duration_s"])
        except (KeyError, TypeError, ValueError):
            pass

        threading.Thread(target=_run, args=(job,), daemon=True, name=f"job-{job_id}").start()
        self._send_json(job.snapshot(), status=HTTPStatus.ACCEPTED)


    def do_DELETE(self) -> None:  # noqa: N802 - stdlib naming
        route = urlparse(self.path)
        match = re.fullmatch(r"/api/jobs/([0-9a-f]{12})", route.path)
        if not match:
            self._send_error_json(HTTPStatus.NOT_FOUND, "not found")
            return
        job_id = match.group(1)
        job = _job(job_id)
        if job is not None:
            proc = job.process
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:  # noqa: BLE001
                    pass
            with JOBS_LOCK:
                JOBS.pop(job_id, None)
            shutil.rmtree(job.directory, ignore_errors=True)
        self._send_json({"deleted": job_id})



def _job(job_id: str) -> Job | None:
    with JOBS_LOCK:
        return JOBS.get(job_id)


def _cleanup() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - JOB_TTL_S
    for directory in WORK.iterdir():
        if directory.is_dir() and directory.stat().st_mtime < cutoff:
            shutil.rmtree(directory, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manual-test web front-end for `voiceiso run`")
    parser.add_argument("--host", default="0.0.0.0", help="bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8801, help="port (default: 8801)")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    _cleanup()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"voiceiso manual-test web app on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
