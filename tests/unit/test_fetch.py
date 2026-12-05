"""Source registry and fetcher (T1 step 1.2).

The downloads are exercised against a throwaway HTTP server on 127.0.0.1 — a real socket, a
real `Range` header, no internet. That keeps the resume path honest: the tests assert the
bytes on disk, not that a helper was called.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from eval import fetch as fetcher
from eval.fetch import FetchError, Source, load_sources

PAYLOAD = bytes(range(256)) * 400  # 102 400 bytes, cheap to hash and chunk


class _StaticServer:
    """Serves one payload at /file.bin, optionally honouring a single-range request."""

    def __init__(self, payload: bytes, *, support_range: bool) -> None:
        self.support_range = support_range
        self.requests: list[dict[str, str | None]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self) -> None:  # noqa: N802 — http.server API
                outer.requests.append({"path": self.path, "range": self.headers.get("Range")})
                range_header = self.headers.get("Range")
                if range_header and outer.support_range:
                    start = int(range_header.split("=", 1)[1].split("-", 1)[0])
                    body = payload[start:]
                    self.send_response(206)
                    self.send_header(
                        "Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}"
                    )
                else:
                    body = payload
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> _StaticServer:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address
        return f"http://{host}:{port}/file.bin"


@pytest.fixture
def server() -> Iterator[_StaticServer]:
    with _StaticServer(PAYLOAD, support_range=True) as instance:
        yield instance


@pytest.fixture
def plain_server() -> Iterator[_StaticServer]:
    """A server that ignores Range, like the older mirrors do."""
    with _StaticServer(PAYLOAD, support_range=False) as instance:
        yield instance


def make_source(name: str = "demo", *, url: str, **overrides: Any) -> Source:
    fields: dict[str, Any] = {
        "name": name,
        "kind": "parquet",
        "url": url,
        "target": f"corpus/{name}.bin",
        "license": "CC BY 4.0",
        "attribution": "test fixture",
        "size_bytes": len(PAYLOAD),
        "sha256": hashlib.sha256(PAYLOAD).hexdigest(),
    }
    fields.update(overrides)
    return Source(**fields)


def write_registry(path: Path, sources: dict[str, dict[str, Any]]) -> Path:
    path.write_text(json.dumps({"version": 1, "sources": sources}), encoding="utf-8")
    return path


def registry_entry(url: str, **overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "kind": "parquet",
        "url": url,
        "target": "corpus/demo.bin",
        "license": "CC BY 4.0",
        "attribution": "test fixture",
        "size_bytes": len(PAYLOAD),
        "sha256": hashlib.sha256(PAYLOAD).hexdigest(),
    }
    entry.update(overrides)
    return entry


# -- registry ----------------------------------------------------------------


def test_repository_registry_is_licence_clean() -> None:
    sources = load_sources()
    assert set(sources) == {"librispeech-dev-clean", "clartts-test"}
    for source in sources.values():
        assert source.license.strip(), f"{source.name} has no licence"
        assert source.url.startswith("https://")
        assert source.md5 or source.sha256, f"{source.name} pins no checksum"
        assert source.size_bytes > 0


def test_registry_rejects_missing_licence(tmp_path: Path) -> None:
    path = write_registry(tmp_path / "sources.json", {"demo": registry_entry("https://x/y", license="")})
    with pytest.raises(FetchError, match="missing 'license'"):
        load_sources(path)


def test_registry_rejects_missing_checksum(tmp_path: Path) -> None:
    entry = registry_entry("https://x/y")
    entry.pop("sha256")
    path = write_registry(tmp_path / "sources.json", {"demo": entry})
    with pytest.raises(FetchError, match="pins no checksum"):
        load_sources(path)


def test_registry_rejects_unknown_kind(tmp_path: Path) -> None:
    path = write_registry(tmp_path / "sources.json", {"demo": registry_entry("https://x/y", kind="zip")})
    with pytest.raises(FetchError, match="kind 'zip'"):
        load_sources(path)


def test_registry_rejects_empty_registry(tmp_path: Path) -> None:
    path = write_registry(tmp_path / "sources.json", {})
    with pytest.raises(FetchError, match="non-empty 'sources'"):
        load_sources(path)


def test_registry_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="not found"):
        load_sources(tmp_path / "absent.json")


def test_data_dir_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(fetcher.DATA_DIR_ENV, str(tmp_path / "env"))
    assert fetcher.resolve_data_dir() == (tmp_path / "env").resolve()
    assert fetcher.resolve_data_dir(tmp_path / "explicit") == (tmp_path / "explicit").resolve()
    monkeypatch.delenv(fetcher.DATA_DIR_ENV)
    assert fetcher.resolve_data_dir() == fetcher.DEFAULT_DATA_DIR


# -- download ----------------------------------------------------------------


def test_download_writes_and_verifies(server: _StaticServer, tmp_path: Path) -> None:
    source = make_source(url=server.url)
    path = fetcher.download(source, tmp_path)

    assert path.read_bytes() == PAYLOAD
    assert not path.with_name(path.name + ".part").exists()
    assert [request["path"] for request in server.requests] == ["/file.bin"]


def test_second_call_is_a_no_op(server: _StaticServer, tmp_path: Path) -> None:
    source = make_source(url=server.url)
    fetcher.download(source, tmp_path)
    fetcher.download(source, tmp_path)
    assert len(server.requests) == 1, "an already verified file must not be downloaded again"


def test_checksum_mismatch_deletes_the_file(plain_server: _StaticServer, tmp_path: Path) -> None:
    source = make_source(url=plain_server.url, sha256="0" * 64)
    with pytest.raises(FetchError, match="sha256 mismatch"):
        fetcher.download(source, tmp_path)
    assert not (tmp_path / source.target).exists()
    assert not (tmp_path / (source.target + ".part")).exists()


def test_size_mismatch_is_reported(tmp_path: Path) -> None:
    source = make_source(url="http://127.0.0.1:1/file.bin", size_bytes=len(PAYLOAD) + 1)
    path = tmp_path / source.target
    path.parent.mkdir(parents=True)
    path.write_bytes(PAYLOAD)
    with pytest.raises(FetchError, match="expected"):
        fetcher.verify_file(source, path)


def test_resume_sends_a_range_request(server: _StaticServer, tmp_path: Path) -> None:
    source = make_source(url=server.url)
    part = tmp_path / (source.target + ".part")
    part.parent.mkdir(parents=True)
    part.write_bytes(PAYLOAD[:40_000])

    path = fetcher.download(source, tmp_path)

    assert path.read_bytes() == PAYLOAD
    assert server.requests[0]["range"] == "bytes=40000-"


def test_server_ignoring_range_restarts(plain_server: _StaticServer, tmp_path: Path) -> None:
    source = make_source(url=plain_server.url)
    part = tmp_path / (source.target + ".part")
    part.parent.mkdir(parents=True)
    part.write_bytes(PAYLOAD[:40_000])

    path = fetcher.download(source, tmp_path)

    assert path.read_bytes() == PAYLOAD, "a 200 response must not be appended to the partial file"
    assert plain_server.requests[0]["range"] == "bytes=40000-"


def test_unreachable_source_reports_every_url(tmp_path: Path) -> None:
    source = make_source(
        url="http://127.0.0.1:1/file.bin", mirrors=("http://127.0.0.1:2/file.bin",)
    )
    with pytest.raises(FetchError) as excinfo:
        fetcher.download(source, tmp_path)
    message = str(excinfo.value)
    assert "127.0.0.1:1" in message and "127.0.0.1:2" in message


# -- extraction --------------------------------------------------------------


def build_tar(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return path


def test_extract_tar_is_idempotent(tmp_path: Path) -> None:
    archive = build_tar(tmp_path / "demo.tar.gz", {"demo/a.txt": b"hello", "demo/b.txt": b"world"})
    size = archive.stat().st_size
    source = Source(
        name="demo",
        kind="tar.gz",
        url="https://x/y",
        target="archives/demo.tar.gz",
        license="CC BY 4.0",
        attribution="test",
        size_bytes=size,
        md5=hashlib.md5(archive.read_bytes()).hexdigest(),
        extract_to="corpus/demo",
    )
    (tmp_path / "archives").mkdir()
    archive.replace(tmp_path / "archives/demo.tar.gz")

    first = fetcher.extract(source, tmp_path)
    assert first is not None and (first / "demo/a.txt").read_bytes() == b"hello"
    assert (first / ".complete").exists()

    second = fetcher.extract(source, tmp_path)
    assert second == first
    assert (first / "demo/b.txt").exists()


def test_extract_rejects_path_traversal(tmp_path: Path) -> None:
    archive = build_tar(tmp_path / "evil.tar.gz", {"../escape.txt": b"boom"})
    size = archive.stat().st_size
    (tmp_path / "archives").mkdir()
    archive.replace(tmp_path / "archives/evil.tar.gz")
    source = Source(
        name="evil",
        kind="tar.gz",
        url="https://x/y",
        target="archives/evil.tar.gz",
        license="CC BY 4.0",
        attribution="test",
        size_bytes=size,
        extract_to="corpus/evil",
    )
    with pytest.raises(FetchError, match="escapes the data directory"):
        fetcher.extract(source, tmp_path)
    assert not (tmp_path / "escape.txt").exists()


# -- CLI ---------------------------------------------------------------------


def test_cli_dry_run_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert fetcher.main(["--dry-run", "--data-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "librispeech-dev-clean" in out and "clartts-test" in out
    assert "CC BY 4.0" in out
    assert list(tmp_path.iterdir()) == []


def test_cli_unknown_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert fetcher.main(["--only", "nope", "--data-dir", str(tmp_path)]) == 1
    assert "unknown source" in capsys.readouterr().err


def test_cli_verify_reports_missing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert fetcher.main(["--verify", "--data-dir", str(tmp_path)]) == 1
    assert "missing" in capsys.readouterr().err


def test_cli_verify_accepts_a_verified_file(
    server: _StaticServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = make_source(url=server.url)
    fetcher.download(source, tmp_path, progress=False)
    registry = write_registry(
        tmp_path / "sources.json", {"demo": registry_entry(server.url)}
    )
    monkeypatch.setattr(fetcher, "REGISTRY_PATH", registry)
    monkeypatch.setattr(fetcher, "load_sources", lambda path=registry: load_sources(path))
    assert fetcher.main(["--verify", "--data-dir", str(tmp_path)]) == 0
    assert "ok" in capsys.readouterr().out
