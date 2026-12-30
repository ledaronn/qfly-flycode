"""Downloader tests against a local HTTP server; no network access is required."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

import google_crc32c
import pytest

from experiments.download_connectome import (DEFAULT_MANIFEST, download, download_file,
                                             validate_file, validate_spec)

FILE_NAME = "table.feather"


class Handler(BaseHTTPRequestHandler):
    """Serve one file with configurable misbehaviour selected by ``server.mode``."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        path = self.path.partition("?")[0]
        server.requests.append(dict(path=path, query=self.path.partition("?")[2],
                                    range=self.headers.get("Range")))
        if path.startswith("/redirect/"):
            self.send_response(302)
            self.send_header("Location", self.path.replace("/redirect/", "/files/", 1))
            self.end_headers()
            return
        if not path.startswith("/files/"):
            self.send_error(404)
            return
        body, mode = server.body, server.mode
        if mode == "fail":
            self.send_error(500)
            return
        offset = 0
        header = self.headers.get("Range")
        if header and mode != "ignore_range":
            offset = int(header.removeprefix("bytes=").rstrip("-"))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {offset}-{len(body) - 1}/{len(body)}")
        else:
            self.send_response(200)
        payload = body[offset:]
        if mode == "truncate" and len(server.requests) == 1:
            payload = payload[: len(payload) // 2]  # correct length, short body
        length = len(body) - offset
        if mode == "wrong_length":
            length += 7
        self.send_header("Content-Length", str(length))
        if server.generation is not None:
            self.send_header("x-goog-generation", server.generation)
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.body = bytes(range(256)) * 40  # 10,240 bytes
    httpd.mode = "range"
    httpd.generation = None
    httpd.requests = []
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    httpd.prefix = f"http://127.0.0.1:{httpd.server_address[1]}/"
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def crc32c(data):
    return base64.b64encode(google_crc32c.Checksum(data).digest()).decode()


def make_spec(server, *, path="files/", name=FILE_NAME, **overrides):
    spec = dict(role="test", name=name, url=server.prefix + path + name, generation="123",
                size=len(server.body), crc32c=crc32c(server.body))
    spec.update(overrides)
    return spec


def fetch(server, spec, output, **options):
    options.setdefault("backoff", 0.0)
    options.setdefault("allowed_prefix", server.prefix)
    return download_file(spec, output, **options)


def test_clean_download_writes_verified_file_and_cleans_temporaries(server, tmp_path):
    spec = make_spec(server)
    hashes = fetch(server, spec, tmp_path)
    assert (tmp_path / FILE_NAME).read_bytes() == server.body
    assert hashes["size"] == len(server.body) and hashes["crc32c"] == spec["crc32c"]
    assert not (tmp_path / (FILE_NAME + ".part")).exists()
    assert not (tmp_path / (FILE_NAME + ".part.json")).exists()
    assert server.requests[0]["range"] is None


def test_resume_from_partial_uses_range_and_keeps_existing_bytes(server, tmp_path):
    spec = make_spec(server)
    half = len(server.body) // 2
    (tmp_path / (FILE_NAME + ".part")).write_bytes(server.body[:half])
    fetch(server, spec, tmp_path)
    assert server.requests == [dict(path="/files/" + FILE_NAME, query="generation=123", range=f"bytes={half}-")]
    assert (tmp_path / FILE_NAME).read_bytes() == server.body


def test_partial_without_sidecar_is_resumed_not_deleted(server, tmp_path, capsys):
    spec = make_spec(server)
    (tmp_path / (FILE_NAME + ".part")).write_bytes(server.body[:100])
    fetch(server, spec, tmp_path)
    assert "resuming partial download at 100 bytes" in capsys.readouterr().out
    assert server.requests[0]["range"] == "bytes=100-"


def test_partial_with_foreign_sidecar_is_discarded_and_logged(server, tmp_path, capsys):
    spec = make_spec(server)
    (tmp_path / (FILE_NAME + ".part")).write_bytes(b"x" * 100)
    (tmp_path / (FILE_NAME + ".part.json")).write_text(json.dumps(dict(
        url="http://other/" + FILE_NAME, size=spec["size"], crc32c=spec["crc32c"])), encoding="utf-8")
    fetch(server, spec, tmp_path)
    assert "discarding partial download (sidecar provenance differs" in capsys.readouterr().out
    assert server.requests[0]["range"] is None
    assert (tmp_path / FILE_NAME).read_bytes() == server.body


def test_partial_larger_than_manifest_is_discarded(server, tmp_path, capsys):
    spec = make_spec(server)
    (tmp_path / (FILE_NAME + ".part")).write_bytes(server.body + b"extra")
    fetch(server, spec, tmp_path)
    assert "larger than manifest size" in capsys.readouterr().out
    assert (tmp_path / FILE_NAME).read_bytes() == server.body


def test_server_ignoring_range_restarts_from_beginning(server, tmp_path, capsys):
    server.mode = "ignore_range"
    spec = make_spec(server)
    (tmp_path / (FILE_NAME + ".part")).write_bytes(b"\xff" * 300)
    fetch(server, spec, tmp_path)
    assert "did not honor Range; restarting" in capsys.readouterr().out
    assert server.requests[0]["range"] == "bytes=300-"
    assert (tmp_path / FILE_NAME).read_bytes() == server.body


def test_wrong_content_length_is_rejected_without_final_file(server, tmp_path):
    server.mode = "wrong_length"
    spec = make_spec(server)
    with pytest.raises(ValueError, match="Content-Length"):
        fetch(server, spec, tmp_path)
    assert not (tmp_path / FILE_NAME).exists()


def test_truncated_transfer_is_resumed_on_retry(server, tmp_path):
    server.mode = "truncate"
    spec = make_spec(server)
    fetch(server, spec, tmp_path)
    assert len(server.requests) == 2
    assert server.requests[1]["range"] == f"bytes={len(server.body) // 2}-"
    assert (tmp_path / FILE_NAME).read_bytes() == server.body


def test_crc_mismatch_raises_and_removes_corrupt_partial(server, tmp_path):
    spec = make_spec(server, crc32c=crc32c(b"different"))
    with pytest.raises(ValueError, match="CRC32C mismatch"):
        fetch(server, spec, tmp_path)
    assert not (tmp_path / FILE_NAME).exists()
    assert not (tmp_path / (FILE_NAME + ".part")).exists()
    assert not (tmp_path / (FILE_NAME + ".part.json")).exists()


def test_size_mismatch_in_manifest_is_reported(server, tmp_path):
    spec = make_spec(server, size=len(server.body) + 1)
    with pytest.raises(ValueError, match="Content-Length"):
        fetch(server, spec, tmp_path)
    assert not (tmp_path / FILE_NAME).exists()


def test_generation_header_mismatch_is_rejected(server, tmp_path):
    server.generation = "999"
    with pytest.raises(ValueError, match="generation 999"):
        fetch(server, make_spec(server), tmp_path)
    assert not (tmp_path / FILE_NAME).exists()


def test_existing_verified_file_is_not_downloaded_again(server, tmp_path):
    server.mode = "fail"
    spec = make_spec(server)
    (tmp_path / FILE_NAME).write_bytes(server.body)
    hashes = fetch(server, spec, tmp_path)
    assert hashes["crc32c"] == spec["crc32c"]
    assert server.requests == []


def test_existing_corrupt_file_is_reported_but_preserved(server, tmp_path):
    spec = make_spec(server)
    (tmp_path / FILE_NAME).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="size mismatch"):
        fetch(server, spec, tmp_path)
    assert (tmp_path / FILE_NAME).read_bytes() == b"corrupt"
    assert server.requests == []


def test_server_failure_exhausts_attempts_and_keeps_no_final_file(server, tmp_path):
    server.mode = "fail"
    with pytest.raises(ValueError, match="failed after 2 attempts"):
        fetch(server, make_spec(server), tmp_path, attempts=2)
    assert len(server.requests) == 2
    assert not (tmp_path / FILE_NAME).exists()


def test_redirect_is_followed(server, tmp_path):
    spec = make_spec(server, path="redirect/")
    fetch(server, spec, tmp_path)
    assert [r["path"] for r in server.requests] == ["/redirect/" + FILE_NAME, "/files/" + FILE_NAME]
    assert (tmp_path / FILE_NAME).read_bytes() == server.body


def test_manifest_receipt_written_only_after_every_file_verifies(server, tmp_path):
    good = make_spec(server)
    bad = make_spec(server, name="other.feather", crc32c=crc32c(b"nope"))
    manifest = dict(dataset="Test", version="1", files=[good, bad])
    with pytest.raises(ValueError, match="CRC32C mismatch"):
        download(manifest, tmp_path, backoff=0.0, allowed_prefix=server.prefix)
    assert (tmp_path / FILE_NAME).exists()
    assert not (tmp_path / "manifest.json").exists()
    receipt = download(dict(manifest, files=[good]), tmp_path, backoff=0.0, allowed_prefix=server.prefix)
    stored = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert stored["files"][0]["sha256"] == receipt["files"][0]["sha256"]
    assert stored["dataset"] == "Test" and "verified_at" in stored
    assert validate_file(tmp_path / FILE_NAME, good)["sha256"] == stored["files"][0]["sha256"]


@pytest.mark.parametrize("bad", [
    dict(url="https://male-cns.janelia.org/download/"),
    dict(url="https://male-cns.janelia.org/download/https://storage.googleapis.com/b/x.feather"),
    dict(url="https://storage.googleapis.com/b/x.feather?generation=1"),
    dict(url="https://storage.googleapis.com/b/download/x.feather"),
    dict(url="https://storage.googleapis.com/b/other.feather"),
    dict(name="../x.feather", url="https://storage.googleapis.com/b/../x.feather"),
    dict(name="x.feather.part", url="https://storage.googleapis.com/b/x.feather.part"),
    dict(generation=123),
    dict(size=0),
    dict(crc32c="notbase64!"),
])
def test_validate_spec_rejects_non_object_urls_and_bad_fields(bad):
    spec = dict(name="x.feather", url="https://storage.googleapis.com/b/x.feather", generation="1",
                size=10, crc32c="AAAAAA==")
    spec.update(bad)
    with pytest.raises(ValueError):
        validate_spec(spec, source_page="https://male-cns.janelia.org/download/")


def test_pinned_manifest_entries_are_direct_gcs_object_urls():
    manifest = json.loads(Path(DEFAULT_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["source_page"].startswith("https://male-cns.janelia.org/")
    assert [spec["role"] for spec in manifest["files"]] == ["annotations", "neurotransmitters", "connections"]
    for spec in manifest["files"]:
        url = validate_spec(spec, source_page=manifest["source_page"])
        assert url == spec["url"] + "?generation=" + spec["generation"]
        assert url.startswith("https://storage.googleapis.com/flyem-male-cns/v1.0/")
        assert manifest["source_page"] not in url
