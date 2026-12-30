"""Fetch pinned public MaleCNS tables, validating publisher CRC32C and size.

Every manifest entry is a direct, immutable Google Cloud Storage object URL
pinned by ``generation``. Downloads stream to ``<name>.part`` with a sidecar
``<name>.part.json`` recording provenance, resume with HTTP Range requests,
and are renamed atomically only after the full file passes the size and
CRC32C check. ``manifest.json`` is written last, after every file verified.
"""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import http.client
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "configs/datasets/malecns-v1.0.json"
ALLOWED_URL_PREFIX = "https://storage.googleapis.com/"
CHUNK_SIZE = 1024 * 1024


def file_checksums(path):
    import google_crc32c
    crc, sha = google_crc32c.Checksum(), hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            crc.update(chunk)
            sha.update(chunk)
    return dict(size=Path(path).stat().st_size, crc32c=base64.b64encode(crc.digest()).decode(),
                sha256=sha.hexdigest())


def validate_file(path, spec):
    hashes = file_checksums(path)
    if hashes["size"] != spec["size"]:
        raise ValueError(f"size mismatch for {path}: {hashes['size']} != manifest {spec['size']}")
    if hashes["crc32c"] != spec["crc32c"]:
        raise ValueError(f"CRC32C mismatch for {path}: {hashes['crc32c']} != manifest {spec['crc32c']}")
    return hashes


def validate_spec(spec, *, source_page=None, allowed_prefix=ALLOWED_URL_PREFIX):
    """Reject manifest entries that could not be a pinned direct object URL."""
    name = spec.get("name")
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("manifest filename must be a plain filename")
    if name.endswith(".part") or name == "manifest.json":
        raise ValueError(f"manifest filename is reserved: {name}")
    url = spec.get("url")
    if not isinstance(url, str) or not url.startswith(allowed_prefix):
        raise ValueError(f"manifest URL must start with {allowed_prefix}: {url!r}")
    parts = urllib.parse.urlsplit(url)
    if parts.query or parts.fragment or not parts.path.endswith("/" + name):
        raise ValueError(f"manifest URL must be a bare object URL ending in the filename: {url!r}")
    if "/download/" in parts.path or (source_page and url.startswith(source_page.rstrip("/"))):
        raise ValueError(f"manifest URL looks like the download page, not an object: {url!r}")
    generation = spec.get("generation")
    if not isinstance(generation, str) or not generation.isdigit():
        raise ValueError("manifest generation must be a decimal string")
    if type(spec.get("size")) is not int or spec["size"] <= 0:
        raise ValueError("manifest size must be a positive integer")
    crc = spec.get("crc32c")
    if not isinstance(crc, str) or len(base64.b64decode(crc, validate=True)) != 4:
        raise ValueError("manifest crc32c must be base64 of 4 bytes")
    return url + "?generation=" + generation


def _check_response_headers(response, spec, name):
    """Fail early when the object the server describes is not the pinned one."""
    published = response.headers.get("x-goog-generation")
    if published is not None and published != spec["generation"]:
        raise ValueError(f"{name}: server generation {published} != manifest {spec['generation']}")
    hashes = response.headers.get("x-goog-hash", "")
    for item in hashes.split(","):
        key, _, value = item.strip().partition("=")
        if key == "crc32c" and value != spec["crc32c"]:
            raise ValueError(f"{name}: server crc32c {value} != manifest {spec['crc32c']}")


def _content_length(response):
    value = response.headers.get("Content-Length")
    if value is None:
        return None
    if not value.isdigit():
        raise ValueError(f"invalid Content-Length header: {value!r}")
    return int(value)


def _sidecar_matches(sidecar, spec, url):
    """Return (ok, reason) describing whether an existing .part may be resumed.

    A partial without a sidecar (written by an older tool) is resumable: the
    pinned generation makes the remote object immutable, and the final CRC32C
    check rejects any partial that came from different bytes.
    """
    if not sidecar.exists():
        return True, "no provenance sidecar; final CRC32C check will verify"
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, f"unreadable sidecar ({type(exc).__name__})"
    expected = dict(url=url, size=spec["size"], crc32c=spec["crc32c"])
    if {key: record.get(key) for key in expected} != expected:
        return False, "sidecar provenance differs from manifest"
    return True, "sidecar matches manifest"


def _log(message):
    print(message, flush=True)


def download_file(spec, output, *, attempts=3, timeout=45, backoff=2.0, source_page=None,
                  allowed_prefix=ALLOWED_URL_PREFIX):
    """Download one manifest entry. Never touches a completed file that verifies."""
    url = validate_spec(spec, source_page=source_page, allowed_prefix=allowed_prefix)
    name = spec["name"]
    target = Path(output) / name
    if target.exists():
        return validate_file(target, spec)
    partial = target.with_name(name + ".part")
    sidecar = target.with_name(name + ".part.json")
    provenance = dict(url=url, size=spec["size"], crc32c=spec["crc32c"])
    if partial.exists():
        offset = partial.stat().st_size
        ok, reason = _sidecar_matches(sidecar, spec, url)
        if not ok or offset > spec["size"]:
            _log(f"{name}: discarding partial download ({reason if not ok else 'larger than manifest size'})")
            partial.unlink()
        else:
            _log(f"{name}: resuming partial download at {offset:,} bytes ({reason})")
    sidecar.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    last_error = None
    for attempt in range(attempts):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == spec["size"]:
            break
        if attempt:
            time.sleep(backoff * attempt)
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status not in (200, 206):
                    raise ValueError(f"{name}: unexpected HTTP status {response.status}")
                _check_response_headers(response, spec, name)
                length = _content_length(response)
                if offset and response.status == 206:
                    content_range = response.headers.get("Content-Range", "")
                    prefix = f"bytes {offset}-"
                    if not content_range.startswith(prefix):
                        raise ValueError(f"{name}: unexpected Content-Range {content_range!r}")
                    total = content_range.rpartition("/")[2]
                    if total != "*" and total != str(spec["size"]):
                        raise ValueError(f"{name}: server object size {total} != manifest {spec['size']}")
                    expected_length = spec["size"] - offset
                else:
                    if offset:
                        # Server ignored Range and sent the whole object; restart cleanly.
                        _log(f"{name}: server did not honor Range; restarting from the beginning")
                        offset = 0
                    expected_length = spec["size"]
                if length is not None and length != expected_length:
                    raise ValueError(f"{name}: Content-Length {length} != expected {expected_length}")
                progress_time = time.monotonic()
                with partial.open("r+b" if partial.exists() else "wb") as handle:
                    handle.seek(offset)
                    handle.truncate()
                    while chunk := response.read(CHUNK_SIZE):
                        if offset + len(chunk) > spec["size"]:
                            raise ValueError(f"{name}: download exceeds manifest size")
                        handle.write(chunk)
                        offset += len(chunk)
                        if time.monotonic() - progress_time >= 15:
                            _log(f"{name}: {offset / spec['size']:.0%}")
                            progress_time = time.monotonic()
            if offset == spec["size"]:
                break
            last_error = ValueError(f"{name}: connection ended at {offset:,} of {spec['size']:,} bytes")
            _log(f"{name}: incomplete transfer, will retry ({offset:,} bytes so far)")
        except (OSError, TimeoutError, http.client.HTTPException) as exc:
            last_error = exc
            _log(f"{name}: attempt {attempt + 1}/{attempts} failed: {type(exc).__name__}: {exc}")
    else:
        raise ValueError(f"{name}: download failed after {attempts} attempts") from last_error
    try:
        hashes = validate_file(partial, spec)
    except ValueError:
        # A full-size partial that fails CRC32C is corrupt; never resume from it again.
        _log(f"{name}: verification failed; removing corrupt partial download")
        partial.unlink()
        sidecar.unlink(missing_ok=True)
        raise
    partial.replace(target)
    sidecar.unlink(missing_ok=True)
    return hashes


def download(manifest, output, **options):
    """Download every manifest file; write manifest.json only after all verify."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    names = [spec.get("name") for spec in manifest["files"]]
    if len(set(names)) != len(names):
        raise ValueError("manifest filenames must be unique")
    records = []
    for spec in manifest["files"]:
        hashes = download_file(spec, output, source_page=manifest.get("source_page"), **options)
        records.append(dict(**spec, sha256=hashes["sha256"]))
        _log(f"Verified {spec['name']} ({hashes['size']:,} bytes)")
    receipt = dict(manifest, files=records, verified_at=datetime.now(timezone.utc).isoformat())
    temporary = output / "manifest.json.part"
    temporary.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    temporary.replace(output / "manifest.json")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=Path("data/raw/malecns-v1.0"))
    args = parser.parse_args(argv)
    return download(json.loads(args.manifest.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
