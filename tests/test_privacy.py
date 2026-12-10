"""Check tracked content for accidental publication of user identifiers."""

import hashlib
import io
import re
import struct
import subprocess
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "YouTube comment ID": re.compile(rb"Ug[A-Za-z0-9_-]{20,}"),
    "YouTube comment permalink": re.compile(
        rb"(?:[?&]|&amp;|%26)lc(?:=|%3D)[A-Za-z0-9_-]{20,}", re.I
    ),
    "Reddit comment permalink": re.compile(
        rb"(?:/(?:r|user)/[\w-]+)?/comments/[a-z0-9]+/[^/\s\"'<>]*/[a-z0-9]+"
        rb"(?=[/?#\s\"'<>),\]]|$)"
        rb"|(?:reddit\.com|redd\.it)/[^\s\"'<>]*(?:[?&]|&amp;)(?:comment|comment_id)=[a-z0-9]+",
        re.I,
    ),
    "email address": re.compile(
        rb"(?<![\w.+-])[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
        rb"(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}\b",
        re.I,
    ),
    "Steam64 ID": re.compile(rb"(?<!\d)7656119\d{10}(?!\d)"),
}
# Each exception covers exactly one authored test value in its original file.
SYNTHETIC_VALUES = {
    "tests/ml/test_data.py": Counter({
        ("Reddit comment permalink", b"/r/example/" + b"comments/testthread/title/testreply"): 1,
    }),
    "tests/recsys/test_recsys.py": Counter({("Steam64 ID", b"7656119" + b"8000000000"): 1}),
}


def _payloads(data: bytes):
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        # Pixel data can spell random tokens. Scan PNG text metadata, including compressed text.
        offset = 8
        while offset + 12 <= len(data):
            length, kind = struct.unpack_from(">I4s", data, offset)
            chunk = data[offset + 8:offset + 8 + length]
            if kind in {b"tEXt", b"eXIf"}:
                yield chunk
            elif kind == b"zTXt":
                keyword, compressed = chunk.split(b"\0", 1)
                yield keyword
                yield zlib.decompress(compressed[1:])
            elif kind == b"iTXt":
                keyword, fields = chunk.split(b"\0", 1)
                language, translated, message = fields[2:].split(b"\0", 2)
                yield b"\0".join((keyword, language, translated))
                yield zlib.decompress(message) if fields[0] else message
            offset += length + 12
    elif data.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for entry in archive.infolist():
                yield entry.filename.encode()
                if not entry.is_dir():
                    yield from _payloads(archive.read(entry))
    elif data.startswith(b"\x1f\x8b"):
        yield from _payloads(zlib.decompress(data, wbits=31))
    elif data.startswith((b"\xff\xfe", b"\xfe\xff")):
        yield data.decode("utf-16").encode()
    else:
        yield data


def _matches(data: bytes) -> Counter:
    return Counter(
        (kind, match.group())
        for payload in _payloads(data)
        for kind, pattern in PATTERNS.items()
        for match in pattern.finditer(payload)
    )


def test_tracked_files_contain_no_user_identifiers():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
    failures = []
    for raw_path in filter(None, tracked):
        path = raw_path.decode()
        file = ROOT / path
        content = str(file.readlink()).encode() if file.is_symlink() else file.read_bytes()
        path_matches = _matches(raw_path)
        matches = path_matches + _matches(content)
        label = f"tracked path {hashlib.sha256(raw_path).hexdigest()[:12]}" if path_matches else path
        allowed = SYNTHETIC_VALUES.get(path, Counter())
        if allowed - matches:
            failures.append(f"{label} (stale synthetic exception)")
        prohibited = Counter()
        for (kind, _), count in (matches - allowed).items():
            prohibited[kind] += count
        if prohibited:
            categories = ", ".join(f"{kind}: {count}" for kind, count in prohibited.items())
            failures.append(f"{label} ({categories})")
    assert not failures, "Remove identifiers from tracked files:\n" + "\n".join(failures)


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("YouTube comment ID", b"Ug" + b"A" * 20),
        ("YouTube comment permalink", b"&lc=" + b"B" * 20),
        ("Reddit comment permalink", b"https://old.reddit.com/r/test/" + b"comments/abc/_/def/"),
        ("email address", b"person+test" + b"@example.com"),
        ("Steam64 ID", b"7656119" + b"1234567890"),
    ],
)
def test_detector_recognises_supported_identifier_formats(kind, value):
    assert any(category == kind for category, _ in _matches(value))
