"""Offline tests for the collection gateway internals (no network)."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from roboforge.gateway.gateway import REPO, _strip_images, IMG_EXT  # noqa: E402
from roboforge.gateway import gateway as gw  # noqa: E402


def test_repo_root_resolution():
    assert (REPO / "src" / "roboforge" / "gateway" / "gateway.py").exists()
    assert (REPO / ".env.example").exists()


def test_strip_images_writes_refs(tmp_path, monkeypatch):
    import base64, struct, zlib

    size = 8
    row = b"\x00" + b"\xff\x00\x00" * size
    raw = row * size

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    b64 = base64.b64encode(png).decode()

    gw.SESSION["dir"] = tmp_path
    (tmp_path / "images").mkdir()

    messages = [{"role": "user", "content": [
        {"type": "text", "text": "what color"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": "?"},
    ]}]
    out, refs = _strip_images(messages, 3)
    assert len(refs) == 1
    assert refs[0] == "images/0003_m0_p1.png"
    assert (tmp_path / refs[0]).read_bytes() == png
    # the message content keeps an ordered image_ref part with hash info
    part = out[0]["content"][1]
    assert part["type"] == "image_ref"
    assert part["bytes"] == len(png)
    assert part["sha1"] and len(part["sha1"]) == 40


def test_strip_images_passthrough_text_only(tmp_path, monkeypatch):
    gw.SESSION["dir"] = tmp_path
    (tmp_path / "images").mkdir()
    messages = [{"role": "user", "content": "plain text"}]
    out, refs = _strip_images(messages, 0)
    assert refs == []
    assert out == messages
