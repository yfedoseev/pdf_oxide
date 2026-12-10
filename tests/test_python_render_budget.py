"""Tests for the render pixel-budget surface: the max_output_pixels kwarg
and the achieved-scale reporting.

Over the budget the renderer reduces the scale to fit instead of failing;
these lock in that the limit is settable per call and the achieved scale
is knowable from the result. The budget is respected on the pre-ceil
raster (the integer dimensions are ceiled, so width*height can exceed it
by the ceil slack); the reported scale must reproduce the width.

Rust-core equivalent: tests/test_render_achieved_scale.rs. These tests run
against a built extension (CI); the local venv carries the released
binding, not the tree.
"""

import struct

import pytest

from pdf_oxide import PdfDocument


def _big_page_bytes() -> bytes:
    """A 2000x2000 pt page: 4167x4167 at 150 dpi, over the 16 Mpx default."""
    content = b"q Q\n"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 2000 2000] "
        b"/Resources << >> /Contents 4 0 R >>",
        b"<< /Length 4 >>\nstream\n" + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    return bytes(out)


@pytest.fixture()
def big_page_doc():
    return PdfDocument.from_bytes(_big_page_bytes())


def _png_size(buf: bytes):
    # IHDR: width and height are big-endian u32 at bytes 16..24.
    return struct.unpack(">II", buf[16:24])


def test_render_page_max_output_pixels_kwarg(big_page_doc):
    reduced = big_page_doc.render_page(0, dpi=150, max_output_pixels=10_000_000)
    w, h = _png_size(reduced)
    assert (w - 1) * (h - 1) <= 10_000_000
    assert (w, h) != (4167, 4167)

    full = big_page_doc.render_page(0, dpi=150, max_output_pixels=(1 << 64) - 1)
    assert _png_size(full) == (4167, 4167)


def test_render_page_default_budget_reduces(big_page_doc):
    # 4167^2 = 17.4 Mpx over the 16 Mpx default: the documented 4000x4000.
    w, h = _png_size(big_page_doc.render_page(0, dpi=150))
    assert (w, h) == (4000, 4000)


def test_render_pixmap_reports_scale(big_page_doc):
    px = big_page_doc.render_pixmap(0, dpi=150, max_output_pixels=10_000_000)
    assert px.scale < 150 / 72 - 0.01
    assert (px.width - 1) * (px.height - 1) <= 10_000_000


def test_render_page_info_reports_achieved_scale(big_page_doc):
    info = big_page_doc.render_page_info(0, dpi=150)
    assert (info.width, info.height) == (4000, 4000)
    assert info.scale < 150 / 72 - 0.01