"""The images a page paints can be listed without decoding any of them.

``extract_images`` decodes every image before it builds the dict that
reports the image's size and placement, so a caller measuring how much of a
page images cover paid for every image's pixels. ``page_image_handles``
gives the same keys read from the image dictionary and the content stream.
"""

import os
import pathlib
import sys
import zlib

import pytest

import pdf_oxide


def _pdf(side: int) -> bytes:
    """One page painting a Flate RGB image of ``side`` x ``side`` samples."""
    image = zlib.compress(bytes([200]) * (side * side * 3), 9)
    content = b"q 300 0 0 200 50 400 cm /Im0 Do Q"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /XObject /Subtype /Image /Width %d /Height %d "
        b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
        b"/Length %d >>\nstream\n" % (side, side, len(image)) + image + b"\nendstream",
    ]
    return _assemble(objs)


FIXTURE = (
    pathlib.Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "image_placements.pdf"
)


def _image_fixture() -> bytes:
    """The page the binding surface tests list images on.

    A 16 x 16 grey image painted upright at 200 x 100 from (50, 60), the
    same image a quarter turn round, and a 2 x 2 inline image.
    """
    content = (
        b"q 200 0 0 100 50 60 cm /Im0 Do Q\n"
        b"q 0 120 -80 0 500 100 cm /Im0 Do Q\n"
        b"q 30 0 0 30 10 700 cm BI /W 2 /H 2 /CS /G /BPC 8 ID \x10\x20\x30\x40 EI Q\n"
    )
    samples = bytes(range(0, 256))
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /XObject /Subtype /Image /Width 16 /Height 16 "
        b"/ColorSpace /DeviceGray /BitsPerComponent 8 /Length %d >>\nstream\n"
        % len(samples)
        + samples
        + b"\nendstream",
    ]
    return _assemble(objs)


def _assemble(objs) -> bytes:
    body = b"%PDF-1.4\n"
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(body))
        body += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(body)
    body += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    body += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    body += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objs) + 1,
        xref,
    )
    return body


def _rss() -> int:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def test_image_handles_carry_the_keys_extract_images_gives():
    doc = pdf_oxide.PdfDocument.from_bytes(_pdf(64))
    handles = doc.page_image_handles(0)
    images = doc.extract_images(0)
    assert len(handles) == len(images) == 1
    h, img = handles[0], images[0]
    for key in ("width", "height", "color_space", "bits_per_component", "rotation"):
        assert h[key] == img[key], key
    assert h["matrix"] == pytest.approx(img["matrix"])
    assert h["bbox"] == pytest.approx(img["bbox"])
    assert h["matrix"] == pytest.approx([300.0, 0.0, 0.0, 200.0, 50.0, 400.0])
    assert h["filters"] == ["FlateDecode"]
    assert h["is_inline"] is False
    assert h["inside_form"] is False
    assert h["paint_order"] == 0
    assert h["xobject_name"] == "Im0"
    assert h["indexed_base"] is None
    assert h["byte_size_compressed"] > 0


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/statm")
def test_image_handles_do_not_decode_the_image():
    # 3000 x 3000 RGB inflates to 27 MB; its stream is about 26 kB.
    doc = pdf_oxide.PdfDocument.from_bytes(_pdf(3000))
    before = _rss()
    handles = doc.page_image_handles(0)
    grown = _rss() - before
    assert handles[0]["width"] == 3000
    assert grown < 8 * 1024 * 1024, f"listing the images grew the process by {grown} bytes"


def test_the_shared_fixture_is_the_one_this_file_builds():
    # The bindings read this file; rewrite it with FIXTURE.write_bytes(_image_fixture()).
    assert FIXTURE.read_bytes() == _image_fixture()


def test_image_handles_on_the_shared_fixture():
    doc = pdf_oxide.PdfDocument(str(FIXTURE))
    handles = doc.page_image_handles(0)
    assert [h["is_inline"] for h in handles] == [False, False, True]
    assert handles[0]["matrix"] == pytest.approx([200, 0, 0, 100, 50, 60])
    assert handles[0]["bbox"] == pytest.approx((50, 60, 200, 100))
    assert handles[1]["rotation"] == 90
    assert handles[2]["width"] == 2 and handles[2]["color_space"] == "DeviceGray"
