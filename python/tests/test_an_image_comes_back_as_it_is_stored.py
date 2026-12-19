"""An image comes back as it is stored, not only re-encoded as PNG.

``extract_image_bytes(page, keep_original=True)`` returns an image stored as
a JPEG as that JPEG; ``extract_image_streams`` returns every painted image
with every filter undone but a trailing image codec (or, with ``raw=True``,
as stored), its remaining filters, and the dictionary entries a caller needs
to judge the codec data.
"""

import zlib

import pdf_oxide


# A valid 1x1 baseline JPEG.
JPEG = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707"
    "070909080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20242e2720222c231c"
    "1c2837292c30313434341f27393d38323c2e333432ffc0000b080001000101011100"
    "ffc4001f0000010501010101010100000000000000000102030405060708090a0bffd9"
)


def _assemble(objects):
    out = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def _page_painting(image_dict, data):
    content = b"q 100 0 0 100 0 0 cm /Im0 Do Q"
    return _assemble(
        [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R "
            b"/Resources << /XObject << /Im0 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
            b"<< /Type /XObject /Subtype /Image "
            + image_dict
            + b" /Length %d >>\nstream\n" % len(data)
            + data
            + b"\nendstream",
        ]
    )


def test_a_jpeg_under_flate_comes_back_as_its_jpeg():
    compressed = zlib.compress(JPEG)
    pdf = _page_painting(
        b"/Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 "
        b"/Filter [/FlateDecode /DCTDecode] /Decode [1 0]",
        compressed,
    )
    doc = pdf_oxide.PdfDocument.from_bytes(pdf)
    (stream,) = doc.extract_image_streams(0)
    assert stream["data"] == JPEG
    assert stream["filters"] == ["DCTDecode"]
    assert stream["decode"] == [1.0, 0.0]
    assert stream["has_smask"] is False and stream["image_mask"] is False
    assert stream["paint_order"] == 0
    (raw,) = doc.extract_image_streams(0, raw=True)
    assert raw["data"] == compressed
    assert raw["filters"] == ["FlateDecode", "DCTDecode"]
    (handle,) = doc.page_image_handles(0)
    assert handle["decode"] == [1.0, 0.0] and handle["has_mask"] is False


def test_keep_original_returns_an_image_stored_as_a_jpeg_as_that_jpeg():
    pdf = _page_painting(
        b"/Width 16 /Height 16 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode", JPEG
    )
    doc = pdf_oxide.PdfDocument.from_bytes(pdf)
    (kept,) = doc.extract_image_bytes(0, keep_original=True)
    assert kept["format"] == "jpeg"
    assert kept["data"] == JPEG


def test_an_image_not_stored_as_a_jpeg_is_still_a_png():
    samples = zlib.compress(bytes(range(256)))
    pdf = _page_painting(
        b"/Width 16 /Height 16 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",
        samples,
    )
    doc = pdf_oxide.PdfDocument.from_bytes(pdf)
    for kept in (doc.extract_image_bytes(0, keep_original=True)[0], doc.extract_image_bytes(0)[0]):
        assert kept["format"] == "png"
        assert kept["data"].startswith(b"\x89PNG")
