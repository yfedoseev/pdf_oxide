"""Opening a document with ``strict=True`` refuses a page whose font cannot
be built, raising ``PdfParseError`` that names the font, instead of
extracting it with substitute metrics."""

import pytest

import pdf_oxide
from pdf_oxide._errors import PdfParseError


def _page_with_unreadable_font() -> bytes:
    content = b"BT /F1 12 Tf 20 150 Td (Sound text) Tj /F2 12 Tf 0 -20 Td (Other text) Tj ET"
    bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"[ 1 2 3 ]",
    ]
    out = b"%PDF-1.7\n"
    offsets = []
    for i, body in enumerate(bodies):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % (i + 1) + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(bodies) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(bodies) + 1,
        xref,
    )
    return out


def test_strict_mode_raises_a_parse_error_naming_the_font():
    doc = pdf_oxide.PdfDocument.from_bytes(_page_with_unreadable_font(), strict=True)
    with pytest.raises(PdfParseError, match="F2"):
        doc.extract_text(0)


def test_the_default_mode_extracts_the_page():
    doc = pdf_oxide.PdfDocument.from_bytes(_page_with_unreadable_font())
    assert "Sound text" in doc.extract_text(0)


def test_strict_mode_survives_an_edit():
    doc = pdf_oxide.PdfDocument.from_bytes(_page_with_unreadable_font(), strict=True)
    doc.set_title("Edited")
    with pytest.raises(PdfParseError, match="F2"):
        doc.extract_text(0)


def test_the_password_constructors_take_strict():
    doc = pdf_oxide.PdfDocument.open_with_password_from_bytes(
        _page_with_unreadable_font(), "", strict=True
    )
    with pytest.raises(PdfParseError, match="F2"):
        doc.extract_text(0)
