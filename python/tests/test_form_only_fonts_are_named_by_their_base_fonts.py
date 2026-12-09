"""Text inside a form XObject is named by its font's /BaseFont, not its resource key.

ISO 32000-1:2008 §7.8.3: "The scope of a resource name shall be local to a
particular content stream and shall be unrelated to externally known
identifiers for objects such as fonts." A key such as /F10 is therefore private
to the form; the name to report is the font dictionary's /BaseFont.

The fixture is a synthetic PDF built in code: the page declares no fonts, and
one text object inside the form switches between two fonts that only the form
defines, one with a /ToUnicode CMap and one without.
"""

from __future__ import annotations

import pdf_oxide


_PAGE = b"q 1 0 0 1 72 650 cm /Fm1 Do Q"
_FORM = b"BT /F10 12 Tf (x = ) Tj /F11 12 Tf (a + b) Tj ET"
_CMAP = (
    b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
    b"/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
    b"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
    b"4 beginbfchar\n<20> <0020>\n<2B> <002B>\n<61> <03B1>\n<62> <03B2>\nendbfchar\n"
    b"endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend"
)


def _stream(entries: bytes, body: bytes) -> bytes:
    return b"<< %s/Length %d >>\nstream\n%s\nendstream" % (entries, len(body), body)


def _form_switching_between_two_form_only_fonts() -> bytes:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        # No /Font on the page: both fonts are reachable only through the form.
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /XObject << /Fm1 7 0 R >> >> >>",
        _stream(b"", _PAGE),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Symbol /ToUnicode 8 0 R >>",
        _stream(
            b"/Type /XObject /Subtype /Form /BBox [0 0 200 20] "
            b"/Resources << /Font << /F10 5 0 R /F11 6 0 R >> >> ",
            _FORM,
        ),
        _stream(b"", _CMAP),
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


# Every glyph of the fixture with the base font that draws it.
_GLYPH_FONTS = [
    ("x", "Helvetica"),
    ("=", "Helvetica"),
    ("α", "Symbol"),
    ("+", "Symbol"),
    ("β", "Symbol"),
]


def _assert_named_by_base_font(what: str, items: list[tuple[str, str]]) -> None:
    # Select items by the glyph their text contains rather than by position, so
    # the check holds however the extractor groups glyphs into items.
    for glyph, font in _GLYPH_FONTS:
        fonts = [f for text, f in items if glyph in text]
        assert fonts, f"{what}: no item contains {glyph!r} in {items!r}"
        assert set(fonts) == {font}, f"{what}: {glyph!r} in {fonts!r}, want {font}"


def test_two_fonts_only_a_form_defines_are_named_by_their_base_fonts() -> None:
    doc = pdf_oxide.PdfDocument.from_bytes(_form_switching_between_two_form_only_fonts())

    # Control: the per-character path already reports the base fonts.
    _assert_named_by_base_font(
        "extract_chars", [(c.char, c.font_name) for c in doc.extract_chars(0)]
    )
    _assert_named_by_base_font(
        "extract_spans", [(s.text, s.font_name) for s in doc.extract_spans(0)]
    )
    _assert_named_by_base_font(
        "extract_words", [(w.text, w.font_name) for w in doc.extract_words(0)]
    )
