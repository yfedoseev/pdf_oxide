"""A line's words and characters are built once and handed out again.

``TextLine.words`` rebuilt every word (and copied each word's characters)
on every access, so walking ``line.words`` in a loop copied the whole nested
list each time round. The objects are now built on first access and the same
ones are returned after, with the same values.
"""

import pdf_oxide


def _two_line_pdf() -> bytes:
    content = (
        b"BT /F1 12 Tf 20 150 Td (Alpha Beta) Tj ET BT /F1 12 Tf 20 120 Td (Gamma Delta) Tj ET"
    )
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
    ]
    body = b"%PDF-1.7\n"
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


def test_line_words_are_the_same_objects_on_every_access():
    doc = pdf_oxide.PdfDocument.from_bytes(_two_line_pdf())
    lines = doc.extract_text_lines(0)
    assert len(lines) == 2
    for line in lines:
        first = line.words
        second = line.words
        assert [w.text for w in first] == line.text.split()
        assert len(first) == len(second)
        assert all(a is b for a, b in zip(first, second, strict=False))
        # A fresh list each time: changing it leaves the line alone.
        first.clear()
        assert len(line.words) == len(second)


def test_word_and_line_chars_are_the_same_objects_on_every_access():
    doc = pdf_oxide.PdfDocument.from_bytes(_two_line_pdf())
    line = doc.extract_text_lines(0)[0]
    assert all(a is b for a, b in zip(line.chars, line.chars, strict=False))
    assert "".join(c.char for c in line.chars) == line.text.replace(" ", "")
    word = line.words[0]
    assert [c.char for c in word.chars] == list(word.text)
    assert all(a is b for a, b in zip(word.chars, word.chars, strict=False))
    assert word.font_name == word.chars[0].font_name


_CHAR_FIELDS = (
    "char",
    "bbox",
    "font_name",
    "font_size",
    "font_weight",
    "is_italic",
    "is_monospace",
    "color",
    "stroke_color",
    "render_mode",
    "is_visible",
    "rotation_degrees",
    "origin_x",
    "origin_y",
    "advance_width",
    "mcid",
    "synthetic",
    "sequence",
    "ascent",
    "descent",
    "rendered_advance",
    "matrix",
    "font_ascent",
    "font_descent",
)


def _fields(obj, names):
    return tuple(getattr(obj, n) for n in names if hasattr(obj, n))


def test_characters_read_through_a_line_or_a_word_carry_every_value():
    # A line's words and characters read the words the line holds instead of
    # copies; every value is the one the page's own word read gives.
    doc = pdf_oxide.PdfDocument.from_bytes(_two_line_pdf())
    page_words = doc.extract_words(0)
    expected = [_fields(c, _CHAR_FIELDS) for w in page_words for c in w.chars]
    lines = doc.extract_text_lines(0)
    through_words = [
        _fields(c, _CHAR_FIELDS) for line in lines for w in line.words for c in w.chars
    ]
    through_lines = [_fields(c, _CHAR_FIELDS) for line in lines for c in line.chars]
    assert expected and through_words == expected
    assert through_lines == expected
    word_fields = (
        "text",
        "bbox",
        "font_name",
        "font_size",
        "is_bold",
        "is_italic",
        "sequence",
        "rotation_degrees",
    )
    assert [_fields(w, word_fields) for line in lines for w in line.words] == [
        _fields(w, word_fields) for w in page_words
    ]
    # A word outlives the line it was read from.
    word = lines[0].words[0]
    del lines
    assert [c.char for c in word.chars] == list(word.text)
