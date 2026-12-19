"""Reads after a destructive redaction see the redacted document.

`apply_redactions_destructive` removed the text from the document being
edited, but the document's reads kept the view taken before the edit, so
`extract_text` went on returning the words the redaction had removed.
"""

import pdf_oxide


def _page(text: bytes) -> bytes:
    content = b"BT /F1 24 Tf 72 700 Td (" + text + b") Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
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


def test_reads_after_a_destructive_redaction_do_not_return_the_redacted_text():
    doc = pdf_oxide.PdfDocument.from_bytes(_page(b"secret word"))
    assert "secret" in doc.extract_text(0)
    doc.add_redaction(0, (60.0, 690.0, 400.0, 730.0))
    doc.apply_redactions_destructive()
    assert "secret" not in doc.extract_text(0)


def test_erasing_a_region_is_seen_the_same_by_every_later_read():
    doc = pdf_oxide.PdfDocument.from_bytes(_page(b"secret word"))
    doc.erase_regions(0, [(60.0, 690.0, 400.0, 730.0)])
    first = doc.extract_text(0)
    doc.rotate_page(0, 90)
    second = doc.extract_text(0)
    assert "secret" not in first
    assert first == second, "an edit made after the erase changed what the erase hides"


def test_clearing_erase_regions_is_seen_by_the_next_read():
    doc = pdf_oxide.PdfDocument.from_bytes(_page(b"secret word"))
    doc.erase_regions(0, [(60.0, 690.0, 400.0, 730.0)])
    assert "secret" not in doc.extract_text(0)
    doc.clear_erase_regions(0)
    assert "secret" in doc.extract_text(0)


def _two_pages() -> bytes:
    pages = [
        b"BT /F1 24 Tf 72 700 Td (secret one) Tj ET",
        b"BT /F1 24 Tf 72 700 Td (plain two) Tj ET",
    ]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R "
        b"/Resources << /Font << /F1 7 0 R >> >> >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R "
        b"/Resources << /Font << /F1 7 0 R >> >> >>",
    ]
    objects += [b"<< /Length %d >>\nstream\n%s\nendstream" % (len(c), c) for c in pages]
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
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


def test_an_erased_region_moves_with_its_page():
    doc = pdf_oxide.PdfDocument.from_bytes(_two_pages())
    doc.erase_regions(0, [(60.0, 690.0, 400.0, 730.0)])
    doc.move_page(0, 1)
    assert "plain" in doc.extract_text(0), "the other page's text was hidden"
    assert "secret" not in doc.extract_text(1), "the moved page lost its erased region"


def test_an_erased_region_stays_with_its_page_when_the_page_before_it_is_deleted():
    doc = pdf_oxide.PdfDocument.from_bytes(_two_pages())
    doc.erase_regions(1, [(60.0, 690.0, 400.0, 730.0)])
    doc.delete_page(0)
    assert "plain" not in doc.extract_text(0), "the page lost its erased region"


def test_one_erase_writes_one_cover():
    doc = pdf_oxide.PdfDocument.from_bytes(_page(b"secret word"))
    doc.erase_region(0, 60.0, 690.0, 400.0, 730.0)
    saved = bytes(
        doc.to_bytes(compress=False, garbage_collect=False, linearize=False, object_streams=False)
    )
    assert saved.count(b"re f\n") == 1, "the erased region was recorded more than once"
