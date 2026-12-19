"""Edits made after a PDF/A conversion reach reads, and regions erased before
the conversion stay erased. The conversion replaces the document; the
editor's record of which edits the reader has already seen must start again
with it, or the next edit is never read."""

from pdf_oxide import DocumentBuilder, PdfDocument


def pages(*texts):
    b = DocumentBuilder()
    for t in texts:
        b.a4_page().paragraph(t).done()
    return bytes(b.build())


def test_a_page_deleted_after_the_conversion_is_gone_from_reads():
    doc = PdfDocument.from_bytes(pages("First page", "Second page", "Third page"))
    doc.delete_page(0)
    doc.convert_to_pdf_a("2b")
    doc.delete_page(0)
    assert len(doc) == 1
    assert "Third page" in doc.extract_text(0)


def test_a_region_erased_before_the_conversion_stays_erased():
    doc = PdfDocument.from_bytes(pages("Erased words here"))
    doc.erase_region(0, 0.0, 0.0, 595.0, 842.0)
    assert "Erased" not in doc.extract_text(0)
    doc.convert_to_pdf_a("2b")
    assert "Erased" not in doc.extract_text(0)
