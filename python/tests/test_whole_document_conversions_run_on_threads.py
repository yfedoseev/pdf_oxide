"""The whole-document conversions take ``parallel`` and ``threads``.

``to_markdown_all``, ``to_plain_text_all`` and ``to_html_all`` can convert the
pages on several threads sharing the one document. What the threads produce
is checked in the Rust tests; here only that the arguments exist, are
accepted, and return what a serial call returns.
"""

import pdf_oxide


def _document():
    b = pdf_oxide.DocumentBuilder()
    for page in range(6):
        p = b.letter_page().font("Helvetica", 10)
        for line in range(5):
            p = p.at(54, 740 - line * 16).paragraph(f"Page {page} line {line} of the text.")
        p.done()
    return b.build()


def test_whole_document_conversions_on_threads_match_a_serial_call():
    data = _document()
    for name in ("to_markdown_all", "to_plain_text_all", "to_html_all"):
        serial = getattr(pdf_oxide.PdfDocument.from_bytes(data), name)()
        assert "Page 5 line 4" in serial, name
        on_threads = getattr(pdf_oxide.PdfDocument.from_bytes(data), name)(parallel=True)
        assert on_threads == serial, name
        counted = getattr(pdf_oxide.PdfDocument.from_bytes(data), name)(threads=3)
        assert counted == serial, name
