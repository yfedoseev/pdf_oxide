"""Reads see the document as edited, not as opened.

`page_count` consulted the editor, but `len(doc)`, `doc[i]`, iteration and
extraction read the document as it was opened: after `delete_page(0)` a
ten-page document reported `page_count == 9` and `len(doc) == 10`, and
`doc[9]` still worked.
"""

import pdf_oxide


def _three_pages():
    b = pdf_oxide.DocumentBuilder()
    for text in ("first", "second", "third"):
        b.letter_page().at(72, 700).text(text).done()
    return pdf_oxide.PdfDocument.from_bytes(b.build())


def test_page_access_follows_a_deletion():
    doc = _three_pages()
    doc.delete_page(0)
    assert doc.page_count == 2
    assert len(doc) == 2
    assert len(list(doc)) == 2
    assert len(list(doc.pages)) == 2
    try:
        doc[2]
    except IndexError:
        pass
    else:
        raise AssertionError("doc[2] exists after deleting one of three pages")


def test_extraction_reads_the_edited_document():
    doc = _three_pages()
    doc.delete_page(0)
    assert "second" in doc.extract_text(0)
    assert "second" in doc[0].text
    assert "third" in doc.extract_text(1)
