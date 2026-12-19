"""An element added to a page can be looked up by its id."""

import os

import pdf_oxide


HERE = os.path.dirname(__file__)
FIXTURE = os.path.normpath(os.path.join(HERE, "..", "..", "tests", "fixtures", "simple.pdf"))


def test_get_element_finds_added_text():
    doc = pdf_oxide.PdfDocument(FIXTURE)
    page = doc.page(0)
    text_id = page.add_text("added", 72, 720)
    assert page.get_element(text_id) is not None
