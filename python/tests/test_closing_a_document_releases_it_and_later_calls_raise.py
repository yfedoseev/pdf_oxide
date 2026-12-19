"""close() releases the document; the context manager and the async wrapper close it."""

import asyncio

import pytest

import pdf_oxide


def _pdf_bytes() -> bytes:
    from pdf_oxide import PdfDocument  # noqa: F401

    builder = getattr(pdf_oxide, "Pdf", None)
    if builder is None:
        pytest.skip("no builder available to make a test document")
    return builder.from_text("closing test").to_bytes()


def test_close_marks_the_document_closed_and_later_calls_raise():
    doc = pdf_oxide.PdfDocument.from_bytes(_pdf_bytes())
    assert doc.closed is False
    doc.close()
    assert doc.closed is True
    with pytest.raises(ValueError, match="closed"):
        doc.extract_text(0)
    doc.close()  # closing twice is harmless


def test_leaving_a_with_block_closes_the_document():
    with pdf_oxide.PdfDocument.from_bytes(_pdf_bytes()) as doc:
        assert doc.extract_text(0)
    assert doc.closed is True
    with pytest.raises(ValueError):
        doc.extract_text(0)


def test_a_closed_document_cannot_be_entered_again():
    doc = pdf_oxide.PdfDocument.from_bytes(_pdf_bytes())
    doc.close()
    with pytest.raises(ValueError), doc:
        pass


def test_leaving_an_async_with_block_closes_the_underlying_document():
    async def run():
        async with await pdf_oxide.AsyncPdfDocument.from_bytes(_pdf_bytes()) as doc:
            assert await doc.extract_text(0)
        return doc

    doc = asyncio.run(run())
    assert doc.doc.closed is True
