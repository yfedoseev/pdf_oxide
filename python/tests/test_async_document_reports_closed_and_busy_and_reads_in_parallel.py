"""The async wrapper's closed and busy errors, and a configurable pool."""

import asyncio

import pytest

import pdf_oxide
from pdf_oxide import AsyncPdfDocument, PdfOxideError


def _pdf() -> bytes:
    text = "\n\n".join(f"page text {i} " * 120 for i in range(3))
    return pdf_oxide.Pdf.from_text(text).to_bytes()


def test_a_closed_async_document_raises_a_clear_error():
    async def run():
        doc = await AsyncPdfDocument.from_bytes(_pdf())
        await doc.close()
        with pytest.raises(ValueError, match="closed"):
            await doc.extract_text(0)
        with pytest.raises(ValueError, match="closed"):
            doc.page_count  # noqa: B018 - reading the property is the call
        await doc.close()  # closing twice is harmless

    asyncio.run(run())


def test_concurrent_reads_with_a_larger_pool_give_the_serial_results():
    async def run():
        doc = await AsyncPdfDocument.from_bytes(_pdf(), max_workers=4)

        async def words():
            return [w.text for w in await doc.extract_words(0)]

        reads = (
            lambda: doc.extract_text(0),
            words,
            lambda: doc.to_plain_text(0),
        )
        serial = [await read() for read in reads]
        parallel = await asyncio.gather(*(reads[i % 3]() for i in range(12)))
        await doc.close()
        return serial, parallel

    serial, parallel = asyncio.run(run())
    assert parallel == [serial[i % 3] for i in range(12)]


def test_a_property_read_during_an_edit_says_the_document_is_busy():
    class Busy:
        closed = False

        @property
        def page_count(self):
            raise RuntimeError("Already borrowed")

    doc = AsyncPdfDocument.__new__(AsyncPdfDocument)
    doc._doc = Busy()  # no executor either: __del__ must cope
    with pytest.raises(PdfOxideError, match="await that call first"):
        _ = doc.page_count
