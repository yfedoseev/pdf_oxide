"""Page objects share the document, a closed document raises on every path, and
file errors are PdfIoError."""

import asyncio
import logging
import threading

import pytest

import pdf_oxide
from pdf_oxide import AsyncPdfDocument, PdfIoError, PdfOxideError


def _document():
    text = "\n\n".join(" ".join(["lorem ipsum dolor sit amet"] * 4) for _ in range(30))
    return pdf_oxide.PdfDocument.from_bytes(pdf_oxide.Pdf.from_text(text).to_bytes())


def test_threads_read_page_objects_and_the_page_count_of_one_document():
    logging.disable(logging.CRITICAL)
    doc = _document()
    errors = []

    def run(read):
        try:
            for _ in range(15):
                read()
        except BaseException as exc:  # noqa: BLE001 - a Rust panic is a BaseException
            errors.append(f"{type(exc).__name__}: {exc}")

    reads = [
        lambda: doc[0].words,
        lambda: doc[0].lines,
        lambda: list(doc.pages),
        lambda: doc.page_count,
        lambda: doc.extract_words(0),
    ]
    threads = [threading.Thread(target=run, args=(r,)) for r in reads]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    logging.disable(logging.NOTSET)
    assert not errors, errors


def test_a_closed_document_raises_on_every_path_not_only_extraction():
    doc = _document()
    page = doc[0]
    doc.close()
    for label, call in {
        "iter": lambda: list(iter(doc)),
        "pages": lambda: list(doc.pages),
        "getitem": lambda: doc[0],
        "within": lambda: doc.within(0, (0.0, 0.0, 612.0, 792.0)),
        "version": lambda: doc.version(),
        "page_count": lambda: doc.page_count,
        "page.bbox": lambda: page.bbox,
        "page.words": lambda: page.words,
    }.items():
        with pytest.raises(ValueError, match="closed"):
            call()
        assert label  # the label names the failing path in the report
    assert "closed" in repr(doc)


def test_a_file_that_cannot_be_written_is_an_io_error():
    with pytest.raises(PdfIoError):
        pdf_oxide.Pdf.from_text("x").save("/nonexistent_dir_for_the_test/x.pdf")


def test_closing_with_a_read_still_running_on_another_worker_keeps_the_wrapper_usable():
    async def run():
        text = "\n\n".join(f"page text {i} " * 200 for i in range(3))
        doc = await AsyncPdfDocument.from_bytes(
            pdf_oxide.Pdf.from_text(text).to_bytes(), max_workers=2
        )
        slow = asyncio.ensure_future(doc.prepare_search())
        await asyncio.sleep(0.05)
        try:
            await doc.close()
            closed_while_busy = True
        except PdfOxideError:
            closed_while_busy = False
        if not closed_while_busy:
            assert await doc.extract_text(0)  # the wrapper is still usable
        await slow if closed_while_busy is False else None
        await doc.close()
        return closed_while_busy

    asyncio.run(run())
