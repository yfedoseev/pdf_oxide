"""Read-only calls on one shared document must not raise 'Already borrowed'.

Several read methods took a mutable borrow of the document, so a second thread
calling any of them while the first was inside raised instead of waiting or
running beside it.
"""

import logging
import threading

import pytest

import pdf_oxide


THREADS = 4
ROUNDS = 12


@pytest.fixture(scope="module")
def shared_document():
    logging.disable(logging.CRITICAL)
    text = "\n\n".join(" ".join(["lorem ipsum dolor sit amet"] * 4) for _ in range(30))
    yield pdf_oxide.PdfDocument.from_bytes(pdf_oxide.Pdf.from_text(text).to_bytes())
    logging.disable(logging.NOTSET)


READS = {
    "extract_words": lambda d: d.extract_words(0),
    "extract_text_lines": lambda d: d.extract_text_lines(0),
    "extract_chars": lambda d: d.extract_chars(0),
    "extract_spans": lambda d: d.extract_spans(0),
    "to_plain_text": lambda d: d.to_plain_text(0),
    "to_plain_text_all": lambda d: d.to_plain_text_all(),
    "extract_tables": lambda d: d.extract_tables(0),
    "extract_images": lambda d: d.extract_images(0),
    "search": lambda d: d.search("lorem"),
    "extract_text": lambda d: d.extract_text(0),
    "to_markdown": lambda d: d.to_markdown(0),
}


@pytest.mark.parametrize("name", sorted(READS))
def test_threads_can_call_the_same_read_on_one_document(shared_document, name):
    read = READS[name]
    errors = []

    def run():
        try:
            for _ in range(ROUNDS):
                read(shared_document)
        except Exception as exc:  # noqa: BLE001 - the failure is the assertion
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=run) for _ in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
