"""Region objects borrow the shared document, so threads can read regions of one document."""

import logging
import threading

import pdf_oxide


def test_threads_read_regions_of_one_document_at_the_same_time():
    logging.disable(logging.CRITICAL)
    text = "\n\n".join(" ".join(["lorem ipsum dolor sit amet"] * 4) for _ in range(30))
    doc = pdf_oxide.PdfDocument.from_bytes(pdf_oxide.Pdf.from_text(text).to_bytes())
    region = doc.within(0, (0.0, 0.0, 612.0, 792.0))
    errors = []

    def run(read):
        try:
            for _ in range(15):
                read()
        except BaseException as exc:  # noqa: BLE001 - a Rust panic is a BaseException
            errors.append(f"{type(exc).__name__}: {exc}")

    reads = [
        region.extract_words,
        region.extract_text_lines,
        region.extract_tables,
        region.extract_images,
        region.extract_paths,
    ]
    threads = [threading.Thread(target=run, args=(r,)) for r in reads]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    logging.disable(logging.NOTSET)
    assert not errors, errors
