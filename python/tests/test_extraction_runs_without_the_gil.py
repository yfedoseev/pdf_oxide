"""Extraction releases the GIL, so threads run in parallel.

``extract_text``, ``to_markdown``, ``to_html``, their ``_all`` forms and
``render_page`` touch no Python object while they work and ``PdfDocument`` is
``Send + Sync``, so the binding detaches from the interpreter for the duration
of the call. Holding the GIL through it made four threads 45 % slower than one.

Two things are pinned. Correctness: four threads extracting the same page of
one document concurrently get the same text as a serial call and raise
nothing — with the GIL released, concurrent calls on one document share a
borrow instead of queueing on the interpreter lock, and that must not surface
as ``RuntimeError: Already borrowed``. And the release itself, observed rather
than timed: while one thread is inside a single long Rust call, a thread that
only executes Python bytecode makes progress. With the GIL held for the whole
call no bytecode can run anywhere, so that count is zero.
"""

import os
import threading

import pdf_oxide


HERE = os.path.dirname(__file__)
FIXTURE = os.path.normpath(os.path.join(HERE, "..", "..", "tests", "fixtures", "simple.pdf"))


def _document():
    return pdf_oxide.PdfDocument(FIXTURE)


def _long_document():
    """Forty pages of paragraphs, so one ``to_markdown_all`` runs long enough
    for another thread to be observed while it does."""
    b = pdf_oxide.DocumentBuilder()
    for page in range(40):
        p = b.letter_page().font("Helvetica", 10)
        for line in range(40):
            p = p.at(54, 740 - line * 16).paragraph(
                f"Page {page} line {line}: the quick brown fox jumps over the lazy dog "
                "while the interpreter lock is not held."
            )
        p.done()
    return pdf_oxide.PdfDocument.from_bytes(b.build())


def test_concurrent_calls_on_one_document_agree_with_a_serial_call():
    doc = _document()
    expected = doc.extract_text(0)
    results = [None] * 4
    errors = []

    def work(i):
        try:
            for _ in range(20):
                results[i] = doc.extract_text(0)
        except Exception as exc:  # noqa: BLE001 — reported by the assertion
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [], f"concurrent extraction raised: {errors!r}"
    assert results == [expected] * 4


def test_a_pure_python_thread_progresses_during_one_long_call():
    doc = _long_document()
    started = threading.Event()
    finished = threading.Event()
    out = {}

    def convert():
        started.set()
        out["md"] = doc.to_markdown_all()
        finished.set()

    worker = threading.Thread(target=convert)
    worker.start()
    started.wait()
    ticks = 0
    while not finished.is_set():
        ticks += 1
    worker.join()
    assert "Page 39 line 39" in out["md"]
    # With the GIL held for the whole conversion the counting loop cannot run
    # a single iteration between `started` and `finished`; released, it runs
    # hundreds of thousands. The bar is far above what thread start-up alone
    # could contribute.
    assert ticks > 10_000, f"the pure-Python thread ticked only {ticks} times during the call"
