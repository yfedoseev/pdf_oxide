"""Long-running calls release the GIL while they work.

Only six methods released it. Every other extraction, search, rendering and
save call -- and the TSA client's network round trip, up to its 30 s timeout --
held it, so no other Python thread could run meanwhile and the asyncio
wrappers blocked the event loop they promise to leave free.
"""

import http.server
import threading
import time
from functools import partial

import pytest

import pdf_oxide


def _heavy_page_pdf() -> bytes:
    """One page of 24,000 short words: enough work to take a while."""
    ops = []
    for row in range(600):
        for col in range(40):
            ops.append(f"BT /F1 4 Tf {10 + col * 15} {3030 - row * 5} Td (w{row}x{col}) Tj ET")
    content = "\n".join(ops).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 3042] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def _many_page_pdf(pages: int, streams: int = 1) -> bytes:
    """`pages` pages that take turns with `streams` heavy content streams.

    With one stream the file stays small, which is enough for a call that reads
    every page. A call that reads a shared stream once needs a stream a page.
    """
    ops = []
    for row in range(150):
        for col in range(40):
            ops.append(f"BT /F1 4 Tf {10 + col * 15} {780 - row * 5} Td (w{row}x{col}) Tj ET")
    content = "\n".join(ops).encode()
    font, first_stream = 3, 4
    first_page = first_stream + streams
    kids = " ".join(f"{first_page + i} 0 R" for i in range(pages))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    objects += [b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream"] * streams
    objects += [
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font} 0 R >> >> "
            f"/Contents {first_stream + i % streams} 0 R >>"
        ).encode()
        for i in range(pages)
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def _longest_stall(call) -> tuple[float, float]:
    """Run `call` on a thread; return (its duration, the main thread's longest stall)."""
    done = threading.Event()
    timing = {}

    def worker():
        started = time.perf_counter()
        call()
        timing["duration"] = time.perf_counter() - started
        done.set()

    thread = threading.Thread(target=worker)
    last = time.perf_counter()
    longest = 0.0
    thread.start()
    while not done.is_set():
        now = time.perf_counter()
        longest = max(longest, now - last)
        last = now
    thread.join()
    return timing["duration"], longest


CALLS = {
    "extract_words": lambda doc: doc.extract_words(0),
    "extract_chars": lambda doc: doc.extract_chars(0),
    "extract_text_lines": lambda doc: doc.extract_text_lines(0),
    "extract_spans": lambda doc: doc.extract_spans(0),
    "extract_tables": lambda doc: doc.extract_tables(0),
    "to_plain_text": lambda doc: doc.to_plain_text(0),
    "to_plain_text_all": lambda doc: doc.to_plain_text_all(),
    "search": lambda doc: doc.search("w149x39"),
}


def _assert_other_threads_run(name, data, call) -> None:
    """`call` on a document fresh from `data` leaves the main thread running.

    Each round reads a new document: a page read once is kept, and reading it
    again is too short to measure. A held GIL stalls the main thread for the
    whole call in every round; a busy machine stalls it now and then, so one
    round that is free of it is enough.
    """
    rounds = []
    for _ in range(5):
        doc = pdf_oxide.PdfDocument.from_bytes(data)
        duration, stall = _longest_stall(partial(call, doc))
        assert duration > 0.02, f"{name} took {duration * 1000:.1f} ms, too short to measure"
        rounds.append(f"{stall:.3f}s of {duration:.3f}s")
        if stall < duration * 0.5:
            return
    pytest.fail(f"{name}: main thread stalled " + ", ".join(rounds))


@pytest.mark.parametrize("name", sorted(CALLS))
def test_extraction_lets_other_threads_run(name):
    _assert_other_threads_run(name, _heavy_page_pdf(), CALLS[name])


def test_a_timestamp_request_lets_other_threads_run():
    """The TSA's reply comes from a Python thread: it can only be served if
    the request releases the GIL while it waits."""
    served = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            served.set()
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"\x30\x00")

        def log_message(self, format, *args):  # noqa: A002 - the base signature
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = None
        try:
            client = pdf_oxide.TsaClient(
                f"http://127.0.0.1:{server.server_port}/tsr", timeout_seconds=5
            )
        except NotImplementedError:
            pytest.skip("built without the tsa-client feature")
        assert client is not None
        started = time.perf_counter()
        with pytest.raises(RuntimeError):  # the reply is not a TimeStampResp
            client.request_timestamp(b"data")
        assert served.is_set(), "the server thread never ran during the request"
        assert time.perf_counter() - started < 4.5
    finally:
        server.shutdown()


def test_building_the_search_index_lets_other_threads_run():
    # The first build reads every page; a second would find the index built.
    _assert_other_threads_run("prepare_search", _many_page_pdf(8), lambda doc: doc.prepare_search())


def test_a_conversion_to_pdf_a_lets_other_threads_run():
    # A stream that pages share is read once, so each page has its own.
    _assert_other_threads_run(
        "convert_to_pdf_a",
        _many_page_pdf(16, streams=16),
        lambda doc: doc.convert_to_pdf_a("2b"),
    )
