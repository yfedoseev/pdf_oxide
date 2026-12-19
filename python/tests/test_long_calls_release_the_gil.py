"""Long-running calls release the GIL while they work.

Only six methods released it. Every other extraction, search, rendering and
save call -- and the TSA client's network round trip, up to its 30 s timeout --
held it, so no other Python thread could run meanwhile and the asyncio
wrappers blocked the event loop they promise to leave free.
"""

import http.server
import threading
import time

import pytest

import pdf_oxide


def _heavy_page_pdf() -> bytes:
    """One page of 6000 short words: enough work to take a while."""
    ops = []
    for row in range(150):
        for col in range(40):
            ops.append(f"BT /F1 4 Tf {10 + col * 15} {780 - row * 5} Td (w{row}x{col}) Tj ET")
    content = "\n".join(ops).encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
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


def _many_page_pdf(pages: int) -> bytes:
    """`pages` pages that share one heavy content stream: the work scales with
    the page count, the file stays small."""
    ops = []
    for row in range(150):
        for col in range(40):
            ops.append(f"BT /F1 4 Tf {10 + col * 15} {780 - row * 5} Td (w{row}x{col}) Tj ET")
    content = "\n".join(ops).encode()
    font, stream = 3, 4
    first_page = 5
    kids = " ".join(f"{first_page + i} 0 R" for i in range(pages))
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
    ] + [
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {stream} 0 R >>"
        ).encode()
        for _ in range(pages)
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


@pytest.mark.parametrize("name", sorted(CALLS))
def test_extraction_lets_other_threads_run(name):
    doc = pdf_oxide.PdfDocument.from_bytes(_heavy_page_pdf())
    call = CALLS[name]
    call(doc)  # warm the page cache so the measured call is the work itself
    duration, stall = _longest_stall(lambda: call(doc))
    if duration < 0.02:
        pytest.skip(f"{name} took {duration * 1000:.1f} ms, too short to measure")
    # Holding the GIL stalls the main thread for the whole call.
    assert stall < duration * 0.5, f"{name}: main thread stalled {stall:.3f}s of {duration:.3f}s"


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
    # The first build reads every page (about 0.4 s a page here), so it is long
    # enough to measure; a second call would find the index already built.
    doc = pdf_oxide.PdfDocument.from_bytes(_many_page_pdf(2))
    duration, stall = _longest_stall(doc.prepare_search)
    if duration < 0.05:
        pytest.skip(f"prepare_search took {duration * 1000:.1f} ms, too short to measure")
    assert stall < duration * 0.5, (
        f"prepare_search: main thread stalled {stall:.3f}s of {duration:.3f}s"
    )
