"""Serialising a document, merging another into it and extracting a page's
images let other Python threads run while they work.

``prepare_search`` already has such a test (``test_long_calls_release_the_gil``);
these three calls did the long part with the GIL released but nothing proved
it, so a change that moved the work back under the GIL would pass every
functional test and block every other thread for the length of the call.

Each test builds an input large enough for the call to take a measurable time
and checks that the main thread, spinning meanwhile, is never stalled for most
of that time.
"""

import random
import threading
import time
import zlib

import pytest

import pdf_oxide


def _assemble(objects: list[bytes]) -> bytes:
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


def _page_with_stream(
    content: bytes, extra_resources: bytes = b"", filter_: bytes = b""
) -> list[bytes]:
    return [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << " + extra_resources + b" >> /Contents 4 0 R >>",
        b"<< /Length %d %s >>\nstream\n" % (len(content), filter_) + content + b"\nendstream",
    ]


def _large_uncompressed_stream_pdf(megabytes: int) -> bytes:
    """A page whose content stream is `megabytes` of comment text, unfiltered:
    saving with ``compress=True`` has to deflate all of it."""
    rng = random.Random(7)
    chunk = b"% " + rng.randbytes(2048).hex().encode() + b"\n"
    content = chunk * (megabytes * 1024 * 1024 // len(chunk))
    return _assemble(_page_with_stream(content))


def _large_image_pdf(side: int) -> bytes:
    """A page showing one `side` x `side` RGB image, Flate-compressed."""
    raw = zlib.compress(bytes(side * side * 3), 1)
    objects = _page_with_stream(
        b"q 400 0 0 400 50 200 cm /Im0 Do Q",
        extra_resources=b"/XObject << /Im0 5 0 R >>",
    ) + [
        b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB "
        b"/BitsPerComponent 8 /Filter /FlateDecode /Length %d >>\nstream\n"
        % (side, side, len(raw))
        + raw
        + b"\nendstream"
    ]
    return _assemble(objects)


def _longest_stall(call) -> tuple[float, float]:
    """Run `call` on a thread; return (its duration, the main thread's longest stall).

    An exception in the call ends the wait and is raised here, so a failing
    call fails the test and cannot leave the main thread spinning.
    """
    done = threading.Event()
    timing = {}

    def worker():
        started = time.perf_counter()
        try:
            call()
        except BaseException as error:  # noqa: BLE001 - re-raised on the main thread
            timing["error"] = error
        finally:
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
    if "error" in timing:
        raise timing["error"]
    return timing["duration"], longest


def _assert_other_threads_run(name: str, prepare) -> None:
    """The call `prepare` returns leaves the main thread running.

    A held GIL stalls the main thread for the whole call in every round; a busy
    machine stalls it now and then, so one round that is free of it is enough.
    """
    rounds = []
    for _ in range(5):
        duration, stall = _longest_stall(prepare())
        assert duration > 0.02, f"{name} took {duration * 1000:.1f} ms, too short to measure"
        rounds.append(f"{stall:.3f}s of {duration:.3f}s")
        if stall < duration * 0.5:
            return
    pytest.fail(f"{name}: main thread stalled " + ", ".join(rounds))


def test_saving_to_bytes_lets_other_threads_run():
    data = _large_uncompressed_stream_pdf(48)

    def prepare():
        doc = pdf_oxide.PdfDocument.from_bytes(data)
        return lambda: doc.to_bytes(compress=True, garbage_collect=True)

    _assert_other_threads_run("to_bytes", prepare)


def test_merging_a_document_lets_other_threads_run():
    small = _large_uncompressed_stream_pdf(1)
    source = _large_uncompressed_stream_pdf(96)

    def prepare():
        target = pdf_oxide.PdfDocument.from_bytes(small)
        return lambda: target.merge_from(source)

    _assert_other_threads_run("merge_from", prepare)


def test_extracting_images_lets_other_threads_run():
    data = _large_image_pdf(6000)

    def prepare():
        doc = pdf_oxide.PdfDocument.from_bytes(data)
        return lambda: doc.extract_images(0)

    _assert_other_threads_run("extract_images", prepare)
