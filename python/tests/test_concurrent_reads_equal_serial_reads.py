"""Threads reading one shared document get what a serial read gets.

Extraction releases the GIL, so a thread pool over one ``PdfDocument`` really
does run concurrently. The Rust suite pins the semantics
(``tests/test_concurrent_reads_equal_serial_reads.rs``); this pins that the
binding, used the way a Python caller uses it, returns the same page for the
same index however the pages are spread over threads. Two defects returned
another page's text under exactly this use.
"""

from concurrent.futures import ThreadPoolExecutor

import pdf_oxide


PAGES = 90


def _fixture():
    """90 pages over two subtrees, the first claiming one page more than
    loads; each page has an uncompressed stream drawing its own form, and the
    form's ``/F1`` repeats a name only even pages define at page level."""
    objs = {}
    ids = lambda k: (10 + 4 * k, 11 + 4 * k, 12 + 4 * k, 13 + 4 * k)  # noqa: E731
    left = 6
    refs = lambda ks: " ".join(f"{ids(k)[0]} 0 R" for k in ks)  # noqa: E731
    objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[2] = f"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count {PAGES + 1} >>".encode()
    objs[3] = (
        f"<< /Type /Pages /Parent 2 0 R /Kids [{refs(range(left - 1))} 99999 0 R] /Count {left} >>"
    ).encode()
    objs[4] = (
        f"<< /Type /Pages /Parent 2 0 R /Kids [{refs(range(left - 1, PAGES))}] "
        f"/Count {PAGES - (left - 1)} >>"
    ).encode()
    objs[5] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"
    for k in range(PAGES):
        page, content, form, font = ids(k)
        parent = 3 if k < left - 1 else 4
        page_font = "/Font << /F1 5 0 R >> " if k % 2 == 0 else ""
        objs[page] = (
            f"<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 400 400] "
            f"/Resources << {page_font}/XObject << /Fm0 {form} 0 R >> >> "
            f"/Contents {content} 0 R >>"
        ).encode()
        text = "q 0.8 0 0 0.8 0 0 cm /Fm0 Do Q\n"
        if k % 2 == 0:
            text += f"BT /F1 10 Tf 20 360 Td (Header of page {k}) Tj ET\n"
        data = text.encode()
        objs[content] = b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"
        body = (
            f"BT /F1 11 Tf 30 200 Td (Page {k} body WWW 10) Tj ET\n"
            f"BT /F1 11 Tf 30 180 Td (Second line of page {k}) Tj ET\n"
        ).encode()
        objs[form] = (
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 400 400] "
            b"/Resources << /Font << /F1 %d 0 R >> >> /Length %d >>\nstream\n"
            % (font, len(body))
            + body
            + b"\nendstream"
        )
        objs[font] = (
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
        )
    size = max(objs) + 1
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for i in sorted(objs):
        offsets[i] = len(out)
        out += b"%d 0 obj\n" % i + objs[i] + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for i in range(1, size):
        out += (b"%010d 00000 n \n" % offsets[i]) if i in offsets else b"0000000000 65535 f \n"
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, xref)
    return bytes(out)


def _or_error(read):
    """A read, or its error as text: the kid that does not load holds its
    slot and fails to read, and it must fail the same way on every thread."""

    def run(d, i):
        try:
            return read(d, i)
        except RuntimeError as e:
            return f"error: {e}"

    return run


def _surfaces():
    return {
        "extract_text": _or_error(lambda d, i: d.extract_text(i)),
        "to_markdown": _or_error(lambda d, i: d.to_markdown(i)),
        "to_html": _or_error(lambda d, i: d.to_html(i)),
    }


def test_a_thread_pool_over_one_document_reads_what_one_thread_reads():
    data = _fixture()
    for name, read in _surfaces().items():
        serial_doc = pdf_oxide.PdfDocument.from_bytes(data)
        n = serial_doc.page_count()
        want = [read(serial_doc, i) for i in range(n)]
        shared = pdf_oxide.PdfDocument.from_bytes(data)
        with ThreadPoolExecutor(max_workers=8) as pool:
            got = list(pool.map(lambda i, read=read, shared=shared: read(shared, i), range(n)))
        differ = [i for i in range(n) if got[i] != want[i]]
        assert differ == [], f"{name}: {len(differ)} of {n} pages differ, first {differ[:10]}"


def test_reading_pages_in_reverse_reads_what_reading_them_in_order_reads():
    data = _fixture()
    doc = pdf_oxide.PdfDocument.from_bytes(data)
    n = doc.page_count()
    read = _surfaces()["extract_text"]
    want = [read(doc, i) for i in range(n)]
    fresh = pdf_oxide.PdfDocument.from_bytes(data)
    got = {i: read(fresh, i) for i in reversed(range(n))}
    differ = [i for i in range(n) if got[i] != want[i]]
    assert differ == [], f"{len(differ)} of {n} pages differ, first {differ[:10]}"
