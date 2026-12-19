"""Opening a document from bytes holds one copy of the file.

``PdfDocument.from_bytes`` kept a copy of the input for a possible editor
beside the copy the parser reads, so a document opened only to read it
cost twice its size in memory. The editor now copies from the parser's
bytes when it is first needed.
"""

import os
import sys

import pytest

import pdf_oxide


SIZE = 64 * 1024 * 1024


def _rss() -> int:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _large_pdf() -> bytes:
    """A one-page PDF padded to SIZE with a comment line after the header."""
    body = b"%PDF-1.4\n%" + b"x" * SIZE + b"\n"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
    ]
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(body))
        body += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(body)
    body += b"xref\n0 4\n0000000000 65535 f \n"
    body += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    body += b"trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref
    return body


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/statm")
def test_from_bytes_holds_one_copy_of_the_file():
    data = _large_pdf()
    before = _rss()
    doc = pdf_oxide.PdfDocument.from_bytes(data)
    grown = _rss() - before
    assert doc.page_count == 1
    assert grown < 1.5 * SIZE, f"opening grew RSS by {grown / SIZE:.2f}x the file size"
