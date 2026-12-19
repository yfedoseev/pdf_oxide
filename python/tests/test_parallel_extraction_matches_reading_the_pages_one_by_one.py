"""extract_all_*_parallel returns one string per page, as reading page by page does."""

import pytest

import pdf_oxide


def _pages_pdf(pages: int) -> bytes:
    contents = [
        f"BT /F1 12 Tf 72 720 Td (page {i} alpha beta gamma) Tj ET".encode() for i in range(pages)
    ]
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        None,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    kids = []
    body = []
    for i, content in enumerate(contents):
        stream_no, page_no = 4 + 2 * i, 5 + 2 * i
        body.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        body.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {stream_no} 0 R >>".encode()
        )
        kids.append(f"{page_no} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {pages} >>".encode()
    objects += body
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


@pytest.fixture()
def pdf_path(tmp_path):
    path = tmp_path / "pages.pdf"
    path.write_bytes(_pages_pdf(6))
    return path


def test_text_per_page_matches_reading_page_by_page(pdf_path):
    doc = pdf_oxide.PdfDocument(str(pdf_path))
    expected = [doc.extract_text(i) for i in range(doc.page_count)]
    got = pdf_oxide.extract_all_text_parallel(str(pdf_path))
    assert len(got) == 6
    assert [t.strip() for t in got] == [t.strip() for t in expected]
    assert all(f"page {i} alpha" in got[i] for i in range(6))


def test_markdown_gives_one_string_per_page_in_order(pdf_path):
    pages = pdf_oxide.extract_all_markdown_parallel(str(pdf_path))
    assert len(pages) == 6
    assert all(f"page {i} alpha" in pages[i] for i in range(6))


def test_a_missing_file_raises_the_io_error(tmp_path):
    with pytest.raises(pdf_oxide.PdfOxideError):
        pdf_oxide.extract_all_text_parallel(str(tmp_path / "missing.pdf"))
