"""The page-range batches return one result per page of the range, in page order."""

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
def doc(tmp_path):
    path = tmp_path / "pages.pdf"
    path.write_bytes(_pages_pdf(6))
    return pdf_oxide.PdfDocument(str(path))


def test_text_pages_give_one_string_per_page_of_the_range(doc):
    pages = doc.extract_text_pages(1, 4, threads=2)
    assert isinstance(pages, list) and len(pages) == 3
    assert all(isinstance(page, str) for page in pages)
    assert pages == doc.extract_text_pages(1, 4)


def test_markdown_and_html_pages_give_one_string_per_page_of_the_range(doc):
    markdown = doc.to_markdown_pages(0, 6, tables="off", threads=3)
    html = doc.to_html_pages(2, 5)
    assert len(markdown) == 6 and all(isinstance(page, str) for page in markdown)
    assert len(html) == 3 and all(isinstance(page, str) for page in html)


def test_render_pages_give_one_image_per_page_of_the_range(doc):
    try:
        images = doc.render_pages(0, 2, dpi=36, threads=2)
    except RuntimeError as e:
        if "not enabled" in str(e):
            pytest.skip(f"render_pages unavailable: {e}")
        raise
    assert len(images) == 2
    assert all(bytes(image)[:4] == b"\x89PNG" for image in images)


def test_a_range_past_the_last_page_or_reversed_raises(doc):
    with pytest.raises(pdf_oxide.PdfOxideError):
        doc.extract_text_pages(4, 7)
    with pytest.raises(pdf_oxide.PdfOxideError):
        doc.to_markdown_pages(4, 2)


def test_an_unknown_table_mode_raises_value_error(doc):
    with pytest.raises(ValueError):
        doc.to_html_pages(0, 1, tables="some")
