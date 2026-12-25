"""The pixel budget of a render: the ``max_output_pixels`` argument, and the
size and scale ``render_page_info`` tells.

Over the budget an image is made smaller instead of being refused.
"""

import struct

import pytest

from pdf_oxide import PdfDocument, RenderPageInfo


NO_LIMIT = 2**64 - 1


def _document(page_entries: bytes) -> PdfDocument:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R " + page_entries + b" >>",
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 4\n0000000000 65535 f \n"
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref
    return PdfDocument.from_bytes(bytes(out))


@pytest.fixture()
def large_page():
    """2000 x 2000 pt: 4167 x 4167 pixels at 150 dpi, over the default budget."""
    return _document(b"/MediaBox [0 0 2000 2000]")


def _png_size(image: bytes):
    return struct.unpack(">II", image[16:24])


def test_the_default_budget_reduces_a_large_page(large_page):
    info = large_page.render_page_info(0, dpi=150)
    assert isinstance(info, RenderPageInfo)
    assert (info.width, info.height) == (4000, 4000)
    assert info.scale == pytest.approx(2.0, abs=1e-3)


def test_a_higher_budget_gives_the_size_asked_for(large_page):
    info = large_page.render_page_info(0, dpi=150, max_output_pixels=NO_LIMIT)
    assert (info.width, info.height) == (4167, 4167)
    assert info.scale == pytest.approx(150 / 72)


def test_every_render_takes_a_budget_and_comes_out_at_the_size_told(large_page):
    budget = 10_000
    width, height, scale = large_page.render_page_info(0, max_output_pixels=budget)
    assert width * height <= budget
    assert scale == pytest.approx(width / 2000, rel=0.02)

    page = large_page.render_page(0, max_output_pixels=budget)
    assert _png_size(page) == (width, height)
    (same,) = large_page.render_pages(0, 1, max_output_pixels=budget)
    assert _png_size(same) == (width, height)
    assert _png_size(large_page[0].render(max_output_pixels=budget)) == (width, height)

    pixmap = large_page.render_pixmap(0, dpi=72, max_output_pixels=budget)
    assert (pixmap.width, pixmap.height) == (width, height)
    pixmap = large_page[0].render_pixmap(dpi=72, max_output_pixels=budget)
    assert (pixmap.width, pixmap.height) == (width, height)


def test_a_fitted_render_takes_a_budget(large_page):
    info = large_page.render_page_info(0, fit=(300, 500))
    assert (info.width, info.height) == (300, 300)
    info = large_page.render_page_info(0, fit=(300, 500), max_output_pixels=10_000)
    assert info.width * info.height <= 10_000
    page = large_page.render_page_fit(0, 300, 500, max_output_pixels=10_000)
    assert _png_size(page) == (info.width, info.height)


def test_the_scale_includes_the_user_unit():
    document = _document(b"/MediaBox [0 0 100 50] /UserUnit 2")
    assert document.render_page_info(0) == (200, 100, 2.0)


def test_a_pixmap_still_unpacks_into_three(large_page):
    data, width, height = large_page.render_pixmap(0, dpi=10)
    assert len(data) == width * height * 4


def test_a_budget_of_no_pixels_is_refused(large_page):
    with pytest.raises(ValueError, match="max_output_pixels"):
        large_page.render_page(0, max_output_pixels=0)
    with pytest.raises(ValueError, match="max_output_pixels"):
        large_page.render_pixmap(0, max_output_pixels=0)
    with pytest.raises(ValueError, match="max_output_pixels"):
        large_page.render_page_info(0, max_output_pixels=0)
