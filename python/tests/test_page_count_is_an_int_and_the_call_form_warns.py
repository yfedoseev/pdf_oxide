"""page_count is a real int; the old call form still works but warns."""

import math
import warnings

import pytest

import pdf_oxide


@pytest.fixture()
def document():
    text = "\n\n".join(f"page text {i} " * 200 for i in range(4))
    return pdf_oxide.PdfDocument.from_bytes(pdf_oxide.Pdf.from_text(text).to_bytes())


def test_page_count_is_an_int(document):
    count = document.page_count
    assert isinstance(count, int)
    assert count == len(document)
    assert list(range(count)) == list(range(len(document)))
    assert math.ceil(count) == count
    assert count + 1 == len(document) + 1
    assert hash(count) == hash(len(document))


def test_the_old_call_form_returns_the_count_and_warns(document):
    with pytest.warns(DeprecationWarning, match="0.4.0"):
        assert document.page_count() == len(document)


def test_the_call_form_raises_under_an_error_filter(document):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(DeprecationWarning):
            document.page_count()


def test_the_attribute_form_does_not_warn(document):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert document.page_count >= 1
