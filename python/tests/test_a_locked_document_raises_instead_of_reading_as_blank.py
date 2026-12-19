"""A document encrypted with a user password, opened without it, raises the
typed authentication error on a read instead of returning empty text that
reads as a blank document."""

import os

import pytest

from pdf_oxide import PdfAuthenticationError, PdfDocument


LOCKED = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "tests", "fixtures", "password_locked.pdf")
)


def test_reading_a_locked_document_raises_the_authentication_error():
    doc = PdfDocument(LOCKED)
    with pytest.raises(PdfAuthenticationError) as caught:
        doc.extract_text(0)
    assert caught.value.code == 1
    assert caught.value.op == "extract_text"
    with pytest.raises(PdfAuthenticationError):
        doc.to_markdown(0)


def test_the_document_reads_once_authenticated():
    doc = PdfDocument(LOCKED)
    assert doc.authenticate("user-secret") is True
    assert "Behind a password" in doc.extract_text(0)
