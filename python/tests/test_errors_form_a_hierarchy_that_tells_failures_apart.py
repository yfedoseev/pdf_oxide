"""Failures are told apart by class; every class is still a RuntimeError."""

import errno

import pytest

import pdf_oxide
from pdf_oxide import (
    PdfAuthenticationError,
    PdfFeatureNotEnabledError,
    PdfIoError,
    PdfOxideError,
    PdfParseError,
)


def _plain_pdf() -> bytes:
    return pdf_oxide.Pdf.from_text("hello world").to_bytes()


def test_the_hierarchy_keeps_old_except_clauses_working():
    for cls in (PdfParseError, PdfAuthenticationError, PdfFeatureNotEnabledError, PdfIoError):
        assert issubclass(cls, PdfOxideError)
        assert issubclass(cls, RuntimeError)
    assert issubclass(PdfFeatureNotEnabledError, NotImplementedError)


def test_garbage_bytes_raise_a_parse_error():
    with pytest.raises(PdfParseError) as info:
        pdf_oxide.PdfDocument.from_bytes(b"this is not a pdf at all")
    assert isinstance(info.value, RuntimeError)  # old code that caught it still does


def test_a_wrong_password_is_an_authentication_error_not_a_parse_error():
    doc = pdf_oxide.PdfDocument.from_bytes(_plain_pdf())
    encrypted = doc.to_bytes_encrypted("user-secret", "owner-secret")
    with pytest.raises(PdfAuthenticationError) as info:
        pdf_oxide.PdfDocument.from_bytes(encrypted, "wrong")
    assert not isinstance(info.value, PdfParseError)
    # The right password opens it.
    assert pdf_oxide.PdfDocument.from_bytes(encrypted, "user-secret").page_count >= 1


def test_a_missing_file_is_an_io_error():
    with pytest.raises(PdfIoError) as info:
        pdf_oxide.PdfDocument("/nonexistent/definitely-missing.pdf")
    assert not isinstance(info.value, PdfParseError)


def test_a_file_error_is_still_an_os_error():
    # Code that caught OSError or FileNotFoundError around an open keeps
    # catching it, as it did when the binding raised a plain OSError.
    assert issubclass(PdfIoError, OSError)
    with pytest.raises(FileNotFoundError) as info:
        pdf_oxide.PdfDocument("/nonexistent/definitely-missing.pdf")
    assert isinstance(info.value, pdf_oxide.PdfFileNotFoundError)
    assert isinstance(info.value, PdfIoError) and isinstance(info.value, RuntimeError)
    assert info.value.errno == errno.ENOENT
    assert issubclass(pdf_oxide.PdfPermissionError, PermissionError)


def test_a_page_out_of_range_is_a_parse_error_on_an_open_document():
    doc = pdf_oxide.PdfDocument.from_bytes(_plain_pdf())
    with pytest.raises(PdfParseError):
        doc.extract_text(999)


def test_every_error_class_is_exported():
    for name in (
        "PdfOxideError",
        "PdfParseError",
        "PdfAuthenticationError",
        "PdfFeatureNotEnabledError",
        "PdfIoError",
        "PdfFileNotFoundError",
        "PdfPermissionError",
    ):
        assert name in pdf_oxide.__all__
        assert getattr(pdf_oxide, name).__module__ == "pdf_oxide._errors"
