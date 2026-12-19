"""A document says whether it is encrypted; a password has a dedicated entry."""

import json
import os
import tempfile

import pytest

import pdf_oxide
from pdf_oxide import PdfAuthenticationError


def _plain_bytes() -> bytes:
    return pdf_oxide.Pdf.from_text("hello world").to_bytes()


def _encrypted_bytes() -> bytes:
    doc = pdf_oxide.PdfDocument.from_bytes(_plain_bytes())
    return doc.to_bytes_encrypted("user-secret", "owner-secret")


def test_a_plain_document_is_not_encrypted():
    assert pdf_oxide.PdfDocument.from_bytes(_plain_bytes()).is_encrypted() is False


def test_an_encrypted_document_reports_encryption_before_and_after_authentication():
    doc = pdf_oxide.PdfDocument.from_bytes(_encrypted_bytes())
    assert doc.is_encrypted() is True
    assert doc.authenticate("user-secret") is True
    assert doc.is_encrypted() is True


def test_open_with_password_opens_a_file_and_rejects_a_wrong_password():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "locked.pdf")
        with open(path, "wb") as handle:
            handle.write(_encrypted_bytes())
        assert pdf_oxide.PdfDocument.open_with_password(path, "user-secret").page_count >= 1
        with pytest.raises(PdfAuthenticationError):
            pdf_oxide.PdfDocument.open_with_password(path, "wrong")


def test_open_from_bytes_with_password_matches_the_constructor_form():
    data = _encrypted_bytes()
    doc = pdf_oxide.PdfDocument.open_with_password_from_bytes(data, "user-secret")
    assert doc.page_count == pdf_oxide.PdfDocument.from_bytes(data, "user-secret").page_count
    with pytest.raises(PdfAuthenticationError):
        pdf_oxide.PdfDocument.open_with_password_from_bytes(data, "wrong")


def test_extract_structured_json_is_the_same_document_as_extract_structured():
    doc = pdf_oxide.PdfDocument.from_bytes(_plain_bytes())
    assert json.loads(doc.extract_structured_json(0)) == json.loads(doc.extract_structured(0))


def test_is_encrypted_on_a_closed_document_raises():
    doc = pdf_oxide.PdfDocument.from_bytes(_plain_bytes())
    doc.close()
    with pytest.raises(ValueError, match="closed"):
        doc.is_encrypted()
