"""A document encrypted for a certificate opens with the recipient's
certificate and private key, and any other key material raises a typed
error rather than returning a quiet ``False``."""

import base64
import os

import pytest

from pdf_oxide import PdfAuthenticationError, PdfDocument


HERE = os.path.dirname(__file__)
FIXTURES = os.path.normpath(os.path.join(HERE, "..", "..", "tests", "fixtures"))
ENCRYPTED = os.path.join(FIXTURES, "certificate_encrypted.pdf")


def _der(name):
    with open(os.path.join(FIXTURES, name), encoding="ascii") as f:
        body = "".join(line for line in f.read().splitlines() if not line.startswith("-----"))
    return base64.b64decode(body)


def _text(doc):
    try:
        return doc.extract_text(0)
    except Exception:
        return ""


def test_the_recipient_key_opens_the_document():
    doc = PdfDocument(ENCRYPTED)
    assert "Recipient only" not in _text(doc)
    assert (
        doc.authenticate_with_certificate(
            _der("test_signing_cert.pem"), _der("test_signing_key.pem")
        )
        is True
    )
    assert "Recipient only" in doc.extract_text(0)


def test_a_certificate_the_document_is_not_encrypted_for_raises():
    doc = PdfDocument(ENCRYPTED)
    with pytest.raises(PdfAuthenticationError, match="certificate"):
        doc.authenticate_with_certificate(
            _der("other_recipient_cert.pem"), _der("other_recipient_key.pem")
        )
    assert "Recipient only" not in _text(doc)


def test_the_recipient_certificate_with_another_key_raises():
    doc = PdfDocument(ENCRYPTED)
    with pytest.raises(PdfAuthenticationError):
        doc.authenticate_with_certificate(
            _der("test_signing_cert.pem"), _der("other_recipient_key.pem")
        )
    assert "Recipient only" not in _text(doc)
