"""A document prepared for signing is signed into its own empty signature
field by name, and a field it does not have raises instead of a signature
landing in a new field."""

import os

import pytest

import pdf_oxide
from pdf_oxide import Certificate, PdfDocument


HERE = os.path.dirname(__file__)
FIXTURES = os.path.normpath(os.path.join(HERE, "..", "..", "tests", "fixtures"))


def _read(name):
    with open(os.path.join(FIXTURES, name), "rb") as f:
        return f.read()


def _cert():
    return Certificate.load_pkcs12(_read("test_signing.p12"), "testpass")


def test_sign_pdf_bytes_into_field_is_public():
    assert "sign_pdf_bytes_into_field" in pdf_oxide.__all__
    assert callable(pdf_oxide.sign_pdf_bytes_into_field)


def test_signing_into_the_named_field_round_trips():
    signed = pdf_oxide.sign_pdf_bytes_into_field(
        _read("empty_signature_field.pdf"), _cert(), "Approval", reason="Approved"
    )
    assert isinstance(signed, bytes)
    doc = PdfDocument.from_bytes(signed)
    assert doc.signature_count() == 1
    assert doc.signatures()[0].reason == "Approved"


def test_a_field_the_document_does_not_have_raises_with_its_code_and_operation():
    with pytest.raises(pdf_oxide.PdfOxideError) as caught:
        pdf_oxide.sign_pdf_bytes_into_field(_read("empty_signature_field.pdf"), _cert(), "Missing")
    assert caught.value.code == 1
    assert caught.value.op == "sign_pdf_bytes_into_field"
