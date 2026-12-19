"""The Python document surface answers the binding contract's stems in the
shapes the contract names: ``version`` is a named ``(major, minor)`` value,
``open`` and ``open_from_bytes`` are entry points, and a failure carries the
C ABI error code and the name of the operation that failed."""

import os
import tempfile

import pytest

import pdf_oxide
from pdf_oxide import PdfDocument, PdfOxideError, PdfParseError


def _bytes() -> bytes:
    return pdf_oxide.Pdf.from_text("contract").to_bytes()


def test_version_is_a_named_major_minor_value_that_is_still_a_tuple():
    v = PdfDocument.from_bytes(_bytes()).version()
    assert isinstance(v, pdf_oxide.PdfVersion)
    assert (v.major, v.minor) == tuple(v)
    major, minor = v
    assert isinstance(major, int) and isinstance(minor, int)


def test_save_to_bytes_is_the_builder_bytes_stem():
    pdf = pdf_oxide.Pdf.from_text("contract")
    assert pdf.save_to_bytes() == pdf.to_bytes()


def test_open_and_open_from_bytes_are_entry_points():
    data = _bytes()
    assert PdfDocument.open_from_bytes(data).page_count == 1
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "doc.pdf")
        with open(path, "wb") as f:
            f.write(data)
        assert PdfDocument.open(path).page_count == 1


def test_a_failure_carries_the_c_abi_code_and_the_operation():
    with pytest.raises(PdfParseError) as caught:
        PdfDocument.from_bytes(b"not a pdf")
    assert caught.value.code == 3
    assert caught.value.op == "from_bytes"


def test_a_failure_on_a_page_names_the_operation():
    doc = PdfDocument.from_bytes(_bytes())
    with pytest.raises(PdfOxideError) as caught:
        doc.extract_text(5)
    assert isinstance(caught.value.code, int) and caught.value.code != 0
    assert caught.value.op == "extract_text"


def test_a_wrong_password_has_the_code_of_an_invalid_argument():
    data = PdfDocument.from_bytes(_bytes()).to_bytes_encrypted("user-secret", "owner-secret")
    with pytest.raises(pdf_oxide.PdfAuthenticationError) as caught:
        PdfDocument.from_bytes(data, "wrong")
    assert caught.value.code == 1
    assert caught.value.op == "from_bytes"
