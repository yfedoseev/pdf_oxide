"""A document encrypted and not yet opened with its password refuses the
reads made of its encrypted strings (ISO 32000-1 §7.6.2): its outline, its
annotations, its form fields, its page labels and its metadata raise the
authentication error instead of returning encrypted bytes as text, and read
once the document is authenticated. What is not a string (whether it is
tagged, how many redactions are queued) still answers."""

import pytest

from pdf_oxide import Pdf, PdfAuthenticationError, PdfDocument


def locked():
    plain = Pdf.from_markdown("# A heading\n\nSome text.").to_bytes()
    return bytes(PdfDocument.from_bytes(plain).to_bytes_encrypted("user-secret", "owner-secret"))


READS = {
    "get_outline": lambda doc: doc.get_outline(),
    "get_annotations": lambda doc: doc.get_annotations(0),
    "get_form_fields": lambda doc: doc.get_form_fields(),
    "page_labels": lambda doc: doc.page_labels(),
    "metadata": lambda doc: doc.metadata,
}


@pytest.mark.parametrize("name", sorted(READS))
def test_a_locked_document_raises_for_the_read(name):
    doc = PdfDocument.from_bytes(locked())
    with pytest.raises(PdfAuthenticationError):
        READS[name](doc)


@pytest.mark.parametrize("name", sorted(READS))
def test_the_read_works_once_the_document_is_authenticated(name):
    doc = PdfDocument.from_bytes(locked())
    assert doc.authenticate("user-secret") is True
    READS[name](doc)


def test_a_locked_document_still_answers_what_is_not_a_string():
    doc = PdfDocument.from_bytes(locked())
    assert doc.redaction_count(0) == 0
    assert isinstance(doc.has_structure_tree(), bool)
