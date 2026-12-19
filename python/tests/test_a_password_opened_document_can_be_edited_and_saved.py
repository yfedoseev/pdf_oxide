"""A document opened with its password can be edited and saved: the editor
works on a second copy of the document's bytes, which needs the password's
access too, or every edit's save is refused as encrypted and unreadable."""

import pytest

from pdf_oxide import Pdf, PdfAuthenticationError, PdfDocument


TEXT = "Kept behind a password"


def encrypted():
    plain = Pdf.from_text(TEXT).to_bytes()
    return bytes(PdfDocument.from_bytes(plain).to_bytes_encrypted("user-secret", "owner-secret"))


def test_a_document_opened_with_its_password_is_edited_and_saved():
    doc = PdfDocument.open_with_password_from_bytes(encrypted(), "user-secret")
    doc.set_title("Edited")
    saved = bytes(doc.to_bytes())
    again = PdfDocument.from_bytes(saved, "user-secret")
    assert TEXT in again.extract_text(0)
    assert again.metadata.get("title") == "Edited"


def test_a_document_authenticated_after_opening_is_edited_and_saved():
    doc = PdfDocument.from_bytes(encrypted())
    assert doc.authenticate("user-secret") is True
    doc.set_title("Edited")
    assert TEXT in PdfDocument.from_bytes(bytes(doc.to_bytes()), "user-secret").extract_text(0)


def test_a_document_converts_to_pdf_a_once_opened_with_its_password():
    doc = PdfDocument.open_with_password_from_bytes(encrypted(), "user-secret")
    doc.convert_to_pdf_a("2b")
    assert TEXT in doc.extract_text(0)


def test_a_document_opened_from_a_file_with_its_password_is_edited_and_saved(tmp_path):
    path = tmp_path / "locked.pdf"
    path.write_bytes(encrypted())
    doc = PdfDocument.open_with_password(str(path), "user-secret")
    doc.set_title("Edited from a file")
    again = PdfDocument.from_bytes(bytes(doc.to_bytes()), "user-secret")
    assert again.metadata.get("title") == "Edited from a file"


def test_an_edit_before_the_password_is_refused_and_works_after_it():
    doc = PdfDocument.from_bytes(encrypted())
    with pytest.raises(PdfAuthenticationError):
        doc.set_title("Too early")
    assert doc.authenticate("user-secret") is True
    doc.set_title("In time")
    again = PdfDocument.from_bytes(bytes(doc.to_bytes()), "user-secret")
    assert again.metadata.get("title") == "In time"


def test_authenticating_a_closed_document_raises():
    doc = PdfDocument.from_bytes(encrypted())
    doc.close()
    with pytest.raises(ValueError):
        doc.authenticate("user-secret")


def test_a_locked_document_still_answers_its_page_boxes():
    # Page geometry is not encrypted: a document not yet opened with its
    # password answers it, as it did before edits were refused on it.
    doc = PdfDocument.from_bytes(encrypted())
    box = doc.page_media_box(0)
    assert len(box) == 4 and box[2] > box[0]


def test_a_read_before_the_password_then_an_edit_after_it_saves_readable_text():
    # The read opens the editor while the document is locked; the password
    # given afterwards reaches that editor, so its metadata reads as text
    # and the edit saves.
    plain = Pdf.from_text(TEXT, "A plain title").to_bytes()
    locked = bytes(PdfDocument.from_bytes(plain).to_bytes_encrypted("user-secret", "owner-secret"))
    doc = PdfDocument.from_bytes(locked)
    doc.page_media_box(0)
    assert doc.authenticate("user-secret") is True
    assert doc.metadata.get("title") == "A plain title"
    doc.set_title("Edited after a read")
    again = PdfDocument.from_bytes(bytes(doc.to_bytes()), "user-secret")
    assert again.metadata.get("title") == "Edited after a read"


def test_a_locked_document_refuses_what_is_encrypted_until_authenticated():
    # Its Info strings and page content are encrypted: they raise instead of
    # reading as garbled text, and read once the password is given.
    plain = Pdf.from_text(TEXT, "A plain title").to_bytes()
    doc = PdfDocument.from_bytes(
        bytes(PdfDocument.from_bytes(plain).to_bytes_encrypted("user-secret", "owner-secret"))
    )
    for read in (lambda: doc.metadata, lambda: doc.page(0), lambda: doc.page_images(0)):
        with pytest.raises(PdfAuthenticationError):
            read()
    assert doc.authenticate("user-secret") is True
    assert doc.metadata.get("title") == "A plain title"
    doc.page(0)
    doc.page_images(0)
