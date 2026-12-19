"""The editor options a save of a signed or certified document depends on
are reachable from Python. Their behaviour is tested in Rust; this checks the
surface: the methods exist, take a bool, and return None."""

import pdf_oxide


def _doc():
    b = pdf_oxide.DocumentBuilder()
    b.letter_page().at(72, 700).text("signed").done()
    return pdf_oxide.PdfDocument.from_bytes(b.build())


def test_signature_save_options_take_a_bool():
    doc = _doc()
    assert doc.allow_invalidating_signatures(True) is None
    assert doc.allow_invalidating_signatures(False) is None
    assert doc.allow_changes_certification_forbids(True) is None
    assert doc.allow_changes_certification_forbids(False) is None
