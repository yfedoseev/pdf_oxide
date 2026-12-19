"""Argument handling at the Python surface.

Bad arguments raise the exception Python code expects (ValueError for a
bad value, TypeError for a wrong type) instead of a RuntimeError or a
silent fallback, and the accepted argument types match the constructor's.
"""

import os
import pathlib

import pytest

import pdf_oxide


HERE = os.path.dirname(__file__)
FIXTURE = os.path.normpath(os.path.join(HERE, "..", "..", "tests", "fixtures", "simple.pdf"))


def test_pdf_len_is_its_page_count():
    pages = pdf_oxide.PdfDocument(FIXTURE).page_count()
    merged = pdf_oxide.Pdf.merge([FIXTURE, FIXTURE])
    assert len(merged) == 2 * pages


def test_merge_from_accepts_a_path_like():
    doc = pdf_oxide.PdfDocument(FIXTURE)
    before = doc.page_count()
    doc.merge_from(pathlib.Path(FIXTURE))
    assert doc.page_count() > before


def test_merge_from_rejects_other_types_with_type_error():
    doc = pdf_oxide.PdfDocument(FIXTURE)
    with pytest.raises(TypeError):
        doc.merge_from(42)


@pytest.mark.parametrize("bad", ["FF00", "GG0000", "a€bc"])
def test_color_from_hex_raises_value_error(bad):
    with pytest.raises(ValueError):
        pdf_oxide.Color.from_hex(bad)


def test_color_from_hex_reads_six_digits():
    c = pdf_oxide.Color.from_hex("#FF0000")
    assert (c.r, c.g, c.b) == (1.0, 0.0, 0.0)


def test_streaming_table_rejects_an_unknown_mode():
    page = pdf_oxide.DocumentBuilder().letter_page()
    with pytest.raises(ValueError):
        page.streaming_table(columns=[pdf_oxide.Column("A", width=100)], mode="smple")


def _form_bytes() -> bytes:
    b = pdf_oxide.DocumentBuilder()
    b.letter_page().text_field("amount", 72, 700, 100, 20).done()
    return bytes(b.build())


def test_set_form_field_value_takes_a_number_as_its_text():
    doc = pdf_oxide.PdfDocument.from_bytes(_form_bytes())
    doc.set_form_field_value("amount", 42)
    assert doc.get_form_field_value("amount") == "42"


def test_set_form_field_value_rejects_other_types_with_type_error():
    doc = pdf_oxide.PdfDocument.from_bytes(_form_bytes())
    with pytest.raises(TypeError):
        doc.set_form_field_value("amount", {"not": "a value"})


def test_table_settings_reject_an_unknown_key():
    doc = pdf_oxide.PdfDocument(FIXTURE)
    with pytest.raises(ValueError):
        doc.extract_tables(0, table_settings={"horizontal_stratergy": "lines"})


def test_auto_options_reject_an_unknown_key():
    doc = pdf_oxide.PdfDocument(FIXTURE)
    with pytest.raises(RuntimeError):
        doc.extract_page_auto(0, options_json='{"min_text_confidance": 0.9}')
