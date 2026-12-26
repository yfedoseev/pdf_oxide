"""The document and page reads, the conversion options, the content-stream
text order and the declared font metrics are reachable from Python.

Surface only: each method exists, answers in the documented shape on the
shared synthetic fixture, and one value round-trips. The semantics are
tested in Rust.
"""

import os

import pytest

import pdf_oxide
from pdf_oxide import PdfDocument


HERE = os.path.dirname(__file__)
FIXTURES = os.path.normpath(os.path.join(HERE, "..", "..", "tests", "fixtures"))
READ = os.path.join(FIXTURES, "read_surface.pdf")

DOCUMENT_READS = {
    "effective_metadata": dict,
    "file_identifier": list,
    "optional_content": type(None),
    "document_additional_actions": list,
    "signature_field_constraints": list,
    "pdf_extensions": list,
    "collection_items": list,
    "alternate_presentations": list,
    "related_files": list,
    "document_javascript": list,
    "web_capture": type(None),
}
PAGE_READS = {
    "page_xmp_metadata": type(None),
    "page_thumbnail": type(None),
    "page_transition": dict,
    "page_user_unit": float,
    "page_tab_order": str,
    "page_display_duration": float,
    "page_last_modified": dict,
    "page_font_descriptors": list,
    "page_viewports": list,
    "separation_info": type(None),
    "page_box_color_info": type(None),
    "page_additional_actions": list,
    "three_d": list,
    "rich_media": list,
}


@pytest.fixture
def doc():
    return PdfDocument(READ)


@pytest.mark.parametrize("name,shape", sorted(DOCUMENT_READS.items()))
def test_each_document_read_answers_in_its_shape(doc, name, shape):
    assert isinstance(getattr(doc, name)(), shape)


@pytest.mark.parametrize("name,shape", sorted(PAGE_READS.items()))
def test_each_page_read_answers_in_its_shape(doc, name, shape):
    assert isinstance(getattr(doc, name)(0), shape)


def test_the_reads_with_an_argument_or_an_optional_page(doc):
    assert doc.name_tree("Dests")[0]["name"] == "Intro"
    assert doc.structure_element_by_id("no-such-id") is None
    assert doc.associated_files() == [] and doc.associated_files(page=0) == []
    assert doc.piece_info()[0]["application"] == "SyntheticApp"
    assert doc.piece_info(0) == []
    with pytest.raises(ValueError):
        doc.name_tree("NoSuchTree")


def test_reads_round_trip_the_fixture_values(doc):
    assert doc.effective_metadata()["title"] == "Read surface"
    assert doc.page_user_unit(0) == 2.0
    assert doc.page_tab_order(0) == "Structure"
    assert doc.page_transition(0)["style"] == "Dissolve"
    assert doc.document_javascript() == [{"name": "Init", "script": "var ready = true;"}]


def test_the_field_annotation_and_signature_types_expose_their_entries():
    for name in ("options", "selected_indices", "top_index", "mapping_name", "rich_value"):
        assert hasattr(pdf_oxide.FormField, name), name
    for name in ("certificates", "changes", "build_properties"):
        assert hasattr(pdf_oxide.Signature, name), name


def test_html_takes_include_artifacts_and_plain_text_include_form_fields(doc):
    assert "Running header" in doc.to_html(0)
    assert "Running header" not in doc.to_html(0, include_artifacts=False)
    assert "Running header" not in doc.to_html_all(include_artifacts=False)
    assert "Ledger" in doc.to_plain_text(0, include_form_fields=False)
    assert "Ledger" in doc.to_plain_text_all(include_form_fields=False)


def test_spans_come_in_content_stream_order_unmerged(doc):
    texts = [s.text for s in doc.extract_spans(0, reading_order="content_stream")]
    drawn = [t for t in texts if t in ("tail", "Title", "Bo", "dy")]
    assert drawn == ["tail", "Title", "Bo", "dy"]
    sequences = [s.sequence for s in doc.extract_spans(0, reading_order="content_stream")]
    assert sequences == sorted(sequences)


def test_chars_give_the_declared_font_metrics(doc):
    chars = doc.extract_chars(0)
    declared = [c for c in chars if c.char == "L"]
    assert declared and declared[0].font_ascent == pytest.approx(0.8)
    assert declared[0].font_descent == pytest.approx(-0.2)
    for c in chars:
        assert isinstance(c.ascent, float) and isinstance(c.rendered_advance, float)


def test_chars_give_their_paint(doc):
    for c in doc.extract_chars(0):
        assert len(c.color) == 3
        assert c.stroke_color is None or len(c.stroke_color) == 3
        assert c.render_mode in range(8)
        assert c.is_visible == (c.render_mode not in (3, 7))


def test_chars_are_read_without_to_unicode_when_asked():
    one_letter_off = PdfDocument(os.path.join(FIXTURES, "to_unicode_one_letter_off.pdf"))

    def read(**options):
        return "".join(c.char for c in one_letter_off.extract_chars(0, **options))

    assert read() == "tbu"
    assert read(use_to_unicode=False) == "sat"
    assert read(use_to_unicode=False, region=(0, 690, 612, 40)) == "sat"
    assert read(use_to_unicode=False, region=(0, 0, 612, 40)) == ""
    assert read(use_to_unicode=True) == "tbu"
