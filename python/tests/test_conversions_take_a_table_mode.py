"""Markdown and HTML conversions take a ``tables`` mode.

``"full"`` (the default), ``"ruled-only"`` and ``"off"`` are accepted on the
page and whole-document conversions; any other value raises ``ValueError``.
The modes' behaviour is tested in the Rust core.
"""

import os

import pytest

import pdf_oxide


HERE = os.path.dirname(__file__)
FIXTURE = os.path.normpath(os.path.join(HERE, "..", "..", "tests", "fixtures", "simple.pdf"))


@pytest.mark.parametrize("mode", ["full", "ruled-only", "off"])
def test_each_conversion_accepts_each_table_mode(mode):
    doc = pdf_oxide.PdfDocument(FIXTURE)
    assert isinstance(doc.to_markdown(0, tables=mode), str)
    assert isinstance(doc.to_html(0, tables=mode), str)
    assert isinstance(doc.to_markdown_all(tables=mode), str)
    assert isinstance(doc.to_html_all(tables=mode), str)


def test_the_default_table_mode_is_full():
    doc = pdf_oxide.PdfDocument(FIXTURE)
    assert doc.to_markdown(0) == doc.to_markdown(0, tables="full")


@pytest.mark.parametrize("call", ["to_markdown", "to_html"])
def test_an_unknown_table_mode_raises_value_error(call):
    doc = pdf_oxide.PdfDocument(FIXTURE)
    with pytest.raises(ValueError):
        getattr(doc, call)(0, tables="sometimes")


@pytest.mark.parametrize("mode", ["full", "ruled-only", "off"])
def test_a_page_object_converts_with_each_table_mode(mode):
    doc = pdf_oxide.PdfDocument(FIXTURE)
    page = doc[0]
    assert page.markdown(tables=mode) == doc.to_markdown(0, tables=mode)
    assert page.html(tables=mode) == doc.to_html(0, tables=mode)
