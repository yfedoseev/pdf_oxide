"""PdfDocument exposes the catalog's viewer settings and its open action."""

import os

from pdf_oxide import PdfDocument


HERE = os.path.dirname(__file__)
FIXTURES = os.path.normpath(os.path.join(HERE, "..", "..", "tests", "fixtures"))
VIEWER = os.path.join(FIXTURES, "viewer_settings_open_action.pdf")
SIMPLE = os.path.join(FIXTURES, "simple.pdf")


def test_viewer_settings_read_the_catalog_entries():
    settings = PdfDocument(VIEWER).viewer_settings()
    assert settings["page_mode"] == "UseOutlines"
    assert settings["page_layout"] == "TwoColumnLeft"
    assert settings["preferences"]["hide_toolbar"] is True
    assert settings["preferences"]["right_to_left"] is True
    assert settings["needs_rendering"] is False


def test_viewer_settings_default_when_the_catalog_has_none():
    settings = PdfDocument(SIMPLE).viewer_settings()
    assert settings["page_mode"] == "UseNone"
    assert settings["page_layout"] == "SinglePage"
    assert settings["preferences"]["hide_toolbar"] is False


def test_open_action_is_the_destination_the_document_opens_at():
    action = PdfDocument(VIEWER).open_action()
    assert action == {
        "kind": "destination",
        "destination": {"type": "explicit", "page": 0, "fit": "Fit", "params": []},
    }


def test_open_action_is_none_without_one():
    assert PdfDocument(SIMPLE).open_action() is None
