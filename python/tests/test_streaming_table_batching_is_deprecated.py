"""StreamingTable batching never bounded memory and is deprecated.

Every row is held until ``done()``; ``flush()`` and ``batch_size`` only moved
rows between two in-memory lists. Using either raises a DeprecationWarning;
the table itself still works.
"""

import warnings

import pytest

import pdf_oxide


def _page():
    return pdf_oxide.DocumentBuilder().letter_page()


def test_batch_size_is_deprecated():
    with pytest.warns(DeprecationWarning, match="batch_size"):
        _page().streaming_table(columns=[pdf_oxide.Column("A", width=100)], batch_size=10)


def test_flush_is_deprecated():
    table = _page().streaming_table(columns=[pdf_oxide.Column("A", width=100)])
    table.push_row(["x"])
    with pytest.warns(DeprecationWarning, match="flush"):
        table.flush()


def test_a_table_without_batching_raises_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        page = _page()
        table = page.streaming_table(columns=[pdf_oxide.Column("A", width=100)])
        table.push_row(["x"])
        table.finish().done()
