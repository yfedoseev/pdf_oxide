"""Enum-like integers and sizes outside their range raise ValueError.

Each of these was silently replaced by a default (an unknown QR error
correction level by Medium, an unknown hash by SHA-256, a non-positive
timeout by 30 s, rowspan 0 by 1) or saturated into a meaningless size (a
negative or NaN barcode dimension became 0).
"""

import math

import pytest

import pdf_oxide


def test_qr_svg_rejects_an_unknown_error_correction_level():
    with pytest.raises(ValueError):
        pdf_oxide.generate_qr_svg("data", 7, 100)


def test_qr_svg_accepts_each_level():
    for level in range(4):
        assert "<svg" in pdf_oxide.generate_qr_svg("data", level, 100)


@pytest.mark.parametrize("kwargs", [{"hash_algorithm": 9}, {"timeout_seconds": 0}])
def test_tsa_client_rejects_an_out_of_range_setting(kwargs):
    with pytest.raises(ValueError):
        pdf_oxide.TsaClient("http://timestamp.invalid", **kwargs)


@pytest.mark.parametrize("size", [-10.0, 0.0, math.nan])
def test_barcode_rejects_a_size_that_is_not_positive(size):
    page = pdf_oxide.DocumentBuilder().letter_page()
    with pytest.raises(ValueError):
        page.barcode_qr("data", 72, 72, size)
    with pytest.raises(ValueError):
        page.barcode_1d(0, "12345", 72, 72, size, 40)


def test_streaming_row_rejects_a_rowspan_of_zero():
    page = pdf_oxide.DocumentBuilder().letter_page()
    table = page.streaming_table(columns=[pdf_oxide.Column("A", width=100)])
    with pytest.raises(ValueError):
        table.push_row_span([("cell", 0)])
