"""A deprecated keyword argument's warning obeys the warnings filters.

Under ``-W error`` (or an "error" filter) a warning is raised as an
exception; the binding discarded that exception, so a test suite run with
warnings as errors never learned it used a deprecated argument.
"""

import os
import warnings

import pytest

import pdf_oxide


HERE = os.path.dirname(__file__)
FIXTURE = os.path.normpath(os.path.join(HERE, "..", "..", "tests", "fixtures", "simple.pdf"))


def test_a_deprecated_kwarg_raises_under_an_error_filter():
    doc = pdf_oxide.PdfDocument(FIXTURE)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(DeprecationWarning):
            doc.extract_words(0, word_gap_threshold=2.0)
