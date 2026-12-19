"""Extracting from a page region warns about nothing.

The region passes its own bounds to the document's extraction, and that
path warned that the caller had used deprecated keyword arguments the
caller never wrote.
"""

import os
import warnings

import pdf_oxide


HERE = os.path.dirname(__file__)
FIXTURE = os.path.normpath(os.path.join(HERE, "..", "..", "tests", "fixtures", "simple.pdf"))


def test_region_extraction_warns_about_nothing():
    doc = pdf_oxide.PdfDocument(FIXTURE)
    region = doc.within(0, (0, 0, 612, 792))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        region.extract_words()
        region.extract_text_lines()
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
