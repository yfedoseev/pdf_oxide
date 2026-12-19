"""A search result carries the box of each text run it touches and whether
those boxes were measured. Surface only: the measuring is tested in Rust."""

import pdf_oxide


def test_a_match_across_two_lines_has_a_box_on_each_line():
    pdf_bytes = pdf_oxide.Pdf.from_text("One Two\nThree Four").to_bytes()
    doc = pdf_oxide.PdfDocument.from_bytes(pdf_bytes)
    hits = doc.search("Two Three", case_insensitive=False)
    assert len(hits) == 1
    m = hits[0]
    assert len(m["span_boxes"]) == 2
    for b in m["span_boxes"]:
        assert set(b) == {"x", "y", "width", "height"}
        assert b["width"] > 0
        assert b["x"] >= m["x"] - 0.01
        assert b["x"] + b["width"] <= m["x"] + m["width"] + 0.01
    assert m["bbox_from_glyphs"] is True
