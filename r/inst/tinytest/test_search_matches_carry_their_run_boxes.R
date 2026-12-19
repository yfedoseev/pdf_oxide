# A search match carries the box of each text run it touches and whether
# those boxes were measured; a PDF/X result lists its warnings and the rules
# it did not check. Surface only: the measuring is tested in Rust.
library(pdfoxide)

doc <- pdf_open_from_bytes(pdf_to_bytes(pdf_from_text("One Two\nThree Four")))
hits <- pdf_search_all(doc, "Two Three", case_sensitive = TRUE)
expect_equal(length(hits), 1L)
m <- hits[[1]]
expect_equal(length(m$span_boxes), 2L)
for (b in m$span_boxes) {
  expect_true(b$width > 0 && b$height > 0)
  expect_true(b$x >= m$bbox$x - 0.01)
  expect_true(b$x + b$width <= m$bbox$x + m$bbox$width + 0.01)
}
expect_true(isTRUE(m$bbox_from_glyphs))

x <- pdf_validate_pdf_x(doc, 2L)
expect_true(is.character(pdf_x_warnings(x)))
rules <- pdf_x_unchecked_rules(x)
expect_true(length(rules) > 0)
expect_true(all(nzchar(rules)))
pdf_x_results_close(x)
pdf_close(doc)
