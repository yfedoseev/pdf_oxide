# A page argument is checked in R, not coerced and passed to the library:
# NA became INT_MIN and a vector silently used its first element.
library(pdfoxide)

pdf <- pdf_from_markdown("# Title\n\nBody text.\n")
doc <- pdf_open_from_bytes(pdf_to_bytes(pdf))

expect_true(nzchar(pdf_extract_text(doc, 0L)))
expect_true(nzchar(pdf_extract_text(doc, 0)))        # a whole-number double is a page

expect_error(pdf_extract_text(doc, NA), "page")
expect_error(pdf_extract_text(doc, NA_integer_), "page")
expect_error(pdf_extract_text(doc, c(0L, 1L)), "page")
expect_error(pdf_extract_text(doc, "0"), "page")
expect_error(pdf_extract_text(doc, 0.5), "page")
expect_error(pdf_extract_text(doc, -1L), "page")
expect_error(pdf_to_markdown(doc, NA), "page")
expect_error(pdf_extract_words(doc, NULL), "page")
