# A value the document does not have is read as NA, not as an error: the C
# ABI returns null with code 0 for an absent string, and a link annotation
# has no /Contents and no /T.
library(pdfoxide)

b <- pdf_builder_create()
pg <- pdf_builder_a4_page(b)
pdf_page_font(pg, "Helvetica", 12)
pdf_page_at(pg, 72, 720)
pdf_page_builder_text(pg, "A link")
pdf_page_link_url(pg, "https://example.com/")
pdf_page_done(pg)
doc <- pdf_open_from_bytes(pdf_builder_build(b))

annotations <- pdf_page_annotations(doc, 0L)
expect_equal(length(annotations), 1L)
expect_true(is.na(annotations[[1]]$content))
expect_true(is.na(annotations[[1]]$author))
