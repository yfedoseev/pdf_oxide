# An open document reads each page's boundary boxes without an editor; a
# builder registers the named destination a page's link names; and a span
# says how its text was mapped to Unicode.
library(pdfoxide)

build_doc <- function(register) {
  b <- pdf_builder_create()
  pg <- pdf_builder_a4_page(b)
  pdf_page_font(pg, "Helvetica", 12)
  pdf_page_at(pg, 72, 720)
  pdf_page_builder_text(pg, "Go to the start")
  pdf_page_link_named(pg, "start")
  pdf_page_done(pg)
  if (register) pdf_builder_named_destination(b, "start", 0L)
  pdf_builder_build(b)
}

bytes <- build_doc(TRUE)
expect_true(length(grepRaw("/Dests", bytes, fixed = TRUE)) > 0)
expect_error(build_doc(FALSE))
expect_error(pdf_builder_named_destination(pdf_builder_create(), "start", -1L))

doc <- pdf_open_from_bytes(bytes)
media <- pdf_page_get_media_box(doc, 0L)
expect_true(media$width > 0 && media$height > 0)
expect_equal(pdf_page_get_crop_box(doc, 0L), media)
expect_equal(pdf_page_get_art_box(doc, 0L), media)
expect_equal(pdf_page_get_bleed_box(doc, 0L), media)
expect_equal(pdf_page_get_trim_box(doc, 0L), media)
expect_error(pdf_page_get_media_box(doc, 99L))

els <- pdf_page_get_elements(doc, 0L)
expect_true(length(els) >= 1)
expect_true(all(vapply(els, function(e) "provenance" %in% names(e), logical(1))))
expect_true(els[[1]]$provenance %in% c("to_unicode", "encoding", "predefined_cmap",
                                       "embedded_cmap", "actual_text", "fallback"))

# A named destination's page is checked before the library is reached: NA, a
# negative or fractional page, or a vector is an R error.
for (bad in list(NA_integer_, -1L, 1.5, c(0L, 1L), "0")) {
  b <- pdf_builder_create()
  expect_error(pdf_builder_named_destination(b, "start", bad))
}
