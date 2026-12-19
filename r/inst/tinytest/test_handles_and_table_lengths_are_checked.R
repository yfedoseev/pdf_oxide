# A handle reaches the core only as the kind it was made as, and every array a
# table, radio group or font list passes must hold the count it claims: a wrong
# value raises a pdfoxide_error instead of being read as another type or past
# its end.
library(pdfoxide)

raises_pdfoxide_error <- function(expr) {
  inherits(tryCatch({ expr; NULL }, error = function(e) e), "pdfoxide_error")
}

# Handles of the wrong kind, and values that are not handles.
built <- pdf_from_markdown("# Kind")
expect_true(raises_pdfoxide_error(pdf_extract_text(built, 0)))
expect_true(raises_pdfoxide_error(pdf_extract_text(structure(list(), class = "pdfoxide_document"), 0)))

# A closed document raises the classed error too.
doc <- pdf_open_from_bytes(pdf_to_bytes(pdf_from_markdown("# Closed")))
pdf_close(doc)
expect_true(raises_pdfoxide_error(pdf_extract_text(doc, 0)))

# Closing a handle re-classed as another kind must not free it as that kind.
# Run in a child R, so a wrong-type free cannot take this runner down.
script <- tempfile(fileext = ".R")
writeLines(c(
  "library(pdfoxide)",
  "p <- pdf_from_markdown('x')",
  "class(p) <- 'pdfoxide_document'",  # an external pointer's class is the object's own
  "r <- tryCatch(pdf_close(p), error = function(e) e)",
  "cat(if (inherits(r, 'pdfoxide_error')) 'REFUSED' else 'FREED', '\\n')",
  "class(p) <- 'pdfoxide_pdf'",
  "pdf_close(p)",
  "cat('ALIVE\\n')"
), script)
out <- system2(file.path(R.home("bin"), "Rscript"), script, stdout = TRUE, stderr = TRUE)
expect_true(any(grepl("REFUSED", out)), info = paste(out, collapse = "\n"))
expect_true(any(grepl("ALIVE", out)), info = paste(out, collapse = "\n"))

# Table and radio-group arrays must hold the count they claim.
builder <- pdf_builder_create()
page <- pdf_builder_letter_page(builder)
expect_true(raises_pdfoxide_error(
  pdf_page_table(page, widths = c(100), aligns = c(0L, 0L), cells = c("a", "b"), n_columns = 2L, n_rows = 1L)))
expect_true(raises_pdfoxide_error(
  pdf_page_table(page, widths = c(100, 100), aligns = c(0L, 0L), cells = c("a", "b", "c"), n_columns = 2L, n_rows = 2L)))
expect_true(raises_pdfoxide_error(
  pdf_page_table(page, widths = c(100, 100), aligns = c(0L, 0L), cells = c("a", "b"), n_columns = NA_integer_, n_rows = 1L)))
expect_true(raises_pdfoxide_error(
  pdf_page_streaming_table_begin(page, headers = c("A", "B"), widths = c(100), aligns = c(0L, 0L))))
expect_true(raises_pdfoxide_error(
  pdf_page_radio_group(page, "choice", values = c("x", "y"), xs = c(10), ys = c(10, 30), ws = c(10, 10), hs = c(10, 10))))

# A table whose arrays agree still renders its cells.
pdf_page_table(page, widths = c(120, 120), aligns = c(0L, 0L),
               cells = c("Left cell", "Right cell"), n_columns = 2L, n_rows = 1L)
pdf_page_streaming_table_begin(page, headers = c("Head one", "Head two"), widths = c(120, 120), aligns = c(0L, 0L))
expect_true(raises_pdfoxide_error(pdf_page_streaming_table_push_row_v2(page, c("p", "q"), rowspans = c(1L))))
expect_true(raises_pdfoxide_error(pdf_page_streaming_table_push_row_v2(page, c("p", "q"), rowspans = c(1L, 0L))))
pdf_page_streaming_table_push_row_v2(page, c("Row one", "Row two"), rowspans = c(1L, 1L))
pdf_page_streaming_table_finish(page)
pdf_page_done(page)
made <- pdf_open_from_bytes(pdf_builder_build(builder))
text <- pdf_extract_text(made, 0)
expect_true(grepl("Left cell", text) && grepl("Right cell", text) && grepl("Row two", text), info = text)

# Font families and font files are paired: unequal lists raise, not truncate.
expect_true(raises_pdfoxide_error(
  pdf_from_html_css_with_fonts("<p>x</p>", "", families = c("A", "B"), font_bytes = list(as.raw(1:4)))))

# Erase rectangles come four numbers each; a trailing partial one raises
# instead of being dropped.
editor <- pdf_editor_open_from_bytes(pdf_to_bytes(pdf_from_markdown("# Erase")))
expect_true(raises_pdfoxide_error(pdf_editor_erase_regions(editor, 0, c(0, 0, 10, 10, 5))))
