# The document and page reads, the conversion options, the content-stream
# text order and the declared font metrics are reachable from R. Surface only:
# each function exists, answers in its shape on the shared synthetic fixture,
# and one value round-trips; semantics are tested in Rust.
library(pdfoxide)

fixture <- normalizePath(file.path("..", "..", "..", "tests", "fixtures", "read_surface.pdf"),
                         mustWork = FALSE)
if (!file.exists(fixture)) exit_file("the repository's read_surface.pdf fixture is not present")
doc <- pdf_open(fixture)

shape <- function(v) {
  if (is.null(v)) return("null")
  if (is.list(v)) return(if (is.null(names(v))) "array" else "object")
  if (is.numeric(v)) return("number")
  if (is.character(v)) return("string")
  "other"
}

# An empty JSON array and object both read as list(); only the shapes that
# can be told apart are pinned here.
for (f in list(pdf_get_file_identifier, pdf_get_document_additional_actions,
               pdf_get_pdf_extensions, pdf_get_document_javascript, pdf_get_piece_info)) {
  expect_equal(shape(f(doc)), "array")
}
expect_equal(shape(pdf_get_effective_metadata(doc)), "object")
for (f in list(pdf_get_optional_content, pdf_get_web_capture)) expect_null(f(doc))
for (f in list(pdf_get_signature_field_constraints, pdf_get_collection_items,
               pdf_get_alternate_presentations, pdf_get_related_files,
               pdf_get_associated_files)) {
  expect_equal(length(f(doc)), 0L)
}
for (f in list(pdf_get_page_xmp_metadata, pdf_get_page_thumbnail, pdf_get_separation_info,
               pdf_get_page_box_color_info)) {
  expect_null(f(doc, 0))
}
for (f in list(pdf_get_page_transition, pdf_get_page_last_modified)) {
  expect_equal(shape(f(doc, 0)), "object")
}
for (f in list(pdf_get_page_user_unit, pdf_get_page_display_duration)) {
  expect_equal(shape(f(doc, 0)), "number")
}
expect_equal(pdf_get_page_tab_order(doc, 0), "Structure")
expect_equal(shape(pdf_get_page_font_descriptors(doc, 0)), "array")
expect_equal(shape(pdf_get_page_additional_actions(doc, 0)), "array")
for (f in list(pdf_get_page_viewports, pdf_get_three_d, pdf_get_rich_media,
               pdf_get_associated_files, pdf_get_piece_info)) {
  expect_equal(length(f(doc, 0)), 0L)
}
expect_equal(pdf_get_name_tree(doc, "Dests")[[1]]$name, "Intro")
expect_null(pdf_get_structure_element_by_id(doc, "no-such-id"))
expect_equal(pdf_get_piece_info(doc)[[1]]$application, "SyntheticApp")
expect_error(pdf_get_name_tree(doc, "NoSuchTree"), class = "pdfoxide_error")
expect_equal(pdf_get_effective_metadata(doc)$title, "Read surface")
expect_equal(pdf_get_page_user_unit(doc, 0), 2)

# Conversions with options.
off <- list(include_artifacts = FALSE)
expect_true(grepl("Running header", pdf_to_plain_text_with_options(doc, 0, list()), fixed = TRUE))
for (out in list(pdf_to_markdown_with_options(doc, 0, off), pdf_to_html_with_options(doc, 0, off),
                 pdf_to_plain_text_with_options(doc, 0, off), pdf_to_markdown_with_options(doc, NULL, off),
                 pdf_to_html_with_options(doc, NULL, off), pdf_to_plain_text_with_options(doc, NULL, off))) {
  expect_false(grepl("Running header", out, fixed = TRUE))
  expect_true(grepl("Ledger", out, fixed = TRUE))
}
expect_error(pdf_to_html_with_options(doc, 0, list(include_artefacts = FALSE)), class = "pdfoxide_error")

# Spans and chars in content-stream order, with their metrics.
spans <- pdf_page_spans(doc, 0, reading_order = "content_stream")
texts <- vapply(spans, function(s) s$text, "")
expect_equal(texts[texts %in% c("tail", "Title", "Bo", "dy")], c("tail", "Title", "Bo", "dy"))
seqs <- vapply(spans, function(s) s$sequence, 0)
expect_false(is.unsorted(seqs))
chars <- pdf_extract_chars(doc, 0, reading_order = "content_stream")
expect_false(is.unsorted(vapply(chars, function(c) c$sequence, 0)))
expect_error(pdf_extract_chars(doc, 0, reading_order = "column_aware"))
l <- Filter(function(c) c$character == utf8ToInt("L"), pdf_extract_chars(doc, 0))[[1]]
expect_equal(l$font_ascent, 0.8, tolerance = 1e-4)
expect_equal(l$font_descent, -0.2, tolerance = 1e-4)
expect_true(l$rendered_advance > 0)
expect_equal(length(l$matrix), 6L)
expect_equal(length(l$color), 3L)
expect_true(all(l$color >= 0 & l$color <= 1))
expect_true(is.null(l$stroke_color) || length(l$stroke_color) == 3L)
expect_true(l$render_mode %in% 0:7)
pdf_close(doc)

# The characters are read without the font's /ToUnicode when asked.
one_letter_off <- pdf_open(file.path(dirname(fixture), "to_unicode_one_letter_off.pdf"))
read_chars <- function(...) {
  chars <- pdf_extract_chars(one_letter_off, 0, ...)
  intToUtf8(vapply(chars, function(c) as.integer(c$character), integer(1)))
}
expect_equal(read_chars(), "tbu")
expect_equal(read_chars(use_to_unicode = FALSE), "sat")
expect_error(read_chars(use_to_unicode = NA))
