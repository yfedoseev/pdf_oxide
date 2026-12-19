# The word, character, line and table reads (one native call per list) carry
# every field with the values a two-line page draws. That each field is the
# value the per-field C getter gives is tested on the C ABI, in Rust, and
# against the getters in the bindings whose tests can call C.
library(pdfoxide)

content <- paste0("BT /F1 12 Tf 20 150 Td (Alpha Beta) Tj ET ",
                  "BT /F1 9 Tf 0 1 -1 0 200 40 Tm (Gamma) Tj ET")
objects <- c(
  "<</Type/Catalog/Pages 2 0 R>>",
  "<</Type/Pages/Kids[3 0 R]/Count 1>>",
  paste0("<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]",
         "/Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>"),
  "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
  sprintf("<</Length %d>>\nstream\n%s\nendstream", nchar(content), content)
)
body <- "%PDF-1.7\n"
offsets <- integer(0)
for (i in seq_along(objects)) {
  offsets <- c(offsets, nchar(body, type = "bytes"))
  body <- paste0(body, sprintf("%d 0 obj\n%s\nendobj\n", i, objects[i]))
}
xref <- nchar(body, type = "bytes")
body <- paste0(body, sprintf("xref\n0 %d\n0000000000 65535 f \n", length(objects) + 1),
               paste0(sprintf("%010d 00000 n \n", offsets), collapse = ""),
               sprintf("trailer<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF",
                       length(objects) + 1, xref))
doc <- pdf_open_from_bytes(charToRaw(body))

words <- pdf_extract_words(doc, 0L)
expect_equal(vapply(words, `[[`, "", "text"), c("Alpha", "Beta", "Gamma"))
expect_equal(names(words[[1]]),
             c("text", "bbox", "font_name", "font_size", "bold", "sequence", "rotation_degrees"))
expect_true(all(vapply(words, function(w) w$font_name == "Helvetica", TRUE)))
expect_equal(words[[1]]$font_size, 12)
expect_true(words[[1]]$sequence < words[[3]]$sequence)
expect_true(words[[3]]$rotation_degrees != 0)
in_rect <- pdf_extract_words_in_rect(doc, 0L, 0, 0, 300, 200)
expect_equal(vapply(in_rect, `[[`, "", "text"), c("Alpha", "Beta", "Gamma"))

chars <- pdf_extract_chars(doc, 0L)
expect_equal(names(chars[[1]]),
             c("character", "bbox", "font_name", "font_size", "synthetic", "ascent", "descent",
               "rendered_advance", "matrix", "sequence", "font_ascent", "font_descent", "color",
               "stroke_color", "render_mode"))
letters <- vapply(Filter(function(ch) !ch$synthetic, chars),
                  function(ch) intToUtf8(ch$character), "")
expect_equal(sort(letters[nzchar(trimws(letters))]), sort(strsplit("AlphaBetaGamma", "")[[1]]))
a <- Filter(function(ch) ch$character == utf8ToInt("A"), chars)[[1]]
expect_equal(a$font_size, 12)
expect_equal(length(a$matrix), 6L)
expect_equal(length(a$color), 3L)
expect_true(a$ascent > 0)

lines <- pdf_extract_text_lines(doc, 0L)
first <- Filter(function(l) l$text == "Alpha Beta", lines)[[1]]
expect_equal(first$word_count, 2L)
expect_true(first$bbox$width > 0)

expect_equal(length(pdf_extract_tables(doc, 0L)), 0L)
