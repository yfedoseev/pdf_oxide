# Strings that come from the library are UTF-8 and R is told so, so they read
# correctly in a session whose native encoding is not UTF-8.
library(pdfoxide)

doc <- pdf_open_from_bytes(pdf_to_bytes(pdf_from_markdown("# Café\n\nnaïve façade\n")))

text <- pdf_extract_text(doc, 0L)
expect_true(grepl("café", text, ignore.case = TRUE))
expect_equal(Encoding(text), "UTF-8")

md <- pdf_to_markdown(doc, 0L)
expect_equal(Encoding(md), "UTF-8")

html <- pdf_to_html(doc, 0L)
expect_equal(Encoding(html), "UTF-8")

words <- pdf_extract_words(doc, 0L)
accented <- Filter(function(w) grepl("[^\\x01-\\x7f]", w$text, perl = TRUE), words)
expect_true(length(accented) >= 1L)
expect_true(all(vapply(accented, function(w) Encoding(w$text) == "UTF-8", logical(1))))
