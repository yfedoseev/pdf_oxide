# Structured diagnostics as a data frame.
#
# The C ABI hands warnings across as a JSON array because JSON is the right
# WIRE format -- it is the frozen contract, and fields can be added without
# touching a C signature. It is the wrong API format: returning the string would
# push the parsing burden onto every R script.
#
# The release-safety property is the unknown category. Rust's WarningCategory is
# #[non_exhaustive] and gains variants in minor releases, so `category` is
# `character` and NOT a `factor` -- a factor's levels are a closed set, and a
# token added in a minor release would arrive as NA, losing the warning silently
# rather than loudly.
#
# These drive the parser directly rather than a live document, so they run
# without the native library and can feed a category that does not exist yet --
# the only way to test the property that matters.

parse_warnings <- pdfoxide:::pdfoxide_parse_warnings

# The one that matters.
w <- parse_warnings(
  '[{"category":"a_category_from_a_future_release","page":3,
     "message":"something new happened","spec_section":"9.9.9"}]'
)
expect_equal(nrow(w), 1L)
expect_equal(w$category[1], "a_category_from_a_future_release")
expect_equal(w$page[1], 3L)

# A data frame, not a string, with the columns callers index by name.
w <- parse_warnings(
  '[{"category":"spec_violation","page":0,
     "message":"SPEC VIOLATION: No newline after stream keyword",
     "spec_section":"7.3.8.1"}]'
)
expect_true(is.data.frame(w))
expect_equal(sort(names(w)), c("category", "message", "page", "spec_section"))
expect_equal(w$category[1], "spec_violation")
expect_equal(w$page[1], 0L)
expect_equal(w$spec_section[1], "7.3.8.1")

# category must be character, never a factor: a factor would turn an unseen
# token into NA and lose the warning.
expect_true(is.character(w$category))
expect_false(is.factor(w$category))

# NA and 0 are different answers: a document-scoped warning (xref recovery,
# trailer parse) has no page at all.
w <- parse_warnings(
  '[{"category":"xref_recovery","page":null,
     "message":"Xref table corrupt; reconstructing","spec_section":null}]'
)
expect_true(is.na(w$page[1]))
expect_true(is.na(w$spec_section[1]))

# A clean document is the common case. Every "nothing to report" shape must be a
# zero-ROW data frame with the same COLUMNS, so nrow(), $category and rbind()
# behave identically either way -- returning NULL here would break every caller
# that indexes a column.
for (raw in c("", "[]", "null")) {
  w <- parse_warnings(raw)
  expect_true(is.data.frame(w), info = raw)
  expect_equal(nrow(w), 0L, info = raw)
  expect_equal(sort(names(w)), c("category", "message", "page", "spec_section"), info = raw)
}

# Forward compatibility in the other direction: a future release may add FIELDS
# as well as categories, and an unrecognised field must be ignored.
w <- parse_warnings(
  '[{"category":"font","page":1,"message":"m","spec_section":null,
     "severity":"advisory","introduced_in":"0.4.0"}]'
)
expect_equal(nrow(w), 1L)
expect_equal(w$category[1], "font")
expect_equal(w$page[1], 1L)

# Malformed input is a real error. Without this, every permissive case above
# could be satisfied by a parser that never fails and returns nothing.
expect_error(parse_warnings('[{"category":'))
expect_error(parse_warnings('{"category":"font"}'))

# Order and per-entry pages survive: the parse is not collapsing entries.
w <- parse_warnings(
  '[{"category":"type3_font","page":0,"message":"a","spec_section":null},
    {"category":"encryption","page":2,"message":"b","spec_section":null},
    {"category":"font","page":null,"message":"c","spec_section":null}]'
)
expect_equal(nrow(w), 3L)
expect_equal(w$message, c("a", "b", "c"))
expect_equal(w$page[2], 2L)
expect_true(is.na(w$page[3]))

# The known-token list is the wire spelling: WarningCategory is
# #[serde(rename_all = "snake_case")] on the Rust side, so a prettified name
# would compare unequal against every real warning and never match.
cats <- pdfoxide::pdf_warning_categories()
expect_true("spec_violation" %in% cats)
expect_true("to_unicode_missing" %in% cats)
expect_true("operator_cap_exceeded" %in% cats)
expect_true(is.character(cats))
