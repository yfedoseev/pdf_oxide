# pdf_open_with_password refuses a password that opens the document with
# neither its user nor its owner password: an error condition with code 1,
# never a document that is still locked.
library(pdfoxide)

locked <- normalizePath(file.path("..", "..", "..", "tests", "fixtures", "password_locked.pdf"),
                        mustWork = FALSE)
if (!file.exists(locked)) exit_file("the repository's password_locked.pdf fixture is not present")

err <- tryCatch({ pdf_open_with_password(locked, "wrong"); NULL }, error = function(e) e)
expect_false(is.null(err))
expect_equal(err$code, 1L)
expect_true(grepl("Behind a password", pdf_extract_text(pdf_open_with_password(locked, "user-secret"), 0)))
