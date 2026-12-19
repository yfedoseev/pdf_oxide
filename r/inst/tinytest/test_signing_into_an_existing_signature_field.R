# A document prepared for signing is signed into its own empty signature
# field by name; a field the document does not have raises.
library(pdfoxide)

fixtures <- normalizePath(file.path("..", "..", "..", "tests", "fixtures"), mustWork = FALSE)
prepared <- file.path(fixtures, "empty_signature_field.pdf")
if (!file.exists(prepared)) exit_file("the repository's empty_signature_field.pdf fixture is not present")

pdf <- readBin(prepared, "raw", file.size(prepared))
p12 <- file.path(fixtures, "test_signing.p12")
cert <- pdf_certificate_load_from_bytes(readBin(p12, "raw", file.size(p12)), "testpass")

signed <- pdf_sign_bytes_into_field(pdf, cert, "Approval", reason = "Approved")
expect_true(is.raw(signed))
expect_equal(pdf_signature_count(pdf_open_from_bytes(signed)), 1L)

expect_error(pdf_sign_bytes_into_field(pdf, cert, "Missing"))
pdf_certificate_close(cert)
