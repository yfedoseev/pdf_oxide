# A signature verdict that cannot be reached raises with the C ABI's error
# code; it is never returned as -1 beside an unread error.
library(pdfoxide)

# A one-page PDF whose only signature field holds `contents_hex` as /Contents.
signed_pdf <- function(contents_hex) {
  objects <- c(
    "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /SigFlags 3 >> >>",
    "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>",
    "<< /Type /Annot /Subtype /Widget /FT /Sig /T (Sig1) /Rect [0 0 0 0] /P 3 0 R /V 5 0 R >>",
    paste0("<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached ",
           "/ByteRange [0 10 20 10] /Contents <", contents_hex, "> >>")
  )
  out <- "%PDF-1.7\n"
  offsets <- integer(0)
  for (i in seq_along(objects)) {
    offsets <- c(offsets, nchar(out, type = "bytes"))
    out <- paste0(out, i, " 0 obj\n", objects[i], "\nendobj\n")
  }
  xref <- nchar(out, type = "bytes")
  out <- paste0(out, "xref\n0 ", length(objects) + 1, "\n0000000000 65535 f \n",
                paste0(sprintf("%010d 00000 n \n", offsets), collapse = ""),
                "trailer\n<< /Size ", length(objects) + 1, " /Root 1 0 R >>\n",
                "startxref\n", xref, "\n%%EOF\n")
  charToRaw(out)
}

doc <- pdf_open_from_bytes(signed_pdf("3082"))  # a CMS blob that does not parse
sig <- pdf_get_signature(doc, 0)
expect_error(pdf_signature_verify(sig))

# No signature: -1 without an error.
plain <- pdf_open_from_bytes(pdf_to_bytes(pdf_from_markdown("# p\n\nbody\n")))
expect_equal(pdf_verify_all_signatures(plain), -1L)
