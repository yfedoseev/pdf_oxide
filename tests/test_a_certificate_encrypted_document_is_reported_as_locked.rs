//! A document encrypted for certificate holders is locked, and says so.
//!
//! The public-key security handler (ISO 32000-1 §7.6.4) decrypts only with a
//! recipient's private key. The open path logged that it could not set the
//! handler up and carried on without one, so text extraction read the
//! encrypted content as clear and failed on its first stream with a
//! decompression error that named nothing about encryption. It now does what
//! a password-locked document does: its text is an error, and the error says
//! the document needs a recipient's certificate.

use pdf_oxide::PdfDocument;

fn certificate_encrypted() -> Vec<u8> {
    // Content that is not a valid Flate stream in the clear, as encrypted
    // content is not.
    let junk: &[u8] = b"\x8a\x13\xf0\x5c\x99\x01\xde\xad\xbe\xef\x42\x17\x00\x77\x31\xc4";
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let mut push = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    push(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    push(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    push(
        &mut pdf,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    let mut stream =
        format!("<< /Length {} /Filter /FlateDecode >>\nstream\n", junk.len()).into_bytes();
    stream.extend_from_slice(junk);
    stream.extend_from_slice(b"\nendstream");
    push(&mut pdf, &stream);
    push(
        &mut pdf,
        b"<< /Filter /Adobe.PubSec /SubFilter /adbe.pkcs7.s5 /V 5 /R 131105 \
          /CF << /DefaultCryptFilter << /CFM /AESV3 /Length 256 /Recipients [<3082>] >> >> \
          /StmF /DefaultCryptFilter /StrF /DefaultCryptFilter >>",
    );
    let xref = pdf.len();
    let n = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {n} /Root 1 0 R /Encrypt 5 0 R \
             /ID [<B8A4D39C60B593488AE32700C9693B04><5A27B2A086D89442AA12BA186134A7AA>] >>\n\
             startxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_certificate_encryption_refuses_the_text_and_says_why() {
    let doc = PdfDocument::from_bytes(certificate_encrypted()).expect("opens");
    let err = doc
        .extract_text(0)
        .expect_err("a locked document's text is an error, not empty text");
    assert!(
        err.to_string().contains("certificate"),
        "the error names the certificate the document needs: {err}"
    );
}
