//! A document whose stream and string crypt filters are `/Identity` is read
//! without a password: only the data its other filters name is encrypted.
//!
//! ISO 32000-1:2008 §7.6.5, Table 26: the `/Identity` crypt filter means the
//! data "shall not be" decrypted; Table 20's `/StmF` and `/StrF` name the
//! filters for streams and strings, and `/EFF` the one for embedded file
//! streams. A producer that encrypts only its attachments writes `/StmF
//! /Identity /StrF /Identity /EFF /StdCF`, and every page of such a file is
//! in the clear. Two pdfium test files are built this way with a user
//! password we do not have; poppler extracts their text and pdfium renders
//! them, and we returned nothing because the password did not authenticate
//!. 0.3.78 read them only because a truncated trailer hid the
//! `/Encrypt` entry.
//!
//! The fixture is a plain one-page file given such an `/Encrypt` dictionary
//! (with `/O` and `/U` values no password matches) and an `/ID`; its content
//! never was encrypted. A second fixture names `/StdCF` for streams and
//! must still be refused without the password.

use pdf_oxide::PdfDocument;

fn document(stmf: &str, strf: &str) -> Vec<u8> {
    let content = b"BT /F1 24 Tf 72 700 Td (Attachments only) Tj ET\n";
    let junk32 = "(00000000000000000000000000000000)";
    let objects: Vec<Vec<u8>> = vec![
        b"<</Type/Catalog/Pages 2 0 R>>".to_vec(),
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>".to_vec(),
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R\
           /Resources<</Font<</F1 5 0 R>>>>>>"
            .to_vec(),
        [
            format!("<</Length {}>>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>".to_vec(),
        format!(
            "<</Filter/Standard/V 4/R 4/Length 128/P -1028\
             /CF<</StdCF<</AuthEvent/EFOpen/CFM/AESV2/Length 16>>>>\
             /StmF/{stmf}/StrF/{strf}/EFF/StdCF/O{junk32}/U{junk32}>>"
        )
        .into_bytes(),
    ];
    let mut pdf = b"%PDF-1.6\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<</Size {n}/Root 1 0 R/Encrypt 6 0 R\
             /ID[<0123456789abcdef0123456789abcdef><0123456789abcdef0123456789abcdef>]>>\n\
             startxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    pdf
}

// Revision 4 security needs the legacy algorithms (MD5, RC4).
#[cfg(legacy_crypto)]
#[test]
fn test_identity_stream_and_string_filters_read_without_a_password() {
    let doc = PdfDocument::from_bytes(document("Identity", "Identity")).expect("parses");
    assert!(doc.is_encrypted(), "the /Encrypt entry is seen");
    let text = doc.extract_text(0).expect("extracts");
    assert!(text.contains("Attachments only"), "{text:?}");
}

#[test]
fn test_a_named_stream_filter_still_needs_the_password() {
    // The control: with /StmF /StdCF the content really is encrypted (here:
    // unreadable junk to the decryptor), and no password authenticates.
    let doc = PdfDocument::from_bytes(document("StdCF", "StdCF")).expect("parses");
    assert!(doc.is_encrypted());
    let text = doc.extract_text(0).unwrap_or_default();
    assert!(!text.contains("Attachments only"), "{text:?}");
}
