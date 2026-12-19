//! A document encrypted for a certificate opens with that certificate's key.
//!
//! ISO 32000-1 §7.6.4: under `/Filter /Adobe.PubSec` each recipient holds a
//! PKCS#7 envelope of a 20-byte seed and its permissions, and the file key
//! is digested from the seed and every envelope (§7.6.4.3.2). The writer
//! produced empty envelopes, so its own output could not be opened by
//! anyone, and the reader had no way to accept a recipient's key at all.
#![cfg(feature = "signatures")]

use pdf_oxide::encryption::{
    CertSubFilter, CertificateEncryption, RecipientInfo, RecipientPermissions,
};
use pdf_oxide::signatures::SigningCredentials;
use pdf_oxide::writer::ObjectSerializer;
use pdf_oxide::PdfDocument;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

fn pdf(sub_filter: CertSubFilter) -> Vec<u8> {
    let creds = credentials();
    let recipient = RecipientInfo::from_der(&creds.certificate)
        .unwrap()
        .with_permissions(RecipientPermissions::print_only());
    let handler = CertificateEncryption::new()
        .add_recipient(recipient)
        .sub_filter(sub_filter)
        .build()
        .expect("the recipient envelope");
    let content = b"BT /F1 24 Tf 72 700 Td (Recipient only) Tj ET";
    let encrypted = handler.encrypt_stream(content, 4, 0).unwrap();
    let encrypt = ObjectSerializer::new()
        .try_serialize(&handler.encrypt_dict().to_object())
        .unwrap();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", encrypted.len()).into_bytes(),
            encrypted,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        encrypt,
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {n} /Root 1 0 R /Encrypt 6 0 R \
             /ID [<0123456789abcdef0123456789abcdef> <0123456789abcdef0123456789abcdef>] >>\n\
             startxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_the_recipient_key_opens_the_document() {
    let creds = credentials();
    for sub_filter in [CertSubFilter::Pkcs7S4, CertSubFilter::Pkcs7S5] {
        let doc = PdfDocument::from_bytes(pdf(sub_filter)).unwrap();
        // **The control.** Without the key the document is locked.
        let locked = doc.extract_text(0).unwrap_or_default();
        assert!(!locked.contains("Recipient only"), "{sub_filter:?}: {locked:?}");

        assert!(
            doc.authenticate_with_certificate(&creds.certificate, &creds.private_key)
                .expect("authenticate"),
            "{sub_filter:?}: the envelope addressed to the certificate was not opened"
        );
        let text = doc.extract_text(0).unwrap();
        assert!(text.contains("Recipient only"), "{sub_filter:?}: {text:?}");
    }
}
