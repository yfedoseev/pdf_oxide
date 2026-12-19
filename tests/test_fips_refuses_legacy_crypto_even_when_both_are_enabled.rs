//! A build with `fips` refuses the legacy algorithms at run time, whatever
//! else is enabled.
//!
//! Cargo unifies features across a dependency graph: one crate asking for
//! `fips` and another keeping the default `legacy-crypto` turn both on. That
//! build compiles, and under it MD5 and RC4 are still refused with a typed
//! error, so a file encrypted with the standard security handler at R<=4
//! (ISO 32000-1 7.6.3, which derives its key with MD5) is refused.
#![cfg(feature = "fips")]

use pdf_oxide::crypto::{CryptoProvider, Error as CryptoError, HashAlgorithm, RustCryptoProvider};
use pdf_oxide::encryption::{Algorithm, EncryptionWriteHandler};
use pdf_oxide::{Error, PdfDocument};

#[test]
fn test_the_software_provider_refuses_md5_and_rc4_under_fips() {
    let provider = RustCryptoProvider::new();
    assert!(!provider.is_legacy_allowed());
    assert!(matches!(
        provider.hasher(HashAlgorithm::Md5),
        Err(CryptoError::AlgorithmNotPermitted { .. })
    ));
    assert!(matches!(
        provider.symmetric().rc4(b"key", b"data"),
        Err(CryptoError::AlgorithmNotPermitted { .. })
    ));
}

/// A one-page file whose trailer names a standard security handler at
/// `/V 1 /R 2` (RC4 with a 40-bit key).
fn rc4_encrypted_file() -> Vec<u8> {
    let filler = "00".repeat(32);
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
        format!("<< /Filter /Standard /V 1 /R 2 /O <{filler}> /U <{filler}> /P -4 >>"),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Encrypt 4 0 R /ID [<{filler}> <{filler}>] >>\n\
             startxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_a_file_encrypted_at_revision_two_is_refused_under_fips() {
    // Opening reads the structure; the refusal comes from the first call
    // that needs the security handler.
    let doc = PdfDocument::from_bytes(rc4_encrypted_file()).unwrap();
    match doc.authenticate(b"") {
        Ok(ok) => panic!("an R=2 file authenticated under fips: {ok}"),
        Err(Error::InvalidPdf(message)) => assert!(message.contains("R=2"), "{message}"),
        Err(other) => panic!("not the refusal: {other}"),
    }
}

#[test]
fn test_writing_with_an_md5_derived_object_key_is_an_error_under_fips() {
    // R<=4 per-object keys are MD5 of the file key (ISO 32000-1 7.6.3.3,
    // Algorithm 1): a handler for such an algorithm refuses, it does not panic.
    for algorithm in [Algorithm::RC4_40, Algorithm::Rc4_128, Algorithm::Aes128] {
        let handler = EncryptionWriteHandler::from_key(vec![7; 16], algorithm, true);
        assert!(matches!(handler.encrypt_string(b"text", 1, 0), Err(Error::InvalidPdf(_))));
        assert!(matches!(handler.encrypt_stream(b"text", 1, 0), Err(Error::InvalidPdf(_))));
    }
    // AES-256 uses the file key itself and still encrypts.
    let handler = EncryptionWriteHandler::from_key(vec![7; 32], Algorithm::Aes256, true);
    assert!(handler.encrypt_string(b"text", 1, 0).is_ok());
}
