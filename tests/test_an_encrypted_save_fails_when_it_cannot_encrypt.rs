//! A save asked to encrypt fails when it cannot encrypt; it never writes
//! plaintext under an `/Encrypt` dictionary.
//!
//! Each AES-encrypted string and stream carries a fresh random 16-byte IV
//! (ISO 32000-1:2008 §7.6.2: "the initialization vector is a 16-byte random
//! number"). When the random source failed, the encrypting function logged the
//! failure and returned the data unencrypted, and so it did on an AES error or
//! an RC4 rejection. It returned bytes, not a result, so nothing above it could
//! tell: the file carried an `/Encrypt` dictionary claiming AES-256 over
//! plaintext content, and the save reported success. A sandbox that denies the
//! random source is enough to produce one.
//!
//! The provider installed here delegates everything to the default one but
//! fails every 16-byte random request made after it is armed — the IVs of the
//! objects being written. The process-wide provider is set once, which is why
//! this test has its own binary.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use pdf_oxide::crypto::{
    set_provider, CryptoProvider, HashAlgorithm, Hasher, RustCryptoProvider, SignatureVerifier,
    Signer, SigningKeyMaterial, SymmetricCipher,
};
use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};

static ARMED: AtomicBool = AtomicBool::new(false);

struct IvRngFails(RustCryptoProvider);

impl CryptoProvider for IvRngFails {
    fn name(&self) -> &'static str {
        "iv-rng-fails"
    }
    fn is_legacy_allowed(&self) -> bool {
        self.0.is_legacy_allowed()
    }
    fn hasher(&self, algo: HashAlgorithm) -> pdf_oxide::crypto::Result<Box<dyn Hasher>> {
        self.0.hasher(algo)
    }
    fn symmetric(&self) -> &dyn SymmetricCipher {
        self.0.symmetric()
    }
    fn verifier(&self) -> &dyn SignatureVerifier {
        self.0.verifier()
    }
    fn random_bytes(&self, out: &mut [u8]) -> pdf_oxide::crypto::Result<()> {
        if ARMED.load(Ordering::SeqCst) && out.len() == 16 {
            return Err(pdf_oxide::crypto::Error::Backend("random source unavailable"));
        }
        self.0.random_bytes(out)
    }
    fn signer(&self, key: &SigningKeyMaterial<'_>) -> pdf_oxide::crypto::Result<Box<dyn Signer>> {
        self.0.signer(key)
    }
}

const MARKER: &str = "PLAINTEXT-MARKER-7F3A";

fn one_page_pdf() -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 72 720 Td ({MARKER}) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_an_aes_save_whose_ivs_cannot_be_drawn_fails() {
    set_provider(Arc::new(IvRngFails(RustCryptoProvider::new()))).expect("first provider");
    let mut editor = DocumentEditor::from_bytes(one_page_pdf()).expect("fixture opens");
    let options = SaveOptions::with_encryption(
        EncryptionConfig::new("user", "owner").with_algorithm(EncryptionAlgorithm::Aes256),
    );
    ARMED.store(true, Ordering::SeqCst);
    let result = editor.save_to_bytes_with_options(options);
    ARMED.store(false, Ordering::SeqCst);
    match result {
        Err(_) => {},
        Ok(bytes) => {
            let leaked = bytes.windows(MARKER.len()).any(|w| w == MARKER.as_bytes());
            panic!(
                "the save reported success{}",
                if leaked {
                    " with the page content in plaintext"
                } else {
                    ""
                }
            );
        },
    }
}
