//! A stream that names a public-key crypt filter with recipients of its own
//! is decrypted with the key from that filter's seed, not the document's.
//!
//! ISO 32000-1:2008 §7.6.4.3 and Table 27: a crypt filter a stream names in
//! its `/Crypt` decode parameters carries `/Recipients` as one PKCS#7 string
//! whose enveloped data is a 20-byte seed, with no permission bytes. The
//! stream's key is the SHA-1 digest of that seed and that envelope, used as
//! is (§7.4.10: no Algorithm 1 object mixing). Only the document's `/StmF`
//! envelopes were read, so the stream was decrypted with the document key and
//! its text came out as noise; and a seed-only envelope was rejected outright.
#![cfg(all(feature = "signatures", feature = "test-support"))]

use aes::cipher::{BlockModeEncrypt, KeyIvInit};
use pdf_oxide::encryption::{
    pubsec_envelope_for_tests, CertSubFilter, CertificateEncryption, RecipientInfo,
};
use pdf_oxide::object::Object;
use pdf_oxide::signatures::SigningCredentials;
use pdf_oxide::writer::ObjectSerializer;
use pdf_oxide::PdfDocument;
use sha1::Digest;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

/// AES-128-CBC with PKCS#7 padding, IV first.
fn aes128(key: &[u8], data: &[u8]) -> Vec<u8> {
    let iv = [7u8; 16];
    let enc = cbc::Encryptor::<aes::Aes128>::new_from_slices(key, &iv).unwrap();
    let mut out = iv.to_vec();
    out.extend(enc.encrypt_padded_vec::<aes::cipher::block_padding::Pkcs7>(data));
    out
}

/// A certificate-encrypted document whose page content stream names the
/// crypt filter `/PageCF`, whose own envelope holds `seed`.
fn pdf(seed: &[u8]) -> Vec<u8> {
    let creds = credentials();
    let handler = CertificateEncryption::new()
        .add_recipient(RecipientInfo::from_der(&creds.certificate).unwrap())
        .sub_filter(CertSubFilter::Pkcs7S4)
        .build()
        .expect("the document envelope");
    let page_envelope = pubsec_envelope_for_tests(&creds.certificate, seed).unwrap();
    let mut encrypt = handler.encrypt_dict().to_object();
    if let Object::Dictionary(d) = &mut encrypt {
        if let Some(Object::Dictionary(cf)) = d.get_mut("CF") {
            let mut page_cf = std::collections::HashMap::new();
            page_cf.insert("CFM".to_string(), Object::Name("AESV2".to_string()));
            page_cf.insert("Length".to_string(), Object::Integer(16));
            page_cf.insert("Recipients".to_string(), Object::String(page_envelope.clone()));
            cf.insert("PageCF".to_string(), Object::Dictionary(page_cf));
        }
    }
    let key = &sha1::Sha1::digest([seed, &page_envelope[..]].concat())[..16];
    let content = aes128(key, b"BT /F1 24 Tf 72 700 Td (Hello) Tj ET");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!(
                "<< /Length {} /Filter /Crypt /DecodeParms << /Name /PageCF >> >>\nstream\n",
                content.len()
            )
            .into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ObjectSerializer::new().try_serialize(&encrypt).unwrap(),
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
fn test_the_stream_reads_with_its_own_filter_seed() {
    let creds = credentials();
    let doc = PdfDocument::from_bytes(pdf(&[0x5A; 20])).unwrap();
    assert!(doc
        .authenticate_with_certificate(&creds.certificate, &creds.private_key)
        .expect("authenticate"));
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Hello"), "{text:?}");
}

#[test]
fn test_a_stream_filter_envelope_shorter_than_its_seed_is_an_error() {
    let creds = credentials();
    let doc = PdfDocument::from_bytes(pdf(&[0x5A; 8])).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        doc.authenticate_with_certificate(&creds.certificate, &creds.private_key)
    }));
    let outcome = result.expect("a short envelope must not panic");
    assert!(outcome.is_err(), "a short seed must be reported: {outcome:?}");
}
