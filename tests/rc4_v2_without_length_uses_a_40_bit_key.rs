//! An RC4 file of version 2 without `/Length` is encrypted with a 40-bit key.
//!
//! ISO 32000-1:2008 Table 20: `/Length` is "the length of the encryption key,
//! in bits … Default value: 40", and applies to versions 2 and 3. A `/V 2`
//! dictionary that omits it was read with a 128-bit key, so the file key
//! derived from the empty user password did not authenticate and nothing
//! decrypted.
//!
//! The key of version 1 always has 40 bits (Algorithm 2, step i), whatever
//! `/Length` a file gives beside it: with it, the right password was refused.
#![cfg(legacy_crypto)]

use md5::{Digest, Md5};
use pdf_oxide::encryption::{
    compute_encryption_key, compute_owner_password_hash, compute_user_password_hash,
};
use pdf_oxide::PdfDocument;

fn rc4(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut s: Vec<u8> = (0..=255).collect();
    let mut j = 0usize;
    for i in 0..256 {
        j = (j + s[i] as usize + key[i % key.len()] as usize) % 256;
        s.swap(i, j);
    }
    let (mut i, mut j) = (0usize, 0usize);
    data.iter()
        .map(|b| {
            i = (i + 1) % 256;
            j = (j + s[i] as usize) % 256;
            s.swap(i, j);
            b ^ s[(s[i] as usize + s[j] as usize) % 256]
        })
        .collect()
}

/// Algorithm 1: the key for object `num`, generation 0.
fn object_key(file_key: &[u8], num: u32) -> Vec<u8> {
    let mut h = Md5::new();
    h.update(file_key);
    h.update(&num.to_le_bytes()[..3]);
    h.update([0u8, 0]);
    h.finalize()[..(file_key.len() + 5).min(16)].to_vec()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02X}")).collect()
}

/// A one-page file encrypted with RC4 at `/V 2 /R 3`, the key `key_bytes`
/// long; `/Length` is written only when `length_entry` is set.
fn encrypted(key_bytes: usize, length_entry: bool) -> Vec<u8> {
    let length = length_entry.then_some(key_bytes * 8);
    encrypted_as(2, 3, key_bytes, length)
}

/// As [`encrypted`], for a `/V` and `/R` and any `/Length` in bits.
fn encrypted_as(version: u32, revision: u32, key_bytes: usize, length: Option<usize>) -> Vec<u8> {
    let file_id = b"0123456789abcdef";
    let permissions = -4i32;
    let owner = compute_owner_password_hash(b"owner", b"", revision, key_bytes).unwrap();
    let key = compute_encryption_key(b"", &owner, permissions, file_id, revision, key_bytes, true)
        .unwrap();
    let user = compute_user_password_hash(&key, file_id, revision).unwrap();

    let content = rc4(&object_key(&key, 4), b"BT /F1 24 Tf 72 700 Td (Forty bits) Tj ET");
    let length = length.map_or(String::new(), |bits| format!(" /Length {bits}"));
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(&content);
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);
    objects.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec());
    objects.push(
        format!(
            "<< /Filter /Standard /V {version} /R {revision}{length} /O <{}> /U <{}> /P {permissions} >>",
            hex(&owner),
            hex(&user)
        )
        .into_bytes(),
    );

    let mut out = b"%PDF-1.4\n".to_vec();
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
    let id = hex(file_id);
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {n} /Root 1 0 R /Encrypt 6 0 R /ID [<{id}> <{id}>] >>\n\
             startxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_v2_without_length_decrypts_with_a_40_bit_key() {
    let doc = PdfDocument::from_bytes(encrypted(5, false)).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert_eq!(text.trim(), "Forty bits");
}

#[test]
fn test_v2_with_an_explicit_128_bit_length_still_decrypts() {
    let doc = PdfDocument::from_bytes(encrypted(16, true)).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert_eq!(text.trim(), "Forty bits");
}

#[test]
fn test_v2_with_an_explicit_40_bit_length_decrypts() {
    let doc = PdfDocument::from_bytes(encrypted(5, true)).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert_eq!(text.trim(), "Forty bits");
}

#[test]
fn test_v1_has_a_40_bit_key_whatever_length_says() {
    for (revision, length) in [(2, Some(128)), (2, Some(40)), (2, None), (3, Some(128))] {
        let doc = PdfDocument::from_bytes(encrypted_as(1, revision, 5, length)).unwrap();
        let text = doc.extract_text(0).unwrap();
        assert_eq!(text.trim(), "Forty bits", "/R {revision} {length:?}");
    }
}
