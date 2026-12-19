//! A signature dictionary's `/Contents` in an encrypted file is not
//! decrypted.
//!
//! ISO 32000-2 §7.6.2 exempts the `/Contents` string of a signature
//! dictionary from encryption, because the signature is computed over the
//! file as written; producers write it in the clear. ISO 32000-1 is silent,
//! and every string of the file was decrypted, `/Contents` included, which
//! turned the signature's CMS into noise before verification.
#![cfg(legacy_crypto)]

use md5::{Digest, Md5};
use pdf_oxide::encryption::{
    compute_encryption_key, compute_owner_password_hash, compute_user_password_hash,
};
use pdf_oxide::object::{Object, ObjectRef};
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

const CMS: &[u8] = b"\x30\x82\x01\x00 signature bytes in the clear";

/// An RC4-128 file whose object 5 is a signature dictionary: its `/Contents`
/// is written in the clear, its `/Reason` encrypted as strings are.
fn file() -> Vec<u8> {
    let file_id = b"0123456789abcdef";
    let owner = compute_owner_password_hash(b"owner", b"", 3, 16).unwrap();
    let key = compute_encryption_key(b"", &owner, -4, file_id, 3, 16, true).unwrap();
    let user = compute_user_password_hash(&key, file_id, 3).unwrap();
    let reason = rc4(&object_key(&key, 5), b"Approved");
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        format!(
            "<< /Filter /Standard /V 2 /R 3 /Length 128 /O <{}> /U <{}> /P -4 >>",
            hex(&owner),
            hex(&user)
        ),
        format!(
            "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached \
             /ByteRange [0 0 0 0] /Contents <{}> /Reason <{}> >>",
            hex(CMS),
            hex(&reason)
        ),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
            "trailer\n<< /Size {n} /Root 1 0 R /Encrypt 4 0 R /ID [<{id}> <{id}>] >>\n\
             startxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    out
}

fn sig_entry(key: &str) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(file()).unwrap();
    let sig = doc.load_object(ObjectRef::new(5, 0)).unwrap();
    match sig.as_dict().unwrap().get(key) {
        Some(Object::String(s)) => s.to_vec(),
        other => panic!("/{key}: {other:?}"),
    }
}

#[test]
fn test_signature_contents_are_read_as_written() {
    assert_eq!(sig_entry("Contents"), CMS);
}

#[test]
fn test_other_strings_of_the_signature_dictionary_are_decrypted() {
    assert_eq!(sig_entry("Reason"), b"Approved");
}
