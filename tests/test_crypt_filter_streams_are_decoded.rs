//! A stream that names a crypt filter is decrypted by that filter.
//!
//! ISO 32000-1 §7.4.10: `/Crypt` is a standard filter. Its decode
//! parameters' `/Name` (default `Identity`) picks a crypt filter of the
//! encryption dictionary's `/CF`, and "the security handler does not apply
//! Algorithm 1 … Instead, the security handler shall decrypt the stream
//! using the key as is". Such a stream was put through Algorithm 1 and then
//! refused as an unknown filter.
#![cfg(legacy_crypto)]

use pdf_oxide::encryption::{compute_encryption_key, Algorithm, EncryptDictBuilder};
use pdf_oxide::object::Object;
use pdf_oxide::writer::ObjectSerializer;
use pdf_oxide::PdfDocument;
use std::collections::HashMap;

/// RC4, for the test's own encryption under the file key as is.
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

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes(),
        data.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

fn pdf() -> Vec<u8> {
    let file_id = b"0123456789abcdef";
    let encrypt = EncryptDictBuilder::new(Algorithm::Aes128)
        .build(file_id)
        .expect("encryption dictionary");
    // Algorithm 2: the file key for the empty user password (R4, 16 bytes).
    let key = compute_encryption_key(
        b"",
        &encrypt.owner_password,
        encrypt.permissions,
        file_id,
        4,
        16,
        true,
    )
    .expect("file key");
    // Add a crypt filter of method V2 (RC4) named MyCF.
    let Object::Dictionary(mut encrypt) = encrypt.to_object() else {
        panic!("not a dictionary");
    };
    if let Some(Object::Dictionary(cf)) = encrypt.get_mut("CF") {
        let mut my_cf = HashMap::new();
        my_cf.insert("CFM".to_string(), Object::Name("V2".to_string()));
        my_cf.insert("Length".to_string(), Object::Integer(16));
        cf.insert("MyCF".to_string(), Object::Dictionary(my_cf));
    }
    let encrypt = ObjectSerializer::new()
        .try_serialize(&Object::Dictionary(encrypt))
        .unwrap();

    let identity = b"BT /F1 24 Tf 72 700 Td (Identity text) Tj ET";
    let named = b"BT /F1 24 Tf 72 600 Td (Named text) Tj ET";
    let hex: String = named.iter().map(|b| format!("{b:02X}")).collect();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents [4 0 R 5 0 R] \
          /Resources << /Font << /F1 6 0 R >> >> >>"
            .to_vec(),
        // Identity: the bytes are in the clear.
        stream(
            "/Filter /Crypt /DecodeParms << /Type /CryptFilterDecodeParms /Name /Identity >>",
            identity,
        ),
        // MyCF: RC4 under the file key as is, then ASCIIHex.
        stream(
            "/Filter [/Crypt /ASCIIHexDecode] /DecodeParms [<< /Name /MyCF >> null]",
            &rc4(&key, format!("{hex}>").as_bytes()),
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        encrypt,
    ];
    let mut out = b"%PDF-1.6\n".to_vec();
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
    let id: String = file_id.iter().map(|b| format!("{b:02x}")).collect();
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {n} /Root 1 0 R /Encrypt 7 0 R /ID [<{id}> <{id}>] >>\n\
             startxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_identity_and_named_crypt_filters_decode() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Identity text"), "the Identity crypt filter failed: {text:?}");
    assert!(text.contains("Named text"), "the named crypt filter failed: {text:?}");
}
