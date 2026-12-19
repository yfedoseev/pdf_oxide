//! An encrypted document's clear metadata stream is read as it is.
//!
//! ISO 32000-1 Table 20: with `/EncryptMetadata false` the document's
//! metadata stream is not encrypted while the rest of the document is.
//! The reader exempted only cross-reference streams from decryption, so a
//! full rewrite ran the clear XMP packet through the decryptor (an AES
//! document then failed to save), while the XMP reader never decrypted at
//! all, returning an encrypted packet as ciphertext.
#![cfg(legacy_crypto)]

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::encryption::{Algorithm, EncryptDictBuilder, EncryptionWriteHandler};
use pdf_oxide::extractors::xmp::XmpExtractor;
use pdf_oxide::writer::ObjectSerializer;
use pdf_oxide::PdfDocument;

const XMP: &str = "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\
<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF \
xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"><rdf:Description rdf:about=\"\" \
xmlns:dc=\"http://purl.org/dc/elements/1.1/\"><dc:title><rdf:Alt>\
<rdf:li xml:lang=\"x-default\">Clear title</rdf:li></rdf:Alt></dc:title>\
</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>";

fn pdf(encrypt_metadata: bool) -> Vec<u8> {
    let file_id = b"0123456789abcdef";
    let encrypt = EncryptDictBuilder::new(Algorithm::Aes128)
        .encrypt_metadata(encrypt_metadata)
        .build(file_id)
        .expect("encryption dictionary");
    // With /EncryptMetadata true the packet is encrypted like any stream.
    let packet = if encrypt_metadata {
        EncryptionWriteHandler::new(
            b"",
            &encrypt.owner_password,
            encrypt.permissions,
            file_id,
            Algorithm::Aes128,
            true,
        )
        .and_then(|h| h.encrypt_stream(XMP.as_bytes(), 4, 0))
        .expect("encrypted packet")
    } else {
        XMP.as_bytes().to_vec()
    };
    let encrypt = ObjectSerializer::new()
        .try_serialize(&encrypt.to_object())
        .unwrap();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_vec(),
        [
            format!("<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n", packet.len())
                .into_bytes(),
            packet,
            b"\nendstream".to_vec(),
        ]
        .concat(),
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
            "trailer\n<< /Size {n} /Root 1 0 R /Encrypt 5 0 R /ID [<{id}> <{id}>] >>\n\
             startxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_clear_metadata_is_not_run_through_the_decryptor() {
    let doc = PdfDocument::from_bytes(pdf(false)).unwrap();
    assert!(doc.is_encrypted());
    let xmp = XmpExtractor::extract(&doc)
        .expect("the clear XMP packet was not readable")
        .expect("no XMP");
    assert_eq!(xmp.dc_title.as_deref(), Some("Clear title"));
}

#[test]
fn test_an_encrypted_metadata_stream_is_decrypted() {
    let doc = PdfDocument::from_bytes(pdf(true)).unwrap();
    let xmp = XmpExtractor::extract(&doc)
        .expect("the encrypted XMP packet was not readable")
        .expect("no XMP");
    assert_eq!(xmp.dc_title.as_deref(), Some("Clear title"));
}

#[test]
fn test_clear_metadata_stays_clear_across_a_rewrite() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("in.pdf");
    let output = dir.path().join("out.pdf");
    std::fs::write(&source, pdf(false)).unwrap();
    let mut editor = DocumentEditor::open(&source).unwrap();
    editor
        .save_with_options(&output, SaveOptions::full_rewrite())
        .expect("the rewrite failed on the clear metadata stream");
    let doc = PdfDocument::open(&output).unwrap();
    let xmp = XmpExtractor::extract(&doc).unwrap().expect("no XMP");
    assert_eq!(xmp.dc_title.as_deref(), Some("Clear title"));
}
