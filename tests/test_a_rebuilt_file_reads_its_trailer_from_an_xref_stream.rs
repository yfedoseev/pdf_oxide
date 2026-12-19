//! A damaged file whose trailer is a cross-reference stream's dictionary keeps
//! `/Encrypt`, `/ID` and `/Info` when its cross-reference table is rebuilt.
//!
//! ISO 32000-1:2008 §7.5.8.1–2: a file that uses cross-reference streams has
//! no `trailer` keyword; the trailer's entries (Table 15) are in the stream's
//! dictionary. Reconstruction looked only for `trailer <<`, found nothing and
//! built a trailer of `/Root` and `/Size` alone, so an encrypted file could not
//! be decrypted and an unencrypted one lost its information dictionary.
//!
//! The files: the writer's output, its classic table and trailer replaced by
//! a `/Type /XRef` stream object holding the trailer's entries, and a
//! `startxref` that points nowhere, so the table has to be rebuilt.

use pdf_oxide::writer::{DocumentBuilder, DocumentMetadata, PageSize};
use pdf_oxide::PdfDocument;

fn builder() -> DocumentBuilder {
    let mut b = DocumentBuilder::new().metadata(DocumentMetadata::new().title("Sample title"));
    b.page(PageSize::Letter)
        .at(72.0, 720.0)
        .text("Sample body text")
        .done();
    b
}

/// Replaces the classic table and trailer of `pdf` with an xref stream whose
/// dictionary carries the trailer's entries, and breaks `startxref`.
fn as_xref_stream_file(pdf: &[u8]) -> Vec<u8> {
    let text = String::from_utf8_lossy(pdf);
    let xref = text.rfind("\nxref").expect("classic table") + 1;
    let open = text.rfind("trailer").expect("trailer") + "trailer".len();
    let close = text.rfind("startxref").expect("startxref");
    let dict = text[open..close].trim();
    let inner = dict
        .strip_prefix("<<")
        .and_then(|d| d.strip_suffix(">>"))
        .expect("dict");
    let size: u32 = {
        let at = inner.find("/Size").expect("/Size") + "/Size".len();
        let digits: String = inner[at..]
            .trim_start()
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        digits.parse().unwrap()
    };
    let mut out = pdf[..xref].to_vec();
    out.extend_from_slice(
        format!(
            "{size} 0 obj\n<< /Type /XRef /W [1 2 1] /Length 0 {inner} >>\nstream\n\nendstream\nendobj\n\
             startxref\n999999999\n%%EOF\n"
        )
        .as_bytes(),
    );
    assert!(!String::from_utf8_lossy(&out).contains("trailer"));
    out
}

#[test]
fn test_a_rebuilt_trailer_keeps_the_xref_streams_info_and_id() {
    let pdf = as_xref_stream_file(&builder().build().unwrap());
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let trailer = doc.trailer().as_dict().expect("trailer");
    assert!(trailer.contains_key("Info"), "the rebuilt trailer lost /Info: {trailer:?}");
    assert!(trailer.contains_key("ID"), "the rebuilt trailer lost /ID: {trailer:?}");
    // The stream's own entries are not trailer entries.
    for key in ["Type", "W", "Length"] {
        assert!(!trailer.contains_key(key), "/{key} leaked into the trailer");
    }
    assert!(doc.extract_text(0).unwrap().contains("Sample body text"));
}

#[cfg(legacy_crypto)]
#[test]
fn test_a_rebuilt_encrypted_file_keeps_its_encryption() {
    let pdf = as_xref_stream_file(&builder().to_bytes_encrypted("user", "owner").unwrap());
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    assert!(doc.is_encrypted(), "the rebuilt trailer lost /Encrypt");
    assert!(doc.authenticate(b"user").unwrap());
    assert!(doc.extract_text(0).unwrap().contains("Sample body text"));
}
