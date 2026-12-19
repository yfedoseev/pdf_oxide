//! A page that cannot be decoded, and a document that cannot be decrypted, are
//! reported — not returned as an empty page.
//!
//! 16 of 25 files in the `FRC_3.5` encryption conformance suites returned empty
//! text from `extract_text` with no error and no warning; the call reported
//! success. A downstream indexer records such a document as processed and
//! empty.
//!
//! Every one of those sites already *logged* the failure:
//!
//! ```ignore
//! log::warn!("Failed to decode content stream for page {}: {}, returning empty", …);
//! return Ok(Vec::new());
//! ```
//!
//! but `log::warn!` needs a logger the host installs, and none of this crate's
//! own binaries installs one — so in practice the page simply vanished. The
//! failure is now a structured warning as well, which is what a caller can
//! actually see.
//!
//! ISO 32000-1:2008 §7.6 makes decryption the precondition for reading content
//! at all: a document that cannot be decrypted has no readable content, which
//! is not the same as a document that contains none. Both used to leave by the
//! same door.

use pdf_oxide::document::PdfDocument;

/// A page whose `/Contents` stream claims `/FlateDecode` and carries bytes that
/// are not a deflate stream — the shape an undecrypted content stream presents
/// to the Flate layer, which is the commonest cause of this in the wild.
fn page_with_an_undecodable_content_stream() -> Vec<u8> {
    let garbage = b"\x9c\x4b\xff\xff\x00\x11\x22\x33\x44\x55\x66\x77\x88\x99\xaa\xbb";
    let mut stream =
        format!("<< /Length {} /Filter /FlateDecode >>\nstream\n", garbage.len()).into_bytes();
    stream.extend_from_slice(garbage);
    stream.extend_from_slice(b"endstream");
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ])
}

/// The same page with a content stream that decodes cleanly — the control. A
/// warning here would mean the check fires on healthy documents.
fn page_with_a_readable_content_stream() -> Vec<u8> {
    let content = "BT /F1 12 Tf 1 0 0 1 60 700 Tm (Readable) Tj ET\n";
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ])
}

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn text_and_warnings(pdf: Vec<u8>) -> (String, Vec<String>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let text = doc
        .extract_text(0)
        .expect("extract_text must still succeed");
    let warnings = doc
        .structured_warnings()
        .iter()
        .filter(|w| w.message.contains("could not be decoded"))
        .map(|w| w.message.clone())
        .collect();
    (text, warnings)
}

#[test]
fn test_undecodable_page_is_reported() {
    let (text, warnings) = text_and_warnings(page_with_an_undecodable_content_stream());
    // Premise: the call must still succeed and return nothing, or this is a
    // different failure than the one under test.
    assert!(
        text.trim().is_empty(),
        "premise: the fixture's content stream must fail to decode.\nGot: {text:?}"
    );
    assert!(
        !warnings.is_empty(),
        "a page returned no text because its content stream could not be decoded, \
         and said nothing. `extract_text` returns Ok either way, so the caller \
         cannot tell this from a page that is genuinely blank"
    );
    assert!(
        warnings.iter().any(|m| m.contains("page 1")),
        "the report must name the page.\nGot: {warnings:?}"
    );
}

#[test]
fn test_readable_page_is_not_reported() {
    // The control: the check must not fire on a healthy document, or the
    // warning is noise and will be ignored.
    let (text, warnings) = text_and_warnings(page_with_a_readable_content_stream());
    assert!(
        text.contains("Readable"),
        "premise: the control page must extract.\nGot: {text:?}"
    );
    assert!(
        warnings.is_empty(),
        "a page that decoded cleanly was reported as undecodable.\nGot: {warnings:?}"
    );
}
