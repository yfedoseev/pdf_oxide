//! Two documents whose fonts share a `/BaseFont` name but carry different
//! `/FontDescriptor`s must not share a parsed font.
//!
//! `font_identity_hash_cheap` folds the descriptor by **presence only**:
//!
//! ```text
//! // FontDescriptor: hash presence
//! if d.get("FontDescriptor").is_some() { 5u8.hash(&mut hasher); }
//! ```
//!
//! and `font_identity_hash_with_descendants` — which folds `/ToUnicode` stream
//! bytes and the resolved `/Encoding` dictionary precisely so that same-named
//! fonts do not collide — folds nothing from the descriptor at all. So two
//! documents with `/BaseFont /Helvetica`, the same `/Subtype` and `/Encoding`,
//! no `/ToUnicode`, and *any* `/FontDescriptor` produce the **same key**, and
//! the cross-document cache (`global_font_cache_get`, "Layer 6") serves the
//! first document's `FontInfo` to the second.
//!
//! Everything `FontInfo` reads from the descriptor is therefore invisible to
//! font identity: `/FontWeight`, `/Flags`, `/StemV`, `/Ascent`, `/Descent`, and
//! the `/FontFile`, `/FontFile2`, `/FontFile3` programs.
//!
//! This is the same class as the collisions already fixed for `/ToUnicode`
//! bytes and for `/Encoding` `/Differences`: a key missing a field that changes
//! the parsed result. It is the fourth instance.
//!
//! The defect is **order-dependent**, which is why both orders are asserted in
//! separate tests. Whichever document is parsed first wins, so a test that only
//! ever parses them in one order can pass while the defect is live.
//!
//! `/FontWeight` is used as the discriminator rather than `/Flags` because it is
//! resolved first and unconditionally (Table 122), which keeps this test
//! measuring the cache and nothing else.

use pdf_oxide::layout::FontWeight;
use pdf_oxide::PdfDocument;

/// A page drawing one run in `/BaseFont /Helvetica` whose descriptor declares
/// `/FontWeight weight`. Every other identity-bearing field is held constant, so
/// the descriptor is the only thing that distinguishes two such documents.
fn page_with_font_weight(weight: i32) -> Vec<u8> {
    let content = b"BT /F1 12 Tf 72 700 Td (Weight) Tj ET\n".to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
           /Encoding /WinAnsiEncoding /FontDescriptor 6 0 R >>"
            .to_vec(),
        format!(
            "<< /Type /FontDescriptor /FontName /Helvetica /Flags 32 \
             /FontWeight {weight} /ItalicAngle 0 /Ascent 718 /Descent -207 \
             /CapHeight 718 /FontBBox [-166 -225 1000 931] >>"
        )
        .into_bytes(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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

fn reported_weight(weight: i32) -> FontWeight {
    let doc = PdfDocument::from_bytes(page_with_font_weight(weight)).expect("fixture should parse");
    let spans = doc.extract_spans(0).expect("page 0 should extract");
    spans
        .iter()
        .find(|s| s.text.contains("Weight"))
        .unwrap_or_else(|| panic!("the run is missing; the fixture drew nothing: {spans:?}"))
        .font_weight
}

/// Table 122 numeric weights. 700 is Bold, 400 is Normal.
const BOLD: i32 = 700;
const NORMAL: i32 = 400;

#[test]
fn test_bold_document_is_bold_when_it_is_parsed_first() {
    let first = reported_weight(BOLD);
    let second = reported_weight(NORMAL);
    assert_eq!(first, FontWeight::Bold, "/FontWeight 700 is Bold (Table 122)");
    assert_eq!(
        second,
        FontWeight::Normal,
        "a second document declaring /FontWeight 400 must report Normal — it \
         shares /BaseFont /Helvetica with the first, and the cross-document \
         font cache served it the first document's descriptor"
    );
}

#[test]
fn test_normal_document_is_normal_when_it_is_parsed_first() {
    // The same two documents in the opposite order. The defect is
    // order-dependent, so one ordering alone cannot detect it.
    let first = reported_weight(NORMAL);
    let second = reported_weight(BOLD);
    assert_eq!(first, FontWeight::Normal, "/FontWeight 400 is Normal");
    assert_eq!(
        second,
        FontWeight::Bold,
        "a second document declaring /FontWeight 700 must report Bold — see above"
    );
}

#[test]
fn test_document_reports_the_same_weight_however_many_others_preceded_it() {
    // The property the cache must preserve, stated directly: parsing other
    // documents first must not change this document's answer.
    let alone = reported_weight(BOLD);
    for _ in 0..3 {
        let _ = reported_weight(NORMAL);
    }
    let after_others = reported_weight(BOLD);
    assert_eq!(
        alone, after_others,
        "a document's parsed font must not depend on what was parsed before it"
    );
}

#[test]
fn test_two_documents_that_are_genuinely_identical_still_agree() {
    // The counter-case. A key that is too specific would stop deduplicating
    // fonts that really are the same, which is what the cache exists for.
    assert_eq!(
        reported_weight(BOLD),
        reported_weight(BOLD),
        "identical descriptors must still resolve identically"
    );
}
