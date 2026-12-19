//! `extract_chars` and `extract_text` answer the same question about what is on
//! the page.
//!
//! `drop_offpage_spans` filtered the span path; `extract_chars` never called it,
//! so it returned glyphs positioned outside the page box while `extract_text`
//! did not. One filter, two sibling paths, one of them missing it.
//!
//! **The spec does not settle which policy is right.** Table 30
//! (`pdf.md:5761`): a page's contents "shall be clipped (cropped)" to the
//! CropBox "when the page is displayed or printed". That governs rendering. A
//! caller extracting text may legitimately want a glyph parked off the media
//! box — an OCR layer, a hidden field, a print trim mark — so the policy is
//! ours to choose.
//!
//! Which is why the durable requirement is not *which* policy but that **both
//! surfaces apply the same one**. That is a differential: it cannot encode a
//! wrong expected value, because it never states one.
//!
//! The predicate now lives in a single function (`rect_is_on_page`) used by both
//! paths, so the two cannot drift apart again — the failure mode an earlier report is about.

use pdf_oxide::document::PdfDocument;
use std::collections::BTreeMap;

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

/// One run inside the page and one at `(x, y)`, so the caller chooses how far
/// off the page the second run sits.
fn page_with_a_run_at(x: f32, y: f32) -> Vec<u8> {
    let content = format!(
        "BT /F1 12 Tf 1 0 0 1 60 700 Tm (VISIBLE) Tj ET\n\
         BT /F1 12 Tf 1 0 0 1 {x} {y} Tm (HIDDENTOKEN) Tj ET\n"
    );
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ])
}

/// Non-whitespace characters and how many of each — the comparison that does
/// not depend on ordering or on how either surface groups runs.
fn multiset(s: &str) -> BTreeMap<char, usize> {
    let mut m = BTreeMap::new();
    for c in s.chars().filter(|c| !c.is_whitespace()) {
        *m.entry(c).or_insert(0) += 1;
    }
    m
}

fn surfaces(pdf: Vec<u8>) -> (String, String) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let text = doc.extract_text(0).unwrap_or_default();
    let chars: String = doc
        .extract_chars(0)
        .unwrap_or_default()
        .iter()
        .map(|c| c.char)
        .collect();
    (text, chars)
}

#[test]
fn test_off_page_glyph_is_absent_from_both_surfaces() {
    let (text, chars) = surfaces(page_with_a_run_at(-9000.0, -9000.0));
    assert!(
        text.contains("VISIBLE") && chars.contains("VISIBLE"),
        "premise: the on-page run must reach both surfaces.\ntext={text:?}\nchars={chars:?}"
    );
    assert!(
        !chars.contains("HIDDENTOKEN"),
        "extract_chars returned a glyph positioned outside the page box while \
         extract_text did not. One filter, two sibling paths.\n\
         chars={chars:?}"
    );
    assert!(!text.contains("HIDDENTOKEN"), "text={text:?}");
}

#[test]
fn test_two_surfaces_report_the_same_non_whitespace_multiset() {
    // The differential. It states no expected value, so it cannot encode a
    // wrong one — it only requires the two answers to match.
    let (text, chars) = surfaces(page_with_a_run_at(-9000.0, -9000.0));
    assert_eq!(
        multiset(&text),
        multiset(&chars),
        "extract_text and extract_chars disagree about which glyphs are on the \
         page.\ntext={text:?}\nchars={chars:?}"
    );
}

#[test]
fn test_glyph_just_inside_the_edge_tolerance_survives_both_surfaces() {
    // The control, at the boundary the filter actually uses: bounds are widened
    // by EDGE_TOLERANCE_PT = 2.0, so a run starting one point left of the media
    // box is still on the page and must survive on *both* paths. Without this,
    // "drop everything" passes the two tests above.
    // y = 650, not 700: `extract_chars` sorts by y then x, so two runs sharing
    // a baseline interleave character-by-character and `contains` stops being a
    // usable test — measured `"HIDDENTOVKIESNIBLE"`. The multiset comparison
    // below is immune to that; the containment checks are not.
    let (text, chars) = surfaces(page_with_a_run_at(-1.0, 650.0));
    assert!(
        text.contains("HIDDENTOKEN"),
        "a run one point outside the box is within the 2pt edge tolerance and \
         must be kept.\ntext={text:?}"
    );
    assert!(chars.contains("HIDDENTOKEN"), "chars={chars:?}");
    assert_eq!(multiset(&text), multiset(&chars));
}

#[test]
fn test_extract_chars_filtered_agrees_with_extract_chars() {
    // The third entry point, which the issue does not mention:
    // `extract_chars_filtered` reaches the same `extract_chars_impl`, so it must
    // inherit the same answer rather than being a fourth policy.
    let doc = PdfDocument::from_bytes(page_with_a_run_at(-9000.0, -9000.0)).expect("open");
    let plain: String = doc
        .extract_chars(0)
        .unwrap_or_default()
        .iter()
        .map(|c| c.char)
        .collect();
    let filtered: String = doc
        .extract_chars_filtered(0, Default::default(), Default::default())
        .unwrap_or_default()
        .iter()
        .map(|c| c.char)
        .collect();
    assert_eq!(plain, filtered, "extract_chars_filtered must not be a third policy");
}
