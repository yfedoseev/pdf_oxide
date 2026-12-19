//! Paths that no clip follows are not measured for one.
//!
//! A path becomes a clip only at `W` or `W*` (ISO 32000-1:2008 §8.5.4); a
//! path that is painted or ended is gone (§8.5.3). Text extraction bounds a
//! clip's region, and it transformed every point of every path to page space
//! as the path was built, though most paths are stroked or filled and never
//! clip anything.
//!
//! The work is counted, not timed: the path points transformed. A page of
//! 1,000 stroked lines inside a `q … Q` block that also holds text, and no
//! clip, transforms none.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

#[test]
fn test_a_thousand_stroked_lines_and_no_clip_transform_no_point() {
    let mut content = String::from("q 0.5 w\n");
    for i in 0..1_000 {
        let y = 20.0 + 0.7 * i as f64;
        content.push_str(&format!("40 {y} m 560 {y} l S\n"));
    }
    content.push_str("BT /F1 10 Tf 72 740 Td (Text among the lines) Tj ET\nQ\n");
    let doc = PdfDocument::from_bytes(common::sized_page(&content, (612.0, 792.0), "", "", &[]))
        .expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    let transformed = pdf_oxide::work::count(pdf_oxide::work::Work::ClipPointTransforms);
    assert!(text.contains("Text among the lines"), "the text is read");
    assert_eq!(
        transformed, 0,
        "{transformed} path points were measured for a clip that never came"
    );
}
