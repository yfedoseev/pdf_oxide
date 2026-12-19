//! Destructive redaction measures a Type 3 glyph through the font's
//! `/FontMatrix`, as every other reader of the glyph does.
//!
//! ISO 32000-1:2008 §9.2.4 puts glyph widths in glyph space, and §9.6.5 makes
//! a Type 3 font's `/FontMatrix` the map from glyph space to text space; only
//! for the other font types is that map fixed at 1/1000. The redaction engine
//! divided every width by 1000, so a Type 3 font declaring its own matrix got
//! glyph boxes that did not match where its glyphs are drawn, and the wrong
//! glyphs were removed — `e.doe@ex` instead of `doe@ex` in the reported case,
//! with no error.
//!
//! The fixture's font declares `/FontMatrix [0.01 0 0 0.01 0 0]` and widths
//! of 50, half an em: at 20 pt each glyph advances 10 pt, so `abcdefgh` shown
//! from x = 100 puts `c` at 120..130 and `d` at 130..140.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::RedactionOptions;
use pdf_oxide::PdfDocument;

fn type3_page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"BT /F1 20 Tf 100 700 Td (abcdefgh) Tj ET");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type3 /FontMatrix [0.01 0 0 0.01 0 0] \
         /FontBBox [0 0 50 70] /FirstChar 97 /LastChar 104 \
         /Widths [50 50 50 50 50 50 50 50] \
         /Encoding << /Type /Encoding /Differences [97 /a /b /c /d /e /f /g /h] >> \
         /CharProcs << /a 6 0 R /b 6 0 R /c 6 0 R /d 6 0 R /e 6 0 R /f 6 0 R /g 6 0 R /h 6 0 R >> \
         /Resources << >> >>",
    );
    // `d1`: advance 50, then a 40 x 70 bar inside the glyph's own cell.
    stream(&mut buf, &mut off, 6, b"50 0 0 0 40 70 d1 5 0 40 70 re f");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_type3_redaction_removes_exactly_the_glyphs_in_the_region() {
    let mut editor = DocumentEditor::from_bytes(type3_page()).expect("open");
    // Inside `c` (120..130) and `d` (130..140), clear of `b` and `e`.
    editor
        .add_redaction(0, [122.0, 695.0, 138.0, 720.0], None)
        .expect("queue");
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redact");
    let saved = editor.save_to_bytes().expect("save");
    let text = PdfDocument::from_bytes(saved)
        .expect("reopen")
        .extract_text(0)
        .expect("text");
    let text: String = text.split_whitespace().collect();
    assert_eq!(text, "abefgh", "the redaction removed the wrong glyphs");
}

/// **The premise.** Extraction, which already maps widths through
/// `/FontMatrix`, reads the fixture where the test above assumes it is drawn.
#[test]
fn test_type3_fixture_glyphs_sit_ten_points_apart() {
    let doc = PdfDocument::from_bytes(type3_page()).expect("open");
    let chars = doc.extract_chars(0).expect("chars");
    let xs: Vec<(char, f32)> = chars.iter().map(|c| (c.char, c.bbox.x)).collect();
    let c = xs.iter().find(|(ch, _)| *ch == 'c').expect("c").1;
    let d = xs.iter().find(|(ch, _)| *ch == 'd').expect("d").1;
    assert!((c - 120.0).abs() < 0.5 && (d - 130.0).abs() < 0.5, "{xs:?}");
}
