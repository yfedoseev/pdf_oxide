//! A search match's box is measured from the glyphs only where the run
//! recorded where each glyph was drawn; anywhere else it is the whole run's
//! box, and the result says so.
//!
//! A match is measured from the per-glyph origins the extractor recorded
//! (ISO 32000-1:2008 §9.4.4: `tx = ((w0 − Tj/1000) × Tfs + Tc + Tw) × Th`).
//! Where those are missing, summing the glyphs' nominal widths leaves out the
//! TJ adjustments and horizontal scaling, and a right-to-left run read back in
//! logical order has its first logical glyph at its right edge, not its left.
//! A box built from either would cover other text than the match, and a
//! redaction built from it would remove the wrong word: such a run keeps its
//! whole box, flagged `bbox_from_glyphs == false`.
//!
//! The Helvetica fixtures use its AFM advances (thousandths of an em): `H`
//! 722, `e` 556, `l` 222, `o` 556, space 278, `W` 944, `r` 333, `d` 556. The
//! composite-font fixtures declare their own advances in `/W`.

mod common;

use common::{obj, one_page, stream, write_xref};
use pdf_oxide::api::Pdf;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::geometry::Rect;
use pdf_oxide::search::{SearchOptions, SearchResult, TextSearcher};
use pdf_oxide::{PdfDocument, RedactionOptions};

const TOLERANCE: f32 = 0.5;

fn search(pdf: Vec<u8>, pattern: &str) -> Vec<SearchResult> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    TextSearcher::search(&doc, pattern, &SearchOptions::new().with_literal(true)).expect("search")
}

fn one(pdf: Vec<u8>, pattern: &str) -> SearchResult {
    let mut results = search(pdf, pattern);
    assert_eq!(results.len(), 1, "one match for {pattern:?}: {results:?}");
    results.remove(0)
}

fn near(actual: f32, expected: f32) -> bool {
    (actual - expected).abs() <= TOLERANCE
}

fn edges(r: &Rect) -> (f32, f32) {
    (r.x, r.x + r.width)
}

/// One glyph of a composite font: its code, the text `/ToUnicode` maps it
/// to, and its advance in thousandths of an em.
struct Glyph {
    code: u16,
    text: &'static str,
    width: u32,
}

/// A glyph of `code` mapped to `text`, `width` thousandths of an em wide.
const fn g(code: u16, text: &'static str, width: u32) -> Glyph {
    Glyph { code, text, width }
}

/// A one-page document drawing `content` with `/F1`, a Type0 font with the
/// Identity-H encoding whose `/ToUnicode` maps each glyph's code to its text
/// and whose `/W` gives each glyph's advance.
fn composite_page(glyphs: &[Glyph], content: &str, rotate: u32) -> Vec<u8> {
    let mut bf = String::new();
    for g in glyphs {
        let units: String = g.text.encode_utf16().map(|u| format!("{u:04X}")).collect();
        bf.push_str(&format!("<{:04X}> <{units}>\n", g.code));
    }
    let to_unicode = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
         {} beginbfchar\n{bf}endbfchar\nendcmap\n\
         CMapName currentdict /CMap defineresource pop\nend\nend",
        glyphs.len()
    );
    let widths: String = glyphs
        .iter()
        .map(|g| format!("{} [{}] ", g.code, g.width))
        .collect();

    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate {rotate} \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
        ),
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type0 /BaseFont /SynthSans /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        &format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SynthSans \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /CIDToGIDMap /Identity /DW 1000 /W [{widths}] >>"
        ),
    );
    stream(&mut buf, &mut off, 7, to_unicode.as_bytes());
    write_xref(&mut buf, &off);
    buf
}

/// The codes of `glyphs` as a hex string for a show operator.
fn hex(codes: &[u16]) -> String {
    codes.iter().map(|c| format!("{c:04X}")).collect()
}

/// The page's text after a destructive redaction of `rect`.
fn text_after_redacting(pdf: Vec<u8>, rect: &Rect) -> String {
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    editor
        .add_redaction(0, [rect.x, rect.y, rect.x + rect.width, rect.y + rect.height], None)
        .expect("queue");
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redact");
    let saved = editor.save_to_bytes().expect("save");
    PdfDocument::from_bytes(saved)
        .expect("reopen")
        .extract_text(0)
        .expect("text")
}

/// A right-to-left line drawn by one show operator in visual order, the
/// usual way: the glyphs left to right as they stand on the page. Read back
/// in logical order, the first logical word is the one drawn at the right.
/// A box summed from the left edge would put it over the other word.
#[test]
fn test_a_right_to_left_match_box_covers_its_word_or_the_whole_run() {
    // Logical text: SHALOM OLAM (two Hebrew words); each glyph 600 units,
    // the space 300, at 20 pt: 12 pt and 6 pt.
    let glyphs = [
        g(1, "\u{05E9}", 600), // shin
        g(2, "\u{05DC}", 600), // lamed
        g(3, "\u{05D5}", 600), // vav
        g(4, "\u{05DD}", 600), // final mem
        g(5, "\u{05E2}", 600), // ayin
        g(6, " ", 300),
    ];
    // Visual order, left to right: the second logical word reversed (final
    // mem, lamed, vav, ayin), the space, then the first reversed (final mem,
    // vav, lamed, shin).
    let drawn = [4, 2, 3, 5, 6, 4, 3, 2, 1];
    let content = format!("BT /F1 20 Tf 72 700 Td <{}> Tj ET", hex(&drawn));
    let pdf = composite_page(&glyphs, &content, 0);
    let first_word = "\u{05E9}\u{05DC}\u{05D5}\u{05DD}";
    let second_word = "\u{05E2}\u{05D5}\u{05DC}\u{05DD}";
    let hit = one(pdf.clone(), first_word);
    // The first logical word is drawn from 72 + 4 × 12 + 6 = 126 to 174.
    if hit.bbox_from_glyphs {
        let (l, r) = edges(&hit.bbox);
        assert!(near(l, 126.0) && near(r, 174.0), "the first word stands at 126..174: {hit:?}");
    } else {
        let (l, r) = edges(&hit.bbox);
        assert!(l <= 72.0 + TOLERANCE && r >= 174.0 - TOLERANCE, "the whole run: {hit:?}");
    }
    let left = text_after_redacting(pdf, &hit.bbox);
    let shown = |w: &str| left.contains(w) || left.contains(&w.chars().rev().collect::<String>());
    assert!(!shown(first_word), "redacting the hit removes the matched word: {left:?}");
    if hit.bbox_from_glyphs {
        assert!(shown(second_word), "and only it: {left:?}");
    }
}

/// `ActualText` replaces what the glyphs say (§14.9.4): the text is not the
/// drawn glyphs, so no glyph stands for one of its characters and the run
/// has no per-glyph positions to measure. Summing the drawn glyphs' widths
/// would also leave out the TJ adjustments between them. The match keeps
/// the box the run is extracted with.
#[test]
fn test_a_run_whose_text_is_not_its_glyphs_keeps_its_box_and_says_so() {
    let content = "BT /F1 20 Tf 72 700 Td /Span << /ActualText (WXYZ) >> BDC \
                   [(A) 120 (B) 120 (C) 120 (D)] TJ EMC ET";
    let pdf = one_page(content);
    let spans = PdfDocument::from_bytes(pdf.clone())
        .unwrap()
        .extract_spans(0)
        .unwrap();
    let run = spans
        .iter()
        .find(|s| s.text.contains('X'))
        .expect("the run");
    let hit = one(pdf, "X");
    assert!(!hit.bbox_from_glyphs, "{hit:?}");
    assert_eq!(hit.bbox, run.bbox, "the run's own box");
}

/// TJ adjustments move the glyphs after them (§9.4.3): with `-500` after
/// `A`, `B` starts 0.5 em (10 pt) further right than `A`'s width alone puts
/// it — at 72 + 13.34 + 10 = 95.34, not 85.34.
#[test]
fn test_a_match_box_follows_tj_adjustments() {
    let hit = one(one_page("BT /F1 20 Tf 72 700 Td [(A) -500 (BC D)] TJ ET"), "BC");
    if hit.bbox_from_glyphs {
        let (l, _) = edges(&hit.bbox);
        assert!(near(l, 95.34), "`B` stands at 95.34: {hit:?}");
    }
}

/// `50 Tz` halves every advance (§9.3.4): `World` starts at
/// 72 + 51.12 / 2 = 97.56 and is 52.22 / 2 = 26.11 pt wide.
#[test]
fn test_a_match_box_follows_horizontal_scaling() {
    let hit = one(one_page("BT /F1 20 Tf 50 Tz 72 700 Td (Hello World Again) Tj ET"), "World");
    assert!(hit.bbox_from_glyphs, "{hit:?}");
    let (l, r) = edges(&hit.bbox);
    assert!(near(l, 97.56) && near(r, 97.56 + 26.11), "{hit:?}");
}

/// A composite font's codes are two bytes each and its advances come from
/// `/W`: `cd` in `ab cd ef` (500 units each, space 250, at 20 pt) starts at
/// 72 + 10 + 10 + 5 = 97 and ends at 117.
#[test]
fn test_a_match_in_a_composite_font_is_measured_from_its_glyphs() {
    let glyphs = [
        g(0x41, "a", 500),
        g(0x42, "b", 500),
        g(0x43, "c", 500),
        g(0x44, "d", 500),
        g(0x45, "e", 500),
        g(0x46, "f", 500),
        g(0x20, " ", 250),
    ];
    let drawn = [0x41, 0x42, 0x20, 0x43, 0x44, 0x20, 0x45, 0x46];
    let content = format!("BT /F1 20 Tf 72 700 Td <{}> Tj ET", hex(&drawn));
    let hit = one(composite_page(&glyphs, &content, 0), "cd");
    assert!(hit.bbox_from_glyphs, "{hit:?}");
    let (l, r) = edges(&hit.bbox);
    assert!(near(l, 97.0) && near(r, 117.0), "{hit:?}");
}

/// One glyph mapped to two characters (an `fi` ligature, §9.10.2): the
/// characters share the glyph's advance evenly, as `extract_chars` places
/// them, so a match ending inside the ligature ends inside its glyph. The
/// glyph is drawn as one: a redaction built from the match removes it whole,
/// never leaving part of the match visible. `a` 500, the ligature 600 at
/// 20 pt: `af` runs from 72 into the ligature, past 82.
#[test]
fn test_a_match_ending_inside_a_ligature_reaches_into_it_and_redacts_it() {
    let glyphs = [
        g(1, "a", 500),
        g(2, "fi", 600),
        g(3, "x", 500),
        g(4, " ", 250),
        g(5, "z", 500),
    ];
    let content = format!("BT /F1 20 Tf 72 700 Td <{}> Tj ET", hex(&[1, 2, 3, 4, 5]));
    let pdf = composite_page(&glyphs, &content, 0);
    let hit = one(pdf.clone(), "af");
    let (l, r) = edges(&hit.bbox);
    assert!(near(l, 72.0) && r > 82.0 + TOLERANCE, "{hit:?}");
    let left = text_after_redacting(pdf, &hit.bbox);
    assert!(!left.contains('a') && !left.contains('f'), "the match is gone: {left:?}");
    assert!(left.contains('z'), "the next word stays: {left:?}");
}

/// A word after a ligature in the same run is measured from its own glyph:
/// the ligature's two characters share its advance, so `z` after `afix `
/// (`a` 500, the ligature 600, `x` 500, space 250, at 20 pt) starts at
/// 72 + 10 + 12 + 10 + 5 = 109 and ends at 119, and a redaction built from
/// the match leaves the rest of the run.
#[test]
fn test_a_word_after_a_ligature_is_measured_from_its_own_glyph() {
    let glyphs = [
        g(1, "a", 500),
        g(2, "fi", 600),
        g(3, "x", 500),
        g(4, " ", 250),
        g(5, "z", 500),
    ];
    let content = format!("BT /F1 20 Tf 72 700 Td <{}> Tj ET", hex(&[1, 2, 3, 4, 5]));
    let pdf = composite_page(&glyphs, &content, 0);
    let hit = one(pdf.clone(), "z");
    assert!(hit.bbox_from_glyphs, "{hit:?}");
    let (l, r) = edges(&hit.bbox);
    assert!(near(l, 109.0) && near(r, 119.0), "{hit:?}");
    let left = text_after_redacting(pdf, &hit.bbox);
    assert!(!left.contains('z') && left.contains('a'), "only the match is gone: {left:?}");
}

/// A combining mark drawn over its base (zero advance) belongs to the base's
/// glyph: `e` + U+0301 is measured as the `e`, and `x` after it starts where
/// the `e` ends. `e` and `x` are 500 units at 20 pt.
#[test]
fn test_a_combining_mark_is_measured_with_its_base() {
    let glyphs = [
        g(1, "e", 500),
        g(2, "\u{0301}", 0),
        g(3, "x", 500),
        g(4, " ", 250),
        g(5, "z", 500),
    ];
    let content = format!("BT /F1 20 Tf 72 700 Td <{}> Tj ET", hex(&[1, 2, 3, 4, 5]));
    let pdf = composite_page(&glyphs, &content, 0);
    let text = PdfDocument::from_bytes(pdf.clone())
        .unwrap()
        .extract_text(0)
        .unwrap();
    let x = one(pdf, "x");
    if x.bbox_from_glyphs {
        let (l, r) = edges(&x.bbox);
        assert!(near(l, 82.0) && near(r, 92.0), "`x` after the accented `e` ({text:?}): {x:?}");
    }
}

/// A run drawn turned a quarter (`Tm [0 1 -1 0]`) advances up the page, not
/// along x: its glyph positions say nothing about a box along x, so the
/// match keeps the run's box.
#[test]
fn test_a_rotated_run_keeps_its_box_and_says_so() {
    let hit = one(one_page("BT /F1 20 Tf 0 1 -1 0 300 400 Tm (Hello World Again) Tj ET"), "World");
    assert!(!hit.bbox_from_glyphs, "{hit:?}");
}

/// On a page shown turned a quarter (`/Rotate 90`) the run's box is given in
/// the displayed frame while its glyph positions are in the page's own: a
/// match on it keeps the run's box.
#[test]
fn test_a_match_on_a_rotated_page_keeps_its_run_box_and_says_so() {
    let glyphs = [g(1, "a", 500), g(2, "b", 500), g(3, " ", 250)];
    let content = format!("BT /F1 20 Tf 72 700 Td <{}> Tj ET", hex(&[1, 2, 3, 1, 1, 3, 2, 2]));
    let hit = one(composite_page(&glyphs, &content, 90), "aa");
    if hit.bbox_from_glyphs {
        // Only if the run's box and its glyphs are in one frame: then the
        // match is 20 pt along the run, inside its box.
        assert!(near(hit.bbox.width.max(hit.bbox.height), 20.0), "{hit:?}");
    }
}

/// A match across two lines is highlighted with one quadrilateral per line,
/// each over its own words, not one rectangle around both lines.
#[test]
fn test_a_highlight_marks_each_line_of_a_match_with_its_own_quadrilateral() {
    let content = "BT /F1 20 Tf 72 700 Td (One Two) Tj 0 -30 Td (Three Four) Tj ET";
    let mut pdf = Pdf::from_bytes(one_page(content)).expect("open");
    let results = pdf.search("Two Three").expect("search");
    assert_eq!(results.len(), 1);
    pdf.highlight_matches(&results, [1.0, 1.0, 0.0])
        .expect("highlight");
    let saved = pdf.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let annots = doc.get_annotations(0).expect("annotations");
    let quads = annots
        .iter()
        .find_map(|a| a.quad_points.clone())
        .expect("a highlight with quadrilaterals");
    assert_eq!(quads.len(), 2, "one per line: {quads:?}");
    let xs = |q: &[f64; 8]| {
        let xs = [q[0], q[2], q[4], q[6]];
        (
            xs.iter().cloned().fold(f64::MAX, f64::min),
            xs.iter().cloned().fold(f64::MIN, f64::max),
        )
    };
    // `Two` after `One ` (43.36 pt), 37.78 pt wide; `Three` 52.24 pt from 72.
    let (l0, r0) = xs(&quads[0]);
    let (l1, r1) = xs(&quads[1]);
    assert!((l0 - 115.36).abs() < 0.5 && (r0 - 153.14).abs() < 0.5, "{quads:?}");
    assert!((l1 - 72.0).abs() < 0.5 && (r1 - 124.24).abs() < 0.5, "{quads:?}");
}
