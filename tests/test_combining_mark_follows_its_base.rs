//! A combining mark is emitted after the glyph it overlays, not before.
//!
//! Unicode requires a combining mark to follow its base. TeX draws `≠` as two
//! separate show operations — the `=` glyph and a zero-width
//! U+0338 COMBINING LONG SOLIDUS OVERLAY placed on top of it — and the overlay
//! reaches the span list first. Emitted in that order the mark attaches to the
//! preceding **space**, the `=` stands bare, and NFC can never repair it:
//!
//! ```text
//! so the boat ran on. When p ̸= q, the river is wide
//! ```
//!
//! The bytes are `p`, SPACE, U+0338, `=`. The intended text is `p ≠ q`.
//!
//! ## The geometry that explains it
//!
//! Seen in books and papers with U+0338 over `=` and with U+0303 over a
//! letter. The report proposed an x-coordinate sort as the cause. The span
//! geometry says it is **two** shapes, and only one of them is about x:
//!
//! - the mark is **zero width** and starts at exactly the x where its base
//!   span starts, on the same baseline. A tie, broken the wrong way.
//! - the mark sits a quarter of the line height above its base letter. The
//!   mark is *above* its base, so it sorts into an earlier row.
//!
//! ## Why the existing pass does not catch either
//!
//! `apply_combining_mark_composition` already folds a diacritic span into the
//! following base, and **both shapes pass all of its geometric gates** — same
//! line, left edges within 1.5 pt, mark span immediately before base span. They
//! fail on two type tests instead:
//!
//! 1. `combining_for` maps *spacing* diacritics (U+00B4, U+0060, …) to their
//!    combining forms and returns `None` for a character that is already a
//!    combining mark. U+0338, U+0303 and U+20D7 are already combining.
//! 2. The base must satisfy `char::is_alphabetic`. In `≠` the base is `=`.
//!
//! So this is not a new mechanism; it is two predicates that were written for
//! accented Latin and never widened to the marks TeX actually emits.
//!
//! ## The fixtures
//!
//! Synthetic (CONTRIBUTING §2): a simple font whose `/ToUnicode` maps one code
//! to the combining mark and others to the bases, with the mark drawn in its
//! own `BT`/`ET` at the base's text-matrix origin — which is what the two real
//! documents do.

use pdf_oxide::PdfDocument;

/// Codes in the fixture font, and the Unicode each maps to.
const CODE_SOLIDUS: u8 = 1; // U+0338 COMBINING LONG SOLIDUS OVERLAY
const CODE_EQUALS: u8 = 2; // U+003D
const CODE_L: u8 = 3; // U+004C
const CODE_TILDE: u8 = 4; // U+0303 COMBINING TILDE
const CODE_A: u8 = 5; // U+0061

fn to_unicode_cmap() -> Vec<u8> {
    let mut s = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CMapName /Fixture def\n/CMapType 2 def\n\
         1 begincodespacerange\n<00> <FF>\nendcodespacerange\n5 beginbfchar\n",
    );
    for (code, uni) in [
        (CODE_SOLIDUS, 0x0338u32),
        (CODE_EQUALS, 0x003D),
        (CODE_L, 0x004C),
        (CODE_TILDE, 0x0303),
        (CODE_A, 0x0061),
    ] {
        s.push_str(&format!("<{code:02X}> <{uni:04X}>\n"));
    }
    s.push_str("endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
    s.into_bytes()
}

/// One `BT`/`ET` drawing `code` at `(x, y)` through the text matrix, which is
/// how a mark lands exactly on top of its base.
fn show(code: u8, x: f32, y: f32) -> String {
    format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm <{code:02X}> Tj ET\n")
}

fn document(content: String) -> Vec<u8> {
    let cmap = to_unicode_cmap();
    let content = content.into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 1 /LastChar 5 \
           /Widths [0 6 6 0 6] /ToUnicode 6 0 R >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", cmap.len()).into_bytes(),
            cmap,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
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

fn text_of(content: String) -> String {
    let doc = PdfDocument::from_bytes(document(content)).expect("the fixture must parse");
    doc.extract_text(0).expect("extract")
}

/// The Unicode blocks that hold combining marks, spelled out because
/// `unicode-normalization` is a dependency of the crate and not of its tests.
/// Enough for the three marks reported and everything alongside them.
fn is_combining(c: char) -> bool {
    matches!(c as u32,
        0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
}

/// Every combining mark in `text` that opens the text or follows whitespace —
/// the proposed gate, which no conforming output can fail.
fn marks_after_non_base(text: &str) -> Vec<(char, Option<char>)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    for (i, &c) in chars.iter().enumerate() {
        if !is_combining(c) {
            continue;
        }
        let prev = i.checked_sub(1).map(|j| chars[j]);
        if prev.map(|p| p.is_whitespace()).unwrap_or(true) {
            out.push((c, prev));
        }
    }
    out
}

/// The zero-width shape: the overlay is drawn at exactly its base's origin.
/// `=` + U+0338 composes to `≠` under NFC, so the fixture's answer is a single
/// character.
#[test]
fn test_zero_width_overlay_composes_with_the_glyph_it_covers() {
    let text = text_of(format!(
        "{}{}",
        show(CODE_SOLIDUS, 100.0, 700.0),
        show(CODE_EQUALS, 100.0, 700.0)
    ));
    assert!(
        text.contains('\u{2260}'),
        "expected ≠ (U+2260): = with U+0338 over it composes under NFC. Got \
         {text:?}, where the overlay is stranded on whatever precedes it"
    );
    assert_eq!(
        marks_after_non_base(&text),
        vec![],
        "no combining mark may follow whitespace or open the text: {text:?}"
    );
}

/// The raised shape: the mark sits above its base rather than on it, which is
/// what sorts it into an earlier row. `L` has no precomposed form with a tilde,
/// so the correct answer is the two-codepoint sequence in the right order.
#[test]
fn test_raised_mark_attaches_to_the_glyph_below_it() {
    let text = text_of(format!("{}{}", show(CODE_TILDE, 200.0, 602.7), show(CODE_L, 200.0, 600.0)));
    assert!(text.contains("L\u{0303}"), "expected L followed by U+0303, got {text:?}");
    assert_eq!(
        marks_after_non_base(&text),
        vec![],
        "no combining mark may follow whitespace or open the text: {text:?}"
    );
}

/// The whole-line shape real pages show: `a ≠ a`, with the overlay
/// arriving between the space and the `=`.
#[test]
fn test_no_combining_mark_opens_a_token() {
    let text = text_of(format!(
        "{}{}{}{}",
        show(CODE_A, 100.0, 500.0),
        show(CODE_SOLIDUS, 112.0, 500.0),
        show(CODE_EQUALS, 112.0, 500.0),
        show(CODE_A, 124.0, 500.0)
    ));
    assert_eq!(
        marks_after_non_base(&text),
        vec![],
        "a combining mark landed on a space instead of its base — the shape \
         this issue is about: {text:?}"
    );
    assert!(
        text.contains('\u{2260}'),
        "expected a composed ≠ between the two a's, got {text:?}"
    );
}

/// **The premise.** Text with no combining marks must come through unchanged,
/// or nothing above is about marks — it would only be about a fixture whose
/// extraction never worked.
#[test]
fn test_text_without_marks_is_unchanged() {
    let text = text_of(format!(
        "{}{}{}",
        show(CODE_A, 100.0, 400.0),
        show(CODE_EQUALS, 112.0, 400.0),
        show(CODE_L, 124.0, 400.0)
    ));
    let visible: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(visible, "a=L", "got {text:?}");
}

/// **What the change must not pick up** (CONTRIBUTING §4), part one: a mark
/// that is drawn over nothing.
///
/// The rule is "the mark's box lies inside the base's", not "the mark is near
/// something". A mark standing alone in the margin has no base, and inventing
/// one would move a glyph across the page. It stays where it is — which leaves
/// the output with a stranded mark, and that is the correct answer for a
/// document that contains one.
#[test]
fn test_mark_over_nothing_is_left_alone() {
    let text = text_of(format!("{}{}", show(CODE_TILDE, 40.0, 300.0), show(CODE_L, 200.0, 300.0)));
    assert!(
        !text.contains("L\u{0303}"),
        "a mark 160 pt from the nearest glyph was attached to it: {text:?}"
    );
    assert!(
        text.contains('\u{0303}'),
        "the mark must still be reported, not dropped: {text:?}"
    );
}

/// **What the change must not pick up**, part two: a mark whose x-range covers
/// a glyph on a *different line*.
///
/// The same-line gate is 0.6 × the larger font size. At 10 pt that is 6 pt, and
/// these two are 30 pt apart — a mark belonging to a line above must not reach
/// down into the line below, however well the columns line up.
#[test]
fn test_mark_does_not_reach_across_lines() {
    let text = text_of(format!("{}{}", show(CODE_TILDE, 200.0, 330.0), show(CODE_L, 200.0, 300.0)));
    assert!(
        !text.contains("L\u{0303}"),
        "a mark 30 pt above the glyph was attached to it: {text:?}"
    );
}

/// **What the change must not disturb**: the spacing-diacritic path.
///
/// `apply_combining_mark_composition` folds U+00B4 and its relatives into an
/// adjacent base and is tuned for accented Latin. The new pass is deliberately
/// separate from it and acts only on characters that are *already* combining
/// marks, so this must behave exactly as it did.
#[test]
fn test_spacing_diacritic_composition_still_works() {
    assert_eq!(
        pdf_oxide::converters::TextPostProcessor::compose_combining_marks("caf\u{00B4}e"),
        "café"
    );
    assert_eq!(
        pdf_oxide::converters::TextPostProcessor::compose_combining_marks("\u{00B4}Ecole"),
        "École"
    );
}
