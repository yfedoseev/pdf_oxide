//! A spacing accent drawn over a letter in the middle of a word composes
//! with that letter.
//!
//! TeX's OT1 fonts have no precomposed accented letters: `\'e` is set as the
//! `acute` glyph positioned over the space the `e` will occupy, then the `e`.
//! The ToUnicode of a Computer Modern subset maps that glyph to the spacing
//! acute U+00B4, so the text layer reads `R´egion`, `Rhˆone`, `Itˆo`,
//! `Schr¨odinger` — 330 such words across the 2,008-document corpus, in both
//! 0.3.78 and 0.3.79 — where a reader sees `Région`, `Rhône`, `Itô`,
//! `Schrödinger`. poppler and MuPDF emit the same two glyphs; composing
//! them is where this crate goes past the panel.
//!
//! The existing pass folds an accent that *begins* a span (`´Ecole`) or sits
//! alone in one. Inside a word the accent and both letters land in one span,
//! and it never saw them. The accent's own advance carries it over the
//! letter that follows, so geometry has already been settled by the merge;
//! the composition is the Unicode one: spacing accent → combining mark, then
//! NFC with the following letter. Only the non-ASCII modifier accents are
//! folded — `^`, `~` and `` ` `` between letters are code and mathematics,
//! not diacritics — and a pair with no precomposed form is left as it was.

use pdf_oxide::PdfDocument;

/// One line in Helvetica/WinAnsi: `text` as a sequence of (string, x)
/// show operations on a common baseline.
fn page(runs: &[(&str, f32)]) -> Vec<u8> {
    let mut c = String::from("BT /F1 12 Tf\n");
    for (s, x) in runs {
        c.push_str(&format!("1 0 0 1 {x} 700 Tm ({s}) Tj\n"));
    }
    c.push_str("ET\n");
    let content = c.into_bytes();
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
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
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

fn text(runs: &[(&str, f32)]) -> String {
    let doc = PdfDocument::from_bytes(page(runs)).expect("fixture parses");
    doc.extract_text(0).expect("extracts").trim().to_string()
}

// Helvetica advances at 12 pt: R = 8.66, acute = 4.0, e = 6.67.
// TeX puts the accent over the letter's column: the acute starts where the
// `e` starts and the `e` is set back over it.

#[test]
fn test_acute_inside_a_word_composes() {
    // (R)(´)(egion) — WinAnsi 0xB4 is the acute accent.
    let got = text(&[("R", 100.0), ("\\264", 108.7), ("egion", 108.9)]);
    assert_eq!(got, "Région", "the acute over the e composes with it");
}

#[test]
fn test_circumflex_and_diaeresis_inside_words_compose() {
    // WinAnsi 0x88 is the modifier circumflex, 0xA8 the diaeresis.
    let rhone = text(&[("Rh", 100.0), ("\\210", 115.3), ("one", 115.5)]);
    assert_eq!(rhone, "Rhône");
    let schr = text(&[("Schr", 100.0), ("\\250", 126.7), ("odinger", 126.9)]);
    assert_eq!(schr, "Schrödinger");
}

#[test]
fn test_an_accent_with_no_precomposed_letter_is_left_alone() {
    // There is no precomposed `q` with acute; the glyphs stay as drawn.
    let got = text(&[("a", 100.0), ("\\264", 106.7), ("q", 106.9)]);
    assert!(got.contains('q'), "the q survives: {got:?}");
    assert!(!got.contains('\u{0301}'), "no bare combining mark is emitted: {got:?}");
}

#[test]
fn test_ascii_caret_between_letters_is_not_an_accent() {
    // `x^n` in a code listing is not a circumflex over the n.
    let got = text(&[("x^n", 100.0)]);
    assert_eq!(got, "x^n");
}
