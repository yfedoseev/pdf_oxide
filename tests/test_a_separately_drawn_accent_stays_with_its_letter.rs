//! An accent drawn as a glyph of its own over a letter is read with that
//! letter, in the letter's place on the line.
//!
//! TeX sets a math accent (`\hat D`) and an OT1 text accent (`\'U`) as two
//! glyphs: the accent, raised over the column the letter occupies, then the
//! letter — 98.6% of the time in that order, and the other way round for the
//! rest. Read as two runs, the raised accent took the line's row and the
//! letter, refused the space the accent held, was read after the whole line:
//! `Let ˆ denoteD`, `by imposingN`.
//!
//! The accent is attached to its letter before rows are built, so it never
//! becomes a row member. Unicode decides first: only a spacing accent
//! (U+0060, U+00A8, U+00AF, U+00B4, U+00B8, U+02C6–U+02DD, U+02C9–U+02CB) or a
//! combining mark can be one — never `−`, a digit, a letter, or the ASCII `^`
//! and `~` of code. Geometry decides second: the accent is drawn right before
//! or right after the letter, at its size, within ±0.45 em of its baseline,
//! with the middle of its advance over the letter's advance. A match is read
//! as the letter followed by the combining mark (composed where Unicode has a
//! precomposed letter, `Ú`); anything else stays where the producer drew it.

use pdf_oxide::PdfDocument;

/// A one-page PDF with `content` as its content stream and Helvetica (`F1`),
/// Courier (`F2`), Symbol (`F3`) and Helvetica-Oblique (`F4`, the math
/// italic a TeX accent's base is set in) as its fonts, and as `F5` a math
/// extension font whose code 0x62 is the wide hat `hatwide`.
fn pdf(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R /F4 8 0 R /F5 9 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /CMEX10 /FirstChar 98 /LastChar 98 \
           /Widths [556] /Encoding << /Type /Encoding /Differences [98 /hatwide] >> >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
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
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// One show operation: font, size, x, y, string (PDF literal syntax).
type Show<'a> = (&'a str, f32, f32, f32, &'a str);

/// Draw the shows in the order given, each moved to with `Td` as pdfTeX
/// moves between the boxes of a formula (a `Td` ends a run, ISO
/// 32000-1:2008 §9.4.2).
fn page(shows: &[Show]) -> Vec<u8> {
    let mut c = String::new();
    for (font, size, x, y, s) in shows {
        c.push_str(&format!("BT /{font} {size} Tf {x} {y} Td ({s}) Tj ET\n"));
    }
    pdf(&c)
}

fn text(shows: &[Show]) -> String {
    let doc = PdfDocument::from_bytes(page(shows)).expect("fixture parses");
    doc.extract_text(0).expect("extracts").trim().to_string()
}

fn lines(t: &str) -> Vec<String> {
    t.lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

fn has_combining_mark(t: &str) -> bool {
    t.chars()
        .any(|c| matches!(c as u32, 0x0300..=0x036F | 0x20D0..=0x20FF))
}

// Helvetica at 12 pt (AFM widths × 0.012): L 8.004, e 6.672, t 3.336,
// space 3.336, D 8.664, U 8.664, x 6.0, circumflex and acute 3.996.
// WinAnsi 0x88 (\210) is the circumflex U+02C6, 0xB4 (\264) the acute.

// The hat of `\hat D`: `Let ` ends at 121.348, the `D` spans 121.348 to
// 130.012, and a 3.996-wide hat centred over it starts at 123.682, 3 pt
// (0.25 em, a capital's height over an x-height) above the line.
const LET: Show = ("F1", 12.0, 100.0, 700.0, "Let ");
const HAT_OVER_D: Show = ("F1", 12.0, 123.682, 703.0, "\\210");
const D: Show = ("F4", 12.0, 121.348, 700.0, "D");
const DENOTE: Show = ("F1", 12.0, 130.012, 700.0, " denote");

#[test]
fn test_accent_drawn_before_its_capital_composes() {
    let got = text(&[LET, HAT_OVER_D, D, DENOTE]);
    assert_eq!(got, "Let D\u{0302} denote", "the hat is read on its D");
}

#[test]
fn test_accent_drawn_after_its_base_composes() {
    let got = text(&[LET, D, HAT_OVER_D, DENOTE]);
    assert_eq!(got, "Let D\u{0302} denote", "the hat is read on its D");
}

#[test]
fn test_accent_glued_to_the_run_before_it_composes() {
    // One text object positioned by `Tm`: a `Tm` landing on the same line
    // continues the run (ISO 32000-1:2008 §9.4.2), so the hat, in the text
    // font like `Let `, ends the run `Let ˆ`, and the D in the math italic
    // begins the next one.
    let doc = PdfDocument::from_bytes(pdf("BT /F1 12 Tf 1 0 0 1 100 700 Tm (Let ) Tj \
         1 0 0 1 123.682 703 Tm (\\210) Tj /F4 12 Tf 1 0 0 1 121.348 700 Tm (D) Tj \
         /F1 12 Tf 1 0 0 1 130.012 700 Tm ( denote) Tj ET"))
    .expect("fixture parses");
    let got = doc.extract_text(0).expect("extracts").trim().to_string();
    assert_eq!(got, "Let D\u{0302} denote", "the hat is read on its D");
}

#[test]
fn test_skewed_hat_over_an_italic_letter_composes() {
    // `set \hat x n`: the math italic skew puts the hat's middle 0.45 of
    // the x's advance (6.0) right of the x's middle — inside the x's advance
    // box, outside a 0.3-advance centring test, and 3.7 pt right of the x's
    // origin. `set ` ends at 119.344.
    let x_mid = 119.344 + 6.0 / 2.0;
    let hat_x = x_mid + 0.45 * 6.0 - 3.996 / 2.0;
    let got = text(&[
        ("F1", 12.0, 100.0, 700.0, "set "),
        ("F1", 12.0, hat_x, 700.0, "\\210"),
        ("F4", 12.0, 119.344, 700.0, "xn"),
    ]);
    assert_eq!(got, "set x\u{0302}n", "the skewed hat is read on its x");
}

#[test]
fn test_accent_at_the_start_of_a_line_after_a_hyphen_stays_on_its_line() {
    // `aug-` / `\hat D ments the`: the hat begins the second line.
    let got = text(&[
        ("F1", 12.0, 100.0, 700.0, "it aug-"),
        ("F1", 12.0, 102.334, 689.0, "\\210"),
        ("F4", 12.0, 100.0, 686.0, "D"),
        ("F1", 12.0, 108.664, 686.0, "ments the"),
    ]);
    let ls = lines(&got);
    assert!(
        got.contains("D\u{0302}ments the"),
        "the hat is read on the D that begins the line: {got:?}"
    );
    assert!(
        !ls.iter()
            .any(|l| l.chars().all(|c| c == '\u{02C6}' || c == ' ')),
        "the hat is no line of its own: {ls:?}"
    );
    assert!(ls.len() <= 2, "no extra line: {ls:?}");
}

#[test]
fn test_lone_accent_without_a_base_is_kept_in_stream_order() {
    // `the ˆ operator`: the circumflex on the baseline in a gap of its own.
    let got = text(&[
        ("F1", 12.0, 100.0, 700.0, "the "),
        ("F1", 12.0, 120.016, 700.0, "\\210"),
        ("F1", 12.0, 124.012, 700.0, " operator"),
    ]);
    assert_eq!(got, "the \u{02C6} operator", "nothing under it, so it stays");
}

#[test]
fn test_wide_hat_from_a_math_extension_font_composes() {
    // `\widehat N`: the extension font's `hatwide` (code 0x62, a `b` in
    // WinAnsi) 0.25 em over the N, as pdfTeX draws it. The glyph name is a
    // circumflex (ISO 32000-1:2008 §9.10.2 reads a simple font's character
    // by its glyph name), so it is an accent like any other.
    let got = text(&[
        ("F1", 12.0, 100.0, 700.0, "by "),
        ("F5", 12.0, 117.0, 703.0, "b"),
        ("F4", 12.0, 116.0, 700.0, "N"),
        ("F1", 12.0, 124.664, 700.0, ", we"),
    ]);
    assert_eq!(got, "by N\u{0302}, we", "the wide hat is read on its N");
}

#[test]
fn test_superscript_over_an_accented_letter_stays_on_its_line() {
    // `(\hat k' H)`: TeX raises the prime over the accented k by the k's
    // height with the hat on it, 0.71 em here, above the half em a script
    // over a bare letter rises, and pdfTeX draws a blank at the prime's
    // height after it. With the hat attached to the k, the k is the prime's
    // base, and the prime is read beside it rather than on a line above.
    let got = text(&[
        ("F1", 12.0, 100.0, 700.0, "\\("),
        ("F1", 12.0, 105.0, 703.0, "\\210"),
        ("F4", 12.0, 103.996, 700.0, "k"),
        ("F1", 8.4, 110.2, 708.5, "'"),
        ("F4", 12.0, 111.8, 708.5, " "),
        ("F4", 12.0, 115.2, 700.0, "H"),
        ("F1", 12.0, 124.0, 700.0, "\\) is"),
    ]);
    let ls = lines(&got);
    assert_eq!(ls.len(), 1, "one line: {ls:?}");
    assert!(ls[0].starts_with("(k\u{0302}'"), "the prime follows its k: {ls:?}");
}

#[test]
fn test_minus_between_operands_is_not_an_accent() {
    // `r − s`: the Symbol minus (0x2D, U+2212) kerned 0.1 em into the r.
    let got = text(&[
        ("F1", 12.0, 100.0, 700.0, "r"),
        ("F3", 12.0, 102.796, 700.0, "-"),
        ("F1", 12.0, 111.384, 700.0, "s"),
    ]);
    let ls = lines(&got);
    assert_eq!(ls.len(), 1, "one line: {ls:?}");
    assert_eq!(
        ls[0].replace(' ', ""),
        "r\u{2212}s",
        "operands either side of the minus: {got:?}"
    );
    assert!(!has_combining_mark(&got), "nothing composed: {got:?}");
}

#[test]
fn test_stacked_fraction_numerator_is_not_an_accent() {
    // `x = ½ + y` with the 1 raised 0.4 em and the 2 lowered 0.5 em, both at
    // 0.7 of the text size, at the same x.
    let got = text(&[
        ("F1", 12.0, 100.0, 700.0, "x = "),
        ("F1", 8.4, 120.0, 704.8, "1"),
        ("F1", 8.4, 120.0, 694.0, "2"),
        ("F1", 12.0, 126.0, 700.0, " + y"),
    ]);
    assert!(!has_combining_mark(&got), "nothing composed: {got:?}");
    assert!(got.contains('1') && got.contains('2'), "both digits read: {got:?}");
    let ls = lines(&got);
    assert!(ls[0].starts_with('x'), "no digit is lifted above the formula: {ls:?}");
}

#[test]
fn test_superscript_over_the_previous_letter_is_not_an_accent() {
    // `x²`: the 2 at 0.7 size, raised 0.4 em, 0.05 em into the x's advance.
    let got = text(&[
        ("F1", 12.0, 100.0, 700.0, "x"),
        ("F1", 8.4, 105.4, 704.8, "2"),
        ("F1", 12.0, 110.0, 700.0, " here"),
    ]);
    let ls = lines(&got);
    assert_eq!(ls.len(), 1, "one line: {ls:?}");
    assert!(!has_combining_mark(&got), "nothing composed: {got:?}");
    assert!(ls[0].starts_with('x'), "x first: {ls:?}");
}

#[test]
fn test_ascii_caret_and_tilde_in_code_are_not_accents() {
    // Courier `x^y a~b` as one run, and as a highlighter draws it: each
    // token a run of its own, the `^` kerned into the `y`'s advance.
    let got = text(&[("F2", 12.0, 100.0, 700.0, "x^y a~b")]);
    assert_eq!(got, "x^y a~b");
    let got = text(&[
        ("F2", 12.0, 100.0, 700.0, "x"),
        ("F2", 12.0, 110.0, 700.0, "^"),
        ("F2", 12.0, 114.4, 700.0, "y"),
    ]);
    assert!(got.contains('^'), "the caret is kept: {got:?}");
    assert!(!has_combining_mark(&got), "nothing composed: {got:?}");
}

#[test]
fn test_accent_over_a_base_on_another_line_is_not_paired() {
    // The hat 1.2 em above the D, where the line above would be.
    let got = text(&[LET, ("F1", 12.0, 123.682, 714.4, "\\210"), D, DENOTE]);
    assert!(!has_combining_mark(&got), "nothing composed: {got:?}");
    assert!(got.contains('\u{02C6}'), "the hat is kept: {got:?}");
    assert!(got.contains("Let D denote"), "the line is whole: {got:?}");
}

#[test]
fn test_accent_over_punctuation_is_not_composed() {
    // A hat over `)`: `(a` ends at 110.676 (( 3.996, a 6.672), `)` 3.996.
    let got = text(&[
        ("F1", 12.0, 100.0, 700.0, "\\(a"),
        ("F1", 12.0, 110.676, 703.0, "\\210"),
        ("F1", 12.0, 110.676, 700.0, "\\) is"),
    ]);
    assert!(!has_combining_mark(&got), "nothing composed: {got:?}");
    assert!(got.contains('\u{02C6}'), "the hat is kept: {got:?}");
    assert!(got.contains("(a") && got.contains(')'), "the parentheses are read: {got:?}");
}
