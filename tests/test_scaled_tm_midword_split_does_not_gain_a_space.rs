//! A `Tm` that carries the font size in its `(a, d)` scale must not insert a
//! space at an intra-word justification split.
//!
//! ISO 32000-1:2008 §9.4.2 (`docs/spec/pdf.md:17262`) defines text space by
//! the text matrix *T*m together with *T*fs: a producer that sets `/F 1 Tf`
//! and then `12 0 0 12 tx ty Tm` is showing 12-point type. Glyph advances
//! accumulate in unscaled text space (§9.4.4); `Tm`'s translation is in user
//! space. Comparing those two quantities as if they shared a unit treats every
//! continuation — including a split that merely continues the same word — as
//! a word space.
//!
//! Distiller-style justified lines do exactly that split:
//!
//! ```text
//! 12 0 0 12 111.60 406.32 Tm  (would be evaluated fo) Tj
//! 12 0 0 12 227.24 406.32 Tm  (r technical complianc) Tj
//! 12 0 0 12 340.68 406.32 Tm  (e, technical excellence, …) Tj
//! ```
//!
//! The two seams are mid-word (`for`, `compliance`). A reader that mixes the
//! units emits `fo r` and `complianc e`.
//!
//! The sibling fixture `test_page_with_inconsistent_widths_keeps_its_spaces.rs`
//! uses `1 0 0 1 tx ty Tm` with `/F 10 Tf`, so the two quantities happen to
//! share a unit and cannot see this. Both arrangements are legal; both must
//! be right.

use pdf_oxide::PdfDocument;

/// Uniform `/Widths` of 500 (0.5 em), so each glyph's user-space advance
/// under `12 0 0 12 tx ty Tm` with `/F 1 Tf` is 6 pt.
fn uniform_widths() -> String {
    (32u8..=126)
        .map(|_| "500".to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn build_pdf(content: &str) -> Vec<u8> {
    let content = content.as_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /FirstChar 32 /LastChar 126 /Widths [{}] >>",
            uniform_widths()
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

fn extract(content: &str) -> String {
    PdfDocument::from_bytes(build_pdf(content))
        .expect("open fixture")
        .extract_text(0)
        .expect("extract_text")
}

/// Glyphs × 0.5 em × Tm scale 12 = 6 user-space points each.
const GLYPH_PT: f32 = 6.0;

/// A producer split of one word, the two halves abutting: no extra space.
#[test]
fn test_abutting_tm_split_inside_a_word_stays_closed() {
    // "fo" is two glyphs → 12 pt. The second Tm starts exactly where the
    // first string's advance ends, which is the justification-split shape.
    let x0 = 100.0f32;
    let x1 = x0 + 2.0 * GLYPH_PT;
    let content = format!(
        "BT\n/F1 1 Tf\n\
         12 0 0 12 {x0:.2} 400 Tm\n(fo) Tj\n\
         12 0 0 12 {x1:.2} 400 Tm\n(r) Tj\n\
         ET\n"
    );
    let out = extract(&content);
    assert!(
        out.contains("for"),
        "an abutting mid-word Tm split must rejoin as one word, got:\n{out}"
    );
    assert!(
        !out.contains("fo r"),
        "an abutting mid-word Tm split must not gain a space, got:\n{out}"
    );
}

/// Three-way justification split of two words, matching the Distiller shape:
/// `fo`+`r` abut, then a real gap, then the next word.
#[test]
fn test_justified_line_with_a_midword_tm_split() {
    let x0 = 100.0f32;
    let x1 = x0 + 2.0 * GLYPH_PT; // "fo" ends, "r" begins — abutting
    let x2 = x1 + 1.0 * GLYPH_PT + GLYPH_PT; // "r" plus a 6 pt word space
    let content = format!(
        "BT\n/F1 1 Tf\n\
         12 0 0 12 {x0:.2} 400 Tm\n(fo) Tj\n\
         12 0 0 12 {x1:.2} 400 Tm\n(r) Tj\n\
         12 0 0 12 {x2:.2} 400 Tm\n(technical) Tj\n\
         ET\n"
    );
    let out = extract(&content);
    assert!(
        out.contains("for technical"),
        "justified mid-word split plus a real word gap, got:\n{out}"
    );
    assert!(
        !out.contains("fo r"),
        "the mid-word half of a justified line must stay closed, got:\n{out}"
    );
}

/// The arrangement this file exists to pin: font size lives in `Tm`, not `Tf`.
#[test]
fn test_fixture_puts_the_font_size_in_the_text_matrix() {
    let scaled = "/F1 1 Tf\n12 0 0 12 100 400 Tm\n(for) Tj\n";
    let unscaled = "/F1 12 Tf\n1 0 0 1 100 400 Tm\n(for) Tj\n";
    assert_ne!(
        scaled, unscaled,
        "the scaled-Tm arrangement must be distinct from putting the size in Tf"
    );
    assert_eq!(0.5 * 1.0 * 12.0, GLYPH_PT);
}

/// The same scaled matrix, but the Tm steps a real word space: the space stays.
/// Green without the unit fix (every Tm continuation looked like a word space)
/// so this is a control, not evidence the defect existed.
#[test]
fn test_tm_word_gap_on_a_scaled_matrix_keeps_its_space() {
    // "hello" is five glyphs → 30 pt. A 6 pt gap is 0.5 em at the 12 pt
    // visual size — two word spaces — so it must survive.
    let x0 = 100.0f32;
    let x1 = x0 + 5.0 * GLYPH_PT + GLYPH_PT;
    let content = format!(
        "BT\n/F1 1 Tf\n\
         12 0 0 12 {x0:.2} 400 Tm\n(hello) Tj\n\
         12 0 0 12 {x1:.2} 400 Tm\n(world) Tj\n\
         ET\n"
    );
    let out = extract(&content);
    assert!(
        out.contains("hello world"),
        "a Tm that skips a word space on a scaled matrix must keep it, got:\n{out}"
    );
    assert!(!out.contains("helloworld"), "the word-gap case must not fuse, got:\n{out}");
}
