//! A glyph must be painted or not on the evidence of its **outline**, never on
//! a Unicode character inferred from its glyph id.
//!
//! `render_cid_direct` decided whether to draw by asking what character the code
//! represents:
//!
//! ```text
//! let char_at_pos = font_info.char_to_unicode(cid).…;
//! if gid != 0 || char_at_pos.is_whitespace() {
//!     if !char_at_pos.is_whitespace() { … outline_glyph(GlyphId(gid)) … }
//! }
//! ```
//!
//! For a symbolic TrueType font with a byte-indexed `(1,0)` cmap and no
//! `/Encoding`, that character is not text. It is the glyph id reverse-mapped
//! through the font's own Macintosh subtable and decoded as ASCII or Mac Roman —
//! the subset's private glyph ordering read through an encoding it was never
//! expressing. When that decode lands on a whitespace codepoint the outline is
//! silently discarded and only the advance applied. Nothing warns.
//!
//! Six byte values are affected: `0x09`–`0x0D` decode to TAB, LF, VT, FF and CR
//! through the ASCII pass-through, and `0xCA` to U+00A0, the only whitespace in
//! `MAC_ROMAN_HIGH`. Subsets numbering their glyphs from `0x01` upward are
//! ordinary output from several producers, so such a font walks straight through
//! the whole run.
//!
//! **The trap this fixture is built around.** `gid_to_unicode` is assembled by
//! walking the 256-entry format-0 array in code order and inserting
//! `gid -> char`, so the *last* code resolving to a given glyph wins. Two codes
//! pointing at one glyph therefore rescue or suppress each other purely by
//! numeric order, and a fixture that reused six glyphs across both rows would
//! show almost nothing. This font uses **twelve distinct glyphs**, six per row.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A symbolic TrueType font: 13 glyphs (0 is an empty `.notdef`, 1..12 are
/// identical filled boxes), one platform-1 / encoding-0 format-0 cmap, and no
/// Windows Unicode subtable — which is what routes the renderer down the
/// byte-indexed path.
///
/// Row 1's codes `09 0A 0B 0C 0D CA` address glyphs 1..6; row 2's ordinary codes
/// `41..46` address glyphs 7..12.
const SYMBOLIC_TTF: &[u8] = &[
    0, 1, 0, 0, 0, 9, 0, 128, 0, 3, 0, 16, 99, 109, 97, 112, 0, 0, 0, 0, 0, 0, 0, 156, 0, 0, 1, 18,
    103, 108, 121, 102, 0, 0, 0, 0, 0, 0, 1, 176, 0, 0, 1, 176, 104, 101, 97, 100, 0, 0, 0, 0, 0,
    0, 3, 96, 0, 0, 0, 54, 104, 104, 101, 97, 0, 0, 0, 0, 0, 0, 3, 152, 0, 0, 0, 36, 104, 109, 116,
    120, 0, 0, 0, 0, 0, 0, 3, 188, 0, 0, 0, 52, 108, 111, 99, 97, 0, 0, 0, 0, 0, 0, 3, 240, 0, 0,
    0, 56, 109, 97, 120, 112, 0, 0, 0, 0, 0, 0, 4, 40, 0, 0, 0, 32, 110, 97, 109, 101, 0, 0, 0, 0,
    0, 0, 4, 72, 0, 0, 0, 6, 112, 111, 115, 116, 0, 0, 0, 0, 0, 0, 4, 80, 0, 0, 0, 32, 0, 0, 0, 1,
    0, 1, 0, 0, 0, 0, 0, 12, 0, 0, 1, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 8, 9, 10, 11, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 100, 0, 0, 3, 132, 2, 188, 0, 3,
    0, 0, 1, 1, 1, 1, 0, 100, 3, 32, 0, 0, 252, 224, 0, 0, 0, 0, 2, 188, 0, 0, 0, 0, 0, 1, 0, 100,
    0, 0, 3, 132, 2, 188, 0, 3, 0, 0, 1, 1, 1, 1, 0, 100, 3, 32, 0, 0, 252, 224, 0, 0, 0, 0, 2,
    188, 0, 0, 0, 0, 0, 1, 0, 100, 0, 0, 3, 132, 2, 188, 0, 3, 0, 0, 1, 1, 1, 1, 0, 100, 3, 32, 0,
    0, 252, 224, 0, 0, 0, 0, 2, 188, 0, 0, 0, 0, 0, 1, 0, 100, 0, 0, 3, 132, 2, 188, 0, 3, 0, 0, 1,
    1, 1, 1, 0, 100, 3, 32, 0, 0, 252, 224, 0, 0, 0, 0, 2, 188, 0, 0, 0, 0, 0, 1, 0, 100, 0, 0, 3,
    132, 2, 188, 0, 3, 0, 0, 1, 1, 1, 1, 0, 100, 3, 32, 0, 0, 252, 224, 0, 0, 0, 0, 2, 188, 0, 0,
    0, 0, 0, 1, 0, 100, 0, 0, 3, 132, 2, 188, 0, 3, 0, 0, 1, 1, 1, 1, 0, 100, 3, 32, 0, 0, 252,
    224, 0, 0, 0, 0, 2, 188, 0, 0, 0, 0, 0, 1, 0, 100, 0, 0, 3, 132, 2, 188, 0, 3, 0, 0, 1, 1, 1,
    1, 0, 100, 3, 32, 0, 0, 252, 224, 0, 0, 0, 0, 2, 188, 0, 0, 0, 0, 0, 1, 0, 100, 0, 0, 3, 132,
    2, 188, 0, 3, 0, 0, 1, 1, 1, 1, 0, 100, 3, 32, 0, 0, 252, 224, 0, 0, 0, 0, 2, 188, 0, 0, 0, 0,
    0, 1, 0, 100, 0, 0, 3, 132, 2, 188, 0, 3, 0, 0, 1, 1, 1, 1, 0, 100, 3, 32, 0, 0, 252, 224, 0,
    0, 0, 0, 2, 188, 0, 0, 0, 0, 0, 1, 0, 100, 0, 0, 3, 132, 2, 188, 0, 3, 0, 0, 1, 1, 1, 1, 0,
    100, 3, 32, 0, 0, 252, 224, 0, 0, 0, 0, 2, 188, 0, 0, 0, 0, 0, 1, 0, 100, 0, 0, 3, 132, 2, 188,
    0, 3, 0, 0, 1, 1, 1, 1, 0, 100, 3, 32, 0, 0, 252, 224, 0, 0, 0, 0, 2, 188, 0, 0, 0, 0, 0, 1, 0,
    100, 0, 0, 3, 132, 2, 188, 0, 3, 0, 0, 1, 1, 1, 1, 0, 100, 3, 32, 0, 0, 252, 224, 0, 0, 0, 0,
    2, 188, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 95, 15, 60, 245, 0, 11, 3, 232, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 56, 3, 232, 3, 32, 0, 0, 0, 8, 0, 2, 0, 1,
    0, 0, 0, 0, 0, 1, 0, 0, 3, 32, 255, 56, 0, 0, 3, 232, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 13, 3, 232, 0, 0, 3, 232, 0, 0, 3, 232, 0, 0, 3, 232, 0, 0, 3, 232,
    0, 0, 3, 232, 0, 0, 3, 232, 0, 0, 3, 232, 0, 0, 3, 232, 0, 0, 3, 232, 0, 0, 3, 232, 0, 0, 3,
    232, 0, 0, 3, 232, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 36, 0, 0, 0, 72, 0, 0, 0, 108, 0, 0,
    0, 144, 0, 0, 0, 180, 0, 0, 0, 216, 0, 0, 0, 252, 0, 0, 1, 32, 0, 0, 1, 68, 0, 0, 1, 104, 0, 0,
    1, 140, 0, 0, 1, 176, 0, 1, 0, 0, 0, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

fn stream_obj(dict: &str, body: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes(),
        body.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

/// A page drawing `codes` as a single show string at (20, 40) on a 200x80 page.
fn page_with_codes(codes: &[u8]) -> Vec<u8> {
    let mut content = b"BT /F1 24 Tf 20 40 Td <".to_vec();
    for c in codes {
        content.extend_from_slice(format!("{c:02X}").as_bytes());
    }
    content.extend_from_slice(b"> Tj ET\n");

    let widths: String = (0..=255).map(|_| "1000 ").collect();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 80] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", &content),
        // A simple TrueType font, symbolic (/Flags 4), with NO /Encoding — so
        // §9.6.6.4's built-in encoding applies and the (1,0) cmap is consulted
        // directly by byte code.
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /AAAAAA+Test \
             /FirstChar 0 /LastChar 255 /Widths [{widths}] /FontDescriptor 6 0 R >>"
        )
        .into_bytes(),
        b"<< /Type /FontDescriptor /FontName /AAAAAA+Test /Flags 4 /ItalicAngle 0 \
           /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 \
           /FontBBox [0 -200 1000 800] /FontFile2 7 0 R >>"
            .to_vec(),
        stream_obj("", SYMBOLIC_TTF),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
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

/// Fraction of the page carrying ink.
fn ink(codes: &[u8]) -> f64 {
    let doc = PdfDocument::from_bytes(page_with_codes(codes)).expect("fixture parses");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page renders");
    let n = img
        .data
        .chunks(4)
        .filter(|p| p[0] < 200 && p[1] < 200 && p[2] < 200)
        .count();
    n as f64 / (img.width as f64 * img.height as f64)
}

/// Codes whose glyph ids reverse-map to whitespace: TAB, LF, VT, FF, CR and
/// U+00A0.
const WHITESPACE_INFERRING: &[u8] = &[0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0xCA];
/// Ordinary codes addressing six different glyphs with identical outlines.
const ORDINARY: &[u8] = &[0x41, 0x42, 0x43, 0x44, 0x45, 0x46];

#[test]
fn test_ordinary_row_paints() {
    // The control. If this draws nothing the fixture is broken and every
    // assertion below is meaningless.
    let ink = ink(ORDINARY);
    assert!(ink > 0.05, "the control row must paint six boxes; got ink {ink:.4}");
}

#[test]
fn test_glyph_is_painted_even_when_its_inferred_unicode_is_whitespace() {
    // Both rows address six distinct glyphs with identical outlines, so they
    // must paint the same amount. The only difference is the byte codes.
    let whitespace_row = ink(WHITESPACE_INFERRING);
    let ordinary_row = ink(ORDINARY);
    assert!(
        (whitespace_row - ordinary_row).abs() < 0.01,
        "the two rows draw the same six outlines and must paint the same \
         amount. The codes 09 0A 0B 0C 0D CA reverse-map through the font's own \
         (1,0) cmap to TAB, LF, VT, FF, CR and U+00A0, and the painter decided \
         on that inferred character instead of on the outline. \
         whitespace-coded row {whitespace_row:.4}, ordinary row {ordinary_row:.4}"
    );
}

#[test]
fn test_each_whitespace_inferring_code_paints_on_its_own() {
    // Per-code, so a partial fix cannot hide behind the six-glyph total.
    //
    // Each code is paired with an ordinary one rather than shown alone: a
    // one-code show string paints nothing in this renderer whatever the code
    // is — `[0x41]` alone measures 0.00000 while `[0x41, 0x42]` measures
    // 0.02125 — which is unrelated to this defect (glyph 7 reverse-maps to
    // 'A', not whitespace) but would make a solo measurement meaningless.
    let two_ordinary = ink(&ORDINARY[..2]);
    assert!(two_ordinary > 0.01, "the two-glyph control must paint: {two_ordinary:.5}");
    for &c in WHITESPACE_INFERRING {
        let got = ink(&[c, ORDINARY[0]]);
        assert!(
            (got - two_ordinary).abs() < 0.005,
            "byte {c:#04X} addresses a glyph with an outline and must paint like \
             any other; paired with an ordinary code it measured {got:.5} against \
             the two-ordinary control {two_ordinary:.5}"
        );
    }
}

/// The counter-case: `.notdef` must still be kept out. Byte `0x7F` is mapped to
/// no glyph, so the cmap yields glyph 0, whose outline is empty.
#[test]
fn test_unmapped_code_still_paints_nothing() {
    let got = ink(&[0x7F]);
    assert!(
        got < 0.005,
        "an unmapped code resolves to .notdef, which has no outline and must \
         paint nothing; got {got:.4}"
    );
}
