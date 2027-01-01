//! An embedded CFF font draws the glyphs its encoding dictionary's base
//! encoding names, and the glyphs `MacExpertEncoding` names.
//!
//! ISO 32000-1:2008 Table 114: an encoding dictionary's codes keep their
//! `/BaseEncoding` glyphs except where `/Differences` names others; Annex D.4
//! defines `MacExpertEncoding`. The CFF glyph lookup read every unmodified
//! byte through WinAnsi names, so byte 0x80 under a MacRoman base painted
//! `Euro` (WinAnsi 0x80) instead of `Adieresis`, and a MacExpert font
//! painted `a` instead of `Asmall`.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A bare CFF program, glyphs `.notdef space Adieresis Euro A Asmall`;
/// `Adieresis` and `A` are a box over the left half of the em, `Euro` and
/// `Asmall` one over the right half. Written with fontTools' FontBuilder
/// (`setupCFF`), the CFF table extracted. Embedded because a CFF program
/// cannot be written by hand and the repository carries no binary fonts.
const CFF: &[u8] = &[
    0x01, 0x00, 0x04, 0x01, 0x00, 0x01, 0x01, 0x01, 0x09, 0x53, 0x79, 0x6E, 0x74, 0x68, 0x43, 0x46,
    0x46, 0x00, 0x01, 0x01, 0x01, 0x13, 0xF8, 0x1C, 0x02, 0x8B, 0x8B, 0xFA, 0x7C, 0xF9, 0x50, 0x05,
    0xC7, 0x0F, 0x8B, 0xF7, 0x1D, 0x12, 0xD2, 0x11, 0x00, 0x02, 0x01, 0x01, 0x05, 0x0D, 0x45, 0x75,
    0x72, 0x6F, 0x53, 0x79, 0x6E, 0x74, 0x68, 0x43, 0x46, 0x46, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
    0xAD, 0x01, 0x87, 0x00, 0x22, 0x01, 0x12, 0x00, 0x06, 0x01, 0x01, 0x04, 0x07, 0x13, 0x20, 0x2C,
    0x39, 0xFA, 0x7C, 0x0E, 0xFA, 0x7C, 0x0E, 0xFA, 0x7C, 0x8B, 0x16, 0xF8, 0x56, 0xF9, 0x50, 0xFC,
    0x56, 0x06, 0x0E, 0xFA, 0x7C, 0xF8, 0xBA, 0x16, 0xF8, 0x56, 0xF9, 0x50, 0xFC, 0x56, 0x06, 0x0E,
    0xFA, 0x7C, 0x8B, 0x16, 0xF8, 0x56, 0xF9, 0x50, 0xFC, 0x56, 0x06, 0x0E, 0xFA, 0x7C, 0xF8, 0xBA,
    0x16, 0xF8, 0x56, 0xF9, 0x50, 0xFC, 0x56, 0x06, 0x0E,
];

/// A page showing byte `code` at 100 pt in a Type 1 font with this CFF
/// program and `/Encoding` `encoding`.
fn page(program: &[u8], encoding: &str, code: u8) -> Vec<u8> {
    let content = format!("BT /F1 100 Tf 0 20 Td <{code:02X}> Tj ET");
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let mut obj = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    obj(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    obj(
        &mut pdf,
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).as_bytes(),
    );
    obj(
        &mut pdf,
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /SynthCFF /FirstChar 0 /LastChar 255 \
             /Widths [{}] /Encoding {encoding} /FontDescriptor 6 0 R >>",
            vec!["1000"; 256].join(" ")
        )
        .as_bytes(),
    );
    obj(
        &mut pdf,
        b"<< /Type /FontDescriptor /FontName /SynthCFF /Flags 32 /FontBBox [0 0 1000 700] \
          /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 /FontFile3 7 0 R >>",
    );
    let mut s = format!("<< /Subtype /Type1C /Length {} >>\nstream\n", program.len()).into_bytes();
    s.extend_from_slice(program);
    s.extend_from_slice(b"\nendstream");
    obj(&mut pdf, &s);
    let xref = pdf.len();
    let n = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Whether the left and the right half of the glyph's em are inked.
fn halves(encoding: &str, code: u8) -> (bool, bool) {
    halves_of(CFF, encoding, code)
}

fn halves_of(program: &[u8], encoding: &str, code: u8) -> (bool, bool) {
    let doc = PdfDocument::from_bytes(page(program, encoding, code)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let dark = |x: usize| img.data[((h - 1 - 50) * w + x) * 4] < 128;
    (dark(20), dark(80))
}

#[test]
fn test_mac_roman_base_paints_its_own_glyph() {
    let enc = "<< /Type /Encoding /BaseEncoding /MacRomanEncoding /Differences [32 /space] >>";
    assert_eq!(halves(enc, 0x80), (true, false), "Adieresis, not Euro");
}

#[test]
fn test_win_ansi_base_still_paints_its_glyph() {
    let enc = "<< /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [32 /space] >>";
    assert_eq!(halves(enc, 0x80), (false, true), "Euro");
}

#[test]
fn test_mac_expert_encoding_paints_the_expert_glyph() {
    assert_eq!(halves("/MacExpertEncoding", 0x61), (false, true), "Asmall");
}

/// WinAnsiEncoding shows its bullet for the codes it leaves unused (Annex D.2,
/// note 3), as the base of an encoding dictionary too.
#[test]
fn test_an_unused_win_ansi_code_paints_the_bullet() {
    // `Adieresis`, string 173 of the standard strings, becomes `bullet`, 116.
    let mut program = CFF.to_vec();
    let charset = program.windows(2).position(|w| w == [0x00, 0xAD]).unwrap();
    program[charset + 1] = 116;
    let based = |base: &str| {
        format!("<< /Type /Encoding /BaseEncoding /{base} /Differences [32 /space 129 /Euro] >>")
    };
    let (bullet, euro, nothing) = ((true, false), (false, true), (false, false));
    for code in [0x7F, 0x8D, 0x8F, 0x90, 0x9D] {
        assert_eq!(halves_of(&program, "/WinAnsiEncoding", code), bullet, "{code}");
        assert_eq!(halves_of(&program, &based("WinAnsiEncoding"), code), bullet, "{code}");
    }
    assert_eq!(halves_of(&program, &based("WinAnsiEncoding"), 129), euro);
    assert_eq!(halves_of(&program, &based("MacRomanEncoding"), 0x7F), nothing);
}
