//! A code of a named encoding selects the glyph Annex D names for it in an
//! embedded Type 1 program, and a TrueType (1,0) cmap is read as Mac OS
//! Roman.
//!
//! ISO 32000-1:2008 §9.6.6.2: for a Type 1 font whose `/Encoding` names a
//! base encoding, a code selects the glyph whose name Annex D gives it.
//! Table D.2 names WinAnsi 047 `quotesingle`, 140 `grave`, 200 `Euro` and 267
//! `periodcentered`; StandardEncoding 320 `emdash`; MacRomanEncoding 333
//! `currency` (note 1). The tables that turn a code into a glyph name gave
//! `quoteright`, `quoteleft`, `euro` and `middot` for the WinAnsi codes,
//! nothing for StandardEncoding 320, and a Euro for MacRoman 333, so the
//! program's own glyph was missed or a different one painted. Mac OS Roman
//! puts the curly quotes at 0xD2–0xD5, which were read as straight ones.
//!
//! In each program the right name is a wide square and the wrong one a
//! narrow bar, so the ink the render leaves tells which glyph was drawn.
#![cfg(feature = "rendering")]

use pdf_oxide::fonts::type1_program::synth::{build_pfa, num};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A rectangle charstring: hsbw, then the four sides.
fn rect(width: i32, w: i32) -> Vec<u8> {
    let mut cs = Vec::new();
    cs.extend(num(0));
    cs.extend(num(width));
    cs.push(13); // hsbw
    cs.extend(num(0));
    cs.extend(num(0));
    cs.push(21); // rmoveto
    cs.extend(num(w));
    cs.push(6); // hlineto
    cs.extend(num(600));
    cs.push(7); // vlineto
    cs.extend(num(-w));
    cs.push(6); // hlineto
    cs.push(9); // closepath
    cs.push(14); // endchar
    cs
}

/// A one-page PDF drawing byte `code` at 100 pt in `program`, with
/// `/Encoding /{encoding}`.
fn page(program: &[u8], encoding: &str, code: u8) -> Vec<u8> {
    let content = format!("BT /F1 100 Tf 20 20 Td <{code:02X}> Tj ET");
    let clear_len = program
        .windows(5)
        .position(|w| w == b"eexec")
        .map(|p| p + 6)
        .unwrap_or(0);
    let mut file = format!(
        "<< /Length {} /Length1 {clear_len} /Length2 {} /Length3 0 >>\nstream\n",
        program.len(),
        program.len() - clear_len
    )
    .into_bytes();
    file.extend_from_slice(program);
    file.extend_from_slice(b"\nendstream");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 120 100] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+TestFont /Encoding /{encoding} \
             /FontDescriptor 6 0 R >>"
        )
        .into_bytes(),
        b"<< /Type /FontDescriptor /FontName /ABCDEF+TestFont /Flags 32 \
          /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
          /CapHeight 700 /StemV 80 /FontFile 7 0 R >>"
            .to_vec(),
        file,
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

fn ink(pdf: Vec<u8>) -> usize {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    img.data
        .chunks(4)
        .filter(|p| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]) < 3 * 128)
        .count()
}

/// Shows `code` under `encoding` in a program whose glyph `right` is a
/// 600-unit square and whose glyph `wrong` is a 150-unit bar; the program's
/// own encoding maps neither, so only the encoding's name can find them.
fn assert_selects_in(encoding: &str, code: u8, right: &'static str, wrong: &'static str) {
    let program = build_pfa(
        &[
            (".notdef", vec![13, 14]),
            (right, rect(700, 600)),
            (wrong, rect(700, 150)),
        ],
        &[],
    );
    let got = ink(page(&program, encoding, code));
    let want = 60 * 60;
    assert!(
        got.abs_diff(want) <= want / 10,
        "{encoding} 0x{code:02X} is /{right} (Table D.2): expected its square (~{want} px), got {got} px"
    );
}

fn assert_selects(code: u8, right: &'static str, wrong: &'static str) {
    assert_selects_in("WinAnsiEncoding", code, right, wrong);
}

#[test]
fn test_winansi_0x27_is_quotesingle() {
    assert_selects(0x27, "quotesingle", "quoteright");
}

#[test]
fn test_winansi_0x60_is_grave() {
    assert_selects(0x60, "grave", "quoteleft");
}

#[test]
fn test_winansi_0x80_is_euro() {
    assert_selects(0x80, "Euro", "euro");
}

#[test]
fn test_winansi_0xb7_is_periodcentered() {
    assert_selects(0xB7, "periodcentered", "middot");
}

#[test]
fn test_winansi_0x41_is_a() {
    // The control.
    assert_selects(0x41, "A", "a");
}

#[test]
fn test_standard_encoding_0xd0_is_emdash() {
    assert_selects_in("StandardEncoding", 0xD0, "emdash", "Eth");
}

#[test]
fn test_mac_roman_0xdb_is_currency() {
    assert_selects_in("MacRomanEncoding", 0xDB, "currency", "Euro");
}

#[path = "common/truetype.rs"]
mod truetype;

/// A symbolic TrueType font with only a (1,0) cmap: §9.6.6.4 maps a code
/// straight through it, and its codes are Mac OS Roman, which puts “ ” ‘ ’
/// at 0xD2–0xD5. The glyphs' names are not in the Adobe Glyph List, so only
/// the cmap's encoding gives their text.
#[test]
fn test_mac_os_roman_cmap_reads_curly_quotes() {
    use truetype::{font, Glyph, Subtable};
    let glyphs = [
        Glyph {
            name: ".notdef",
            ink: 0,
        },
        Glyph {
            name: "g1",
            ink: 300,
        },
        Glyph {
            name: "g2",
            ink: 300,
        },
        Glyph {
            name: "g3",
            ink: 300,
        },
        Glyph {
            name: "g4",
            ink: 300,
        },
    ];
    let program = font(
        &glyphs,
        &[Subtable {
            platform: 1,
            encoding: 0,
            map: vec![(0xD2, 1), (0xD3, 2), (0xD4, 3), (0xD5, 4)],
        }],
    );
    let pdf = truetype::page(&program, 4, "", &[0xD2, 0xD3, 0xD4, 0xD5]);
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert_eq!(text.trim(), "\u{201C}\u{201D}\u{2018}\u{2019}");
}

/// Annex D.2 note 1: MacRomanEncoding's code 333 (0xDB) stays `currency`
/// (U+00A4) in text as in glyph selection.
#[test]
fn test_mac_roman_0xdb_reads_as_currency() {
    let content = "BT /F1 12 Tf 72 700 Td <DB> Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /Encoding /MacRomanEncoding >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert_eq!(text.trim(), "\u{00A4}");
}
