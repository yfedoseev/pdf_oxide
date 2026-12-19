//! A large operator of an extension font is drawn with its baseline at the
//! glyph's top and its ink below it, so the baseline it is drawn on lies
//! between the sentence above and the formula the operator stands in. Read
//! on that baseline, the operator joins the sentence above; read on its ink,
//! it stands in its formula. A brace piece of the same font, its ink at the
//! baseline, and a delimiter piece read as blank keep their places, and a
//! font whose glyph box does not hang moves nothing. Invented text.

use pdf_oxide::fonts::type1_program::synth::{build_pfa, num};
use pdf_oxide::PdfDocument;

/// A rectangle charstring `w` wide from `bottom` to `top` (glyph units).
fn rect(bottom: i32, top: i32, w: i32) -> Vec<u8> {
    let mut cs = Vec::new();
    cs.extend(num(0));
    cs.extend(num(w + 50));
    cs.push(13); // hsbw
    cs.extend(num(0));
    cs.extend(num(bottom));
    cs.push(21); // rmoveto
    cs.extend(num(w));
    cs.push(6); // hlineto
    cs.extend(num(top - bottom));
    cs.push(7); // vlineto
    cs.extend(num(-w));
    cs.push(6); // hlineto
    cs.push(9); // closepath
    cs.push(14); // endchar
    cs
}

/// The extension font: `summation` hangs a full em below its baseline,
/// `braceleft` lies at the baseline, `parenleftbig` hangs and reads blank
/// (its ToUnicode maps it to a space).
fn extension_program() -> Vec<u8> {
    build_pfa(
        &[
            ("summation", rect(-1000, 40, 900)),
            ("braceleft", rect(-200, 10, 400)),
            ("parenleftbig", rect(-1200, 40, 400)),
        ],
        &[
            (0x50, "summation"),
            (0x7A, "braceleft"),
            (0x28, "parenleftbig"),
        ],
    )
}

/// A page: a sentence at baseline 240, a formula line at 220 (`x =`, then
/// `a + b` after a gap) and, drawn at baseline 232 between them, `glyph`
/// (one code of F2). The extension font's descriptor declares `ascent` and
/// `descent`.
fn page(glyph: u8, ascent: i32, descent: i32) -> Vec<u8> {
    let program = extension_program();
    let content = format!(
        "BT /F1 10 Tf 1 0 0 1 20 240 Tm (Let the total be written as) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 20 220 Tm (x =) Tj ET\n\
         BT /F2 10 Tf 1 0 0 1 40 232 Tm [<{glyph:02X}>] TJ ET\n\
         BT /F1 10 Tf 1 0 0 1 52 220 Tm (a + b) Tj ET\n"
    );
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
    file.extend_from_slice(&program);
    file.extend_from_slice(b"\nendstream");
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                1 begincodespacerange <00> <FF> endcodespacerange\n\
                3 beginbfchar <50> <2211> <7A> <23DE> <28> <0020> endbfchar\n\
                endcmap CMapName currentdict /CMap defineresource pop end end";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+TestExtension \
          /FirstChar 40 /LastChar 122 /Widths [450 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 \
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 950 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 \
          0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 450] \
          /FontDescriptor 7 0 R /ToUnicode 9 0 R >>"
            .to_vec(),
        format!(
            "<< /Type /FontDescriptor /FontName /ABCDEF+TestExtension /Flags 4 \
             /FontBBox [0 -1200 950 40] /ItalicAngle 0 /Ascent {ascent} /Descent {descent} \
             /CapHeight 40 /StemV 40 /FontFile 8 0 R >>"
        )
        .into_bytes(),
        file,
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()).into_bytes(),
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

fn text(glyph: u8, ascent: i32, descent: i32) -> String {
    PdfDocument::from_bytes(page(glyph, ascent, descent))
        .expect("open")
        .extract_text(0)
        .expect("text")
}

/// The line of `text` holding `needle`.
fn line_of<'a>(text: &'a str, needle: &str) -> &'a str {
    text.lines()
        .find(|l| l.contains(needle))
        .unwrap_or_else(|| panic!("{needle} read: {text:?}"))
}

#[test]
fn test_a_large_operator_hanging_from_its_baseline_reads_in_its_formula() {
    let t = text(0x50, 40, -600);
    assert!(
        line_of(&t, "a + b").contains('\u{2211}'),
        "the operator stands in its formula: {t:?}"
    );
    assert!(
        !line_of(&t, "written as").contains('\u{2211}'),
        "the operator is not read into the sentence above: {t:?}"
    );
}

#[test]
fn test_an_operator_of_a_descriptor_declaring_its_deepest_glyph_reads_in_its_formula() {
    let t = text(0x50, 40, -2960);
    assert!(line_of(&t, "a + b").contains('\u{2211}'), "{t:?}");
}

#[test]
fn test_a_brace_piece_at_its_baseline_keeps_its_place() {
    let t = text(0x7A, 40, -600);
    assert!(
        !line_of(&t, "a + b").contains('\u{23DE}'),
        "a brace piece drawn above the formula is not pulled into it: {t:?}"
    );
}

#[test]
fn test_a_blank_delimiter_piece_does_not_part_the_formula_line() {
    let t = text(0x28, 40, -600);
    let formula = line_of(&t, "a + b");
    assert!(formula.contains("x ="), "the formula reads as one line: {t:?}");
}

#[test]
fn test_a_font_whose_box_does_not_hang_moves_nothing() {
    let t = text(0x50, 750, -250);
    assert!(
        line_of(&t, "written as").contains('\u{2211}'),
        "a glyph of a font that does not hang is read on its baseline: {t:?}"
    );
}
