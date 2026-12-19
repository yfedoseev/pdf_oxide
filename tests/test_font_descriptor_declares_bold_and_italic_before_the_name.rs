//! A font descriptor states weight and slant (ISO 32000-1 Table 122 and
//! Table 123); a font whose name says nothing, or something else, is bold or
//! italic by what its descriptor declares.

mod common;

use common::{obj, stream};
use pdf_oxide::PdfDocument;

/// A page showing "Sample" in a simple font with the given base font name and
/// descriptor entries.
fn page(base_font: &str, descriptor: &str) -> Vec<u8> {
    let content = b"BT /F1 12 Tf 72 700 Td (Sample) Tj ET";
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
    stream(&mut buf, &mut off, 4, content);
    obj(
        &mut buf,
        &mut off,
        5,
        &format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} /FirstChar 32 /LastChar 32 \
             /Widths [250] /FontDescriptor 6 0 R /Encoding /WinAnsiEncoding >>"
        ),
    );
    obj(
        &mut buf,
        &mut off,
        6,
        &format!(
            "<< /Type /FontDescriptor /FontName /{base_font} {descriptor} \
             /FontBBox [0 -200 1000 900] /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"
        ),
    );
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", off.len()).as_bytes());
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", off.len())
            .as_bytes(),
    );
    buf
}

fn style_of(base_font: &str, descriptor: &str) -> (bool, bool) {
    let doc = PdfDocument::from_bytes(page(base_font, descriptor)).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let s = spans
        .iter()
        .find(|s| s.text.contains("Sample"))
        .expect("span");
    (s.font_weight.is_bold(), s.is_italic)
}

#[test]
fn test_a_force_bold_flag_makes_an_opaque_name_bold() {
    // Flags: Nonsymbolic (bit 6) and ForceBold (bit 19).
    let (bold, italic) = style_of("ABCDEF+F12", "/Flags 262176");
    assert!(bold && !italic, "bold: {bold}, italic: {italic}");
}

#[test]
fn test_a_declared_weight_makes_an_opaque_name_bold() {
    let (bold, _) = style_of("ABCDEF+F12", "/Flags 32 /FontWeight 700");
    assert!(bold);
}

#[test]
fn test_a_declared_weight_overrides_a_name_that_says_bold() {
    let (bold, _) = style_of("ABCDEF+Sample-Bold", "/Flags 32 /FontWeight 400");
    assert!(!bold);
}

/// A slanted `/ItalicAngle` alone does not make a span italic: math and
/// symbol fonts declare a slant on every variable and punctuation glyph, and
/// emphasis on each of them buries the text in markers (on the corpus it made
/// emphasis spans five times as many, most around single punctuation marks).
/// The Italic flag (Table 123 bit 7) or the name decides.
#[test]
fn test_a_slanted_italic_angle_alone_does_not_make_a_span_italic() {
    let (bold, italic) = style_of("ABCDEF+F12", "/Flags 32 /ItalicAngle -12");
    assert!(!italic && !bold, "bold: {bold}, italic: {italic}");
}

#[test]
fn test_the_italic_flag_makes_an_opaque_name_italic() {
    // Flags: Nonsymbolic (bit 6) and Italic (bit 7).
    let (bold, italic) = style_of("ABCDEF+F12", "/Flags 96 /ItalicAngle -12");
    assert!(italic && !bold, "bold: {bold}, italic: {italic}");
}

#[test]
fn test_an_upright_angle_and_flags_leave_an_opaque_name_upright() {
    let (bold, italic) = style_of("ABCDEF+F12", "/Flags 32 /ItalicAngle 0");
    assert!(!bold && !italic);
}
