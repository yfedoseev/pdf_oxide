//! U+FEFF is not right-to-left text.
//!
//! U+FEFF (ZERO WIDTH NO-BREAK SPACE) lies in the Arabic Presentation
//! Forms-B block, whose letters end at U+FEFC; its bidirectional class is BN
//! (Unicode Standard Annex #9, Table 4), which carries no direction. Taken
//! for an Arabic letter, a U+FEFF in a left-to-right line made the line
//! right-to-left: Markdown wrapped it in RIGHT-TO-LEFT ISOLATE … POP
//! DIRECTIONAL ISOLATE, so a table row no longer began with `|`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A page drawing `Marking: <U+FEFF> AB12` at 10 pt: a Type0 font whose
/// ToUnicode maps code 1 to U+FEFF and codes 2–5 to `A`, `B`, `1`, `2`, after
/// a Helvetica label.
fn page() -> Vec<u8> {
    let content = "BT /F1 10 Tf 72 700 Td (Marking: ) Tj /F2 10 Tf <0001> Tj \
                   ( ) Tj <0002000300040005> Tj ET";
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def \
                /CMapName /Adobe-Identity-UCS def /CMapType 2 def \
                1 begincodespacerange <0000> <FFFF> endcodespacerange \
                5 beginbfchar <0001> <FEFF> <0002> <0041> <0003> <0042> <0004> <0031> \
                <0005> <0032> endbfchar endcmap \
                CMapName currentdict /CMap defineresource pop end end";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SynthSans /Encoding /Identity-H \
         /DescendantFonts [7 0 R] /ToUnicode 9 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SynthSans \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 8 0 R /DW 600 /W [1 [0]] >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SynthSans /Flags 32 /FontBBox [0 -200 1000 800] \
         /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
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
    pdf
}

const ISOLATES: [char; 4] = ['\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}'];

#[test]
fn test_markdown_does_not_isolate_a_line_holding_u_feff() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("Marking:"), "{md:?}");
    assert!(md.contains("AB12"), "{md:?}");
    assert!(!md.contains(ISOLATES), "no bidi isolate around left-to-right text: {md:?}");
}

#[test]
fn test_html_does_not_mark_a_line_holding_u_feff_right_to_left() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(!html.contains("dir=\"rtl\""), "{html}");
    assert!(!html.contains(ISOLATES), "{html}");
}
