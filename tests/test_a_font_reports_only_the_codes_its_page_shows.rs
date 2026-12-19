//! A font is reported for the codes a page shows, never for codes it does
//! not: decoding is done code by code as text is shown, and a table built
//! over every code of a font raises nothing on its own.
//!
//! ISO 32000-1:2008 §9.10.2 decides each code's Unicode value; a code no
//! method maps is extracted as U+FFFD and reported. A page showing only
//! codes its font maps must raise no such report, however many codes the
//! font leaves unmapped.

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

/// A one-page document whose page shows `content` with font object 5,
/// `font`, plus `extra` objects numbered from 6.
fn document(content: &str, font: &str, extra: &[&str]) -> Vec<u8> {
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        font.into(),
    ];
    objects.extend(extra.iter().map(|o| o.to_string()));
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

fn text_and_categories(pdf: Vec<u8>) -> (String, Vec<WarningCategory>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let text = doc.extract_text(0).expect("extract");
    let categories = doc
        .structured_warnings()
        .iter()
        .map(|w| w.category)
        .collect();
    (text, categories)
}

/// A ToUnicode CMap mapping codes 0x41 and 0x42 only.
const TWO_CODE_TOUNICODE: &str = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
     1 begincodespacerange <0000> <FFFF> endcodespacerange \
     2 beginbfchar <0041> <0041> <0042> <0042> endbfchar endcmap";

/// A composite Identity-H font whose ToUnicode maps two codes.
fn composite_font() -> (String, Vec<String>) {
    let font = "<< /Type /Font /Subtype /Type0 /BaseFont /Sample /Encoding /Identity-H \
                /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
        .to_string();
    let extra = vec![
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Sample \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /CIDToGIDMap /Identity /DW 500 >>"
            .to_string(),
        format!(
            "<< /Length {} >>\nstream\n{TWO_CODE_TOUNICODE}\nendstream",
            TWO_CODE_TOUNICODE.len()
        ),
    ];
    (font, extra)
}

#[test]
fn test_a_simple_font_leaving_codes_unmapped_reports_nothing_for_a_page_of_mapped_codes() {
    // /Differences names two glyphs over a symbolic font with no base
    // encoding: every other code has no name and no Unicode value.
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Sample \
                /Encoding << /Type /Encoding /Differences [65 /A /B] >> \
                /FirstChar 65 /LastChar 66 /Widths [500 500] /FontDescriptor 6 0 R >>";
    let descriptor = "<< /Type /FontDescriptor /FontName /Sample /Flags 4 \
                      /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
                      /CapHeight 700 /StemV 80 >>";
    let (text, categories) =
        text_and_categories(document("BT /F1 12 Tf 10 100 Td (ABBA) Tj ET", font, &[descriptor]));
    assert_eq!(text.trim(), "ABBA");
    assert!(!categories.contains(&WarningCategory::ToUnicodeMissing), "{categories:?}");
}

#[test]
fn test_a_composite_font_reports_nothing_for_a_page_of_mapped_codes() {
    let (font, extra) = composite_font();
    let extra: Vec<&str> = extra.iter().map(String::as_str).collect();
    let (text, categories) =
        text_and_categories(document("BT /F1 12 Tf 10 100 Td <00410042> Tj ET", &font, &extra));
    assert_eq!(text.trim(), "AB");
    assert!(!categories.contains(&WarningCategory::ToUnicodeMissing), "{categories:?}");
}

#[test]
fn test_a_composite_font_reports_an_unmapped_code_its_page_shows() {
    let (font, extra) = composite_font();
    let extra: Vec<&str> = extra.iter().map(String::as_str).collect();
    let (_, categories) =
        text_and_categories(document("BT /F1 12 Tf 10 100 Td <00410043> Tj ET", &font, &extra));
    assert!(categories.contains(&WarningCategory::ToUnicodeMissing), "{categories:?}");
}
