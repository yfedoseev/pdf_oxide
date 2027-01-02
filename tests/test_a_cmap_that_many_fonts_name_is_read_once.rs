//! An embedded CMap (ISO 32000-1:2008 §9.7.5.3) may be the `/Encoding` of any number of fonts,
//! and the one that any number of other CMaps use (Table 120). Each is decoded once.

#![cfg(feature = "test-support")]

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;

const FONTS: u32 = 12;

fn cmap(dictionary: &str, mappings: &str) -> Vec<u8> {
    let program = format!(
        "begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange {mappings} endcmap"
    );
    stream_body(&format!("/Type /CMap /CMapName /Own {dictionary}"), program.as_bytes())
}

/// A page that shows the codes 0041 and 0042 in each of its fonts, half of which name one
/// CMap and half another; both use a third. The glyph of 0041 is 300 wide, that of 0042 700.
fn page() -> Vec<u8> {
    let fonts: String = (0..FONTS)
        .map(|i| format!("/F{i} {} 0 R ", 20 + i))
        .collect();
    let content: String = (0..FONTS)
        .map(|i| format!("BT /F{i} 10 Tf 20 {} Td <00410042> Tj ET\n", 700 - 40 * i))
        .collect();
    let to_unicode = "begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange \
                      2 beginbfchar <0041> <0041> <0042> <0042> endbfchar endcmap";
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                 /Resources << /Font << {fonts} >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, cmap("/UseCMap 7 0 R", "1 begincidrange <0041> <0041> 1 endcidrange")),
        (
            6,
            0,
            cmap("/UseCMap 7 0 R /WMode 0", "1 begincidrange <0041> <0041> 1 endcidrange"),
        ),
        (7, 0, cmap("", "1 begincidrange <0042> <0042> 2 endcidrange")),
        (8, 0, stream_body("", to_unicode.as_bytes())),
    ];
    for i in 0..FONTS {
        let (font, descendant) = (20 + i, 40 + i);
        let encoding = 5 + i % 2;
        objects.push((
            font,
            0,
            format!(
                "<< /Type /Font /Subtype /Type0 /BaseFont /Made{i} /Encoding {encoding} 0 R \
                 /DescendantFonts [{descendant} 0 R] /ToUnicode 8 0 R >>"
            )
            .into_bytes(),
        ));
        objects.push((
            descendant,
            0,
            format!(
                "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Made{i} /DW 1000 \
                 /W [1 [300 700]] /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) \
                 /Supplement 0 >> >>"
            )
            .into_bytes(),
        ));
    }
    build_pdf_from_objects(&objects)
}

#[test]
fn test_a_cmap_that_many_fonts_name_is_read_once() {
    let document = PdfDocument::from_bytes(page()).expect("open");
    pdf_oxide::work::reset();
    let spans = document.extract_spans(0).expect("spans");
    let read = pdf_oxide::work::count(pdf_oxide::work::Work::EncodingCMapReads);
    let runs: Vec<(&str, i32)> = spans
        .iter()
        .map(|span| (span.text.as_str(), span.bbox.width.round() as i32))
        .collect();
    assert_eq!(runs, [("AB", 10); FONTS as usize]);
    assert_eq!(read, 3);
}

/// CMaps that use one another in a ring are read as far as one builds on others, which is
/// eight times, for each that fonts name, and not for each of the fonts.
#[test]
fn test_cmaps_that_use_one_another_are_read() {
    let mut bytes = page();
    // A later object of its number gives the third one a base.
    let ring = cmap("/UseCMap 5 0 R", "1 begincidrange <0042> <0042> 2 endcidrange");
    let previous = String::from_utf8_lossy(&bytes)
        .rsplit("startxref")
        .next()
        .and_then(|tail| tail.split_whitespace().next()?.parse::<usize>().ok())
        .expect("startxref");
    let object = bytes.len();
    bytes.extend_from_slice(b"7 0 obj\n");
    bytes.extend_from_slice(&ring);
    bytes.extend_from_slice(b"\nendobj\n");
    let xref = bytes.len();
    bytes.extend_from_slice(
        format!(
            "xref\n7 1\n{object:010} 00000 n \ntrailer\n<< /Size 60 /Root 1 0 R /Prev {previous} \
             >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    let document = PdfDocument::from_bytes(bytes).expect("open");
    pdf_oxide::work::reset();
    let spans = document.extract_spans(0).expect("spans");
    let read = pdf_oxide::work::count(pdf_oxide::work::Work::EncodingCMapReads);
    assert_eq!(read, 2 * 9);
    let runs: Vec<(&str, i32)> = spans
        .iter()
        .map(|span| (span.text.as_str(), span.bbox.width.round() as i32))
        .collect();
    assert_eq!(runs, [("AB", 10); FONTS as usize]);
}
