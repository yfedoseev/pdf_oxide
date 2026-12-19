//! A page's fonts that no content selects are neither built nor hashed: the
//! check that the page's font set matches one already read compares the
//! fonts' dictionaries, and reads no font program to do so.
//!
//! One page names 30 TrueType fonts with programs of their own besides the
//! Helvetica its content draws with. The control is the same page without
//! the 30.
#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

fn pdf(unused: usize) -> Vec<u8> {
    let first = 10u32;
    let names: String = (0..unused as u32)
        .map(|i| format!("/G{} {} 0 R ", i + 1, first + 3 * i))
        .collect();
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                 /Resources << /Font << /F1 5 0 R {names}>> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, common::stream_body("", b"BT /F1 12 Tf 72 700 Td (Selected) Tj ET")),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ];
    for i in 0..unused as u32 {
        let id = first + 3 * i;
        objects.push((
            id,
            0,
            format!(
                "<< /Type /Font /Subtype /TrueType /BaseFont /Unused{i} /FontDescriptor {} 0 R >>",
                id + 1
            )
            .into_bytes(),
        ));
        objects.push((
            id + 1,
            0,
            format!(
                "<< /Type /FontDescriptor /FontName /Unused{i} /Flags 32 /FontBBox [0 0 1000 1000] \
                 /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 /FontFile2 {} 0 R >>",
                id + 2
            )
            .into_bytes(),
        ));
        objects.push((id + 2, 0, common::stream_body("", &[i as u8; 1024])));
    }
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_thirty_fonts_no_content_selects_are_not_hashed() {
    for unused in [0, 30] {
        let doc = PdfDocument::from_bytes(pdf(unused)).unwrap();
        assert!(doc.extract_text(0).unwrap().contains("Selected"));
        assert_eq!(
            doc.font_stream_digest_count(),
            0,
            "a page naming {unused} fonts no content selects hashed their programs"
        );
    }
}
