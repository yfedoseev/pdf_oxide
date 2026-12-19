//! A tagged page's runs are annotated for Markdown and HTML in one walk of
//! its structure content.
//!
//! Markdown and HTML attach to each run what its structure element says of
//! it (ISO 32000-1:2008 §14.8): its role and paragraph, its layout
//! attributes (§14.8.5.4), the containers it sits in, its language
//! (§14.9.2), print fields and table rows. Each of those walked the page's
//! structure content again, about seven walks per conversion. The work is
//! counted, not timed: the walks.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const LINES: usize = 200;

fn tagged_page() -> Vec<u8> {
    let mut content = String::new();
    for l in 0..LINES {
        content.push_str(&format!(
            "/P <</MCID {l}>> BDC BT /F1 5 Tf 40 {} Td (annotated line {l}) Tj ET EMC\n",
            780.0 - 3.5 * l as f64
        ));
    }
    let kids: String = (0..LINES).map(|l| format!("{l} ")).collect();
    let parents: String = (0..LINES).map(|_| "7 0 R ").collect();
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /StructParents 0 \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (6, 0, b"<< /Type /StructTreeRoot /K 7 0 R /ParentTree 8 0 R >>".to_vec()),
        (
            7,
            0,
            format!("<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [{kids}] >>").into_bytes(),
        ),
        (8, 0, format!("<< /Nums [0 [{parents}]] >>").into_bytes()),
    ];
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_a_tagged_page_is_annotated_for_markdown_and_html_in_one_walk_of_its_structure() {
    let doc = PdfDocument::from_bytes(tagged_page()).expect("open");
    for format in ["markdown", "html"] {
        pdf_oxide::work::reset();
        let out = match format {
            "markdown" => doc.to_markdown(0, &ConversionOptions::default()),
            _ => doc.to_html(0, &ConversionOptions::default()),
        }
        .expect("conversion");
        assert!(out.contains("annotated line 199"), "{format}: the page is read: {out:.200}");
        let walks = pdf_oxide::work::count(pdf_oxide::work::Work::StructContentWalks);
        assert!(walks >= 1, "{format}: the structure content is read");
        assert!(walks <= 1, "{format}: {walks} walks of the page's structure content");
    }
}
