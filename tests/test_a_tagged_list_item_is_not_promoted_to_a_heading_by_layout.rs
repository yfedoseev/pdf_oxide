//! The structure tree is authoritative (ISO 32000-1 §14.8): a run that is the
//! body of a tagged list item is not made a section heading by the layout rule
//! for numbered titles, whatever it looks like.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT\n\
        /LBody <</MCID 0>> BDC /F2 10 Tf 1 0 0 1 72 700 Tm (2. Introduction) Tj EMC\n\
        /P <</MCID 1>> BDC /F1 10 Tf 1 0 0 1 72 686 Tm (the text of the page goes on under it for a line or two) Tj EMC\n\
        /P <</MCID 2>> BDC /F1 10 Tf 1 0 0 1 72 674 Tm (and then for another line so that it reads as body text) Tj EMC\n\
        ET\n";
    build_pdf_from_objects(&[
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
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R /F2 11 0 R >> >> /Contents 4 0 R /StructParents 0 >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (6, 0, b"<< /Type /StructTreeRoot /K [7 0 R 10 0 R] >>".to_vec()),
        (7, 0, b"<< /Type /StructElem /S /L /P 6 0 R /Pg 3 0 R /K [8 0 R] >>".to_vec()),
        (8, 0, b"<< /Type /StructElem /S /LI /P 7 0 R /Pg 3 0 R /K [9 0 R] >>".to_vec()),
        (9, 0, b"<< /Type /StructElem /S /LBody /P 8 0 R /Pg 3 0 R /K [0] >>".to_vec()),
        (10, 0, b"<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [1 2] >>".to_vec()),
        (
            11,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

#[test]
fn test_a_tagged_list_item_is_not_promoted_to_a_heading_by_layout() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(!md.lines().any(|l| l.starts_with('#')), "{md:?}");
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(
        !["<h1", "<h2", "<h3", "<h4"]
            .iter()
            .any(|t| html.contains(t)),
        "{html:?}"
    );
}
