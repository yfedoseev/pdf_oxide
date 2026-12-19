//! A tagged page without /ActualText gathers no drawn text for it.
//!
//! A structure element's /ActualText (ISO 32000-1:2008 §14.9.4) replaces the
//! text its marked content draws, and the replacement is declined when it
//! would drop letters it does not carry: the drawn text of each covered
//! marked-content key is gathered for that test. It was gathered for every
//! key of every tagged page, whether any /ActualText covered it or not.
//!
//! The work is counted, not timed: the keys whose drawn text is gathered.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

const LINES: usize = 200;

/// One tagged page: a paragraph element over `LINES` marked lines, MCIDs 0
/// upward, and no /ActualText anywhere.
fn tagged_page() -> Vec<u8> {
    let mut content = String::new();
    for l in 0..LINES {
        content.push_str(&format!(
            "/P <</MCID {l}>> BDC BT /F1 3 Tf 40 {} Td (tagged line {l}) Tj ET EMC\n",
            780 - 3 * l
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
fn test_a_tagged_page_without_actual_text_gathers_no_glyph_text() {
    let doc = PdfDocument::from_bytes(tagged_page()).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    let gathered = pdf_oxide::work::count(pdf_oxide::work::Work::GlyphTextInserts);
    assert!(text.contains("tagged line 199"), "the page is read: {text:.200}");
    assert_eq!(
        gathered, 0,
        "the drawn text of {gathered} keys was gathered with no /ActualText on the page"
    );
}

/// The same page with one /ActualText, over MCID 0 only: the drawn text is
/// gathered for that key, not for the 199 others.
fn page_with_one_actual_text() -> Vec<u8> {
    let mut content = String::new();
    for l in 0..LINES {
        content.push_str(&format!(
            "/P <</MCID {l}>> BDC BT /F1 3 Tf 40 {} Td (tagged line {l}) Tj ET EMC\n",
            780 - 3 * l
        ));
    }
    let kids: String = (1..LINES).map(|l| format!("{l} ")).collect();
    let parents: String = std::iter::once("7 0 R ".to_string())
        .chain((1..LINES).map(|_| "9 0 R ".to_string()))
        .collect();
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
        (6, 0, b"<< /Type /StructTreeRoot /K [7 0 R 9 0 R] /ParentTree 8 0 R >>".to_vec()),
        (
            7,
            0,
            b"<< /Type /StructElem /S /Span /P 6 0 R /Pg 3 0 R /ActualText (first line) /K [0] >>"
                .to_vec(),
        ),
        (8, 0, format!("<< /Nums [0 [{parents}]] >>").into_bytes()),
        (
            9,
            0,
            format!("<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [{kids}] >>").into_bytes(),
        ),
    ];
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_a_tagged_page_gathers_glyph_text_only_for_the_key_its_actual_text_covers() {
    let doc = PdfDocument::from_bytes(page_with_one_actual_text()).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    let markdown = doc
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("md");
    let gathered = pdf_oxide::work::count(pdf_oxide::work::Work::GlyphTextInserts);
    assert!(
        text.contains("tagged line 199") && markdown.contains("tagged line 199"),
        "the page is read"
    );
    assert!(
        gathered <= 10,
        "the drawn text of {gathered} keys was gathered for one /ActualText over one key"
    );
}
