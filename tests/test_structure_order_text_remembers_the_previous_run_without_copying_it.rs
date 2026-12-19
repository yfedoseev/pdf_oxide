//! Structure-order text remembers the previous run without copying it.
//!
//! Text read in structure order (ISO 32000-1:2008 §14.8.2.3.1) decides the
//! break or space before each run from the run before it. That run was
//! copied, text and font name included, at every step, so a tagged page of
//! N runs made N copies of runs it already held. The work is counted, not
//! timed: the runs copied.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

const LINES: usize = 120;

/// A tagged page of `LINES` marked lines in one paragraph element.
fn tagged_page() -> Vec<u8> {
    let mut content = String::new();
    for l in 0..LINES {
        content.push_str(&format!(
            "/P <</MCID {l}>> BDC BT /F1 5 Tf 40 {} Td (structured line {l}) Tj ET EMC\n",
            780 - 6 * l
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
fn test_a_tagged_page_is_read_in_structure_order_without_copying_its_runs() {
    for read in ["text", "markdown"] {
        // A fresh document for each, so its structure tree is parsed here:
        // the witness that the structure-order path ran.
        let doc = PdfDocument::from_bytes(tagged_page()).expect("open");
        pdf_oxide::work::reset();
        let text = match read {
            "text" => doc.extract_text(0).expect("text"),
            _ => doc
                .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
                .expect("markdown"),
        };
        assert!(text.contains("structured line 119"), "{read}: the page is read: {text:.200}");
        assert_eq!(
            pdf_oxide::work::count(pdf_oxide::work::Work::StructureTreeParses),
            1,
            "{read}: the page is read in structure order"
        );
        assert_eq!(
            pdf_oxide::work::count(pdf_oxide::work::Work::PrevSpanCopies),
            0,
            "{read}: runs copied to remember the previous run"
        );
    }
}
