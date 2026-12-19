//! An outline entry names ONE heading on its page (ISO 32000-1 §12.3.3 gives a
//! page and a position): the copy of its title nearest the position, never a
//! running header in the page's margin, never a cell of a table, and never on
//! a tagged page, whose structure tree is authoritative.

mod common;

use common::text_pages::{body_lines, bold, line, text_pdf};
use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn headings(md: &str) -> Vec<&str> {
    md.lines().filter(|l| l.starts_with('#')).collect()
}

#[test]
fn test_a_running_header_equal_to_a_title_is_not_a_second_heading() {
    let mut page = vec![
        line(72.0, 770.0, 9.0, "Results"),
        bold(72.0, 700.0, 9.0, "Results"),
    ];
    page.extend(body_lines(72.0, 686.0, 9.0, 11.0, 5));
    let doc = PdfDocument::from_bytes(text_pdf(&[page], &[("Results", 0, 0)])).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let found = headings(&md);
    assert_eq!(found.len(), 1, "{md:?}");
    // And it is the real heading, the one above the body text.
    assert!(md.find("# Results").unwrap() < md.find("the measured values").unwrap());
    assert!(md.matches("Results").count() == 2, "the header text must stay: {md:?}");
}

#[test]
fn test_a_table_cell_equal_to_a_title_is_not_a_heading() {
    let mut c = String::new();
    c.push_str("0.5 w 72 600 m 272 600 l S 72 580 m 272 580 l S 72 560 m 272 560 l S\n");
    c.push_str("72 600 m 72 560 l S 172 600 m 172 560 l S 272 600 m 272 560 l S\n");
    for (x, y, t) in [
        (76, 586, "Summary"),
        (176, 586, "Value"),
        (76, 566, "total"),
        (176, 566, "42"),
    ] {
        c.push_str(&format!("BT /F2 9 Tf {x} {y} Td ({t}) Tj ET\n"));
    }
    c.push_str(
        "BT /F1 9 Tf 72 700 Td (The page holds a table of figures below this line.) Tj ET\n",
    );
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R /Outlines 6 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 8 0 R >>"
                .to_vec(),
        ),
        (4, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec()),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>".to_vec()),
        (6, 0, b"<< /Type /Outlines /First 7 0 R /Last 7 0 R /Count 1 >>".to_vec()),
        (7, 0, b"<< /Title (Summary) /Parent 6 0 R /Dest [3 0 R /Fit] >>".to_vec()),
        (8, 0, stream_body("", c.as_bytes())),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(headings(&md).is_empty(), "a column head was promoted: {md:?}");
}

#[test]
fn test_the_outline_is_ignored_on_a_tagged_page() {
    let content = "BT /F2 9 Tf\n\
        /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Overview) Tj EMC\n\
        /P <</MCID 1>> BDC 1 0 0 1 72 688 Tm (the text of the page goes on under it for a line) Tj EMC\n\
        ET\n";
    let pdf = build_pdf_from_objects(&[
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R /Outlines 9 0 R >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F2 5 0 R >> >> /Contents 4 0 R /StructParents 0 >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (6, 0, b"<< /Type /StructTreeRoot /K [7 0 R 8 0 R] >>".to_vec()),
        (7, 0, b"<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [0] >>".to_vec()),
        (8, 0, b"<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [1] >>".to_vec()),
        (9, 0, b"<< /Type /Outlines /First 10 0 R /Last 10 0 R /Count 1 >>".to_vec()),
        (
            10,
            0,
            b"<< /Title (Overview) /Parent 9 0 R /Dest [3 0 R /Fit] >>".to_vec(),
        ),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(headings(&md).is_empty(), "the outline overrode the tags: {md:?}");
}
