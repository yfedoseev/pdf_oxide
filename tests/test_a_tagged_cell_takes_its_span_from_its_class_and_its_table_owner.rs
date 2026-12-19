//! A tagged table cell takes its span from every attribute the structure
//! tree gives it for the Table owner: from an attribute class named in its
//! `/C` entry, and only from attribute objects whose owner is Table. A cell
//! whose rows continue on the next page spans, on this page, only the rows
//! this page holds.
//!
//! Page (classes): a tagged table of a heading cell over two rows of two
//! cells; the heading's `/C /wide` names a class that the root's
//! `/ClassMap` maps to `<< /O /Table /ColSpan 2 >>`. Expected: the HTML
//! writes the heading with `colspan="2"`.
//!
//! Page (owners): the same table, the heading's `/A` an array of
//! `<< /O /Table /ColSpan 2 >>` and then `<< /O /Layout /ColSpan 3 >>`.
//! Expected: `colspan="2"`; the Layout object owns no table span.
//!
//! Two pages (rows across a page break): a tagged table whose first cell
//! has `/RowSpan 3`; two of its rows are on page one, the third on page
//! two. Expected: the HTML of page one writes no rowspan above 2.
//!
//! ISO 32000-1:2008 §14.7.5.1 (each attribute object has an owner, `/O`),
//! §14.7.5.2 (classes in `/C`, resolved through the root's `/ClassMap`, are
//! attached to the element along with `/A`), §14.8.5.7, Table 349
//! (`ColSpan`, `RowSpan`, owner Table).

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const FONT: &str =
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";

/// One tagged page: a heading cell (`heading_entries` added to its
/// dictionary) over two rows of two cells. `root_entries` are added to the
/// structure tree root.
fn one_tagged_page(root_entries: &str, heading_entries: &str) -> Vec<u8> {
    let content = "\
        /TD <</MCID 0>> BDC BT /F1 10 Tf 1 0 0 1 72 700 Tm (Combined heading) Tj ET EMC\n\
        /TD <</MCID 1>> BDC BT /F1 10 Tf 1 0 0 1 72 680 Tm (North) Tj ET EMC\n\
        /TD <</MCID 2>> BDC BT /F1 10 Tf 1 0 0 1 200 680 Tm (120) Tj ET EMC\n\
        /TD <</MCID 3>> BDC BT /F1 10 Tf 1 0 0 1 72 660 Tm (South) Tj ET EMC\n\
        /TD <</MCID 4>> BDC BT /F1 10 Tf 1 0 0 1 200 660 Tm (90) Tj ET EMC\n";
    let mut buf = Vec::new();
    let mut off = vec![0usize; 16];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /StructParents 0 >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(&mut buf, &mut off, 5, FONT);
    obj(
        &mut buf,
        &mut off,
        6,
        &format!("<< /Type /StructTreeRoot /K [7 0 R] {root_entries} >>"),
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /StructElem /S /Table /P 6 0 R /K [8 0 R 9 0 R 10 0 R] >>",
    );
    obj(&mut buf, &mut off, 8, "<< /Type /StructElem /S /TR /P 7 0 R /K [11 0 R] >>");
    obj(
        &mut buf,
        &mut off,
        9,
        "<< /Type /StructElem /S /TR /P 7 0 R /K [12 0 R 13 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        10,
        "<< /Type /StructElem /S /TR /P 7 0 R /K [14 0 R 15 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        11,
        &format!("<< /Type /StructElem /S /TD /P 8 0 R /Pg 3 0 R /K 0 {heading_entries} >>"),
    );
    for k in 0..4usize {
        let tr = 9 + k / 2;
        obj(
            &mut buf,
            &mut off,
            12 + k,
            &format!("<< /Type /StructElem /S /TD /P {tr} 0 R /Pg 3 0 R /K {} >>", k + 1),
        );
    }
    write_xref(&mut buf, &off);
    buf
}

/// Two tagged pages: a table whose first cell spans three rows, two rows
/// on page one and the third on page two.
fn rows_across_a_page_break() -> Vec<u8> {
    let first = "\
        /TD <</MCID 0>> BDC BT /F1 10 Tf 1 0 0 1 72 690 Tm (Shared) Tj ET EMC\n\
        /TD <</MCID 1>> BDC BT /F1 10 Tf 1 0 0 1 200 700 Tm (Item one) Tj ET EMC\n\
        /TD <</MCID 2>> BDC BT /F1 10 Tf 1 0 0 1 200 680 Tm (Item two) Tj ET EMC\n";
    let second = "/TD <</MCID 0>> BDC BT /F1 10 Tf 1 0 0 1 200 700 Tm (Item three) Tj ET EMC\n";
    let page = |contents: usize, parents: usize| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 7 0 R >> >> /Contents {contents} 0 R \
             /StructParents {parents} >>"
        )
    };
    let mut buf = Vec::new();
    let mut off = vec![0usize; 17];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 8 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>");
    obj(&mut buf, &mut off, 3, &page(5, 0));
    obj(&mut buf, &mut off, 4, &page(6, 1));
    stream(&mut buf, &mut off, 5, first.as_bytes());
    stream(&mut buf, &mut off, 6, second.as_bytes());
    obj(&mut buf, &mut off, 7, FONT);
    obj(&mut buf, &mut off, 8, "<< /Type /StructTreeRoot /K [9 0 R] >>");
    obj(
        &mut buf,
        &mut off,
        9,
        "<< /Type /StructElem /S /Table /P 8 0 R /K [10 0 R 11 0 R 12 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        10,
        "<< /Type /StructElem /S /TR /P 9 0 R /K [13 0 R 14 0 R] >>",
    );
    obj(&mut buf, &mut off, 11, "<< /Type /StructElem /S /TR /P 9 0 R /K [15 0 R] >>");
    obj(&mut buf, &mut off, 12, "<< /Type /StructElem /S /TR /P 9 0 R /K [16 0 R] >>");
    obj(
        &mut buf,
        &mut off,
        13,
        "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 0 /A << /O /Table /RowSpan 3 >> >>",
    );
    obj(
        &mut buf,
        &mut off,
        14,
        "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 1 >>",
    );
    obj(
        &mut buf,
        &mut off,
        15,
        "<< /Type /StructElem /S /TD /P 11 0 R /Pg 3 0 R /K 2 >>",
    );
    obj(
        &mut buf,
        &mut off,
        16,
        "<< /Type /StructElem /S /TD /P 12 0 R /Pg 4 0 R /K 0 >>",
    );
    write_xref(&mut buf, &off);
    buf
}

/// Every `rowspan="N"` value in `html`.
fn rowspans(html: &str) -> Vec<u32> {
    html.split("rowspan=\"")
        .skip(1)
        .filter_map(|rest| rest.split('"').next()?.parse().ok())
        .collect()
}

#[test]
fn test_a_cell_takes_its_column_span_from_its_attribute_class() {
    let pdf = one_tagged_page("/ClassMap << /wide << /O /Table /ColSpan 2 >> >>", "/C /wide");
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let html = doc.to_html(0, &Default::default()).unwrap();
    assert!(html.contains("Combined heading"), "html: {html}");
    assert!(html.contains("colspan=\"2\""), "the class's ColSpan is read: {html}");
}

#[test]
fn test_a_cell_takes_its_column_span_only_from_the_table_owner() {
    let pdf = one_tagged_page("", "/A [<< /O /Table /ColSpan 2 >> << /O /Layout /ColSpan 3 >>]");
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let html = doc.to_html(0, &Default::default()).unwrap();
    assert!(html.contains("colspan=\"2\""), "the Table owner's ColSpan: {html}");
    assert!(!html.contains("colspan=\"3\""), "a Layout key is no table span: {html}");
}

#[test]
fn test_a_cell_spans_only_the_rows_its_page_holds() {
    let doc = PdfDocument::from_bytes(rows_across_a_page_break()).unwrap();
    let html = doc.to_html(0, &Default::default()).unwrap();
    assert!(html.contains("Shared"), "html: {html}");
    let spans = rowspans(&html);
    assert!(
        spans.iter().all(|&n| n <= 2),
        "page one holds two of the rows: rowspans {spans:?}: {html}"
    );
}

#[test]
fn test_a_class_named_over_and_over_is_applied_once() {
    // The same class named a hundred thousand times, and a class of many
    // attribute objects: the cell still reads its span, and the tree is
    // read in time.
    let names = "/wide ".repeat(100_000);
    let objects = "<< /O /Layout /Placement /Block >> ".repeat(10_000);
    let pdf = one_tagged_page(
        &format!("/ClassMap << /wide [<< /O /Table /ColSpan 2 >> {objects}] >>"),
        &format!("/C [{names}]"),
    );
    let started = common::cost::thread_cpu();
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let html = doc.to_html(0, &Default::default()).unwrap();
    assert!(html.contains("colspan=\"2\""), "the class's ColSpan is read: {html}");
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(30),
        "{:?}",
        common::cost::thread_cpu().saturating_sub(started)
    );
}
