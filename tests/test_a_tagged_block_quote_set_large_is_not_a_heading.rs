//! A pull quote the structure tree tags as a block quotation is a quotation,
//! however large it is set: no markdown or HTML heading is made of it, and
//! the page's tagged heading stays one.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// A tagged heading, a body paragraph in 10 pt, a block quotation set in
/// 22 pt, then body text again.
fn page_with_a_large_block_quote() -> Vec<u8> {
    build(&Doc {
        content: "BT\n\
            /H1 <</MCID 0>> BDC /F1 24 Tf 1 0 0 1 72 740 Tm (A page title) Tj EMC\n\
            /P <</MCID 1>> BDC /F1 10 Tf 1 0 0 1 72 700 Tm (The first paragraph of the body text.) Tj EMC\n\
            /P <</MCID 2>> BDC /F1 22 Tf 1 0 0 1 90 660 Tm (The ferry kept the old names) Tj EMC\n\
            /P <</MCID 3>> BDC /F1 10 Tf 1 0 0 1 72 620 Tm (The last paragraph of the body text.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 13 0 R 10 0 R 12 0 R] >>"
                    .into(),
            ),
            (9, "<< /Type /StructElem /S /H1 /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (13, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 >>".into()),
            (10, "<< /Type /StructElem /S /BlockQuote /P 8 0 R /K [11 0 R] >>".into()),
            (11, "<< /Type /StructElem /S /P /P 10 0 R /Pg 3 0 R /K 2 >>".into()),
            (12, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 3 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_tagged_block_quote_set_large_is_no_markdown_heading() {
    let doc = PdfDocument::from_bytes(page_with_a_large_block_quote()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("The ferry kept the old names"), "{md:?}");
    assert!(
        !md.lines()
            .any(|l| l.trim_start_matches(['>', ' ']).starts_with('#') && l.contains("ferry kept")),
        "a block quotation is not a heading: {md:?}"
    );
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("A page title")),
        "{md:?}"
    );
}

#[test]
fn test_a_tagged_block_quote_set_large_is_no_html_heading() {
    let doc = PdfDocument::from_bytes(page_with_a_large_block_quote()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    let open = html.find("<blockquote>").expect("blockquote element");
    let close = html.find("</blockquote>").expect("closed");
    let inner = &html[open..close];
    assert!(inner.contains("The ferry kept the old names"), "{html:?}");
    assert!(!inner.contains("<h"), "a block quotation is not a heading: {html:?}");
}

/// A heading the structure tree tags, worded as a quotation and set in from
/// the body between two paragraphs, is a heading in markdown and HTML
/// alike: the tree's heading is not taken for a pull quote.
fn page_with_a_tagged_quoted_heading() -> Vec<u8> {
    build(&Doc {
        content: "BT\n\
            /P <</MCID 0>> BDC /F1 10 Tf 1 0 0 1 72 700 Tm (The first paragraph of the body text.) Tj EMC\n\
            /H2 <</MCID 1>> BDC /F1 16 Tf 1 0 0 1 90 680 Tm (\"The ferry kept the old names\") Tj EMC\n\
            /P <</MCID 2>> BDC /F1 10 Tf 1 0 0 1 72 658 Tm (The last paragraph of the body text.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (10, "<< /Type /StructElem /S /H2 /P 8 0 R /Pg 3 0 R /K 1 >>".into()),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_tagged_quoted_heading_is_a_heading_in_markdown_and_html() {
    let doc = PdfDocument::from_bytes(page_with_a_tagged_quoted_heading()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(
        md.lines()
            .any(|l| l.starts_with("## ") && l.contains("ferry kept")),
        "{md:?}"
    );
    assert!(html.contains("<h2>") && html.contains("ferry kept"), "{html:?}");
    let h2 = html.find("<h2>").unwrap();
    assert!(
        html[h2..].find("ferry kept").unwrap() < html[h2..].find("</h2>").unwrap(),
        "{html:?}"
    );
}
