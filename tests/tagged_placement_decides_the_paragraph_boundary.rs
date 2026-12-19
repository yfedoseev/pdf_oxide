//! `Placement` (ISO 32000-1:2008 §14.8.5.4.2, Table 343) says how an element
//! sits in its parent's layout. An inline-level element whose `Placement` is not
//! `Inline` "shall be treated as" a block-level one, so it starts a block of
//! its own even on the previous text's baseline; an `Inline` element that wraps
//! onto a new line stays in its paragraph. Markdown and HTML follow it; plain
//! text keeps the page's lines (it has no paragraph markup, and the two runs
//! share one visual line).

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// A paragraph whose second run is a `Span` declared `/Placement /Block`, drawn
/// on the paragraph's baseline right after it.
fn block_span_on_the_same_line() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (First paragraph text.) Tj EMC\n\
            /Span <</MCID 1>> BDC 1 0 0 1 200 700 Tm (A block of its own.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [0 10 0 R] >>".into()),
            (
                10,
                "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /K 1 \
                 /A << /O /Layout /Placement /Block >> >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

/// A paragraph whose inline `Span` continues the sentence on the next line.
fn inline_span_on_a_new_line() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (This sentence runs on and) Tj EMC\n\
            /Span <</MCID 1>> BDC 1 0 0 1 72 640 Tm (wraps onto the next line.) Tj EMC\n\
            /P <</MCID 2>> BDC 1 0 0 1 72 560 Tm (A second paragraph.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 11 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [0 10 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /K 1 >>".into()),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 >>".into()),
        ],
        ..Doc::default()
    })
}

fn opts() -> ConversionOptions {
    ConversionOptions::default()
}

#[test]
fn test_a_span_placed_as_a_block_starts_a_paragraph_on_the_same_line() {
    let doc = PdfDocument::from_bytes(block_span_on_the_same_line()).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(
        html.contains("<p>First paragraph text.</p>")
            && html.contains("<p>A block of its own.</p>"),
        "{html}"
    );
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("First paragraph text.\n\nA block of its own."), "{md:?}");
}

#[test]
fn test_an_inline_span_that_wraps_stays_in_its_paragraph() {
    let doc = PdfDocument::from_bytes(inline_span_on_a_new_line()).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(
        html.contains("<p>This sentence runs on and wraps onto the next line.</p>"),
        "{html}"
    );
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("This sentence runs on and wraps onto the next line."), "{md:?}");
}
