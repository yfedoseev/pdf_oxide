//! A dash that opens a second paragraph inside one list item's body is text of
//! that item, not the marker of another item.
//!
//! An item's `LBody` may hold several paragraphs. Only the first run of the
//! item is its marker (ISO 32000-1:2008 Table 336); a later paragraph that
//! happens to begin with a dash belongs to the same `LI`.

mod tagged_pdf_support;

use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// One list of two items; the first item's body holds a second paragraph that
/// opens with a dash run of its own, drawn apart from the text after it.
fn page() -> Vec<u8> {
    let content = "BT /F1 11 Tf\n\
        /P <</MCID 0>> BDC 1 0 0 1 90 700 Tm (First item opening text) Tj EMC\n\
        /P <</MCID 1>> BDC 1 0 0 1 90 684 Tm (-) Tj 1 0 0 1 108 684 Tm (aside note of the first item) Tj EMC\n\
        /P <</MCID 2>> BDC 1 0 0 1 90 668 Tm (Second item text) Tj EMC\n\
        ET\n";
    let objects = vec![
        (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".to_string()),
        (9, "<< /Type /StructElem /S /L /P 8 0 R /K [10 0 R 14 0 R] >>".to_string()),
        (10, "<< /Type /StructElem /S /LI /P 9 0 R /K [11 0 R] >>".to_string()),
        (11, "<< /Type /StructElem /S /LBody /P 10 0 R /K [12 0 R 13 0 R] >>".to_string()),
        (12, "<< /Type /StructElem /S /P /P 11 0 R /Pg 3 0 R /K 0 >>".to_string()),
        (13, "<< /Type /StructElem /S /P /P 11 0 R /Pg 3 0 R /K 1 >>".to_string()),
        (14, "<< /Type /StructElem /S /LI /P 9 0 R /K [15 0 R] >>".to_string()),
        (15, "<< /Type /StructElem /S /LBody /P 14 0 R /Pg 3 0 R /K 2 >>".to_string()),
    ];
    build(&Doc {
        content,
        root: "/K [8 0 R]",
        objects,
        ..Doc::default()
    })
}

#[test]
fn test_a_second_paragraph_of_an_item_body_opening_with_a_dash_is_no_new_item() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &Default::default()).unwrap();
    assert_eq!(html.matches("<li>").count(), 2, "two items, not three: {html}");
    let first_item = html.split("</li>").next().unwrap_or("");
    assert!(
        first_item.contains("aside note of the first item"),
        "the second paragraph left its item: {html}"
    );
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(md.contains("aside note of the first item"), "the paragraph was lost: {md}");
    assert!(md.contains("Second item text"), "the next item was lost: {md}");
    let at = |needle: &str| md.find(needle).unwrap_or(usize::MAX);
    assert!(
        at("First item opening text") < at("aside note of the first item")
            && at("aside note of the first item") < at("Second item text"),
        "the paragraphs left their order: {md}"
    );
    assert_eq!(
        md.lines().filter(|l| l.starts_with("- ")).count(),
        2,
        "two bullets, not three: {md}"
    );
}
