//! An intermediate `/Pages` node holding one page is not itself a page.
//!
//! ISO 32000-1:2008 §7.7.3.2, Table 29: a page tree node's `/Count` is the
//! number of leaf pages below it, and its `/Kids` may hold page tree nodes as
//! well as pages. The page list took a node whose `/Count` equals its kid
//! count as a list of leaves, so a kid that is a `/Pages` node of one page
//! was listed as the page, and a destination naming the real page resolved
//! to none.
//!
//! The file: root `/Pages` with `/Count 1 /Kids [3 0 R]`, object 3 a `/Pages`
//! node with `/Count 1 /Kids [4 0 R]`, object 4 the page, and an outline item
//! whose destination is `[4 0 R /Fit]`.

use pdf_oxide::outline::Destination;
use pdf_oxide::PdfDocument;

fn file() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Outlines 5 0 R >>",
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        "<< /Type /Pages /Parent 2 0 R /Count 1 /Kids [4 0 R] >>",
        "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 612 792] >>",
        "<< /Type /Outlines /First 6 0 R /Last 6 0 R /Count 1 >>",
        "<< /Title (Only page) /Parent 5 0 R /Dest [4 0 R /Fit] >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        off.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &off {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_an_intermediate_pages_node_with_one_page_is_not_a_page() {
    let doc = PdfDocument::from_bytes(file()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
    let outline = doc.get_outline().unwrap().expect("an outline");
    assert!(
        matches!(outline[0].dest, Some(Destination::PageIndex(0))),
        "the destination is page 0: {:?}",
        outline[0].dest
    );
}
