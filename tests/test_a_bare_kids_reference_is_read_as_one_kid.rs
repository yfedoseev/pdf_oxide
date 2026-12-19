//! A page tree node whose `/Kids` is one bare reference, not an array, is
//! read as having that one kid.
//!
//! ISO 32000-1:2008 §7.7.3.2 Table 29 makes `/Kids` an array. A damaged file
//! that lost the array's `[` (`/Kids 3 0 R]`) still names its one page, and
//! pdfium follows it; the page lookup failed with `Page index 0 not found by
//! scanning`, so a document v0.3.78 rendered could not be opened at all.
//!
//! The fixture is built in code. Its page also has no `/Type`, as the
//! damaged file's garbled key left it, so the page scan cannot find it by
//! its type either: only the tree leads to it.

use pdf_oxide::PdfDocument;

fn bare_kids_tree() -> Vec<u8> {
    let content = b"0 0 1 rg 10 10 50 50 re f\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids 3 0 R /Count 1 >>".to_string(),
        "<< /Parent 2 0 R >>".to_string(),
        format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            content.len(),
            std::str::from_utf8(content).unwrap()
        ),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_a_bare_kids_reference_is_read_as_one_kid() {
    let doc = PdfDocument::from_bytes(bare_kids_tree()).expect("open");
    assert_eq!(doc.page_count().expect("count"), 1);
    let page = doc.get_page(0).expect("the one kid is the page");
    assert!(
        page.as_dict().and_then(|d| d.get("Parent")).is_some(),
        "the page dictionary is the kid's"
    );
    doc.extract_text(0).expect("the page extracts");
}
