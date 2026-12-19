//! A page-tree kid that does not resolve holds its slot; no other page fills
//! it.
//!
//! `/Count` numbers every leaf under a node (ISO 32000-1 §7.7.3.2), and a
//! kid that refers to an object the file does not have is still one of them.
//! The walker skipped it without advancing, so the pages after it moved up one
//! index, and the index at the end, found in no slot, fell to the object
//! scan, which returned a page already served: two indices, one page.

use pdf_oxide::PdfDocument;

/// Root `/Kids [3 0 R 99 0 R 4 0 R] /Count 3`: object 99 does not exist.
fn tree_with_a_dangling_kid() -> Vec<u8> {
    let page = |text: &str, contents: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contents} 0 R \
             /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >> % {text}"
        )
    };
    let stream = |text: &str| {
        let content = format!("BT /F1 12 Tf 72 700 Td ({text}) Tj ET");
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 99 0 R 4 0 R] /Count 3 >>".to_string(),
        page("Alpha", 5),
        page("Beta", 6),
        stream("Alpha page"),
        stream("Beta page"),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_the_slot_of_a_missing_page_is_not_filled_by_another() {
    let doc = PdfDocument::from_bytes(tree_with_a_dangling_kid()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 3);
    assert!(doc.extract_text(0).unwrap().contains("Alpha"));
    // The missing page is not another page.
    let missing = doc.extract_text(1).unwrap_or_default();
    assert!(
        !missing.contains("Alpha") && !missing.contains("Beta"),
        "slot 1 served another page: {missing:?}"
    );
    // The page after it keeps its index.
    let third = doc.extract_text(2).expect("page 2");
    assert!(third.contains("Beta"), "page 2 is {third:?}");
}
