//! A page tree nested fifty-odd levels deep still counts its page.
//!
//! This pins the count for deep trees; it does not fail at the old scan limit of
//! 50 because the count recovers the page by another route when the root's
//! `/Count` is wrong. Hand-built: a chain of `/Pages` nodes, each holding the next
//! as its only kid, ending in one page; the root claims two pages and its kid one.

use pdf_oxide::PdfDocument;

fn nested_page_tree(levels: usize) -> Vec<u8> {
    // Objects: 1 catalog, 2..=levels+1 the chain of /Pages nodes, levels+2 the page.
    let page = levels + 2;
    let mut objects: Vec<String> = vec!["<< /Type /Catalog /Pages 2 0 R >>".to_string()];
    for level in 0..levels {
        let this = 2 + level;
        let kid = this + 1;
        let parent = if level == 0 {
            String::new()
        } else {
            format!("/Parent {} 0 R ", this - 1)
        };
        // The root's /Count disagrees with its kid's, which sends the count to a walk.
        let count = if level == 0 { 2 } else { 1 };
        objects.push(format!("<< /Type /Pages {parent}/Kids [{kid} 0 R] /Count {count} >>"));
    }
    objects.push(format!("<< /Type /Page /Parent {} 0 R /MediaBox [0 0 100 100] >>", page - 1));
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
fn test_a_page_tree_nested_fifty_five_levels_deep_counts_its_page() {
    let doc = PdfDocument::from_bytes(nested_page_tree(55)).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
}

#[test]
fn test_a_page_tree_nested_beyond_the_limit_does_not_hang_or_panic() {
    let doc = PdfDocument::from_bytes(nested_page_tree(200)).unwrap();
    // The walk stops at its limit; what matters is that it returns.
    let _ = doc.page_count();
}
