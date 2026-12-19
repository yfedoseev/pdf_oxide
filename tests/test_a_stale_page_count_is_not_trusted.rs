//! A page tree whose root `/Count` disagrees with its kids reports the pages
//! it holds.
//!
//! ISO 32000-1:2008 §7.7.3.2, Table 29: a node's `/Count` is the number of
//! page objects below it. `page_count()` returned the root's `/Count` once it
//! passed a range check, so a stale count (a hand-edited file, a producer's
//! slip) gave a page that does not exist.
//!
//! The file: two pages under a root `/Pages` that says `/Count 3`.

use pdf_oxide::PdfDocument;

#[test]
fn test_a_stale_page_count_is_not_trusted() {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Count 3 /Kids [3 0 R 4 0 R] >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        off.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for o in &off {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    assert_eq!(doc.page_count().unwrap(), 2);
}
