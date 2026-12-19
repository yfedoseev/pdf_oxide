//! A catalog's `/Version` supersedes the header's when it is later.
//!
//! ISO 32000-1 Table 28: the catalog's `/Version` names the version the
//! document conforms to "if later than the version specified in the file's
//! header" — an incremental update that uses newer features raises the
//! version here, since the header cannot change. `version()` read the header
//! only.

use pdf_oxide::PdfDocument;

fn with_catalog_version(version: &str) -> Vec<u8> {
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R {version} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_later_catalog_version_is_the_documents() {
    let doc = PdfDocument::from_bytes(with_catalog_version("/Version /1.7")).unwrap();
    assert_eq!(doc.version(), (1, 7));
}

#[test]
fn test_an_earlier_catalog_version_leaves_the_header() {
    let doc = PdfDocument::from_bytes(with_catalog_version("/Version /1.3")).unwrap();
    assert_eq!(doc.version(), (1, 4));
    let doc = PdfDocument::from_bytes(with_catalog_version("")).unwrap();
    assert_eq!(doc.version(), (1, 4));
}
