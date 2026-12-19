//! `get_annotations` returns an annotation written inline in `/Annots`.
//!
//! Table 30 asks `/Annots` for references, but producers write annotation
//! dictionaries inline and viewers show them. The text and markdown paths read
//! them since the widget fix; `get_annotations` still skipped everything that
//! was not a reference, so such a link or note was missing from the list.

use pdf_oxide::PdfDocument;

fn page_with_inline_link() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [<< /Type /Annot \
         /Subtype /Link /Rect [72 700 200 720] /A << /S /URI /URI (https://example.com) >> >>] >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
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
fn test_an_inline_link_is_listed() {
    let doc = PdfDocument::from_bytes(page_with_inline_link()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 1, "the inline link is missing");
    assert_eq!(annots[0].subtype.as_deref(), Some("Link"));
}
