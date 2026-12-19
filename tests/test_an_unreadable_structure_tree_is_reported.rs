//! A structure tree that cannot be read is reported, not silently taken for
//! no structure tree: the document then reads in page order instead of its
//! structure order, and the caller is told why.

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

fn marked_page_with_root(root: &str) -> Vec<u8> {
    let content = "/P <</MCID 0>> BDC BT /F1 12 Tf 72 700 Td (Body text) Tj ET EMC";
    let objects = [
        format!(
            "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot {root} >>"
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "42".to_string(),
    ];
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
fn test_a_structure_tree_root_that_is_not_a_dictionary_is_reported() {
    // The catalog names object 6, which is the number 42.
    let doc = PdfDocument::from_bytes(marked_page_with_root("6 0 R")).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Body text"), "{text}");
    let warnings = doc.structured_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.category == WarningCategory::SpecViolation
                && w.message.contains("structure tree")),
        "{warnings:?}"
    );
}
