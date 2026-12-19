//! An incremental update's trailer always names the catalog.
//!
//! ISO 32000-1 Table 15 requires `/Root` in every trailer, and an update's
//! trailer carries it from the previous one (§7.5.6). A source whose trailer
//! lacks `/Root` has it recovered on open, and the update names it.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};

/// A one-page document whose trailer carries `root` (empty: no `/Root`).
fn with_trailer_root(root: &str) -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Rootless) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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
        format!("trailer\n<< /Size {n} {root} >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn assert_update_names_the_catalog(source: Vec<u8>) {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.pdf");
    std::fs::write(&input, source).unwrap();
    let mut editor = DocumentEditor::open(&input).expect("the source opens");
    editor.set_title("Updated");
    let output = dir.path().join("out.pdf");
    // Refusing is right; so is an update whose trailer names the catalog.
    if editor
        .save_with_options(&output, SaveOptions::incremental())
        .is_ok()
    {
        let saved = String::from_utf8_lossy(&std::fs::read(&output).unwrap()).into_owned();
        let update_trailer = &saved[saved.rfind("trailer").expect("trailer")..];
        assert!(
            update_trailer.contains("/Root"),
            "the update's trailer has no /Root:\n{update_trailer}"
        );
    }
}

#[test]
fn test_update_of_a_source_without_root_names_the_catalog_or_is_refused() {
    assert_update_names_the_catalog(with_trailer_root(""));
}
