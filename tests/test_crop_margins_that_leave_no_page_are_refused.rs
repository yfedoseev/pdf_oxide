//! Crop margins that leave nothing of the page are refused.
//!
//! Cropping by margins takes each margin off its side of the media box.
//! Margins wider than the page crossed over — `5000` on each side of a Letter
//! page gave `/CropBox [5000 5000 -4388 -4208]` — and the box was written, a
//! crop that leaves no visible area. §7.9.5 lets a rectangle's corners come in
//! either order, so the fault is not the order but that the margins meet: the
//! request is refused, naming the page.

use pdf_oxide::editor::DocumentEditor;

fn one_page() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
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
fn test_margins_wider_than_the_page_are_refused() {
    let mut editor = DocumentEditor::from_bytes(one_page()).unwrap();
    assert!(editor.crop_margins(5000.0, 5000.0, 5000.0, 5000.0).is_err());
    // Exactly meeting margins leave a zero-width box: refused too.
    assert!(editor.crop_margins(306.0, 306.0, 0.0, 0.0).is_err());
}

/// **The control.** Ordinary margins crop as before.
#[test]
fn test_ordinary_margins_crop() {
    let mut editor = DocumentEditor::from_bytes(one_page()).unwrap();
    editor
        .crop_margins(36.0, 36.0, 36.0, 36.0)
        .expect("ordinary margins");
}
