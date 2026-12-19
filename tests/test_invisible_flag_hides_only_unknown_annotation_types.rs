//! The Invisible flag hides only annotations of a type the reader does not
//! know; text extraction follows the same rule as the renderer.
//!
//! ISO 32000-1 §12.5.3, Table 165: Invisible (bit 1) applies "if the
//! annotation does not belong to one of the standard annotation types and
//! no annotation handler is available"; Hidden (bit 2) always hides it. The
//! renderer applied this, but text extraction dropped every annotation with
//! bit 1 set, so a widget or text box the page shows was missing from the
//! extracted text.

use pdf_oxide::PdfDocument;

/// One page with a text widget (value `Jane`) and a FreeText (`Boxed note`)
/// carrying `/F widget_flags` and `/F note_flags`.
fn pdf(widget_flags: u32, note_flags: u32) -> Vec<u8> {
    let ap = "BT /Helv 10 Tf 2 5 Td (Jane) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] \
         /DR << /Font << /Helv 7 0 R >> >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Annots [4 0 R 5 0 R] >>".to_string(),
        format!(
            "<< /FT /Tx /T (name) /V (Jane) /F {widget_flags} /Type /Annot /Subtype /Widget \
             /Rect [10 10 100 30] /P 3 0 R /DA (/Helv 10 Tf 0 g) /AP << /N 6 0 R >> >>"
        ),
        format!(
            "<< /Type /Annot /Subtype /FreeText /F {note_flags} /Rect [10 100 200 130] \
             /Contents (Boxed note) /DA (/Helv 10 Tf 0 g) >>"
        ),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 90 20] \
             /Resources << /Font << /Helv 7 0 R >> >> /Length {} >>\nstream\n{ap}\nendstream",
            ap.len()
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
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

fn text(widget_flags: u32, note_flags: u32) -> String {
    PdfDocument::from_bytes(pdf(widget_flags, note_flags))
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_invisible_standard_annotations_are_extracted() {
    // Invisible | Print on both: standard types, so both are shown.
    let t = text(5, 5);
    assert!(t.contains("Jane"), "{t:?}");
    assert!(t.contains("Boxed note"), "{t:?}");
}

#[test]
fn test_hidden_annotations_are_not_extracted() {
    let t = text(2, 2);
    assert!(!t.contains("Jane"), "{t:?}");
    assert!(!t.contains("Boxed note"), "{t:?}");
}

/// **The control.** Unflagged annotations are extracted.
#[test]
fn test_unflagged_annotations_are_extracted() {
    let t = text(4, 4);
    assert!(t.contains("Jane") && t.contains("Boxed note"), "{t:?}");
}
