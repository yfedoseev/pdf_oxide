//! `DocumentEditor::get_page_images` lists the images a page paints, at
//! the matrix they are painted under, and does not list a form XObject as an
//! image (ISO 32000-1 §8.8 for forms, §8.9 for images).
//!
//! The editor kept its own copy of the content walk, which took every `Do` for
//! an image and never entered a form.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A page that paints image `/Im0` at 50 x 40 from (10, 20), then a form
/// `/Fm0` under a translation of (100, 100). The form paints image `/Im0`
/// of its own resources at 20 x 20 from (5, 5), under its own `/Matrix`
/// of a translation of (1, 2).
fn pdf() -> Vec<u8> {
    let page_content = "q 50 0 0 40 10 20 cm /Im0 Do Q q 1 0 0 1 100 100 cm /Fm0 Do Q";
    let form_content = "q 20 0 0 20 5 5 cm /Im1 Do Q";
    let image = |len_hint: usize| {
        format!(
            "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
             /BitsPerComponent 8 /Length {len_hint} >>\nstream\n\u{1}\nendstream"
        )
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
         /Resources << /XObject << /Im0 5 0 R /Fm0 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{page_content}\nendstream", page_content.len()),
        image(1),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Matrix [1 0 0 1 1 2] \
             /Resources << /XObject << /Im1 5 0 R >> >> /Length {} >>\n\
             stream\n{form_content}\nendstream",
            form_content.len()
        ),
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

fn editor() -> DocumentEditor {
    DocumentEditor::from_document(PdfDocument::from_bytes(pdf()).unwrap()).unwrap()
}

#[test]
fn test_a_form_is_not_listed_as_an_image_and_its_image_is() {
    let images = editor().get_page_images(0).unwrap();
    // The page's own image, then the one inside the form: two images, not
    // three, and the form's 1 x 1 unit square is not among them.
    assert_eq!(images.len(), 2, "{images:?}");
    assert_eq!(images[0].name, "Im0");
    assert_eq!(images[0].bounds, [10.0, 20.0, 50.0, 40.0]);
    // The form's image sits at (5, 5) in the form, which its /Matrix moves
    // by (1, 2) and the page's translation by (100, 100).
    assert_eq!(images[1].name, "Fm0");
    assert_eq!(images[1].bounds, [106.0, 107.0, 20.0, 20.0]);
}
