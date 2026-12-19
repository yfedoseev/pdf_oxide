//! A 3D markup annotation is shown only while its 3D view is current.
//!
//! ISO 32000-1 §13.6.6, Table 313: a markup annotation whose `/ExData` is a
//! `/Markup3D` external data dictionary belongs to the 3D annotation `/3DA`
//! and the view `/3DV`, and "shall only be printed and displayed when the
//! specified view is the current view of its parent 3D annotation". A page
//! render shows the 3D annotation inactive (§13.6.2: the default activation
//! is explicit), so no view is current and the markup is not drawn. It was
//! painted like any other annotation, and its `/ExData` was not read.
#![cfg(feature = "rendering")]

use pdf_oxide::object::ObjectRef;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page with a 3D annotation (object 5) and a FreeText (object 7) whose
/// appearance fills its rectangle black and whose `/ExData` is `ex_data`.
fn page(ex_data: &str) -> Vec<u8> {
    let ap = "0 0 0 rg 0 0 40 40 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Annots [5 0 R 7 0 R] >>"
            .to_string(),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
        "<< /Type /Annot /Subtype /3D /Rect [100 100 190 190] /NM (model) /3DD 6 0 R >>"
            .to_string(),
        "<< /Type /3D /Subtype /U3D /VA [9 0 R] /Length 3 >>\nstream\nU3D\nendstream".to_string(),
        format!(
            "<< /Type /Annot /Subtype /FreeText /Rect [20 20 60 60] /DA (/Helv 10 Tf) /Contents (Boxed remark) \
             /AP << /N 8 0 R >> {ex_data} >>"
        ),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 40 40] /Length {} >>\nstream\n{ap}\nendstream",
            ap.len()
        ),
        "<< /Type /3DView /XN (Front) /IN (v0) >>".to_string(),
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

/// Whether the FreeText's rectangle is painted.
fn markup_painted(pdf: Vec<u8>) -> bool {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let (x, y) = (40usize, 40usize);
    img.data[((h - 1 - y) * w + x) * 4] < 128
}

const MARKUP_3D: &str = "/ExData << /Type /ExData /Subtype /Markup3D /3DA 5 0 R /3DV 9 0 R >>";

#[test]
fn test_markup_3d_is_not_drawn_while_the_3d_annotation_is_inactive() {
    assert!(!markup_painted(page(MARKUP_3D)));
}

#[test]
fn test_markup_3d_naming_its_annotation_is_not_drawn() {
    let by_name = "/ExData << /Type /ExData /Subtype /Markup3D /3DA (model) /3DV 9 0 R >>";
    assert!(!markup_painted(page(by_name)));
}

/// **The control.** The same FreeText without `/ExData` is drawn.
#[test]
fn test_markup_without_ex_data_is_drawn() {
    assert!(markup_painted(page("")));
}

/// Text extraction agrees with the render: the hidden markup's text is not
/// page text, while the control's is.
#[test]
fn test_markup_3d_text_is_not_extracted() {
    let text = |pdf| {
        PdfDocument::from_bytes(pdf)
            .unwrap()
            .extract_text(0)
            .unwrap()
    };
    assert!(!text(page(MARKUP_3D)).contains("Boxed remark"));
    assert!(text(page("")).contains("Boxed remark"));
}

#[test]
fn test_markup_3d_is_reported_with_its_annotation_and_view() {
    let doc = PdfDocument::from_bytes(page(MARKUP_3D)).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    let free_text = annots
        .iter()
        .find(|a| a.subtype.as_deref() == Some("FreeText"))
        .unwrap();
    let m = free_text.markup_3d.as_ref().expect("markup 3D");
    assert_eq!(m.annotation, Some(ObjectRef { id: 5, gen: 0 }));
    assert_eq!(m.annotation_name, None);
    assert_eq!(m.view, Some(ObjectRef { id: 9, gen: 0 }));

    let doc = PdfDocument::from_bytes(page(
        "/ExData << /Type /ExData /Subtype /Markup3D /3DA (model) /3DV 9 0 R >>",
    ))
    .unwrap();
    let annots = doc.get_annotations(0).unwrap();
    let m = annots
        .iter()
        .find_map(|a| a.markup_3d.clone())
        .expect("markup 3D");
    assert_eq!(m.annotation, None);
    assert_eq!(m.annotation_name.as_deref(), Some("model"));
}
