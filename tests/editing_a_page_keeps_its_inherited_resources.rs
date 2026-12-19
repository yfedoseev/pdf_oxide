//! Adding content to a page that inherits its resources keeps every
//! inherited resource reachable.
//!
//! ISO 32000-1:2008 §7.7.3.4: an inheritable attribute such as `/Resources`
//! is inherited only when the page omits it; a page's own `/Resources` is
//! not merged with an ancestor's. When the editor gave such a page a
//! `/Resources` of its own (to register an overlay font), it copied only the
//! inherited `/Font`: the page's `/Im0 Do` and `/GS0 gs` then named nothing,
//! and the image and the transparency were gone.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::elements::TextContent;
use pdf_oxide::geometry::Rect;
use pdf_oxide::PdfDocument;

/// A page whose `/Resources` (a font, an image and an ExtGState) sit on the
/// `/Pages` node; the page draws the image under the ExtGState and a line of
/// text.
fn file() -> Vec<u8> {
    let content =
        "q /GS0 gs 100 0 0 100 50 500 cm /Im0 Do Q BT /F1 12 Tf 72 700 Td (Original) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 /Resources << /Font << /F1 5 0 R >> \
         /XObject << /Im0 6 0 R >> /ExtGState << /GS0 << /ca 0.5 >> >> >> >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        // 8 × 8: `extract_images` leaves out images smaller than that.
        format!(
            "<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray \
             /BitsPerComponent 8 /Length 64 >>\nstream\n{}\nendstream",
            "A".repeat(64)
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

fn edited() -> PdfDocument {
    let mut editor = DocumentEditor::from_bytes(file()).unwrap();
    let mut page = editor.get_page(0).unwrap();
    page.add_text(TextContent {
        text: "Added line".to_string(),
        bbox: Rect::new(72.0, 650.0, 100.0, 14.0),
        ..Default::default()
    });
    editor.save_page(page).unwrap();
    PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap()
}

#[test]
fn test_edited_page_still_finds_its_inherited_image() {
    let doc = edited();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1, "the inherited /Im0 must still resolve");
}

#[test]
fn test_edited_page_still_has_its_inherited_ext_gstate_and_font() {
    let doc = edited();
    let page = doc.get_page(0).unwrap();
    let resources = doc
        .resolve_object(
            page.as_dict()
                .unwrap()
                .get("Resources")
                .expect("the page's resources"),
        )
        .unwrap();
    let resources = resources.as_dict().unwrap();
    for (category, name) in [("ExtGState", "GS0"), ("XObject", "Im0"), ("Font", "F1")] {
        let sub = doc
            .resolve_object(
                resources
                    .get(category)
                    .unwrap_or_else(|| panic!("/{category}")),
            )
            .unwrap();
        assert!(sub.as_dict().unwrap().contains_key(name), "/{category} /{name} is lost");
    }
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Original") && text.contains("Added line"), "{text:?}");
}
