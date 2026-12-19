//! An alternate optional-content configuration can be chosen for rendering
//! and for extraction.
//!
//! ISO 32000-1:2008 §8.11.4.3, Table 100: `/OCProperties /Configs` lists
//! alternate configurations beside the default `/D`, each a set of groups
//! on and off; a reader may apply one in place of `/D`. Only `/D` was ever
//! applied, so a document's other views (a print view, a language variant)
//! could be read but not shown.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// Group A (object 5) paints the left half red, group B (object 6) the right
/// half blue. `/D` turns B off; the configuration "Alternate view" turns
/// everything off but B.
fn page() -> Vec<u8> {
    let content = "/OC /A BDC 1 0 0 rg 0 0 50 100 re f EMC \
                   /OC /B BDC 0 0 1 rg 50 0 50 100 re f EMC";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [5 0 R 6 0 R] \
         /D << /OFF [6 0 R] >> \
         /Configs [ << /Name (Alternate view) /BaseState /OFF /ON [6 0 R] >> ] >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Properties << /A 5 0 R /B 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /OCG /Name (Left) >>".to_string(),
        "<< /Type /OCG /Name (Right) >>".to_string(),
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

/// (left red, right blue) at 72 dpi.
fn halves(doc: &PdfDocument, options: &RenderOptions) -> (bool, bool) {
    let img = render_page(doc, 0, options).unwrap();
    let at = |x: usize| {
        let i = (50 * img.width as usize + x) * 4;
        [img.data[i], img.data[i + 1], img.data[i + 2]]
    };
    (at(25) == [255, 0, 0], at(75) == [0, 0, 255])
}

#[test]
fn test_the_default_configuration_applies_unless_another_is_named() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    assert_eq!(halves(&doc, &RenderOptions::with_dpi(72).as_raw()), (true, false));
}

#[test]
fn test_a_named_configuration_replaces_the_default() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let options = RenderOptions::with_dpi(72)
        .as_raw()
        .with_oc_configuration("Alternate view");
    assert_eq!(halves(&doc, &options), (false, true));
}

#[test]
fn test_an_unknown_configuration_is_an_error() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let options = RenderOptions::with_dpi(72)
        .as_raw()
        .with_oc_configuration("No such view");
    assert!(render_page(&doc, 0, &options).is_err());
}

#[test]
fn test_a_configuration_gives_the_layers_extraction_excludes() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let off = pdf_oxide::optional_content::compute_config_off_ocgs(&doc, "Alternate view").unwrap();
    assert!(off.contains("Left") && !off.contains("Right"), "{off:?}");
    assert!(pdf_oxide::optional_content::compute_config_off_ocgs(&doc, "No such view").is_err());
}
