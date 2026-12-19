//! An axial or radial shading with no `/Function` has no colour at any
//! point (ISO 32000-1 §8.7.4.5.3 and §8.7.4.5.4, Tables 80 and 81): it paints
//! nothing, and the page keeps its background.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(shading: &str) -> Vec<u8> {
    let content = "/Sh0 sh";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Shading << /Sh0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        shading.to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

/// How many pixels of the page are not white.
fn painted(pdf: Vec<u8>) -> usize {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    img.data
        .chunks(4)
        .filter(|p| p[0] != 255 || p[1] != 255 || p[2] != 255)
        .count()
}

const FUNCTION: &str = "/Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >>";

#[test]
fn test_an_axial_shading_without_a_function_paints_nothing() {
    let bare =
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] /Extend [true true] >>";
    assert_eq!(painted(page(bare)), 0);
}

#[test]
fn test_a_radial_shading_without_a_function_paints_nothing() {
    let bare = "<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [50 50 0 50 50 40] \
                /Extend [true true] >>";
    assert_eq!(painted(page(bare)), 0);
}

#[test]
fn test_shadings_with_a_function_still_paint() {
    let axial = format!(
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] /Extend [true true] \
         {FUNCTION} >>"
    );
    assert!(painted(page(&axial)) > 5000);
    let radial = format!(
        "<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [50 50 0 50 50 40] \
         /Extend [true true] {FUNCTION} >>"
    );
    assert!(painted(page(&radial)) > 1000);
}

/// A function that is present but cannot be turned into colours (a type the
/// renderer does not know) is told apart from a missing one in the log, and
/// paints nothing just the same.
#[test]
fn test_a_shading_whose_function_does_not_resolve_paints_nothing() {
    let unknown = "/Function << /FunctionType 9 /Domain [0 1] >>";
    let axial = format!(
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] /Extend [true true] \
         {unknown} >>"
    );
    assert_eq!(painted(page(&axial)), 0);
    let no_space = "<< /ShadingType 3 /Coords [50 50 0 50 50 40] /Extend [true true] \
                    /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >>";
    assert_eq!(painted(page(no_space)), 0);
}
