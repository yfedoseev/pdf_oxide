//! `scn` with a name operand selects that pattern for filling, whether or not
//! `/Pattern cs` came first.
//!
//! ISO 32000-1:2008 §8.6.8 Table 74 gives `scn` a name operand for one
//! purpose: "name shall be the name of an entry in the Pattern
//! subdictionary". A name cannot be a colour component, so a `scn` that
//! carries one selects that pattern; pdfium reads it this way whatever
//! colour space is current. We kept the name only under `/Pattern cs` and
//! otherwise filled with the graphics state's previous solid colour —
//! four fuzzer-reduced files in pdfium's corpus name a shading pattern whose
//! shading has no data, and painted a page black where pdfium paints
//! nothing.
//!
//! The fixtures are built in code: a 100 × 100 page, filled through `scn`
//! without `/Pattern cs`, once with a red-to-blue axial pattern and once
//! with a mesh shading that is a bare dictionary.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(shading: &str) -> Vec<u8> {
    let content = "/P1 scn 0 0 100 100 re f\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Pattern << /P1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /PatternType 2 /Shading 6 0 R >>".to_string(),
        shading.to_string(),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn render(shading: &str) -> image::RgbImage {
    let doc = PdfDocument::from_bytes(page(shading)).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_rgb8()
}

#[test]
fn test_a_named_axial_pattern_is_painted_without_pattern_cs() {
    let img = render(
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] \
         /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> \
         /Extend [true true] >>",
    );
    let left = img.get_pixel(5, 50);
    let right = img.get_pixel(95, 50);
    assert!(left[0] > 200 && left[2] < 60, "the left edge is the shading's red: {left:?}");
    assert!(
        right[2] > 200 && right[0] < 60,
        "the right edge is the shading's blue: {right:?}"
    );
}

#[test]
fn test_a_named_pattern_whose_shading_has_no_data_paints_nothing() {
    // pdfium's bug_481_* shape: a mesh shading that is a dictionary, not a
    // stream, so there is nothing to draw — and no solid colour to fall
    // back to.
    let img = render("<< /ShadingType 6 /ColorSpace /DeviceRGB /BitsPerComponent 16 >>");
    let dark = img.pixels().filter(|p| p[0] < 128).count();
    assert_eq!(dark, 0, "nothing is painted; {dark} dark pixels");
}
