//! A function's input is clipped to its domain, whatever the function type.
//!
//! ISO 32000-1:2008 §7.10.1: "If an input value is outside the function's
//! domain, it shall be clipped to the nearest valid value." A stitching
//! function's `/Encode` may map its sub-domain outside the subfunction's
//! domain — pdf.js's `issue6006` maps `[0, 0.4]` onto `[-1, 1]` for an
//! exponential subfunction whose domain is `[0, 1]` — so the subfunction sees
//! inputs down to -1. Clipped, they give its `C0`; the Type 2 evaluator did
//! not clip, and `C0 + (-1)(C1 - C0)` put negative components into the colour,
//! which came out black at the centre of a radial gradient that is blue.
//!
//! The fixture is that shading, rebuilt in code: a radial gradient of radius 1
//! in pattern space, scaled 50 times, over a 100 × 100 page.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const SHADING: &str = "<< /ShadingType 3 /ColorSpace /DeviceRGB /Coords [0 0 0 0 0 1] \
     /Extend [true true] /Function << /FunctionType 3 /Domain [0 1] /Bounds [0.4 0.5] \
     /Encode [-1 1 0 1 0 1] /Functions [\
     << /FunctionType 2 /Domain [0 1] /C0 [0 0 1] /C1 [1 1 1] /N 1 >> \
     << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 1 1] /N 1 >> \
     << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >>] >> >>";

/// A page whose content is `content`, with the shading available both as a
/// pattern `/P1` and as a shading resource `/Sh1`.
fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Pattern << /P1 5 0 R >> /Shading << /Sh1 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /PatternType 2 /Matrix [50 0 0 50 50 50] /Shading 6 0 R >>".to_string(),
        SHADING.to_string(),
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

fn render(content: &str) -> image::RgbImage {
    let doc = PdfDocument::from_bytes(page(content)).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_rgb8()
}

fn at(img: &image::RgbImage, x: u32, y: u32) -> [u8; 3] {
    let p = img.get_pixel(x, 100 - y);
    [p[0], p[1], p[2]]
}

#[test]
fn test_an_encoded_input_below_the_domain_takes_the_first_colour() {
    let img = render("/Pattern cs /P1 scn 0 0 100 100 re f");
    // At the centre t = 0, which the first subfunction sees as -1 and must
    // clip to 0: its C0, blue.
    let centre = at(&img, 50, 50);
    assert!(
        centre[2] > 200 && centre[0] < 60 && centre[1] < 60,
        "the centre is the first subfunction's C0, blue: {centre:?}"
    );
    // A tenth of the radius out, t = 0.1 is encoded to -0.5: still C0.
    let near = at(&img, 55, 50);
    assert!(near[2] > 200 && near[0] < 60, "t = 0.1 is still blue: {near:?}");
}

/// **The control.** Inside the domain the gradient is unchanged: at t = 0.3
/// (encoded 0.5) the first subfunction is half way from blue to white.
#[test]
fn test_an_encoded_input_inside_the_domain_is_interpolated() {
    let img = render("/Pattern cs /P1 scn 0 0 100 100 re f");
    let mid = at(&img, 65, 50);
    assert!(
        mid[2] > 200 && (100..=160).contains(&mid[0]),
        "t = 0.3 is half way from blue to white: {mid:?}"
    );
}
