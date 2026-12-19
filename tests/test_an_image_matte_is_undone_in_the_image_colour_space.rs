//! A soft-masked image's `/Matte` pre-blend is undone in the image's own
//! colour space, so a one-component Matte names an ink value, not grey.
//!
//! Page: 100 x 100 pt, white. One 1 x 1 image fills the page. Its space is
//! `[/Separation /Spot /DeviceRGB f]` where `f` maps tint 0 to white and tint 1
//! to red. Its `/SMask` is a 1 x 1 DeviceGray image of 128 (alpha 0.502) with
//! `/Matte [1]`: the image was pre-blended with full ink. The stored tint is
//! 127, which is `m + α(c − m)` for the original tint c = 0 (no ink). Undone in
//! the image space the colour is tint 0, white; at alpha 0.5 over the white
//! page the pixel is white (255, 255, 255).
//!
//! Undoing it in RGB after conversion reads `/Matte [1]` as RGB white and turns
//! the pink stored colour into full red: (255, 128, 128) on the page.
//!
//! ISO 32000-1:2008 §11.6.5.3 and Table 146: `/Matte` is "an array of component
//! values specifying the matte color with which the image data in the parent
//! image shall have been preblended", given "in the colour space of the parent
//! image", and `c' = m + α × (c − m)`.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const TOL: i32 = 12;

fn stream(extra: &str, content: &str) -> String {
    format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len())
}

fn build(objects: &[String]) -> Vec<u8> {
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

fn matte_page() -> Vec<u8> {
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /XObject << /Im 5 0 R >> >> >>"
            .to_string(),
        stream("", "q 100 0 0 100 0 0 cm /Im Do Q"),
        stream(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 \
             /ColorSpace [/Separation /Spot /DeviceRGB 7 0 R] /BitsPerComponent 8 \
             /SMask 6 0 R /Filter /ASCIIHexDecode",
            "7F>",
        ),
        stream(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
             /BitsPerComponent 8 /Matte [1] /Filter /ASCIIHexDecode",
            "80>",
        ),
        "<< /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >>".to_string(),
    ])
}

#[test]
fn test_a_one_component_matte_is_an_ink_value_not_grey() {
    let doc = PdfDocument::from_bytes(matte_page()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - 50) * w + 50) * 4;
    let got = [
        i32::from(img.data[i]),
        i32::from(img.data[i + 1]),
        i32::from(img.data[i + 2]),
    ];
    let want = [255, 255, 255];
    assert!(
        got.iter().zip(want).all(|(g, w)| (g - w).abs() <= TOL),
        "un-blended against full ink the image is tint 0 (white); got {got:?}, \
         expected {want:?} (±{TOL})"
    );
}
