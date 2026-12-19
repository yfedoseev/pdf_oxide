//! A Separation colour paints the same whether it fills a path or an image,
//! when its tint transform is a stitching function with indirect arrays.
//!
//! Page: 100 x 100 pt. The space is `[/Separation /Spot /DeviceRGB 6 0 R]`,
//! where object 6 is a Type 3 stitching function whose `/Functions` (object 7)
//! and `/Bounds` (object 8, `[0.5]`) are indirect. Below tint 0.5 it runs from
//! white to red; from 0.5 up it is constant blue. The left half is a path
//! filled at tint 1 (`1 scn`); the right half is a 1 x 1 image whose one
//! sample is 255, also tint 1. Both halves are blue (0, 0, 255).
//!
//! A tint transform of stitching functions nested six deep, each passing its
//! input on to the next, ends in a constant blue: the fill and the image
//! paint it alike, the fill no longer refusing a nesting the image path
//! evaluates.
//!
//! ISO 32000-1:2008 §7.3.10: any object in a dictionary or array may be an
//! indirect reference, so `/Functions` and `/Bounds` (§7.10.4, Table 39) are
//! valid as references. §8.6.6.4: a Separation colour is converted through its
//! tint transform in the same way for every painting operator.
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

fn spot_page() -> Vec<u8> {
    let content = "/CS0 cs 1 scn 0 0 50 100 re f q 50 0 0 100 50 0 cm /Im Do Q";
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ColorSpace << /CS0 9 0 R >> /XObject << /Im 5 0 R >> >> >>"
            .to_string(),
        stream("", content),
        stream(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace 9 0 R \
             /BitsPerComponent 8 /Filter /ASCIIHexDecode",
            "FF>",
        ),
        "<< /FunctionType 3 /Domain [0 1] /Functions 7 0 R /Bounds 8 0 R \
         /Encode [0 1 0 1] >>"
            .to_string(),
        "[ << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >> \
           << /FunctionType 2 /Domain [0 1] /C0 [0 0 1] /C1 [0 0 1] /N 1 >> ]"
            .to_string(),
        "[0.5]".to_string(),
        "[/Separation /Spot /DeviceRGB 6 0 R]".to_string(),
    ])
}

fn rgb_at(img: &pdf_oxide::rendering::RenderedImage, x: usize, y: usize) -> [i32; 3] {
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    [
        i32::from(img.data[i]),
        i32::from(img.data[i + 1]),
        i32::from(img.data[i + 2]),
    ]
}

fn assert_near(got: [i32; 3], want: [i32; 3], what: &str) {
    assert!(
        got.iter().zip(want).all(|(g, w)| (g - w).abs() <= TOL),
        "{what}: got {got:?}, expected {want:?} (±{TOL})"
    );
}

#[test]
fn test_a_separation_fill_reads_an_indirect_stitching_function() {
    let doc = PdfDocument::from_bytes(spot_page()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    assert_near(rgb_at(&img, 25, 50), [0, 0, 255], "path filled at tint 1");
}

#[test]
fn test_a_separation_fill_and_image_paint_the_same_colour() {
    let doc = PdfDocument::from_bytes(spot_page()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let fill = rgb_at(&img, 25, 50);
    let image = rgb_at(&img, 75, 50);
    assert_near(image, [0, 0, 255], "image sample at tint 1");
    assert_near(fill, image, "the fill must match the image in the same space and tint");
}

/// A page filling its left half and imaging its right half at tint 1 in a
/// Separation space whose tint transform is `levels` Type 3 functions, each
/// the one function of the next, around a constant blue Type 2.
fn nested_page(levels: usize) -> Vec<u8> {
    let mut function =
        "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 1] /C1 [0 0 1] /N 1 >>".to_string();
    for _ in 0..levels {
        function = format!(
            "<< /FunctionType 3 /Domain [0 1] /Functions [{function}] /Bounds [] \
             /Encode [0 1] >>"
        );
    }
    let content = "/CS0 cs 1 scn 0 0 50 100 re f q 50 0 0 100 50 0 cm /Im Do Q";
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ColorSpace << /CS0 6 0 R >> /XObject << /Im 5 0 R >> >> >>"
            .to_string(),
        stream("", content),
        stream(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace 6 0 R \
             /BitsPerComponent 8 /Filter /ASCIIHexDecode",
            "FF>",
        ),
        format!("[/Separation /Spot /DeviceRGB {function}]"),
    ])
}

#[test]
fn test_a_tint_transform_nested_six_deep_fills_as_it_images() {
    let doc = PdfDocument::from_bytes(nested_page(6)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    assert_near(rgb_at(&img, 75, 50), [0, 0, 255], "image sample at tint 1");
    assert_near(rgb_at(&img, 25, 50), [0, 0, 255], "path filled at tint 1");
}
