//! Default colour spaces apply to images, and only within their resources.
//!
//! ISO 32000-1 §8.6.5.6: whichever way a device colour space is selected,
//! graphics state or image XObject, the current resource dictionary's
//! DefaultGray (DefaultRGB, DefaultCMYK) is the space used; §7.8.3 makes the
//! current dictionary the one attached to the content stream. A DeviceGray
//! image ignored the page's DefaultGray, and a form with its own Resources
//! kept the page's DefaultGray although its dictionary declares none.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page whose DefaultGray is CalGray (Gamma 1): `0.5 g` fills x 0..30, a
/// 1×1 DeviceGray image of sample 128 covers x 35..65, and a form with its
/// own Resources (no DefaultGray) fills x 70..100 with `0.5 g`.
fn pdf() -> Vec<u8> {
    let content = "0.5 g 0 0 30 100 re f q 30 0 0 100 35 0 cm /Im Do Q /Fm Do";
    let form = "0.5 g 70 0 30 100 re f";
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
          /Resources << /ColorSpace << /DefaultGray [/CalGray << /WhitePoint [0.9505 1 1.089] /Gamma 1 >>] >> \
          /XObject << /Im 5 0 R /Fm 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
    ];
    let mut image =
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
                      /BitsPerComponent 8 /Length 1 >>\nstream\n"
            .to_vec();
    image.push(128);
    image.extend_from_slice(b"\nendstream");
    objects.push(image);
    objects.push(
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Resources << /ColorSpace << /CS1 /DeviceRGB >> >> /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        )
        .into_bytes(),
    );
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// Red channel at x (page space), mid-height.
fn red_at(x: usize) -> u8 {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let w = img.width as usize;
    img.data[(50 * w + x) * 4]
}

#[test]
fn test_a_device_gray_image_takes_default_gray() {
    let page_fill = red_at(15);
    assert!(page_fill > 150, "DefaultGray applies to the page fill: {page_fill}");
    let image = red_at(50);
    assert!(
        (image as i32 - page_fill as i32).abs() <= 2,
        "image {image} vs fill {page_fill}"
    );
}

#[test]
fn test_a_form_with_its_own_resources_has_no_page_default_gray() {
    let form_fill = red_at(85);
    assert!((form_fill as i32 - 128).abs() <= 1, "{form_fill}");
}
