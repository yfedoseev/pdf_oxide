//! An axial shading whose stitching function has many sub-functions is
//! rendered with every band the function describes.
//!
//! ISO 32000-1:2008 §8.7.4.5.3 defines the colour at each parametric
//! distance t by the shading's `/Function`; §7.10.4 lets a stitching function
//! carry any number of sub-functions with `/Bounds` at their joins. The
//! gradient was built from 33 samples of the function whatever it contained,
//! so a function with 199 sub-functions — a skia fixture in pdfium's corpus,
//! 66 red-green-blue cycles — came out as eight soft bands where pdfium and
//! poppler render every stripe.
//!
//! The fixture is built in code: 40 constant sub-functions alternating black
//! and white across a 400-unit page, so each band is 10 units wide and its
//! centre has one right answer.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const BANDS: usize = 40;

fn page() -> Vec<u8> {
    let mut functions = String::new();
    let mut bounds = String::new();
    let mut encode = String::new();
    for i in 0..BANDS {
        let v = if i % 2 == 0 { 0 } else { 1 };
        functions
            .push_str(&format!("<< /FunctionType 2 /Domain [0 1] /C0 [{v}] /C1 [{v}] /N 1 >> "));
        if i > 0 {
            bounds.push_str(&format!("{} ", i as f32 / BANDS as f32));
        }
        encode.push_str("0 1 ");
    }
    let shading = format!(
        "<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 400 0] /Extend [true true] \
         /Function << /FunctionType 3 /Domain [0 1] /Functions [{functions}] \
         /Bounds [{bounds}] /Encode [{encode}] >> >>"
    );
    let content = "/Sh1 sh\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 50] /Contents 4 0 R \
         /Resources << /Shading << /Sh1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        shading,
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

#[test]
fn test_every_band_centre_has_its_own_colour() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    let img = image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_luma8();
    let mut wrong = Vec::new();
    for i in 0..BANDS {
        let x = (i as u32) * 10 + 5;
        let v = img.get_pixel(x, 25)[0];
        let ok = if i % 2 == 0 { v < 60 } else { v > 195 };
        if !ok {
            wrong.push((i, v));
        }
    }
    assert!(wrong.is_empty(), "bands whose centre is not their colour: {wrong:?}");
}
