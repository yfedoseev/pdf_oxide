//! A Luminosity soft mask's CalRGB backdrop is carried from its white point
//! to the output's, as a CalRGB fill is.
//!
//! ISO 32000-1:2008 §8.6.5.4 and Table 70: under the default
//! RelativeColorimetric intent the source white maps to the output white.
//! Table 144: `/BC` is a colour in the group's `/CS`. For a DeviceN group the
//! backdrop's tints go through the tint transform into the alternate space,
//! and a CalRGB alternate was converted through the D65 matrix without
//! adaptation, so a D50 white backdrop read as a slightly yellow white whose
//! luminosity falls short of 1, and a black fill under the mask let the white
//! page show through.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// The tint transform: every backdrop goes to `1 1 1`, CalRGB white.
const TINT: &str = "{pop pop pop pop pop 1 1 1}";

/// A page that fills black under a Luminosity mask whose group is empty. The
/// group's space is a five-ink DeviceN over a D50 CalRGB alternate (a
/// diagonal `/Matrix` takes `1 1 1` to that white).
fn page() -> Vec<u8> {
    let content = "/GS0 gs 0 g 0 0 100 100 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /ExtGState << /GS0 << /SMask << /S /Luminosity /G 5 0 R \
         /BC [0 0 0 0 0] >> >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency \
         /CS [/DeviceN [/A /B /C /D /E] [/CalRGB << /WhitePoint [0.9642 1 0.8249] \
         /Matrix [0.9642 0 0 0 1 0 0 0 0.8249] >>] 6 0 R] >> /Length 0 >>\nstream\n\nendstream"
            .to_string(),
        format!(
            "<< /FunctionType 4 /Domain [0 1 0 1 0 1 0 1 0 1] /Range [0 1 0 1 0 1] \
             /Length {} >>\nstream\n{TINT}\nendstream",
            TINT.len()
        ),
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

#[test]
fn test_a_d50_white_backdrop_lets_the_whole_fill_through() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let i = ((img.height as usize / 2) * img.width as usize + img.width as usize / 2) * 4;
    let p = (img.data[i], img.data[i + 1], img.data[i + 2]);
    // White's luminosity is 1, so the black fill is wholly opaque. Read
    // without adaptation the white is yellowish, luminosity about 0.98, and
    // the page shows through at about 5/255.
    assert!(p.0 <= 2 && p.1 <= 2 && p.2 <= 2, "expected black, got {p:?}");
}
