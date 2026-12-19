//! A stroke under a transform that squeezes one axis and stretches the other
//! (`1e11 0 0 1e-13`): the mean scale is a tenth, so a one-unit width looks
//! thin, but the outline of a vertical line reaches across it, along the
//! stretched axis, 5e10 device pixels. The renderer bounds a stroke by the
//! transform's largest stretch and narrows it to what it can carry: the page
//! renders without aborting, and the line, still far wider than the page,
//! covers the band it runs along, 20 to 30 points up.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "q 100000000000 0 0 0.0000000000001 50 20 cm 0 0 0 RG 1 w \
                   0 0 m 0 100000000000000 l S Q";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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
fn test_a_stroke_under_a_squeezing_and_stretching_transform_renders() {
    let doc = PdfDocument::from_bytes(page()).expect("the fixture must parse");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let image = render_page(&doc, 0, &opts).expect("the page renders");
    assert_eq!(image.data.len(), 100 * 100 * 4);
    let grey = |x: usize, y: usize| image.data[(y * 100 + x) * 4];
    for x in [5, 50, 95] {
        assert!(grey(x, 75) < 60, "the line covers the band at x {x}: got {}", grey(x, 75));
        assert!(grey(x, 40) > 200, "and nothing above it at x {x}: got {}", grey(x, 40));
    }
}
