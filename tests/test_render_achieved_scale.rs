//! The render memory budget must report the scale it actually used.
//!
//! Over budget, the renderer reduces the scale to fit (the budget exists
//! deliberately: huge /MediaBox values, decode footprint) and reports the
//! reduction only as a log warning. Callers that must render at a
//! requested size (previews, OCR pipelines, thumbnails) need the limit
//! settable per call and the achieved scale knowable from the result.
//!
//! Fixture: a 2000x2000 pt page. At 150 dpi the full scale is 25/12 and
//! the raster would be 4167x4167 (17.4 Mpx), over a 10 Mpx budget: the
//! scale must shrink, the pixel count must respect the budget, and the
//! reported scale must reproduce the reported width. With an unbounded
//! budget the full scale survives.

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn big_page_pdf() -> Vec<u8> {
    let content = b"q Q\n";
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 2000 2000] \
           /Resources << >> /Contents 4 0 R >>"
            .to_vec(),
        {
            let mut o = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
            o.extend_from_slice(content);
            o.extend_from_slice(b"\nendstream");
            o
        },
    ];

    let mut out = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref_pos = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in offsets {
        out.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref_pos
        )
        .as_bytes(),
    );
    out
}

#[test]
#[cfg(feature = "rendering")]
fn test_achieved_scale_reports_budget_reduction() {
    let doc = PdfDocument::from_bytes(big_page_pdf()).expect("open fixture");
    let full_scale = 150.0 / 72.0; // 25/12

    let mut opts = RenderOptions::with_dpi(150);
    opts.max_output_pixels = 10_000_000;
    let img = render_page(&doc, 0, &opts).expect("render under budget");
    assert!(
        img.achieved_scale < full_scale - 0.01,
        "over-budget render must reduce the scale, got {}",
        img.achieved_scale
    );
    assert!(
        (img.width as u64 - 1) * (img.height as u64 - 1) <= 10_000_000,
        "the pre-ceil raster must respect the budget: {}x{}",
        img.width,
        img.height
    );
    assert_eq!(
        img.width,
        ((2000.0 * img.achieved_scale).ceil() as u32),
        "reported width must reproduce from the reported scale"
    );

    let mut unbounded = RenderOptions::with_dpi(150);
    unbounded.max_output_pixels = u64::MAX;
    let img2 = render_page(&doc, 0, &unbounded).expect("render unbounded");
    assert!(
        (img2.achieved_scale - full_scale).abs() < 1e-3,
        "unbounded budget must keep the full scale, got {}",
        img2.achieved_scale
    );
    assert_eq!(img2.width, 4167, "4167 = ceil(2000 * 25/12)");
}