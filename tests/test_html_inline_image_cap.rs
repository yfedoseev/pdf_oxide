//! HTML holds inline images to the same size cap as markdown.
//!
//! Markdown inlines an image as a data URI only up to 200 KB, and reports a
//! larger one as `ImageSuppressed`; HTML had no cap, so a large photo inlined
//! as megabytes of base64. Both share one rule now, and HTML writes no empty
//! image block when nothing is inlined.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

/// A page showing one `side` x `side` RGB image of noise (which PNG cannot
/// compress, so its data URI is about 4/3 of its raw size).
fn pdf(side: usize) -> Vec<u8> {
    let mut state: u32 = 0x1234_5678;
    let pixels: Vec<u8> = (0..side * side * 3)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 24) as u8
        })
        .collect();
    let content = format!("q {side} 0 0 {side} 50 50 cm /Im1 Do Q\n");
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {0} {0}] /Contents 4 0 R \
             /Resources << /XObject << /Im1 5 0 R >> >> >>",
            side + 100
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
    ];
    let mut image = format!(
        "<< /Type /XObject /Subtype /Image /Width {side} /Height {side} /ColorSpace /DeviceRGB \
         /BitsPerComponent 8 /Length {} >>\nstream\n",
        pixels.len()
    )
    .into_bytes();
    image.extend_from_slice(&pixels);
    image.extend_from_slice(b"\nendstream");
    objects.push(image);
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn options() -> ConversionOptions {
    ConversionOptions {
        include_images: true,
        embed_images: true,
        ..Default::default()
    }
}

#[test]
fn test_html_does_not_inline_an_image_over_the_cap() {
    // 400 x 400 noise: ~480 KB raw, well over the 200 KB data-URI cap.
    let doc = PdfDocument::from_bytes(pdf(400)).unwrap();
    let html = doc.to_html(0, &options()).unwrap();
    assert!(!html.contains("data:image"), "a {} KB page was written", html.len() / 1024);
    assert!(!html.contains("page-images"), "no empty image block");
    assert!(doc
        .take_structured_warnings()
        .iter()
        .any(|w| w.category == WarningCategory::ImageSuppressed));
}

#[test]
fn test_html_inlines_an_image_under_the_cap() {
    let doc = PdfDocument::from_bytes(pdf(64)).unwrap();
    let html = doc.to_html(0, &options()).unwrap();
    assert!(html.contains("data:image/png;base64,"), "{}", &html[..html.len().min(400)]);
}
