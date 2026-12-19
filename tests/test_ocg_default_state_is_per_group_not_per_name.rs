//! A layer the default configuration turns off hides its own content, not
//! every layer that shares its name.
//!
//! §8.11.4.3: /D /OFF lists optional content *group dictionaries*, and
//! §8.11.2.1 says a group's /Name is only "the name of the optional content
//! group, suitable for presentation in an interactive PDF processor's user
//! interface". Two groups may carry the same name — merged documents often do.
//! Visibility was keyed by name, so turning one group off hid both.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 100x50 page: group 6 fills the left half red, group 7 the right half.
/// Both are named "Layer"; /D turns only group 6 off.
fn pdf() -> Vec<u8> {
    let content = "/OC /L1 BDC 1 0 0 rg 0 0 50 50 re f EMC\n\
                   /OC /L2 BDC 1 0 0 rg 50 0 50 50 re f EMC\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R 7 0 R] \
         /D << /OFF [6 0 R] >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 50] /Contents 4 0 R \
         /Resources 5 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Properties << /L1 6 0 R /L2 7 0 R >> >>".to_string(),
        "<< /Type /OCG /Name (Layer) >>".to_string(),
        "<< /Type /OCG /Name (Layer) >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

fn pixel(img: &pdf_oxide::rendering::RenderedImage, x: usize, y: usize) -> (u8, u8, u8) {
    let at = (y * img.width as usize + x) * 4;
    (img.data[at], img.data[at + 1], img.data[at + 2])
}

#[test]
fn test_turning_one_group_off_leaves_its_namesake_visible() {
    let doc = PdfDocument::from_bytes(pdf()).expect("parse");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).expect("render");
    let (left, right) = (pixel(&img, 25, 25), pixel(&img, 75, 25));
    assert_eq!(left, (255, 255, 255), "the group /D turns off is hidden");
    assert_eq!(right, (255, 0, 0), "its namesake, not in /D /OFF, is drawn");
}
