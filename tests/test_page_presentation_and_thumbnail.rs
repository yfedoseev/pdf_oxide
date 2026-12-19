//! A page's thumbnail, transition and display duration are readable.
//!
//! §12.3.4: a page's /Thumb is an image XObject picturing it. §12.4.4.1,
//! Table 162: /Trans describes the effect a presentation moves to the page
//! with, and /Dur how long the page is shown before advancing by itself.
//! None of the three was read. A thumbnail's dictionary need not carry
//! /Subtype (the spec's own example has none), and its image entries other
//! than Width, Height, ColorSpace, BitsPerComponent and Decode are ignored.

use pdf_oxide::presentation::{TransitionDirection, TransitionStyle};
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let thumb_px = [255u8, 0, 0, 0, 0, 255]; // 2x1 RGB: red, blue
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Thumb 4 0 R /Dur 5 \
           /Trans << /Type /Trans /D 3.5 /S /Split /Dm /V /M /O >> >>"
            .to_vec(),
    ];
    let mut thumb = format!(
        "<< /Width 2 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8 /ImageMask true /Length {} >>\nstream\n",
        thumb_px.len()
    )
    .into_bytes();
    thumb.extend_from_slice(&thumb_px);
    thumb.extend_from_slice(b"\nendstream");
    objects.push(thumb);
    objects.push(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Trans 6 0 R >>".to_vec());
    objects.push(b"<< /S /Fly /Di /None /SS 0.5 /B true >>".to_vec());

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

#[test]
fn test_a_page_thumbnail_is_decoded() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let thumb = doc
        .page_thumbnail(0)
        .unwrap()
        .expect("page 1 has a thumbnail");
    assert_eq!((thumb.width(), thumb.height()), (2, 1));
    let rgb = thumb.to_dynamic_image().unwrap().to_rgb8();
    assert_eq!(rgb.get_pixel(0, 0).0, [255, 0, 0]);
    assert_eq!(rgb.get_pixel(1, 0).0, [0, 0, 255]);
    assert!(doc.page_thumbnail(1).unwrap().is_none());
}

#[test]
fn test_a_page_transition_and_display_duration_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();

    let t = doc
        .page_transition(0)
        .unwrap()
        .expect("page 1 has a transition");
    assert_eq!(t.style, TransitionStyle::Split);
    assert_eq!(t.duration, 3.5);
    assert!(t.vertical && t.outward);
    assert_eq!(doc.page_display_duration(0).unwrap(), Some(5.0));

    // An indirect /Trans, with the defaults of the entries it leaves out.
    let fly = doc
        .page_transition(1)
        .unwrap()
        .expect("page 2 has a transition");
    assert_eq!(fly.style, TransitionStyle::Fly);
    assert_eq!(fly.direction, TransitionDirection::None);
    assert_eq!((fly.scale, fly.opaque, fly.duration), (0.5, true, 1.0));
    assert_eq!(doc.page_display_duration(1).unwrap(), None);
}
