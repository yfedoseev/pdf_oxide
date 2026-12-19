//! Sound and Movie annotations with no appearance stream are drawn as their
//! standard icon and their poster.
//!
//! ISO 32000-1:2008 Table 185: "Conforming readers shall provide predefined
//! icon appearances for at least the standard names Speaker and Mic"
//! (Speaker by default). Table 295: a movie's /Poster stream is the image
//! shown for it. With no /AP neither was drawn.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page with one annotation; object 6 is a 1 × 1 red RGB image.
fn page(annot: &str) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R /Annots [5 0 R] >>"
            .to_vec(),
        b"<< /Length 0 >>\nstream\n\nendstream".to_vec(),
        annot.as_bytes().to_vec(),
    ];
    let mut image = b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 \
        /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 3 >>\nstream\n"
        .to_vec();
    image.extend_from_slice(&[255, 0, 0]);
    image.extend_from_slice(b"\nendstream");
    objects.push(image);
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

/// Non-white and red pixels in [50, 150) × [50, 150), at 72 dpi.
fn ink(pdf: Vec<u8>) -> (usize, usize) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let (mut any, mut red) = (0, 0);
    for y in 50..150 {
        for x in 50..150 {
            let i = ((h - 1 - y) * w + x) * 4;
            let (r, g, b) = (img.data[i], img.data[i + 1], img.data[i + 2]);
            any += usize::from(r < 230 || g < 230 || b < 230);
            red += usize::from(r > 200 && g < 60 && b < 60);
        }
    }
    (any, red)
}

#[test]
fn test_a_sound_annotation_shows_the_speaker_icon_by_default() {
    let (any, _) = ink(page("<< /Type /Annot /Subtype /Sound /Rect [50 50 150 150] >>"));
    assert!(any > 500, "the Speaker icon is missing ({any} px)");
}

#[test]
fn test_a_sound_annotation_shows_the_mic_icon() {
    let (any, _) = ink(page("<< /Type /Annot /Subtype /Sound /Name /Mic /Rect [50 50 150 150] >>"));
    assert!(any > 500, "the Mic icon is missing ({any} px)");
}

#[test]
fn test_a_movie_annotation_shows_its_poster() {
    let (_, red) = ink(page(
        "<< /Type /Annot /Subtype /Movie /Rect [50 50 150 150] \
         /Movie << /F (clip.mov) /Poster 6 0 R >> >>",
    ));
    assert!(red > 9000, "the poster is missing ({red} px)");
}
