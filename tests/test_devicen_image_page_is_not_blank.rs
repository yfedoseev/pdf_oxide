//! A page whose only content is a 3-ink `/DeviceN` image is not blank.
//!
//! This is the user-visible half of `test_ink_tints_pass_through_the_tint_transform`,
//! which pins the same defect at the extraction level. `ColorSpace::DeviceN` is
//! a unit variant, so `color_space_to_pixel_format` answers `CMYK` for every
//! ink count; a 3-ink space therefore declared a 4-byte stride over a 3-byte
//! buffer, the samples were left packed, `ImageBuffer::from_raw` rejected the
//! short buffer, and `render_image` returned `Err`. The image was never
//! painted.
//!
//! pdf.js's `colorspace_sin.pdf`, `colorspace_cos.pdf` and
//! `colorspace_atan.pdf` are exactly this shape and render blank for us where
//! Ghostscript, MuPDF, pdfium and poppler all paint — a unanimous four-engine
//! panel, coverage 0.0000 against their 0.17084–0.17328, which agree with each
//! other to within 0.0024. The fixture here is synthetic (CONTRIBUTING §2) and
//! carries the same shape: three inks, a `/DeviceRGB` alternate, and a Type 4
//! tint transform that fans one value out to three.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

/// `{ pop pop 1 exch sub dup dup }` — drop Z, drop Y, return `1 − X` three
/// times, which is a grey. The three inks painted raw would be colour.
const INVERT_FIRST_INK: &str = "{ pop pop 1 exch sub dup dup }";

const SIDE: usize = 8;

/// A one-page document, `PAGE × PAGE` points, entirely covered by a `SIDE ×
/// SIDE` `/DeviceN` image whose right half transforms to black.
fn page_with_devicen_image() -> Vec<u8> {
    let mut samples = Vec::new();
    for _ in 0..SIDE {
        for x in 0..SIDE {
            // Left half: X = 0, so 1 − X = 1 — white. Right half: X = 255 —
            // black. Y and Z are set to the opposite of the transformed
            // answer, so painting the inks raw could not produce it by luck.
            samples.extend_from_slice(if x < SIDE / 2 {
                &[0u8, 255, 255]
            } else {
                &[255u8, 0, 0]
            });
        }
    }

    let program = INVERT_FIRST_INK;
    let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q".to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im0 7 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        [
            format!(
                "<< /FunctionType 4 /Domain [0 1 0 1 0 1] /Range [0 1 0 1 0 1] \
                 /Length {} >>\nstream\n",
                program.len()
            )
            .into_bytes(),
            program.as_bytes().to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"[/DeviceN [/X /Y /Z] /DeviceRGB 5 0 R]".to_vec(),
        [
            format!(
                "<< /Type /XObject /Subtype /Image /Width {SIDE} /Height {SIDE} \
                 /ColorSpace 6 0 R /BitsPerComponent 8 /Length {} >>\nstream\n",
                samples.len()
            )
            .into_bytes(),
            samples,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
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

/// Render page 0 at 72 dpi and return its pixels as RGB triples.
fn rendered_pixels(pdf: Vec<u8>) -> Vec<[u8; 3]> {
    let doc = PdfDocument::from_bytes(pdf).expect("the fixture must parse");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let image = render_page(&doc, 0, &opts).expect("render page 0");
    image
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| [p[0], p[1], p[2]])
        .collect()
}

/// The gate: the page must carry ink.
#[test]
fn test_devicen_image_paints() {
    let pixels = rendered_pixels(page_with_devicen_image());
    let inked = pixels.iter().filter(|p| **p != [255, 255, 255]).count();
    assert!(
        inked > 0,
        "the page rendered blank: all {} pixels are white. Its only content is \
         a 3-ink /DeviceN image, and a 3-byte buffer labelled CMYK is rejected \
         by every consumer, so the image is never painted",
        pixels.len()
    );
}

/// And it must carry the colour the tint transform produces, not the inks.
///
/// The transform ends `dup dup`, so every output component is equal — the
/// image is grey. The raw inks are `(0, 255, 255)` and `(255, 0, 0)`: cyan and
/// red. A render that is *not* blank but *is* coloured would be the other
/// failure, the one that giving `ColorSpace::DeviceN` its ink count produces.
#[test]
fn test_devicen_image_paints_grey_not_its_inks() {
    let pixels = rendered_pixels(page_with_devicen_image());
    let coloured: Vec<[u8; 3]> = pixels
        .iter()
        .copied()
        .filter(|p| p[0] != p[1] || p[1] != p[2])
        .collect();
    assert!(
        coloured.is_empty(),
        "{} pixels are not grey, e.g. {:?}. This transform fans one value out \
         to three, so its output is grey everywhere; colour means the three \
         inks were painted as red, green and blue",
        coloured.len(),
        &coloured[..coloured.len().min(4)]
    );
    assert!(
        pixels.iter().any(|p| p[0] < 64),
        "no dark pixel: the right half of the image transforms to black"
    );
}
