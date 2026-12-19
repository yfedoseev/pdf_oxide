//! An annotation's appearance stream is clipped to its `/BBox`.
//!
//! ISO 32000-1:2008 Table 95, Form XObject dictionary, `/BBox`
//! (`docs/spec/pdf.md:15247`):
//!
//! > An array of four numbers in the form coordinate system … giving the
//! > coordinates of the left, bottom, right, and top edges, respectively, of
//! > the form XObject's bounding box. **These boundaries shall be used to clip
//! > the form XObject** and to determine its size for caching.
//!
//! Not optional, and §12.5.5 additionally fits the transformed `/BBox` to the
//! annotation's `/Rect`.
//!
//! ## What this pins, and what it does not claim
//!
//! **The defect is fixed; this test is the pin, not the fix.** It passes at the
//! commit that adds it, so by CONTRIBUTING.md §1 it is not a bug-fix test and
//! is not claimed as one. What makes it worth having is that it goes red
//! against the published v0.3.78, measured rather than asserted:
//!
//! | arm | non-white fraction |
//! |---|---|
//! | v0.3.78 (`ad49c4cb`) | **0.971516** |
//! | this tree | **0.004930** |
//! | MuPDF / pdfium / poppler / Ghostscript | mean red 254.710 – 254.717 vs our 254.699 |
//!
//! `0.971516` is the figure an earlier report reports for the original document, to four
//! decimal places, from a fixture built independently out of the issue's
//! description — which is what says this synthetic reproduces the real one.
//!
//! ## Why the expected value is arithmetic and not a measurement
//!
//! The appearance is a 980 × 980 fill inside a 61.6 × 34.9 box on a 595 × 842
//! page. Clipped, it can cover at most
//!
//! ```text
//! 61.601 × 34.864 / (595 × 842) = 2,148 / 501,  = 0.00429
//! ```
//!
//! so the bound below is derived from the file, not from calling the renderer
//! (CONTRIBUTING.md §1's second named failure). The small excess over 0.00429
//! is the boundary-stroke widening an earlier report describes.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};

/// Assemble a PDF with a correct xref from raw object bodies.
fn build_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out: Vec<u8> = b"%PDF-1.7\n".to_vec();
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

/// An earlier report's document: a page that paints nothing (`q Q`), and a `/Redact`
/// annotation whose appearance fills 980 × 980 inside a 61.6 × 34.9 `/BBox`.
fn page_with_oversized_appearance() -> Vec<u8> {
    let ap = b"0.75 g\n10 10 980 980 re\nf\n";
    build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R \
           /Resources << >> /Annots [5 0 R] >>"
            .to_vec(),
        b"<< /Length 4 >>\nstream\nq Q\nendstream".to_vec(),
        b"<< /Type /Annot /Subtype /Redact \
           /Rect [180.539993 403.567993 242.141006 438.432007] /F 4 \
           /AP << /N 6 0 R >> >>"
            .to_vec(),
        [
            b"<< /Type /XObject /Subtype /Form \
               /BBox [180.539993 403.567993 242.141006 438.432007] \
               /Matrix [1 0 0 1 -180.539993 -403.567993] /Length "
                .to_vec(),
            format!("{} >>\nstream\n", ap.len()).into_bytes(),
            ap.to_vec(),
            b"endstream".to_vec(),
        ]
        .concat(),
    ])
}

/// Non-white pixel fraction at 72 dpi, compositing premultiplied RGBA over
/// white. A bounded fraction rather than a byte-exact image, per §6.
fn nonwhite_fraction(pdf: Vec<u8>) -> f64 {
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).expect("render");
    assert_eq!(img.format, ImageFormat::RawRgba8);
    let total = (img.data.len() / 4) as f64;
    let mut ink = 0u64;
    for px in img.data.as_chunks::<4>().0 {
        let a = px[3] as u32;
        let r = (px[0] as u32 + 255 - a).min(255);
        let g = (px[1] as u32 + 255 - a).min(255);
        let b = (px[2] as u32 + 255 - a).min(255);
        if r < 250 || g < 250 || b < 250 {
            ink += 1;
        }
    }
    ink as f64 / total
}

/// The clip bound, derived from the file's own numbers.
const CLIPPED_CEILING: f64 = 0.00429;

#[test]
fn test_oversized_appearance_cannot_paint_past_its_bbox() {
    let ink = nonwhite_fraction(page_with_oversized_appearance());
    // A 5x margin over the arithmetic bound, which the boundary-stroke
    // widening needs and which is still 100x below the unclipped 0.9715.
    assert!(
        ink < CLIPPED_CEILING * 5.0,
        "the appearance painted {ink:.6} of the page; clipped to its /BBox it \
         can cover at most {CLIPPED_CEILING:.5} (61.601 x 34.864 on 595 x 842). \
         Table 95 says the /BBox shall be used to clip the form XObject. \
         v0.3.78 painted 0.971516 here."
    );
}

/// **The control.** The appearance must actually be drawn — a renderer that
/// skipped annotations entirely would satisfy the bound above with zero ink
/// and prove nothing.
#[test]
fn test_the_appearance_is_drawn_at_all() {
    let ink = nonwhite_fraction(page_with_oversized_appearance());
    assert!(
        ink > CLIPPED_CEILING * 0.5,
        "the appearance painted {ink:.6} of the page, which is less than half \
         the {CLIPPED_CEILING:.5} its /BBox covers — the annotation is being \
         skipped rather than clipped, and the bound in the sibling test would \
         pass for the wrong reason"
    );
}

/// The page's own content stream paints nothing, so every pixel measured above
/// comes from the appearance. Without this, a page that painted its own grey
/// rectangle would satisfy both bounds.
#[test]
fn test_the_page_content_paints_nothing_by_itself() {
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R \
           /Resources << >> >>"
            .to_vec(),
        b"<< /Length 4 >>\nstream\nq Q\nendstream".to_vec(),
    ];
    objects.truncate(4);
    let ink = nonwhite_fraction(build_pdf(&objects));
    assert!(
        ink < 0.0001,
        "the page without its annotation must be blank, or the measurement \
         above is not about the appearance: {ink:.6}"
    );
}
