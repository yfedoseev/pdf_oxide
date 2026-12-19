//! A `/SMask` finer than its base image keeps its shape.
//!
//! ISO 32000-1:2008 §8.9.6.3: base and mask *"need not have the same
//! resolution … their boundaries on the page will coincide"*, and Table 145:
//! *"Both images shall be mapped to the unit square … **regardless of whether
//! the samples coincide individually**."* Neither image is forced onto the
//! other's grid.
//!
//! Sampling the mask at **base-image** pixel coordinates does force it:
//!
//! ```ignore
//! let sx = (x * sw / iw).min(sw - 1);
//! let sy = (y * sh / ih).min(sh - 1);
//! ```
//!
//! The trigger is not exotic. A 2×2 solid-colour image stretched over the page
//! carrying a high-resolution stencil `/SMask` is what PowerPoint and other
//! Office exporters emit for decorative shapes and display lettering. With a
//! 2×2 base the loop reads the mask at exactly four points — `(0,0)`,
//! `(sw/2,0)`, `(0,sh/2)`, `(sw/2,sh/2)` — so a mask of any resolution
//! collapses to four samples and shaped lettering renders as a solid
//! rectangle. Poppler, PDFium and Acrobat all render the lettering; poppler's
//! stencil path carries the comment *"If the mask is higher resolution than
//! the image, use drawSoftMaskedImage() instead"* — it detects this exact
//! condition.
//!
//! **The off-grid hole is the whole test.** A hole placed on those four points
//! passes on the unfixed baseline, so this one is deliberately away from them.
#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

const PAGE: u32 = 200;
const MASK: usize = 200;
/// The hole's bounds in mask pixels, chosen to contain none of the four points
/// a 2×2 base samples: (0,0), (100,0), (0,100), (100,100).
const HOLE_LO: usize = 130;
const HOLE_HI: usize = 190;

fn stream_obj(dict: &str, data: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes(),
        data.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

fn build_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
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

/// A `base`×`base` solid-orange image stretched over the whole page, carrying
/// a `mask`×`mask` soft mask that is opaque except for one square hole.
fn masked_page(base: usize, mask: usize) -> Vec<u8> {
    let mut colour = Vec::with_capacity(base * base * 3);
    for _ in 0..(base * base) {
        colour.extend_from_slice(&[255, 90, 20]);
    }
    // The hole's position is expressed as a fraction so it lands in the same
    // place whatever the mask's resolution.
    let lo = HOLE_LO * mask / MASK;
    let hi = HOLE_HI * mask / MASK;
    let mut alpha = Vec::with_capacity(mask * mask);
    for y in 0..mask {
        for x in 0..mask {
            let inside = (lo..hi).contains(&x) && (lo..hi).contains(&y);
            alpha.push(if inside { 0u8 } else { 255u8 });
        }
    }
    build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE} {PAGE}] /Contents 4 0 R \
               /Resources << /XObject << /Im 5 0 R >> >> >>"
        )
        .into_bytes(),
        stream_obj("", format!("q {PAGE} 0 0 {PAGE} 0 0 cm /Im Do Q").as_bytes()),
        stream_obj(
            &format!(
                "/Type /XObject /Subtype /Image /Width {base} /Height {base} \
                 /ColorSpace /DeviceRGB /BitsPerComponent 8 /SMask 6 0 R"
            ),
            &colour,
        ),
        stream_obj(
            &format!(
                "/Type /XObject /Subtype /Image /Width {mask} /Height {mask} \
                 /ColorSpace /DeviceGray /BitsPerComponent 8"
            ),
            &alpha,
        ),
    ])
}

/// The rendered colour at a device pixel.
fn pixel(pdf: &[u8], x: u32, y: u32) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgba8();
    let p = px.get_pixel(x.min(px.width() - 1), y.min(px.height() - 1));
    [p[0], p[1], p[2]]
}

fn is_orange(c: [u8; 3]) -> bool {
    c[0] > 200 && c[1] < 160 && c[2] < 100
}

fn is_white(c: [u8; 3]) -> bool {
    c[0] > 230 && c[1] > 230 && c[2] > 230
}

/// Device coordinates of the hole's centre. Mask row 0 is the top of the
/// image, and the page is drawn 1:1 at 72 dpi, so mask pixel (m, m) is device
/// pixel (m, m).
const HOLE_CENTRE: u32 = ((HOLE_LO + HOLE_HI) / 2) as u32;
/// A point well outside the hole, and off the four-point grid as well.
const OPAQUE_CONTROL: u32 = 40;

/// The premise: the fixture paints an opaque orange field, so a white reading
/// at the hole means the mask cut it and not that nothing was drawn.
#[test]
fn test_fixture_paints_an_opaque_field() {
    let c = pixel(&masked_page(2, MASK), OPAQUE_CONTROL, OPAQUE_CONTROL);
    assert!(is_orange(c), "the opaque part of the image must be painted; got {c:?}");
}

/// **The defect.** A 2×2 base with a 200×200 mask: the hole must appear.
#[test]
fn test_high_res_mask_keeps_its_hole() {
    let pdf = masked_page(2, MASK);
    let hole = pixel(&pdf, HOLE_CENTRE, HOLE_CENTRE);
    assert!(
        is_white(hole),
        "a 2x2 base samples its 200x200 mask at four points — (0,0), (100,0), \
         (0,100), (100,100) — and this hole contains none of them, so \
         undersampling paints straight over it. The mask is mapped to the unit \
         square regardless of whether the samples coincide (Table 145), so the \
         hole must show. Got {hole:?} at device ({HOLE_CENTRE}, {HOLE_CENTRE})."
    );
    // And the rest of the field is still painted, so the fix cannot be "drop
    // the image".
    let control = pixel(&pdf, OPAQUE_CONTROL, OPAQUE_CONTROL);
    assert!(is_orange(control), "the opaque control must stay orange; got {control:?}");
}

/// The equal-resolution counter-case: base and mask the same size, where the
/// sampling is already exact. It must be unaffected.
#[test]
fn test_equal_resolution_mask_is_unchanged() {
    let pdf = masked_page(MASK, MASK);
    let hole = pixel(&pdf, HOLE_CENTRE, HOLE_CENTRE);
    let control = pixel(&pdf, OPAQUE_CONTROL, OPAQUE_CONTROL);
    assert!(is_white(hole), "the hole must show at equal resolution too; got {hole:?}");
    assert!(is_orange(control), "and the field must be painted; got {control:?}");
}

/// A moderately coarser base — 8×8 against 200×200 — because the fix must not
/// be special-cased to the degenerate 2×2.
#[test]
fn test_moderately_coarse_base_keeps_the_hole_too() {
    let pdf = masked_page(8, MASK);
    let hole = pixel(&pdf, HOLE_CENTRE, HOLE_CENTRE);
    assert!(
        is_white(hole),
        "an 8x8 base samples the mask at 64 points, still far too few to \
         resolve a 60-pixel hole placed between them; got {hole:?}"
    );
}
