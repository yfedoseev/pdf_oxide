//! A stencil mask finer than the grid it composites on contributes all the
//! samples each output pixel covers, not one of them.
//!
//! ISO 32000-1:2008 §8.9.6.3 (`docs/spec/pdf.md`:14929):
//!
//! > The base image and the image mask need not have the same resolution
//! > (**Width** and **Height** values), but since all images shall be defined
//! > on the unit square in user space, their boundaries on the page will
//! > coincide; that is, they will overlay each other.
//!
//! An output pixel that spans several mask samples is therefore covered by all
//! of them, and the ink it receives is their average. `fold_mask_into_alpha`
//! composites on the finer of the two grids capped at the device footprint —
//! which is right, and is a fix — and then reads exactly one sample:
//!
//! ```text
//! let mx = ((x as u64 * mw as u64 / iw as u64) as u32).min(mw - 1);
//! let sample = mask_gray.get_pixel(mx, my)[0];
//! ```
//!
//! Nearest neighbour on a regular stencil locks onto one phase of it. This
//! fixture makes that maximal: the mask is exactly twice the composite grid, so
//! `mx` is always even, and its columns alternate — every sample read has the
//! same value while the truth is 50% everywhere.
//!
//! The shape occurs in the wild: a small base image whose `/Mask` is twenty
//! times finer, painted into fewer device pixels than the mask has. We
//! covered nearly twice the page MuPDF and pdfium cover, with the page tone
//! matching both — more ink in the same places.
//!
//! Polarity is pinned separately, in
//! `test_explicit_stencil_mask_marks_where_its_samples_are_zero.rs`, so a failure
//! here is about sampling and nothing else.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 52x52 page drawing a solid black 8x8 image into a 32x32 pt box through a
/// stencil `/Mask` of `mask_px` square.
///
/// `stripe` picks the stencil: `true` alternates single-sample columns, `false`
/// marks everywhere (`0x00` is "mark" under the default `/Decode`).
fn masked_image(mask_px: u32, stripe: bool) -> Vec<u8> {
    let content = b"q 32 0 0 32 10 10 cm /img Do Q\n".to_vec();
    let base: Vec<u8> = vec![0u8; 8 * 8];
    let row_bytes = (mask_px as usize).div_ceil(8);
    let fill = if stripe { 0x55u8 } else { 0x00u8 };
    let mask_data: Vec<u8> = vec![fill; row_bytes * mask_px as usize];

    let mut pdf: Vec<u8> = Vec::new();
    let last = 6usize;
    let mut off = vec![0usize; last + 1];
    let obj = |pdf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    let stream = |pdf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, dict: &str, data: &[u8]| {
        off[id] = pdf.len();
        pdf.extend_from_slice(
            format!("{id} 0 obj\n<< {dict} /Length {} >>\nstream\n", data.len()).as_bytes(),
        );
        pdf.extend_from_slice(data);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
    };

    pdf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut pdf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 52 52] /Contents 4 0 R \
         /Resources << /XObject << /img 5 0 R >> >> >>",
    );
    stream(&mut pdf, &mut off, 4, "", &content);
    stream(
        &mut pdf,
        &mut off,
        5,
        "/Type /XObject /Subtype /Image /Width 8 /Height 8 /BitsPerComponent 8 \
         /ColorSpace /DeviceGray /Mask 6 0 R",
        &base,
    );
    stream(
        &mut pdf,
        &mut off,
        6,
        &format!(
            "/Type /XObject /Subtype /Image /Width {mask_px} /Height {mask_px} \
             /BitsPerComponent 1 /ImageMask true"
        ),
        &mask_data,
    );

    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \r\n", last + 1).as_bytes());
    for id in 1..=last {
        pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", last + 1)
            .as_bytes(),
    );
    pdf
}

/// `(mean grey, fraction of pixels saturated at either extreme)` inside the
/// drawn box.
///
/// Rendered at 72 dpi so the composite grid is exactly the 32 device pixels the
/// box occupies — `RenderOptions::default()` is 150 dpi, which would put the
/// mask's resolution in a non-integer ratio to the grid and turn a clean phase
/// lock into a moiré.
fn box_stats(mask_px: u32, stripe: bool) -> (f64, f64) {
    let doc = PdfDocument::from_bytes(masked_image(mask_px, stripe)).expect("synthetic parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("page renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgb8();
    let (mut sum, mut n, mut sat) = (0f64, 0f64, 0f64);
    // The image covers 10..42 of a 52 pt page; inset by 3 so the blit's edge
    // filtering does not colour the statistic.
    for y in 13..39u32 {
        for x in 13..39u32 {
            let g = f64::from(px.get_pixel(x, y)[0]);
            sum += g;
            n += 1.0;
            if !(12.0..=243.0).contains(&g) {
                sat += 1.0;
            }
        }
    }
    (sum / n, sat / n)
}

// ---------------------------------------------------------------------------
// Controls: the cases point sampling and averaging must agree on.
// ---------------------------------------------------------------------------

#[test]
fn test_marking_stencil_is_solid_at_any_resolution() {
    // Every sample is the same value, so no sampling rule can disagree. This is
    // the guard against a "fix" that lightens every masked image.
    for mask_px in [8u32, 64] {
        let (mean, _) = box_stats(mask_px, false);
        assert!(
            mean < 20.0,
            "an all-marking stencil at {mask_px}px must leave the black image \
             solid; mean {mean:.1}"
        );
    }
}

#[test]
fn test_stencil_at_the_grid_resolution_keeps_its_stripes() {
    // 32px mask against a 32px grid: one sample per output pixel, so averaging
    // reduces to point sampling and this case must not move. The stripes are
    // resolved, so the box is neither solid nor blank.
    let (mean, _) = box_stats(32, true);
    assert!(
        (40.0..=215.0).contains(&mean),
        "a stencil at the grid's own resolution resolves its stripes; mean {mean:.1}"
    );
}

// ---------------------------------------------------------------------------
// The defect.
// ---------------------------------------------------------------------------

#[test]
fn test_finer_stencil_paints_the_ink_it_actually_covers() {
    // 64px mask, 32px grid: each output pixel covers exactly one marking and
    // one masking sample, so half the ink belongs there. Point sampling reads
    // only even columns — one phase — and paints a solid block.
    let (mean, _) = box_stats(64, true);
    assert!(
        (60.0..=195.0).contains(&mean),
        "a half-covering stencil must paint about half the ink; mean {mean:.1} \
         is what reading one phase of it gives"
    );
}

#[test]
fn test_finer_stencil_does_not_paint_in_all_or_nothing() {
    // The same defect as a shape rather than a level, kept separate because a
    // fix that merely scaled alpha down uniformly would pass the mean above
    // while still discarding the stencil.
    let (_, saturated) = box_stats(64, true);
    assert!(
        saturated < 0.30,
        "{:.0}% of the box is fully opaque or fully clear; a stencil finer than \
         the composite grid should leave partial coverage",
        saturated * 100.0
    );
}
