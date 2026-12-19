//! An image outside the rendered region is not decoded, and one that merely
//! overhangs it is.
//!
//! ISO 32000-1:2008 §8.9.5.2 says an image "shall be painted in the shape of
//! the unit square in user space" — the CTM is temporarily altered to map it
//! there — so an image's device extent is that square's under the current
//! transform, and it is known before a single sample is read.
//!
//! That makes the reject exact rather than heuristic: an image whose unit
//! square misses the canvas paints nothing, whatever its content, so the
//! decode and resample that precede the blit are provably wasted. On the
//! 2384x4533 pt drawing an earlier report was filed against, 87.9% of the image `Do`s
//! cannot reach a 256x256 crop, and the decode is where the time goes.
//!
//! **The output cannot show this happened**, since a rejected image painted
//! nothing either way — so the behaviour asserted here is the safety
//! property, that an image which *can* reach the canvas still paints every
//! pixel it should, including when only a corner of it is on-screen. The
//! saving itself is counted in the module.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// A 200x200 page carrying one 4x4 solid-black image, placed by `cm` at
/// `(x, y)` with size `w` x `h` in user space.
fn page_with_image_at(x: i32, y: i32, w: i32, h: i32) -> Vec<u8> {
    // A 4x4 8-bit grey image, all zeros: solid black, 16 bytes.
    let samples = vec![0u8; 16];
    let content = format!("q {w} 0 0 {h} {x} {y} cm /Im1 Do Q\n").into_bytes();

    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
          /Resources << /XObject << /Im1 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(&content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);

    let mut o5 = format!(
        "<< /Type /XObject /Subtype /Image /Width 4 /Height 4 /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /Length {} >>\nstream\n",
        samples.len()
    )
    .into_bytes();
    o5.extend_from_slice(&samples);
    o5.extend_from_slice(b"\nendstream");
    objs.push(o5);

    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// Pixels darker than 250 on the mean channel.
fn inked(pdf: Vec<u8>) -> usize {
    let doc = PdfDocument::from_bytes(pdf).expect("open synthetic pdf");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    image::load_from_memory(&img.data)
        .expect("decode png")
        .to_rgba8()
        .pixels()
        .filter(|p| {
            let [r, g, b, _] = p.0;
            (u32::from(r) + u32::from(g) + u32::from(b)) / 3 < 250
        })
        .count()
}

#[test]
fn test_image_inside_the_page_paints() {
    // The premise. Without it every assertion below is satisfied by a build
    // that never paints an image at all.
    let ink = inked(page_with_image_at(50, 50, 60, 60));
    assert!(
        ink > 3000,
        "a 60x60 pt image at 72 dpi is ~3,600 pixels of ink and must paint (got {ink})"
    );
}

#[test]
fn test_image_wholly_off_the_page_paints_nothing() {
    // Placed past the right edge: its unit square under the CTM cannot reach
    // the canvas, so it paints nothing whether or not it is decoded — which
    // is exactly what makes skipping the decode safe.
    let ink = inked(page_with_image_at(400, 400, 60, 60));
    assert_eq!(ink, 0, "an image mapped entirely off the canvas marks no pixel (got {ink})");
}

#[test]
fn test_image_overhanging_the_edge_still_paints_the_part_that_is_on_it() {
    // **The assertion that keeps the reject honest.** A bounds test that
    // required the image to be fully inside, or that compared the wrong
    // corner, would drop this one — and it is the common case: artwork
    // bled off the trim edge.
    //
    // Placed at x=170 with width 60, so 30 pt of it is on the page and 30 pt
    // beyond the right edge. 30 x 60 pt at 72 dpi is ~1,800 pixels.
    let ink = inked(page_with_image_at(170, 70, 60, 60));
    assert!(
        ink > 1500,
        "an image overhanging the right edge must still paint the part that is on \
         the page — got {ink} inked pixels. A reject that tested containment rather \
         than intersection would lose it entirely."
    );
}

#[test]
fn test_image_just_touching_the_edge_paints() {
    // The boundary case on the other side: flush against the left edge, fully
    // on the page. An off-by-one in the bounds comparison shows up here.
    let ink = inked(page_with_image_at(0, 0, 40, 40));
    assert!(ink > 1400, "a 40x40 pt image at the page origin must paint (got {ink})");
}
