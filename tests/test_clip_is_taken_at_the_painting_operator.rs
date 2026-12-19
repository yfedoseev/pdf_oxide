//! `W` takes its clip from the path current at the *painting* operator.
//!
//! ISO 32000-1:2008 §8.5.4 (`docs/spec/pdf.md:16289`), on `W`:
//!
//! > The `W` operator shall... **The clipping path shall not be modified until
//! > the succeeding path-painting operator.**
//!
//! So the clip is taken from the path current **at the painting operator**, not
//! at the moment `W` is parsed. For a conforming file the two are the same —
//! §8.5.4 also says `W` "shall appear after the last path construction
//! operator" — but a file that puts `W` first is still unambiguous, and every
//! reference engine honours it.
//!
//! pdf.js's `clippath.pdf` is 459 bytes and does exactly that:
//!
//! ```text
//! W
//! 40 20 m  160 20 l  160 80 l  40 80 l  h
//! n
//! 0 0 0 sc
//! 0 0 200 100 re
//! f
//! ```
//!
//! The painting operator is `n`, and by then the current path is the
//! 120 × 60 rectangle.
//!
//! ## The expected value is arithmetic, from the file
//!
//! The page is 200 × 100 and the black fill covers all of it, clipped to
//! 120 × 60:
//!
//! ```text
//! 120 × 60 / (200 × 100) = 7,200 / 20,000 = 0.36
//! ```
//!
//! which is a mean red of `(1 − 0.36) × 255 = 163.2`. Measured on the real
//! document, all four engines agree:
//!
//! | engine | mean red |
//! |---|---|
//! | MuPDF | 163.200 |
//! | pdfium | 163.200 |
//! | poppler | 163.104 |
//! | Ghostscript | 163.200 |
//! | **ours, before this fix** | **0.000** — the whole page black |
//!
//! The predicted number and the unanimous panel agree to a tenth of a grey
//! level, which identifies the mechanism without inspecting a pixel.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};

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

/// A 200 × 100 page whose content stream is exactly `content`.
fn page(content: &[u8]) -> Vec<u8> {
    build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
           /Resources << >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ])
}

/// Non-white pixel fraction at 72 dpi — a bounded quantity, not a byte-exact
/// image (CONTRIBUTING.md §6).
fn ink(pdf: Vec<u8>) -> f64 {
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).expect("render");
    let total = (img.data.len() / 4) as f64;
    let mut n = 0u64;
    for px in img.data.as_chunks::<4>().0 {
        let a = px[3] as u32;
        let r = (px[0] as u32 + 255 - a).min(255);
        let g = (px[1] as u32 + 255 - a).min(255);
        let b = (px[2] as u32 + 255 - a).min(255);
        if r < 250 || g < 250 || b < 250 {
            n += 1;
        }
    }
    n as f64 / total
}

/// `120 × 60 / (200 × 100)`, worked out from the file rather than measured.
const CLIPPED: f64 = 0.36;

/// An earlier report's content stream: `W` before the path it clips to.
const W_FIRST: &[u8] = b"W\n40 20 m\n160 20 l\n160 80 l\n40 80 l\nh\nn\n\
                         0 0 0 sc\n0 0 200 100 re\nf\n";

/// The same page with `W` in the conforming position, after the path.
const W_LAST: &[u8] = b"40 20 m\n160 20 l\n160 80 l\n40 80 l\nh\nW\nn\n\
                        0 0 0 sc\n0 0 200 100 re\nf\n";

/// **The control, and the reference value.** With `W` in its conforming place
/// the clip already worked, and it establishes what the fixture's geometry is
/// worth — so the assertion below is not comparing against a number this file
/// invented.
#[test]
fn test_clip_after_the_path_covers_the_rectangle_only() {
    let got = ink(page(W_LAST));
    assert!(
        (got - CLIPPED).abs() < 0.02,
        "with `W` after the path the black fill must be clipped to 120x60 of \
         200x100 = {CLIPPED}; got {got:.4}"
    );
}

/// The defect: `W` before the path must clip the same way.
#[test]
fn test_clip_before_the_path_clips_the_same_way() {
    let got = ink(page(W_FIRST));
    assert!(
        (got - CLIPPED).abs() < 0.02,
        "`W` issued before path construction lost the clip and the page was \
         painted unclipped: got {got:.4}, expected {CLIPPED} (120x60 of \
         200x100). §8.5.4 takes the clip from the path current at the \
         succeeding path-painting operator, which here is `n`, and by then the \
         path is the rectangle. All four reference engines paint {CLIPPED}."
    );
}

/// Both orderings must agree with each other, which is the invariant §8.5.4
/// actually states — the clip depends on the path at the painting operator and
/// not on where `W` sits relative to it.
#[test]
fn test_both_orderings_agree() {
    let first = ink(page(W_FIRST));
    let last = ink(page(W_LAST));
    assert!(
        (first - last).abs() < 0.01,
        "the two operator orderings describe the same page and must render the \
         same: W-first {first:.4}, W-last {last:.4}"
    );
}

/// **The other control.** Without any `W` the fill covers the whole page, so
/// the tests above are measuring a clip and not a fill that was always small.
#[test]
fn test_without_a_clip_the_fill_covers_the_page() {
    let got = ink(page(b"0 0 0 sc\n0 0 200 100 re\nf\n"));
    assert!(got > 0.99, "an unclipped full-page fill must cover the page; got {got:.4}");
}
