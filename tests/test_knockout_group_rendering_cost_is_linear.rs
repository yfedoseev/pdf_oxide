//! A knockout group holding thousands of small paints renders in time that
//! grows with the number of paints, not with its square.
//!
//! Page: 300 x 300 pt, white. One isolated knockout group (`/K true`) fills
//! 3,000 separate 2 x 2 pt squares on a grid, alternating red and blue. Painted
//! once each, that is a few milliseconds of work. Replaying every earlier
//! operator for each paint, with a page-sized scratch raster and a whole-raster
//! comparison per paint, is about 13 million operator executions and 3,000
//! page-sized allocations: seconds in a release build. The render must finish
//! within 2 s. As a pixel check, the first and last squares are painted.
//!
//! ISO 32000-1:2008 §11.4.6 defines a knockout group by compositing each
//! element with the initial backdrop; nothing in it requires the elements
//! before it to be executed again. Cost must stay proportional to the content
//! (no unbounded work on a well-formed file).
#![cfg(feature = "rendering")]

mod common;

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;
use std::fmt::Write as _;
use std::time::Duration;

const PAINTS: usize = 3_000;
const BOUND: Duration = Duration::from_secs(2);

fn stream(extra: &str, content: &str) -> String {
    format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len())
}

fn build(objects: &[String]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

/// The page-space origin of square `i`: a 60-wide grid with a 5 pt pitch.
fn square(i: usize) -> (usize, usize) {
    (5 * (i % 60), 5 * (i / 60))
}

fn many_paints_page() -> Vec<u8> {
    let mut group = String::new();
    for i in 0..PAINTS {
        let (x, y) = square(i);
        let colour = if i % 2 == 0 { "1 0 0 rg" } else { "0 0 1 rg" };
        let _ = writeln!(group, "{colour} {x} {y} 2 2 re f");
    }
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
         /Resources << /XObject << /G 5 0 R >> >> >>"
            .to_string(),
        stream("", "q /G Do Q"),
        stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 300 300] /Resources << >> \
             /Group << /Type /Group /S /Transparency /I true /K true >>",
            &group,
        ),
    ])
}

#[test]
fn test_a_knockout_group_of_many_paints_renders_within_a_bounded_time() {
    let doc = PdfDocument::from_bytes(many_paints_page()).unwrap();
    let start = common::cost::thread_cpu();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let elapsed = common::cost::thread_cpu().saturating_sub(start);

    let (w, h) = (img.width as usize, img.height as usize);
    let rgb = |x: usize, y: usize| {
        let i = ((h - 1 - y) * w + x) * 4;
        [img.data[i], img.data[i + 1], img.data[i + 2]]
    };
    let (fx, fy) = square(0);
    let (lx, ly) = square(PAINTS - 1);
    let first = rgb(fx + 1, fy + 1);
    let last = rgb(lx + 1, ly + 1);
    assert!(first[0] > 200 && first[2] < 60, "first square is red: {first:?}");
    assert!(last[2] > 200 && last[0] < 60, "last square is blue: {last:?}");

    assert!(
        elapsed < BOUND,
        "a knockout group of {PAINTS} paints took {elapsed:?} (bound {BOUND:?})"
    );
}
