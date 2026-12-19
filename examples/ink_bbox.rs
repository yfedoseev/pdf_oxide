//! Debug aid: report the bounding box and coverage of the ink on a page.
//!
//! Isolates "the clip is too small" from "the paint is too narrow" — the two
//! remain indistinguishable from a coverage number alone.
//!
//! Usage: cargo run --features rendering --example ink_bbox -- <file.pdf> [page]
use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

fn main() {
    let path = std::env::args().nth(1).expect("usage: <file.pdf> [page]");
    let page: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let doc = PdfDocument::open(&path).expect("open pdf");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, page, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode")
        .to_rgba8();
    let (w, h) = px.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
    let mut inked = 0usize;
    for (x, y, p) in px.enumerate_pixels() {
        let lum = (u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])) / 3;
        if p[3] > 0 && lum < 250 {
            inked += 1;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
    }
    println!("page {page}: {w}x{h} px");
    if inked == 0 {
        println!("  no ink");
        return;
    }
    // Device y grows downward; report PDF user space too (y measured up).
    println!(
        "  ink bbox device x {x0}..{x1} y {y0}..{y1}  (pdf y {}..{})",
        h - 1 - y1,
        h - 1 - y0
    );
    println!("  coverage {:.5}  ({inked} of {} px)", inked as f64 / (w * h) as f64, w * h);
    // Mean grey over the page, composited onto white as a viewer would — the
    // quantity the issue tables report against the reference panel.
    let sum: u64 = px
        .pixels()
        .map(|p| {
            let a = u64::from(p[3]);
            let lum = (u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2])) / 3;
            (lum * a + 255 * (255 - a)) / 255
        })
        .sum();
    println!("  mean tone {:.2}", sum as f64 / px.pixels().len() as f64);
    // Per-channel means, composited onto white. A colour defect moves the
    // channels apart while leaving the grey mean almost unchanged, so the
    // tone above cannot see one.
    let n = px.pixels().len() as f64;
    let mut ch = [0u64; 3];
    for p in px.pixels() {
        let a = u64::from(p[3]);
        for (i, slot) in ch.iter_mut().enumerate() {
            *slot += (u64::from(p[i]) * a + 255 * (255 - a)) / 255;
        }
    }
    println!(
        "  mean rgb {:.1}, {:.1}, {:.1}",
        ch[0] as f64 / n,
        ch[1] as f64 / n,
        ch[2] as f64 / n
    );
    // The dominant colours, quantised, so a pattern collapsed to a flat wash
    // is visible as a histogram with one entry.
    let mut counts: std::collections::HashMap<[u8; 3], usize> = std::collections::HashMap::new();
    for p in px.pixels() {
        if p[3] == 0 {
            continue;
        }
        let q = |v: u8| (v / 32) * 32;
        *counts.entry([q(p[0]), q(p[1]), q(p[2])]).or_default() += 1;
    }
    let mut top: Vec<_> = counts.into_iter().collect();
    top.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    print!("  colours:");
    for ([r, g, b], n) in top.iter().take(6) {
        print!(" rgb({r},{g},{b})x{n}");
    }
    println!();
}
