//! Per-document render timing for a two-arm regression sweep.
//!
//! Writes `path<TAB>pages_rendered<TAB>total_ms<TAB>bytes<TAB>status`.
//!
//! Mirrors `render_sig`'s calls — `RenderOptions::default()` mutated to
//! 72 dpi and `ImageFormat::RawRgba8`, which exists in both arms — so a timing
//! difference cannot be a difference in what was rendered. `bytes` is the sum
//! of the rasterised buffers, reported so a render that got faster by
//! producing nothing is visible as such.
//!
//! Usage: render_timing <manifest> <out.tsv> [max_pages]
#[cfg(feature = "rendering")]
fn run() -> i32 {
    use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
    use pdf_oxide::PdfDocument;
    use std::io::Write;
    use std::time::Instant;

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: render_timing <manifest> <out.tsv> [max_pages]");
        return 2;
    }
    let manifest = std::fs::read_to_string(&args[1]).expect("manifest");
    let max_pages: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
    let mut out = std::fs::File::create(&args[2]).expect("out");
    writeln!(out, "path\tpages_rendered\ttotal_ms\tbytes\tstatus").unwrap();

    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;

    for line in manifest.lines() {
        let path = line.trim();
        if path.is_empty() {
            continue;
        }
        let doc = match PdfDocument::open(path) {
            Ok(d) => d,
            Err(_) => {
                writeln!(out, "{path}\t0\t0\t0\topen_error").unwrap();
                out.flush().ok();
                continue;
            },
        };
        let _ = doc.authenticate(b"");
        let n = doc.page_count().unwrap_or(0).min(max_pages);
        let t = Instant::now();
        let mut rendered = 0usize;
        let mut bytes = 0usize;
        for p in 0..n {
            if let Ok(img) = render_page(&doc, p, &opts) {
                rendered += 1;
                bytes += img.data.len();
            }
        }
        let ms = t.elapsed().as_millis();
        writeln!(out, "{path}\t{rendered}\t{ms}\t{bytes}\tok").unwrap();
        out.flush().ok();
    }
    0
}

#[cfg(not(feature = "rendering"))]
fn run() -> i32 {
    eprintln!("render_timing needs --features rendering");
    2
}

fn main() {
    std::process::exit(run());
}
