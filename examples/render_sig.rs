//! Per-page render signature for a two-arm regression sweep.
//!
//! Writes `path\tpage\tW\tH\tmean_r\tmean_g\tmean_b\tnonwhite_frac\twhy` at 72 dpi.
//!
//! `why` is empty on a page that rendered. On a failure it carries the error
//! text, because a sweep that writes only a bare failure token has thrown away
//! the one fact needed to classify it: recovering nine error classes over 134
//! documents once cost a second binary and a second pass over the corpus
//! A panic is reported as `panic`, an unopenable document on its own
//! row at page `-1`.
//!
//! Both quantities are emitted because they move independently and the recipe
//! this implements is explicit that either alone is blind: coverage counts
//! pixels under a threshold, so it measures edge softness as much as ink and
//! **saturates at 1.0 on a scanned page**, where tone can still move 60+ grey
//! levels. Flagging is on either; RANKING is on tone.
//!
//! Usage: render_sig <manifest> <out.tsv> [max_pages]
#[cfg(feature = "rendering")]
fn run() -> i32 {
    use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
    use pdf_oxide::PdfDocument;
    use std::io::Write;

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: render_sig <manifest> <out.tsv> [max_pages]");
        return 2;
    }
    let manifest = std::fs::read_to_string(&args[1]).expect("manifest");
    let mut out = std::fs::File::create(&args[2]).expect("out");
    let max_pages: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
    writeln!(out, "path\tpage\tw\th\tmean_r\tmean_g\tmean_b\tnonwhite\twhy").unwrap();

    // Tabs and newlines would split the row into columns that are not columns.
    fn one_line(s: &str) -> String {
        s.chars()
            .map(|c| if c.is_control() || c == '\t' { ' ' } else { c })
            .collect::<String>()
            .trim()
            .to_string()
    }

    // Raw premultiplied RGBA, so the signature is computed from pixels rather
    // than from a PNG encoder's output — an encoder change would otherwise
    // register as a rendering difference. `RawRgba8` and the public `data` /
    // `width` / `height` / `format` fields are present in both arms, which is
    // what makes the same probe source build against each.
    // Built by mutating a default rather than with struct-update syntax:
    // `RenderOptions` carries a private field, so `..Default::default()` is
    // rejected outside the crate.
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;

    for line in manifest.lines() {
        let path = line.trim();
        if path.is_empty() {
            continue;
        }
        let doc = match std::panic::catch_unwind(|| PdfDocument::open(path)) {
            Ok(Ok(d)) => d,
            Ok(Err(e)) => {
                let why = one_line(&format!("open: {e}"));
                writeln!(out, "{path}\t-1\t0\t0\t0\t0\t0\t0\t{why}").unwrap();
                continue;
            },
            Err(_) => {
                writeln!(out, "{path}\t-1\t0\t0\t0\t0\t0\t0\topen: panic").unwrap();
                continue;
            },
        };
        let _ = doc.authenticate(b"");
        let pages = doc.page_count().unwrap_or(0).min(max_pages);
        for pg in 0..pages {
            let rendered = std::panic::catch_unwind(|| render_page(&doc, pg, &opts));
            let img = match rendered {
                Ok(Ok(img)) => img,
                Ok(Err(e)) => {
                    let why = one_line(&format!("render: {e}"));
                    writeln!(out, "{path}\t{pg}\t-1\t0\t0\t0\t0\t0\t{why}").unwrap();
                    continue;
                },
                Err(_) => {
                    writeln!(out, "{path}\t{pg}\t-1\t0\t0\t0\t0\t0\trender: panic").unwrap();
                    continue;
                },
            };
            if img.format != ImageFormat::RawRgba8 || img.data.len() < 4 {
                let why = one_line(&format!(
                    "render: {:?} of {} bytes, wanted RawRgba8",
                    img.format,
                    img.data.len()
                ));
                writeln!(out, "{path}\t{pg}\t-2\t0\t0\t0\t0\t0\t{why}").unwrap();
                continue;
            }
            let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
            let mut nonwhite = 0u64;
            let n = (img.data.len() / 4) as u64;
            for px in img.data.as_chunks::<4>().0 {
                // Premultiplied over white: out = c + (255 - a).
                let a = px[3] as u32;
                let r = (px[0] as u32 + 255 - a).min(255);
                let g = (px[1] as u32 + 255 - a).min(255);
                let b = (px[2] as u32 + 255 - a).min(255);
                sr += r as u64;
                sg += g as u64;
                sb += b as u64;
                if r < 250 || g < 250 || b < 250 {
                    nonwhite += 1;
                }
            }
            writeln!(
                out,
                "{path}\t{pg}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.6}\t",
                img.width,
                img.height,
                sr as f64 / n as f64,
                sg as f64 / n as f64,
                sb as f64 / n as f64,
                nonwhite as f64 / n as f64
            )
            .unwrap();
        }
    }
    out.flush().ok();
    // Sentinel last, so a truncated run is detectable.
    std::fs::write(format!("{}.DONE", args[2]), b"ok").ok();
    0
}

#[cfg(not(feature = "rendering"))]
fn run() -> i32 {
    eprintln!("render_sig needs --features rendering");
    2
}

fn main() {
    std::process::exit(run());
}
