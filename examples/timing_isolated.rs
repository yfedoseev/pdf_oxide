//! Per-surface cost with a **cold cache for every surface**.
//!
//! `timing_sig` measures the three surfaces against one `PdfDocument`, in the
//! order text → markdown → html. That made `extract_text` look like the
//! expensive one (75.7 s of a 121.8 s corpus total on v0.3.78, against 23.4 s
//! for markdown), and the obvious explanation is that whichever surface runs
//! first pays to warm `page_spans_cache` and the other two ride it.
//!
//! **That explanation is a hypothesis and this probe is what tests it.** Each
//! surface is measured against its **own freshly parsed document**, so no
//! surface can be charged or credited for another's cache. If the ordering
//! story is right, the four numbers come out close together. If `extract_text`
//! is still several times `to_markdown` on a cold cache, then text extraction
//! genuinely does more work than the converter built on top of it — which is
//! the shape reported elsewhere (char-to-word assembly dominating `extract_text`
//! CPU, with `extract_spans` far cheaper than `extract_text` while returning
//! more content).
//!
//! `extract_spans` is measured too, as the floor: it is the stage all three
//! surfaces are built on, so nothing can legitimately be cheaper than it.
//!
//! Writes `path<TAB>pages<TAB>spans_ms<TAB>text_ms<TAB>md_ms<TAB>html_ms<TAB>spans_n<TAB>text_len<TAB>md_len<TAB>html_len<TAB>status`.
//!
//! At the end it prints, for each surface, the documents measured, the mean
//! and the p50 / p95 / p99 / max of the per-document times (nearest rank),
//! and the slowest documents: a mean over a corpus with a long tail says
//! little about the document a reader opens. The work and the process model
//! are printed with them.
//!
//! Usage: timing_isolated <manifest> <out.tsv> [max_pages]
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;
use std::io::Write;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: timing_isolated <manifest> <out.tsv> [max_pages]");
        std::process::exit(2);
    }
    let manifest = std::fs::read_to_string(&args[1]).expect("manifest");
    let max_pages: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(20);
    let mut out = std::fs::File::create(&args[2]).expect("out");
    writeln!(
        out,
        "path\tpages\tspans_ms\ttext_ms\tmd_ms\thtml_ms\tspans_n\ttext_len\tmd_len\thtml_len\tstatus"
    )
    .unwrap();

    // Per surface: (microseconds, path) of every document measured: whole
    // milliseconds would put most documents of a fast corpus at 0 or 1.
    let mut times: [Vec<(u128, String)>; 4] = Default::default();
    for line in manifest.lines() {
        let path = line.trim();
        if path.is_empty() {
            continue;
        }
        let Ok(bytes) = std::fs::read(path) else {
            writeln!(out, "{path}\t0\t0\t0\t0\t0\t0\t0\t0\t0\tunreadable").unwrap();
            continue;
        };

        // A fresh document per surface. `from_bytes` takes the bytes by value,
        // so each gets its own clone — that is the point, not an accident.
        let fresh = |b: &Vec<u8>| -> Option<PdfDocument> {
            let d = PdfDocument::from_bytes(b.clone()).ok()?;
            let _ = d.authenticate(b"");
            Some(d)
        };

        let Some(probe) = fresh(&bytes) else {
            writeln!(out, "{path}\t0\t0\t0\t0\t0\t0\t0\t0\t0\tparse_error").unwrap();
            out.flush().ok();
            continue;
        };
        let pages = probe.page_count().unwrap_or(0);
        let n = pages.min(max_pages);
        drop(probe);
        let opts = ConversionOptions::default();

        let mut spans_ms = 0u128;
        let mut spans_us = 0u128;
        let mut spans_n = 0usize;
        if let Some(doc) = fresh(&bytes) {
            let t = Instant::now();
            for p in 0..n {
                if let Ok(v) = doc.extract_spans(p) {
                    spans_n += v.len();
                }
            }
            let d = t.elapsed();
            spans_ms = d.as_millis();
            spans_us = d.as_micros();
        }

        let mut text_ms = 0u128;
        let mut text_us = 0u128;
        let mut text_len = 0usize;
        if let Some(doc) = fresh(&bytes) {
            let t = Instant::now();
            for p in 0..n {
                if let Ok(s) = doc.extract_text(p) {
                    text_len += s.len();
                }
            }
            let d = t.elapsed();
            text_ms = d.as_millis();
            text_us = d.as_micros();
        }

        let mut md_ms = 0u128;
        let mut md_us = 0u128;
        let mut md_len = 0usize;
        if let Some(doc) = fresh(&bytes) {
            let t = Instant::now();
            for p in 0..n {
                if let Ok(s) = doc.to_markdown(p, &opts) {
                    md_len += s.len();
                }
            }
            let d = t.elapsed();
            md_ms = d.as_millis();
            md_us = d.as_micros();
        }

        let mut html_ms = 0u128;
        let mut html_us = 0u128;
        let mut html_len = 0usize;
        if let Some(doc) = fresh(&bytes) {
            let t = Instant::now();
            for p in 0..n {
                if let Ok(s) = doc.to_html(p, &opts) {
                    html_len += s.len();
                }
            }
            let d = t.elapsed();
            html_ms = d.as_millis();
            html_us = d.as_micros();
        }

        writeln!(
            out,
            "{path}\t{pages}\t{spans_ms}\t{text_ms}\t{md_ms}\t{html_ms}\t{spans_n}\t{text_len}\t{md_len}\t{html_len}\tok"
        )
        .unwrap();
        out.flush().ok();
        for (k, us) in [spans_us, text_us, md_us, html_us].into_iter().enumerate() {
            times[k].push((us, path.to_string()));
        }
    }
    eprintln!(
        "work: pages 0..min(pages, {max_pages}) of each document, one surface at a time; \
         process model: one process, one thread, a freshly parsed document per surface"
    );
    for (name, mut t) in ["spans", "text", "markdown", "html"].into_iter().zip(times) {
        let us: Vec<u128> = t.iter().map(|(u, _)| *u).collect();
        let Some(s) = summary(&us) else { continue };
        let ms = |v: u128| v as f64 / 1000.0;
        eprintln!(
            "{name}: n={} mean={:.3} ms p50={:.3} p95={:.3} p99={:.3} max={:.3} ms",
            s.n,
            s.mean / 1000.0,
            ms(s.p50),
            ms(s.p95),
            ms(s.p99),
            ms(s.max)
        );
        t.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for (u, path) in t.iter().take(10) {
            eprintln!("  slowest {name}: {:.3} ms {path}", *u as f64 / 1000.0);
        }
    }
}

/// The count, mean and nearest-rank percentiles of a set of times.
#[derive(Debug, PartialEq)]
struct Summary {
    n: usize,
    mean: f64,
    p50: u128,
    p95: u128,
    p99: u128,
    max: u128,
}

/// The nearest-rank `q`-th percentile of sorted values: the smallest value
/// at or above which `q` per cent of the values lie, `ceil(q/100 * n)`-th.
fn percentile(sorted: &[u128], q: u32) -> u128 {
    let n = sorted.len();
    let rank = (q as usize * n).div_ceil(100).clamp(1, n);
    sorted[rank - 1]
}

fn summary(values: &[u128]) -> Option<Summary> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    Some(Summary {
        n: sorted.len(),
        mean: sorted.iter().sum::<u128>() as f64 / sorted.len() as f64,
        p50: percentile(&sorted, 50),
        p95: percentile(&sorted, 95),
        p99: percentile(&sorted, 99),
        max: *sorted.last().unwrap(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_percentiles_are_nearest_rank() {
        let v: Vec<u128> = (1..=100).collect();
        let s = summary(&v).unwrap();
        assert_eq!((s.n, s.p50, s.p95, s.p99, s.max), (100, 50, 95, 99, 100));
        assert!((s.mean - 50.5).abs() < 1e-9);
    }

    #[test]
    fn test_a_long_tail_shows_in_the_percentiles_not_the_median() {
        let mut v = vec![10u128; 98];
        v.extend([5_000, 20_000]);
        let s = summary(&v).unwrap();
        assert_eq!((s.p50, s.p95, s.p99, s.max), (10, 10, 5_000, 20_000));
    }

    #[test]
    fn test_one_value_is_every_percentile_and_none_is_no_summary() {
        assert_eq!(summary(&[7]).map(|s| (s.p50, s.p99, s.max)), Some((7, 7, 7)));
        assert_eq!(summary(&[]), None);
    }
}
