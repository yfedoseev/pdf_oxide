//! Many runs drawn over other text and repeated from page to page, at
//! places that drift, do not make the reading of a document cost more than
//! its size: four times the pages cost far less than sixteen times as much.

mod common;

mod layout_support;

use layout_support::pages_from_streams;
use pdf_oxide::PdfDocument;
use std::time::Duration;

/// `pages` pages of `pairs` pairs of runs, each pair one run over another.
/// The texts repeat on every page; their places drift page by page, so no
/// two pages agree on where a text stands.
fn hostile(pages: usize, pairs: usize) -> Vec<u8> {
    let contents: Vec<String> = (0..pages)
        .map(|p| {
            let mut c = String::new();
            for k in 0..pairs {
                let x = 20.0 + ((p * 37 + k * 11) % 400) as f32;
                let y = 100.0 + ((p * 53 + k * 7) % 600) as f32;
                c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm (under {k}) Tj ET\n"));
                c.push_str(&format!(
                    "BT /F1 10 Tf 1 0 0 1 {} {} Tm (over {k}) Tj ET\n",
                    x + 4.0,
                    y + 2.0
                ));
            }
            c
        })
        .collect();
    pages_from_streams(&contents)
}

/// The time to read the first page of a document of `pages` pages, which
/// reads the whole document's chrome once.
fn time_for(pages: usize) -> Duration {
    let doc = PdfDocument::from_bytes(hostile(pages, 60)).unwrap();
    let started = common::cost::thread_cpu();
    let spans = doc.extract_spans(0).unwrap();
    assert!(!spans.is_empty());
    common::cost::thread_cpu().saturating_sub(started)
}

/// A guard: the work is linear in the pages by construction (one hit per
/// page and text, a grid for the places), so quadruple the pages is not
/// sixteen times the time.
#[test]
fn test_many_overlapping_repeated_runs_are_read_in_time_that_grows_with_the_pages() {
    let (small, large) = common::cost::least_costs(|| time_for(75), || time_for(300));
    let small = small.max(Duration::from_millis(20));
    assert!(
        large < small * 12,
        "four times the pages took {large:?} against {small:?}: more than linear growth"
    );
}
