//! Markdown and HTML make the same untagged lines headings: a one-character
//! Chinese title set large, and a long Chinese title set a little over a small
//! body. Layout decides (a single line, larger than the body by a ratio, not
//! ending a sentence), not a count of characters.

mod common;

use common::scripts::{type0_page, Placed};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page(title: &str, title_size: f32, body_size: f32) -> Vec<u8> {
    let mut runs = vec![Placed {
        x: 72.0,
        y: 700.0,
        size: title_size,
        text: title.to_string(),
    }];
    for k in 0..6 {
        runs.push(Placed {
            x: 72.0,
            y: 670.0 - (body_size + 2.0) * k as f32,
            size: body_size,
            text: "园中河水清晨光线石路安静小窗桌上纸张绿田风后沿着园中河水清晨光线石路"
                .to_string(),
        });
    }
    type0_page(&runs, false)
}

fn decisions(title: &str, title_size: f32, body_size: f32) -> (bool, bool) {
    let doc = PdfDocument::from_bytes(page(title, title_size, body_size)).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    (
        md.lines().any(|l| l.starts_with('#') && l.contains(title)),
        html.lines()
            .any(|l| l.starts_with("<h") && l.contains(title)),
    )
}

#[test]
fn test_markdown_and_html_agree_on_untagged_cjk_headings() {
    let long: String = "园中河水清晨光线石路安静小窗桌上纸张绿田风后沿着"
        .chars()
        .cycle()
        .take(41)
        .collect();
    for (title, size, body) in [
        ("序", 20.0, 10.0),
        (long.as_str(), 13.0, 7.0),
        ("园中河水", 16.0, 10.0),
    ] {
        let (md, html) = decisions(title, size, body);
        assert_eq!(md, html, "{title:?}: markdown says {md}, html says {html}");
        // A title set that far over its body is a heading.
        assert!(md, "{title:?} is no heading");
    }
}

/// Parity with Latin `Fig 1`: a short label that is a word and a number is not
/// a title at any size the text around it is set in a body 2x smaller.
#[test]
fn test_a_figure_label_is_no_heading_in_either_surface() {
    for label in ["図1", "表1", "注2", "1章"] {
        let (md, html) = decisions(label, 20.0, 10.0);
        assert!(!md && !html, "{label}: markdown {md}, html {html}");
    }
}
