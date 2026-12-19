//! Every character the span layer finds on a page reaches the text, the
//! Markdown and the HTML: no run is lost between extraction and output.
//! Spaces aside, each surface holds at least as many of each character as
//! the spans do.

mod common;

use common::sized_page;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use std::collections::BTreeMap;

fn bag(s: &str) -> BTreeMap<char, usize> {
    let mut m = BTreeMap::new();
    for c in s.chars().filter(|c| !c.is_whitespace()) {
        *m.entry(c).or_insert(0) += 1;
    }
    m
}

fn strip_tags(s: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {},
        }
    }
    out
}

/// The characters of `want` that `got` lacks, with how many.
fn missing(want: &str, got: &str) -> Vec<String> {
    let have = bag(got);
    bag(want)
        .into_iter()
        .filter_map(|(c, n)| {
            let h = have.get(&c).copied().unwrap_or(0);
            (h < n).then(|| format!("{c:?} x{}", n - h))
        })
        .collect()
}

fn assert_every_character_kept(content: &str, page_entries: &str, extra: &[String]) {
    let pdf = sized_page(content, (400.0, 760.0), page_entries, "", extra);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let spans: String = doc
        .extract_spans(0)
        .expect("spans")
        .iter()
        .map(|s| s.text.as_str())
        .collect();
    assert!(!spans.trim().is_empty(), "the page has spans");
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("md", doc.to_markdown(0, &opts).expect("md")),
        ("html", strip_tags(&doc.to_html(0, &opts).expect("html"))),
    ] {
        let lost = missing(&spans, &out);
        assert!(lost.is_empty(), "{name} lost {lost:?}\nspans: {spans:?}\n{name}: {out:?}");
    }
}

#[test]
fn test_the_comparison_reports_a_lost_character() {
    assert_eq!(missing("abc", "ab"), vec!["'c' x1".to_string()]);
    assert!(missing("ab c", "abc").is_empty());
}

#[test]
fn test_a_run_partly_under_a_link_keeps_its_uncovered_part() {
    let annot = "<< /Type /Annot /Subtype /Link /Rect [40 695 130 715] /Border [0 0 0] \
                 /A << /S /URI /URI (https://example.org/a) >> >>"
        .to_string();
    assert_every_character_kept(
        "BT /F1 12 Tf 40 700 Td (Mary Green, Thomas Brown Hill) Tj ET",
        "/Annots [6 0 R]",
        &[annot],
    );
}

#[test]
fn test_a_short_run_between_two_columns_is_kept() {
    assert_every_character_kept(
        "BT /F1 10 Tf 40 700 Td (see the map on page 1) Tj ET\n\
         BT /F1 10 Tf 150 700 Td (12 for a) Tj ET\n\
         BT /F1 10 Tf 210 700 Td (longer walk) Tj ET\n\
         BT /F1 10 Tf 40 680 Td (around the lake and back again) Tj ET",
        "",
        &[],
    );
}

#[test]
fn test_a_centred_title_over_a_grid_of_names_is_kept() {
    assert_every_character_kept(
        "BT /F1 14 Tf 60 720 Td (Harbour Lights: A Study of Small) Tj ET\n\
         BT /F1 14 Tf 80 700 Td (Boats and Their Winter) Tj ET\n\
         BT /F1 14 Tf 150 680 Td (Moorings) Tj ET\n\
         BT /F1 9 Tf 50 650 Td (First Writer) Tj ET\n\
         BT /F1 9 Tf 180 650 Td (Second Writer) Tj ET\n\
         BT /F1 9 Tf 300 650 Td (Third Writer) Tj ET\n\
         BT /F1 9 Tf 50 636 Td (North College) Tj ET\n\
         BT /F1 9 Tf 180 636 Td (South College) Tj ET\n\
         BT /F1 9 Tf 300 636 Td (East College) Tj ET",
        "",
        &[],
    );
}
