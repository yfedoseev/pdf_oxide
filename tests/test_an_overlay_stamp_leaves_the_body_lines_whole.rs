//! A stamp drawn over the body, the same text at the same place on most
//! pages, is not part of the lines it covers: it is read as a block of its
//! own, after the page, and is never a heading.

mod layout_support;

use layout_support::{pages_from_streams, run};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const BODY: [&str; 5] = [
    "(a) outer element",
    "element that lies partly or wholly outside the frame but touches it",
    "(b) finished item whose description runs on across the page under the stamp",
    "element that has passed through every step of assembly including wrapping",
    "(c) sealed",
];

/// A word that differs from page to page, ending each body line, as a body's
/// text differs from one page to the next.
fn page_word(page: usize) -> &'static str {
    ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"][page % 6]
}

/// A page of five body lines, a stamp over the middle ones when `stamped`.
fn page_stream(page: usize, stamped: bool) -> String {
    let mut c = String::new();
    for (i, line) in BODY.iter().enumerate() {
        let r = run(72.0, 700.0 - 14.0 * i as f32, 10.0, &format!("{line} {}", page_word(page)));
        c.push_str(&format!(
            "BT /F1 {} Tf 1 0 0 1 {} {} Tm ({}) Tj ET\n",
            r.size, r.x, r.y, r.text
        ));
    }
    if stamped {
        c.push_str("BT /F2 16 Tf 1 0 0 rg 1 0 0 1 170 664 Tm (SAMPLE COPY NOTICE) Tj ET\n");
        c.push_str("BT /F2 14 Tf 1 0 0 rg 1 0 0 1 190 652 Tm ((copies.example.test)) Tj ET\n");
    }
    c
}

fn document(pages: usize, stamped: bool) -> PdfDocument {
    let contents: Vec<String> = (0..pages).map(|p| page_stream(p, stamped)).collect();
    PdfDocument::from_bytes(pages_from_streams(&contents)).unwrap()
}

/// The surfaces that set a block of text out line by line. The plain-text
/// converter is left out: it sets a page out in rows by design and joins the
/// runs that share a baseline.
fn surfaces(doc: &PdfDocument, page: usize) -> Vec<(&'static str, String)> {
    let opts = ConversionOptions::default();
    vec![
        ("extract_text", doc.extract_text(page).unwrap()),
        ("markdown", doc.to_markdown(page, &opts).unwrap()),
        ("html", doc.to_html(page, &opts).unwrap()),
    ]
}

/// The stamp is read after the body, as a block of its own: every body line
/// comes before it, and no line holds both its words and the body's.
fn stamp_is_a_block_of_its_own(what: &str, out: &str) {
    let stamp = out.find("SAMPLE COPY NOTICE");
    assert!(stamp.is_some(), "{what} lost the stamp: {out:?}");
    let last_body = out.rfind("(c) sealed").expect("last body line");
    assert!(stamp > Some(last_body), "{what}: the stamp is read inside the body: {out:?}");
    // Markdown and HTML run a paragraph's lines together, so only the plain
    // text keeps lines to judge.
    if what != "extract_text" {
        return;
    }
    for block in out.split('\n') {
        let stamp = block.contains("COPY NOTICE") || block.contains("copies.example");
        let body = block.contains("finished item")
            || block.contains("element that")
            || block.contains("(c) sealed");
        assert!(!(stamp && body), "{what}: the stamp is merged into body text: {out:?}");
    }
}

#[test]
fn test_a_stamp_repeated_over_the_body_is_read_apart_from_the_lines_it_covers() {
    let doc = document(4, true);
    for page in 0..4 {
        for (what, out) in surfaces(&doc, page) {
            for body in BODY {
                assert!(
                    out.contains(&format!("{body} {}", page_word(page))),
                    "{what}: the line {body:?} is cut: {out:?}"
                );
            }
            stamp_is_a_block_of_its_own(what, &out);
        }
    }
}

#[test]
fn test_a_stamp_repeated_over_the_body_is_not_a_heading() {
    let doc = document(4, true);
    let md = doc.to_markdown(1, &ConversionOptions::default()).unwrap();
    assert!(
        md.lines()
            .filter(|l| l.starts_with('#'))
            .all(|l| !l.contains("SAMPLE")),
        "the stamp became a heading: {md:?}"
    );
}

#[test]
fn test_a_stamp_repeated_over_the_body_is_left_out_when_artifacts_are_not_wanted() {
    let doc = document(4, true);
    let opts = ConversionOptions {
        include_artifacts: false,
        ..ConversionOptions::default()
    };
    for (what, out) in [
        ("text", doc.to_plain_text(2, &opts).unwrap()),
        ("markdown", doc.to_markdown(2, &opts).unwrap()),
        ("html", doc.to_html(2, &opts).unwrap()),
        ("extract_text", doc.extract_text_with_options(2, &opts).unwrap()),
    ] {
        assert!(!out.contains("COPY NOTICE"), "{what} kept the stamp: {out:?}");
        for body in BODY {
            assert!(out.contains(body), "{what}: the line {body:?} is lost: {out:?}");
        }
        assert!(out.contains(page_word(2)), "{what}: {out:?}");
    }
}

#[test]
fn test_text_drawn_over_the_body_on_one_page_only_is_left_where_it_is() {
    // Guard: one page is no repetition, so nothing marks the text a stamp.
    let doc = document(1, true);
    let spans = doc.extract_spans(0).unwrap();
    assert!(spans.iter().all(|s| s.artifact_type.is_none()), "{spans:?}");
}

#[test]
fn test_body_lines_repeated_on_every_page_are_not_taken_for_a_stamp() {
    // Guard: the same five lines at the same place on four pages, with
    // nothing drawn over them, are content.
    let doc = document(4, false);
    for page in 0..4 {
        let spans = doc.extract_spans(page).unwrap();
        assert!(spans.iter().all(|s| s.artifact_type.is_none()), "page {page}: {spans:?}");
    }
}
