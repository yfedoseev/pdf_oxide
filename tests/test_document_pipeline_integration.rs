//! Integration tests for the text pipeline behind `PdfDocument`'s conversion
//! methods (`to_markdown`, `to_html`, `to_plain_text`) on a real document.
//!
//! The fixture is tracked (`tests/fixtures/TRACKED_PDFS.txt`), so a missing
//! file is a broken checkout and fails loudly rather than skipping.

#![allow(clippy::field_reassign_with_default)]

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

const FIXTURE: &str = "tests/fixtures/1008.3918v2.pdf";

fn open_fixture() -> PdfDocument {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    PdfDocument::open(&path).expect("the tracked fixture opens")
}

fn has_words(s: &str) -> bool {
    s.chars().any(|c| c.is_alphanumeric())
}

#[test]
fn test_document_to_markdown_produces_output() {
    let doc = open_fixture();
    let markdown = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("to_markdown on page 0");
    assert!(has_words(&markdown), "markdown carries the page's words");
}

#[test]
fn test_document_to_html_produces_output() {
    let doc = open_fixture();
    let html = doc
        .to_html(0, &ConversionOptions::default())
        .expect("to_html on page 0");
    assert!(has_words(&html), "html carries the page's words");
    assert!(html.contains('<') && html.contains('>'), "html carries markup");
}

#[test]
fn test_document_to_plain_text_produces_output() {
    let doc = open_fixture();
    let text = doc
        .to_plain_text(0, &ConversionOptions::default())
        .expect("to_plain_text on page 0");
    assert!(has_words(&text), "plain text carries the page's words");
    assert!(!text.contains('<'), "plain text carries no markup");
}

#[test]
fn test_conversion_options_preserved() {
    let doc = open_fixture();
    let mut without = ConversionOptions::default();
    without.detect_headings = false;
    let mut with = ConversionOptions::default();
    with.detect_headings = true;
    let md_without = doc
        .to_markdown(0, &without)
        .expect("to_markdown, headings off");
    let md_with = doc.to_markdown(0, &with).expect("to_markdown, headings on");
    assert!(has_words(&md_without) && has_words(&md_with), "both settings produce the page");
    assert!(
        !md_without.lines().any(|l| l.starts_with('#')),
        "with heading detection off no line is a heading:\n{md_without}"
    );
}

#[test]
fn test_pipeline_config_adapter() {
    // `TextPipelineConfig::from_conversion_options()` carries the legacy
    // options across.
    use pdf_oxide::pipeline::TextPipelineConfig;

    let mut options = ConversionOptions::default();
    options.detect_headings = true;
    options.preserve_layout = true;
    options.extract_tables = true;

    let config = TextPipelineConfig::from_conversion_options(&options);
    assert!(config.output.detect_headings, "detect_headings should be preserved");
    assert!(config.output.preserve_layout, "preserve_layout should be preserved");
    assert!(config.output.extract_tables, "extract_tables should be preserved");
}

#[test]
fn test_output_formats_consistent() {
    // The three surfaces carry the same words in different markup.
    let doc = open_fixture();
    let options = ConversionOptions::default();
    let markdown = doc.to_markdown(0, &options).expect("to_markdown");
    let html = doc.to_html(0, &options).expect("to_html");
    let text = doc.to_plain_text(0, &options).expect("to_plain_text");

    type Words = std::collections::BTreeSet<String>;
    let words = |s: &str| -> Words {
        s.split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 4)
            .map(|w| w.to_ascii_lowercase())
            .collect()
    };
    let (wt, wm, wh) = (words(&text), words(&markdown), words(&html));
    assert!(wt.len() >= 20, "premise: the page has words, got {}", wt.len());
    let shared = |a: &Words, b: &Words| a.intersection(b).count() as f32 / a.len() as f32;
    assert!(shared(&wt, &wm) > 0.9, "markdown keeps the text's words: {}", shared(&wt, &wm));
    assert!(shared(&wt, &wh) > 0.9, "html keeps the text's words: {}", shared(&wt, &wh));
}

#[test]
fn test_pipeline_reading_order_context() {
    use pdf_oxide::pipeline::ReadingOrderContext;

    let context = ReadingOrderContext::new().with_page(0);
    assert_eq!(context.page_number, 0, "Page number should be set");
    assert!(context.mcid_order.is_none(), "MCID order should be empty initially");
}

#[test]
fn test_extract_spans_foundation() {
    // `extract_spans` is the foundation the pipeline is built on and stays
    // usable on its own.
    let doc = open_fixture();
    let spans = doc.extract_spans(0).expect("extract_spans on page 0");
    assert!(!spans.is_empty(), "the first page yields spans");
}

#[test]
fn test_multiple_pages_conversion() {
    let doc = open_fixture();
    let page_count = doc.page_count().expect("page_count");
    assert!(page_count >= 2, "premise: a multi-page fixture, got {page_count}");
    let options = ConversionOptions::default();
    let first = doc.to_markdown(0, &options).expect("first page");
    let last = doc
        .to_markdown(page_count - 1, &options)
        .expect("last page");
    assert!(has_words(&first), "first page markdown has words");
    assert!(has_words(&last), "last page markdown has words");
    assert_ne!(first, last, "two different pages convert to different markdown");
}

#[test]
fn test_markdown_output_has_content() {
    let doc = open_fixture();
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("to_markdown on page 0");
    let trimmed = md.trim();
    assert!(!trimmed.is_empty(), "Markdown should have content after trimming");
    assert!(has_words(trimmed), "Markdown should contain words, not only formatting");
}
