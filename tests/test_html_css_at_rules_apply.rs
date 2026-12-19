//! At-rules in an HTML document's CSS take effect when it is converted to PDF.
//!
//! The converter handed the parsed stylesheet straight to the cascade, which
//! reads only top-level style rules, so every rule inside `@media print` or
//! `@supports` was dropped. The page size was fixed at A4, whatever
//! `@page { size }` asked for. An `@font-face` naming a registered font under
//! another family name was ignored. A stylesheet the converter cannot load (an
//! `@import`, an `@font-face` `url()` source) was dropped without a word.

use pdf_oxide::api::Pdf;
use pdf_oxide::extractors::warnings::drain_global_warnings;
use pdf_oxide::PdfDocument;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");
const DEJAVU_MONO: &[u8] = include_bytes!("fixtures/fonts/DejaVuSansMono.ttf");

fn convert(html: &str, css: &str) -> PdfDocument {
    let pdf = Pdf::from_html_css_with_fonts(
        html,
        css,
        vec![
            ("DejaVu Sans".to_string(), DEJAVU.to_vec()),
            ("DejaVu Sans Mono".to_string(), DEJAVU_MONO.to_vec()),
        ],
    )
    .expect("convert");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("re-open")
}

fn content(doc: &PdfDocument) -> String {
    String::from_utf8_lossy(&doc.get_page_content_data(0).expect("content")).into_owned()
}

fn aspect(doc: &PdfDocument) -> f32 {
    let (x0, y0, x1, y1) = doc.get_page_media_box(0).expect("media box");
    (x1 - x0) / (y1 - y0)
}

#[test]
fn test_rules_inside_matching_media_and_supports_blocks_apply() {
    let doc = convert("<p>Printed</p>", "@media print { p { color: red } }");
    assert!(content(&doc).contains("1 0 0 rg"), "@media print rule lost:\n{}", content(&doc));

    let doc = convert("<p>Flexible</p>", "@supports (display: flex) { p { color: red } }");
    assert!(content(&doc).contains("1 0 0 rg"), "@supports rule lost:\n{}", content(&doc));

    // **The control.** A block for another medium stays out.
    let doc = convert("<p>Screen only</p>", "@media screen { p { color: red } }");
    assert!(!content(&doc).contains("1 0 0 rg"), "@media screen rule applied to print");
}

#[test]
fn test_page_size_comes_from_the_page_rule() {
    // Letter is 8.5 × 11 in; A4, the default, is 210 × 297 mm.
    let letter = aspect(&convert("<p>Letter</p>", "@page { size: letter }"));
    assert!((letter - 8.5 / 11.0).abs() < 0.005, "letter aspect {letter}");

    let landscape = aspect(&convert("<p>Wide</p>", "@page { size: A4 landscape }"));
    assert!((landscape - 297.0 / 210.0).abs() < 0.005, "A4 landscape aspect {landscape}");

    let default = aspect(&convert("<p>Default</p>", ""));
    assert!((default - 210.0 / 297.0).abs() < 0.005, "default aspect {default}");
}

#[test]
fn test_font_face_local_source_names_a_registered_font() {
    let doc = convert(
        "<p><code>mono</code></p>",
        "@font-face { font-family: Code; src: local(\"DejaVu Sans Mono\") } code { font-family: Code }",
    );
    let spans = doc.extract_spans(0).expect("spans");
    let mono = spans
        .iter()
        .find(|s| s.text.contains("mono"))
        .expect("span");
    assert!(mono.font_name.contains("Mono"), "drawn in {}", mono.font_name);
}

#[test]
fn test_a_stylesheet_that_cannot_be_loaded_is_reported() {
    let _ = drain_global_warnings();
    convert(
        "<p>Text</p>",
        "@import url(\"theme.css\"); @font-face { font-family: Web; src: url(\"web.woff2\") }",
    );
    let messages: Vec<String> = drain_global_warnings()
        .into_iter()
        .map(|w| w.message)
        .collect();
    assert!(
        messages.iter().any(|m| m.contains("theme.css")),
        "@import unreported: {messages:?}"
    );
    assert!(
        messages.iter().any(|m| m.contains("web.woff2")),
        "font url unreported: {messages:?}"
    );
}
