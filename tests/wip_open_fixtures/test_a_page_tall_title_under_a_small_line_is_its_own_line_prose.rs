//! A page-tall title under a small line. The text
//! is running prose set to a measure, so that no layout is a table by accident.

mod layout_support;

use layout_support::{bold, page, prose_line, run};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    vec![
        ("extract_text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

#[test]
fn test_a_page_tall_title_under_a_small_line_is_its_own_line() {
    let mut runs = vec![
        run(72.0, 740.0, 8.0, "Journal of Examples volume four"),
        bold(72.0, 690.0, 36.0, "Section Title Words"),
        run(30.0, 700.0, 8.0, "12"),
    ];
    for i in 0..10 {
        runs.push(run(72.0, 640.0 - 13.0 * i as f32, 10.0, &prose_line(1, i, 10.0, 440.0)));
    }
    for (what, out) in surfaces(page(&runs)) {
        assert!(!out.contains("fourSection"), "{what}: {out:?}");
        assert!(
            !out.contains("volume four Section") && !out.contains("volume four 12"),
            "{what} glued the title to the small line: {out:?}"
        );
    }
    let md = PdfDocument::from_bytes(page(&runs))
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    assert!(
        md.lines().any(|l| l.starts_with('#') && l.contains("Section Title Words")),
        "the title lost its heading: {md:?}"
    );
}

