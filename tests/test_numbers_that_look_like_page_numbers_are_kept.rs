//! Lines that look like page numbers (an equation number, a count, "Page 3")
//! are content: Markdown output and the Markdown cleanup keep them.

mod layout_support;

use layout_support::{page, run};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    vec![
        ("extract_text", doc.extract_text(0).unwrap()),
        ("text", doc.to_plain_text(0, &opts).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

#[test]
fn test_numbers_standing_alone_in_the_body_are_kept() {
    let runs = vec![
        run(72.0, 700.0, 10.0, "The energy balance is written as"),
        run(250.0, 676.0, 10.0, "E = m c"),
        run(520.0, 676.0, 10.0, "(12)"),
        run(72.0, 640.0, 10.0, "Column of counts follows"),
        run(100.0, 620.0, 10.0, "42"),
        run(100.0, 606.0, 10.0, "7"),
        run(72.0, 580.0, 10.0, "Page 3"),
        run(72.0, 560.0, 10.0, "- 4 -"),
        run(72.0, 540.0, 10.0, "[5]"),
    ];
    for (what, out) in surfaces(page(&runs)) {
        for kept in ["(12)", "42", "7", "Page 3", "4 -", "[5]"] {
            assert!(
                out.replace("\\[", "[").replace("\\]", "]").contains(kept),
                "{what} deleted {kept:?}: {out:?}"
            );
        }
    }
}

#[test]
fn test_the_markdown_cleanup_keeps_lines_that_look_like_page_numbers() {
    let text = "Equation\n\n(12)\n\n42\n\nPage 3\n\n- 4 -\n\n[5]\n\nEnd";
    let out = pdf_oxide::converters::cleanup_markdown(text);
    for kept in ["(12)", "42", "Page 3", "- 4 -", "[5]"] {
        assert!(out.contains(kept), "cleanup deleted {kept:?}: {out:?}");
    }
}
