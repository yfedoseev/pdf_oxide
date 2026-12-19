//! The words that follow a subscript on the same line are kept by markdown
//! and HTML as they are by plain text.
//!
//! A subscript is a smaller run set a little below the baseline (ISO
//! 32000-1:2008 §9.3.7 text rise, or a lowered text matrix); the rest of the
//! line goes on at the body size and the baseline of the first words.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Two body lines; the first carries a subscript in its middle, drawn as its
/// own text object lowered by 2.5 pt, with the rest of the line after it.
fn page(rise_operator: bool) -> Vec<u8> {
    let sub = if rise_operator {
        "BT /F1 12 Tf 72 700 Td (Do not assert reset during power-on \\(t) Tj \
         /F1 8 Tf -2.5 Ts (POR) Tj 0 Ts /F1 12 Tf (, 10 us\\), and ensure the application can \
         tolerate shorted) Tj ET\n"
            .to_string()
    } else {
        "BT /F1 12 Tf 72 700 Td (Do not assert reset during power-on \\(t) Tj ET \
         BT /F1 8 Tf 1 0 0 1 233.4 697.5 Tm (POR) Tj ET \
         BT /F1 12 Tf 1 0 0 1 249.4 700 Tm (, 10 us\\), and ensure the application can \
         tolerate shorted) Tj ET\n"
            .to_string()
    };
    one_page(&format!("{sub}BT /F1 12 Tf 72 686 Td (pins during power-on reset.) Tj ET\n"))
}

#[test]
fn test_text_after_a_subscript_is_kept_in_markdown_and_html() {
    let opts = Default::default();
    let mut failures = Vec::new();
    for rise_operator in [true, false] {
        let doc = PdfDocument::from_bytes(page(rise_operator)).unwrap();
        for (surface, out) in [
            ("text", doc.extract_text(0).unwrap()),
            ("markdown", doc.to_markdown(0, &opts).unwrap()),
            ("html", doc.to_html(0, &opts).unwrap()),
        ] {
            for word in ["POR", "ensure", "tolerate", "shorted", "pins"] {
                if !out.contains(word) {
                    failures.push(format!(
                        "rise_operator={rise_operator} {surface}: lost {word:?} in {out:?}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
