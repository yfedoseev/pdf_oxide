//! A schematic's part labels, drawn turned a quarter (text running up the
//! page), each a value and a reference stacked as two lines of the turned
//! text, read as two words, never glued into one.
//!
//! The geometry is a schematic sheet's row of capacitors: at 5 pt, the value
//! (`100uF`) on one turned line and the reference (`C35`) on the next, 2.5 pt
//! further across, the reference starting a little up the value's line, and
//! the part's pin number drawn at a tenth of a point beside them. Read as one
//! line, the two ran together: `100uFC35`.

mod common;

use common::one_page;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A run of `size` turned a quarter counter-clockwise, its baseline at `x`,
/// starting at `y`.
fn turned(size: f32, x: f32, y: f32, text: &str) -> String {
    format!("BT /F1 {size} Tf 0 1 -1 0 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
}

fn page() -> Vec<u8> {
    let mut content =
        String::from("BT /F1 10 Tf 72 720 Td (Power supply decoupling, sheet two) Tj ET\n");
    // Rows of parts down the sheet, each a pin number, a value and a label.
    for row in 0..6 {
        let y = 566.89 - 60.0 * row as f32;
        for (i, x) in [144.29_f32, 169.49, 194.69, 219.89].into_iter().enumerate() {
            // The part's pin number, drawn at a tenth of a point.
            content.push_str(&turned(0.1, x - 11.81, y, "1"));
            content.push_str(&turned(5.01, x, y, "100uF"));
            content.push_str(&turned(5.01, x + 7.56, y + 3.09, &format!("C{}", 35 + i)));
        }
    }
    content.push_str("BT /F1 10 Tf 72 180 Td (Each part is placed near its pin.) Tj ET\n");
    one_page(&content)
}

#[test]
fn test_rotated_part_labels_beside_their_values_stay_apart() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        let words: Vec<&str> = out
            .split(|c: char| c.is_whitespace() || c == '<' || c == '>' || c == '|')
            .collect();
        for i in 0..4 {
            let label = format!("C{}", 35 + i);
            assert!(
                words.contains(&label.as_str()),
                "{name}: {label} is a word of its own: {out:?}"
            );
        }
        assert_eq!(
            words.iter().filter(|w| **w == "100uF").count(),
            24,
            "{name}: every value is a word of its own: {out:?}"
        );
    }
}

/// One part on its own, under the sheet's file name: the value and the label
/// beside it, read one after the other across the page, are two words.
#[test]
fn test_a_turned_value_and_the_label_beside_it_read_as_two_words() {
    let content = format!(
        "BT /F1 5.01 Tf 1 0 0 1 72 720 Tm (power-rail.sch) Tj ET\n{}{}",
        turned(5.01, 144.29, 566.89, "100uF"),
        turned(5.01, 151.85, 569.98, "C35")
    );
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(
            !out.contains("100uFC35") && out.contains("100uF") && out.contains("C35"),
            "{name}: the value and the label are two words: {out:?}"
        );
    }
}

/// A turned label wrapped with a hyphen onto its next turned line reads as
/// one word, as a wrap does in upright text.
#[test]
fn test_a_turned_label_wrapped_with_a_hyphen_reads_as_one_word() {
    let content = format!(
        "BT /F1 5.01 Tf 1 0 0 1 72 720 Tm (power-rail.sch) Tj ET\n{}{}",
        turned(5.01, 144.29, 566.89, "Inter-"),
        turned(5.01, 151.85, 566.89, "national")
    );
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(
        !text.contains("Inter- national")
            && (text.contains("Inter-national") || text.contains("International")),
        "{text:?}"
    );
}
