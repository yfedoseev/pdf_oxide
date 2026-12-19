//! The last, short line of a hanging-indent reference entry stays in its
//! entry; the number of a displayed equation is read with the equation it
//! numbers (the same baseline), not after the next displayed line.

mod common;

use common::text_pages::{line, text_pdf};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

#[test]
fn test_the_last_line_of_a_reference_entry_stays_in_its_entry() {
    let mut page = Vec::new();
    let entries = [
        (
            "[SSB09]",
            "A. Author and B. Writer. A study of rivers and the fields beside them in the",
        ),
        (
            "[KLM11]",
            "C. Carter. Notes on the measurement of water levels in the spring and the",
        ),
        (
            "[PQR14]",
            "D. Dyer and E. Early. Seasonal records kept by hand at a small station on the",
        ),
    ];
    for (k, (label, first)) in entries.iter().enumerate() {
        let y = 700.0 - 60.0 * k as f32;
        page.push(line(72.0, y, 10.0, label));
        page.push(line(120.0, y, 10.0, first));
        page.push(line(
            120.0,
            y - 12.0,
            10.0,
            "second line of the entry runs on with more of the title and",
        ));
        page.push(line(
            120.0,
            y - 24.0,
            10.0,
            &format!("pages {}-{}, 20{:02}.", k + 1, k + 9, k + 9),
        ));
    }
    let doc = PdfDocument::from_bytes(text_pdf(&[page], &[])).unwrap();
    for out in [
        doc.to_markdown(0, &ConversionOptions::default()).unwrap(),
        doc.to_html(0, &ConversionOptions::default()).unwrap(),
    ] {
        for (k, (label, _)) in entries.iter().enumerate() {
            let at = out.find(label).unwrap();
            let last = out
                .find(&format!("pages {}-{}", k + 1, k + 9))
                .expect("last line lost");
            let between = &out[at..last];
            assert!(
                !between.contains("\n\n") && !between.contains("</p>"),
                "the last line of {label} is split from its entry: {out:?}"
            );
        }
    }
}

#[test]
fn test_an_equation_number_is_read_with_its_equation() {
    let page = vec![
        line(72.0, 700.0, 10.0, "The balance of the two sides is written as"),
        line(220.0, 660.0, 10.0, "x = y + z"),
        line(500.0, 660.0, 10.0, "(1)"),
        line(220.0, 636.0, 10.0, "a < b"),
        line(500.0, 636.0, 10.0, "(2)"),
        line(72.0, 600.0, 10.0, "and the text goes on after the displayed lines for a while"),
    ];
    let doc = PdfDocument::from_bytes(text_pdf(&[page], &[])).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let pos = |s: &str| md.find(s).unwrap_or_else(|| panic!("{s:?} lost: {md:?}"));
    assert!(pos("x = y + z") < pos("(1)") && pos("(1)") < pos("a < b"), "{md:?}");
    assert!(pos("a < b") < pos("(2)") && pos("(2)") < pos("and the text"), "{md:?}");
}
