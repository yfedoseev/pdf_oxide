//! An invoice: an address block at the left margin beside a block of
//! labelled dates at the right, the two on interleaved baselines, with two
//! lines of notes across the measure under both. The notes are a block
//! below the two, not lines through the gutter between them: the address
//! reads whole, and no line joins a date's label to an address line.

mod common;

use common::text_pages::{line, text_pdf, Line};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<Line> {
    let s = 9.0;
    vec![
        line(46.0, 452.0, s, "Bill To"),
        line(46.0, 440.0, s, "Lorem Ipsum Works SA"),
        line(46.0, 428.0, s, "Via del Sasso 10"),
        line(46.0, 416.0, s, "AB-123.456.789"),
        line(46.0, 404.0, s, "Lugo"),
        line(46.0, 392.0, s, "1234 Lago"),
        line(46.0, 380.0, s, "Arcadia"),
        line(387.0, 427.0, s, "Issue Date :"),
        line(512.0, 427.0, s, "02/11/2024"),
        line(415.0, 406.0, s, "Terms :"),
        line(462.0, 406.0, s, "Due end of next month"),
        line(401.0, 385.0, s, "Due Date :"),
        line(512.0, 385.0, s, "01/12/2024"),
        line(
            46.0,
            300.0,
            s,
            "For payment by transfer please use the following account at our bank",
        ),
        line(
            46.0,
            286.0,
            s,
            "Please note before making the payment to check the account by telephone",
        ),
    ]
}

#[test]
fn test_an_address_block_beside_labelled_dates_reads_block_by_block() {
    let doc = PdfDocument::from_bytes(text_pdf(&[page()], &[])).expect("open");
    let opts = ConversionOptions::default();
    let address = [
        "Bill To",
        "Lorem Ipsum Works SA",
        "Via del Sasso 10",
        "AB-123.456.789",
        "Lugo",
        "1234 Lago",
        "Arcadia",
    ];
    let labels = ["Issue Date", "Terms", "Due Date"];
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("md", doc.to_markdown(0, &opts).expect("md")),
    ] {
        for l in out.lines() {
            let has_label = labels.iter().any(|w| l.contains(w));
            let has_address = address[1..].iter().any(|w| l.contains(w));
            assert!(
                !(has_label && has_address),
                "{surface}: a label joined to an address line {l:?}:\n{out}"
            );
        }
        let flat: Vec<&str> = out
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        let at = |w: &str| flat.iter().position(|l| l.contains(w)).expect(w);
        for w in address.windows(2) {
            assert!(at(w[0]) <= at(w[1]), "{surface}: the address reads in order:\n{out}");
        }
        let (first, last) = (at(address[0]), at(address[6]));
        for lab in labels {
            let p = at(lab);
            assert!(
                p < first || p > last,
                "{surface}: {lab} is read outside the address block:\n{out}"
            );
        }
    }
}
