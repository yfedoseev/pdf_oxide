//! Line numbers set in the margin beside a body of text do not land between
//! the halves of a word that a line end breaks, on any surface.

mod layout_support;

use layout_support::{in_order, page, run};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// The surfaces that set a block of text out line by line. The plain-text
/// converter is left out: it sets a page out in rows by design and joins the
/// runs that share a baseline.
fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    vec![
        ("extract_text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

const LINES: [&str; 14] = [
    "We found that the committee reviewed the Tech-",
    "nology used for the records and the transla-",
    "tion of the text was adequate for the purpose",
    "of the whole study and its results were then",
    "reported in full to the board of the institute",
    "in the following season by the working group",
    "which met twice before the end of the term to",
    "settle the questions that had been left open by",
    "the earlier reports and to agree on the wording",
    "of the final summary that was sent out to all of",
    "the members of the committee with a request for",
    "comments within a month of the date of the letter",
    "so that the summary could be approved without any",
    "further delay and the work could then be closed.",
];

#[test]
fn test_line_numbers_in_the_margin_stay_out_of_the_words_beside_them() {
    let mut runs = Vec::new();
    for (i, l) in LINES.iter().enumerate() {
        let y = 700.0 - 12.0 * i as f32;
        runs.push(run(72.0, y, 10.0, l));
        runs.push(run(40.0, y, 8.0, &format!("{}", 385 + i)));
    }
    for (what, out) in surfaces(page(&runs)) {
        for n in 385..399 {
            assert!(out.contains(&n.to_string()), "{what} lost line number {n}: {out:?}");
        }
        for glued in [
            "Tech-385",
            "Tech- 385",
            "Tech-386",
            "Tech- 386",
            "transla-387",
            "transla- 387",
        ] {
            assert!(
                !out.contains(glued),
                "{what}: a line number sits inside the text ({glued}): {out:?}"
            );
        }
        // The body reads whole, top to bottom.
        if let Err(e) = in_order(
            &out,
            &[
                "We found",
                "records and",
                "tion of the text",
                "reported in full",
                "closed.",
            ],
        ) {
            panic!("{what}: {e}");
        }
    }
}
