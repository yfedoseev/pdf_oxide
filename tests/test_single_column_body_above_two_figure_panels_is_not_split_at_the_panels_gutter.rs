//! Body text that runs the full width of the page is one column even when
//! two figure panels stand side by side lower on the page: the gutter between
//! the panels is not a gutter of the body.
//!
//! Page: eight lines of body text across x=72..504, the second line ending
//! mid-sentence ("... points (s") and the third continuing ("= 3\\) using the
//! step"); below the text two panels of labelled legend lines, one at
//! x=100..300 and one at x=340..520, with a gutter at x=318 between them.
//! Expected from `extract_text`: the sentence is read whole, the body's lines
//! in order before either panel's labels.
//!
//! The specification places each run by its own position (§9.4.4) and says
//! nothing of gutters; that a body line is not cut by a gutter that does not
//! run beside it is a layout rule, guarded here.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let body = [
        "The errors of the first method are compared with those of the second one",
        "in the figure below for the two families of collocation points \\(s",
        "= 3\\) using the constant step size h = 2-11 and the tolerance given above",
        "The second family shows the same behaviour for every step size tested here",
        "so that the comparison of the two methods does not depend on the family",
        "and the cost per step is the same for both as the table has shown before",
        "which is why the figure reports only the error against the step size now",
        "and the following section turns to the question of the cost per step",
    ];
    let mut c = String::new();
    for (k, line) in body.iter().enumerate() {
        c.push_str(&format!("BT /F1 10 Tf 72 {} Td ({line}) Tj ET\n", 700.0 - 14.0 * k as f32));
    }
    for (k, label) in [
        "Gauss \\(s=1\\)",
        "Gauss \\(s=2\\)",
        "Gauss \\(s=3\\)",
        "Radau \\(s=2\\)",
    ]
    .iter()
    .enumerate()
    {
        let y = 560.0 - 18.0 * k as f32;
        c.push_str(&format!("BT /F1 8 Tf 100 {y} Td ({label}) Tj ET\n"));
        c.push_str(&format!("BT /F1 8 Tf 340 {y} Td ({label}) Tj ET\n"));
    }
    one_page(&c)
}

#[test]
fn test_body_text_above_two_panels_is_read_across_the_panels_gutter() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let joined: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(joined.contains("collocation points (s = 3) using the constant step"), "{text}");
    let last_body = joined.find("cost per step is the same").unwrap();
    let first_panel = joined.find("Gauss (s=1)").unwrap();
    assert!(last_body < first_panel, "{text}");
}
