//! A large run holding a full stop with a sentence after it is a paragraph,
//! not a heading, in every cased script, as it is in English.

mod common;

use common::scripts::{type0_page, Placed};
use pdf_oxide::PdfDocument;

fn markdown(runs: &[Placed]) -> String {
    let doc = PdfDocument::from_bytes(type0_page(runs, false)).unwrap();
    doc.to_markdown(0, &Default::default()).unwrap()
}

/// Body lines around the runs under test, so the page has a body size.
fn body(runs: &mut Vec<Placed>) {
    for k in 0..6 {
        runs.push(Placed {
            x: 72.0,
            y: 600.0 - 13.0 * k as f32,
            size: 10.0,
            text: "the river and the field in the light of the morning".to_string(),
        });
    }
}

#[test]
fn test_a_large_run_holding_two_sentences_is_not_a_heading() {
    for text in [
        "The garden by the river. A quiet path leads",
        "Сад у реки. Тихая тропа ведёт",
        "Ο κήπος στο ποτάμι. Ένα ήσυχο μονοπάτι",
    ] {
        let mut runs = vec![Placed {
            x: 72.0,
            y: 700.0,
            size: 16.0,
            text: text.to_string(),
        }];
        body(&mut runs);
        let md = markdown(&runs);
        assert!(!md.contains(&format!("# {text}")), "{text:?} made a heading: {md:?}");
    }
}
