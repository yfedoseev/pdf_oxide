//! The work a plate render does on Form XObjects is bounded in total, not only in
//! depth: a depth limit still lets a form that invokes two forms, sixteen deep,
//! make 2^16 invocations of the deepest one, and a tree of distinct forms the same.
//! A form is also never drawn inside itself. Each render runs on a thread and
//! must finish in two minutes, with the page rendered and the omission reported.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::render_separation;
use pdf_oxide::PdfDocument;
use std::sync::mpsc;
use std::time::Duration;

fn stream(extra: &str, content: &str) -> Vec<u8> {
    format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

/// A page showing form 1, and `n` forms (object numbers 10..10+n) where form `i`
/// shows form `i + 1` `fan` times and the last one fills a square.
fn page(n: usize, fan: usize) -> Vec<u8> {
    let names: String = (0..n).map(|i| format!("/F{i} {} 0 R ", 10 + i)).collect();
    let res = format!("/Resources << /XObject << {names}>> >>");
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R {res} >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream("", "/F0 Do")),
    ];
    for i in 0..n {
        let body = if i + 1 < n {
            format!("/F{} Do ", i + 1).repeat(fan)
        } else {
            "0 0 0 1 k 0 0 10 10 re f".to_string()
        };
        objects.push((
            10 + i as u32,
            0,
            stream(&format!("/Type /XObject /Subtype /Form /BBox [0 0 612 792] {res}"), &body),
        ));
    }
    build_pdf_from_objects(&objects)
}

/// Render the page on a thread; `None` when it has not finished in two minutes.
fn render_within_a_minute(pdf: Vec<u8>) -> Option<(bool, Vec<String>)> {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let doc = PdfDocument::from_bytes(pdf).unwrap();
            let ok = render_separation(&doc, 0, "Black", 72).is_ok();
            let skipped = doc
                .structured_warnings()
                .into_iter()
                .filter(|w| w.category == WarningCategory::ContentSkipped)
                .map(|w| w.message)
                .collect();
            let _ = tx.send((ok, skipped));
        })
        .unwrap();
    rx.recv_timeout(Duration::from_secs(120)).ok()
}

#[test]
fn test_a_tree_of_forms_that_fans_out_is_cut_off_and_reported() {
    // 24 forms, each showing the next twice: 2^23 invocations of the last one
    // unless the render is bounded in total.
    let (ok, skipped) =
        render_within_a_minute(page(24, 2)).expect("the render finished within two minutes");
    assert!(ok, "the page still renders");
    assert!(
        skipped.iter().any(|m| m.contains("form XObject")),
        "the forms left out are reported: {skipped:?}"
    );
}

#[test]
fn test_a_chain_of_forms_within_the_budget_is_drawn_whole() {
    // Guard: 10 forms in a chain are 10 invocations, and nothing is reported.
    let (ok, skipped) =
        render_within_a_minute(page(10, 1)).expect("the render finished within two minutes");
    assert!(ok);
    assert!(skipped.is_empty(), "{skipped:?}");
}
