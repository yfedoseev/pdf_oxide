//! A Form XObject that invokes itself ends with a report: the plate walker
//! stops drawing forms past a fixed depth instead of recursing until the stack
//! overflows, which aborts the process. Alone in this file because, on a walker
//! without the bound, the overflow takes the whole test binary with it.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::rendering::render_separation;
use pdf_oxide::PdfDocument;

fn stream(extra: &str, content: &str) -> Vec<u8> {
    format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

/// A page showing form 6, which draws a square and then shows itself.
fn page() -> Vec<u8> {
    let res = "/Resources << /XObject << /Fm0 6 0 R >> >>";
    build_pdf_from_objects(&[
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
        (4, 0, stream("", "/Fm0 Do")),
        (
            6,
            0,
            stream(
                &format!("/Type /XObject /Subtype /Form /BBox [0 0 612 792] {res}"),
                "0 0 0 1 k 0 0 10 10 re f /Fm0 Do",
            ),
        ),
    ])
}

fn skipped(doc: &PdfDocument) -> Vec<String> {
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped)
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_a_form_that_invokes_itself_ends_and_is_reported() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    // A thread with a small stack: unbounded recursion overflows it.
    let rendered = std::thread::Builder::new()
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let r = render_separation(&doc, 0, "Black", 72);
            (r.is_ok(), skipped(&doc))
        })
        .unwrap()
        .join()
        .expect("the render did not panic");
    assert!(rendered.0, "the page still renders");
    assert!(
        rendered.1.iter().any(|m| m.contains("form")),
        "the form that is not drawn again is reported: {:?}",
        rendered.1
    );
}
