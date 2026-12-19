//! Converting HTML nested to the deepest level the parser keeps must not
//! overflow the stack of a thread that was given only 2 MiB.
//!
//! Box-tree construction, layout and paint each recurse once per nesting
//! level. A Rust test thread, a cgo thread and many pools have 2 MiB; a stack
//! overflow aborts the whole process. The conversion therefore runs on a
//! thread of its own with a stack of known size, so the caller's stack does
//! not matter. This test names that contract: it calls the public entry point
//! from a thread that has exactly 2 MiB, at the maximum depth.
//!
//! Without the dedicated thread the conversion runs on the caller's 2 MiB and
//! the process aborts with a stack overflow, which the test runner reports as
//! a failed (crashed) test.

use pdf_oxide::api::Pdf;
use pdf_oxide::html_css::html::dom::MAX_DOM_DEPTH;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

const TWO_MIB: usize = 2 * 1024 * 1024;

fn convert_on_a_small_stack(html: String) -> String {
    std::thread::Builder::new()
        .name("two-mib-caller".into())
        .stack_size(TWO_MIB)
        .spawn(move || {
            let pdf = Pdf::from_html_css(&html, "", DEJAVU.to_vec()).expect("converts");
            let doc = pdf_oxide::PdfDocument::from_bytes(pdf.into_bytes()).expect("opens");
            (0..doc.page_count().expect("pages"))
                .map(|i| doc.extract_text(i).expect("text"))
                .collect::<String>()
        })
        .expect("spawn")
        .join()
        .expect("the conversion did not panic")
}

#[test]
fn test_html_nested_to_the_maximum_depth_converts_on_a_two_mib_thread() {
    let html = format!(
        "{}deepest text{}",
        "<div>".repeat(MAX_DOM_DEPTH),
        "</div>".repeat(MAX_DOM_DEPTH)
    );
    assert!(convert_on_a_small_stack(html).contains("deepest text"));
}

#[test]
fn test_html_nested_past_the_maximum_depth_converts_on_a_two_mib_thread() {
    let n = MAX_DOM_DEPTH * 4;
    let html = format!("{}beyond text{}", "<div>".repeat(n), "</div>".repeat(n));
    assert!(convert_on_a_small_stack(html).contains("beyond text"));
}

/// Nested lists and tables recurse through other layout paths than plain
/// blocks: the same bound holds.
#[test]
fn test_deeply_nested_lists_and_tables_convert_on_a_two_mib_thread() {
    let n = MAX_DOM_DEPTH;
    let lists = format!("{}item text{}", "<ul><li>".repeat(n), "</li></ul>".repeat(n));
    assert!(convert_on_a_small_stack(lists).contains("item text"));
    let tables =
        format!("{}cell text{}", "<table><tr><td>".repeat(n), "</td></tr></table>".repeat(n));
    assert!(convert_on_a_small_stack(tables).contains("cell text"));
}
