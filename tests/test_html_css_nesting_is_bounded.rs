//! Deep HTML or CSS nesting cannot overflow the stack.
//!
//! Every stage after parsing — box-tree construction, layout, painting on the
//! HTML side; component values, `calc()`, selectors on the CSS side — walks
//! its tree recursively, one frame per level. Neither parser bounded the
//! depth, so `"<div>".repeat(100_000)` or a `calc(` with 100 000 open
//! parentheses aborted the process with a stack overflow through the public
//! API.
//!
//! The HTML parser now stops nesting at a fixed depth: an element opened
//! deeper is attached to the deepest element allowed, as browsers' parsers
//! do, so its content is kept. A stylesheet nested past the CSS limit is
//! refused.

use pdf_oxide::api::Pdf;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

fn text_of(pdf: Pdf) -> String {
    let doc = pdf_oxide::PdfDocument::from_bytes(pdf.into_bytes()).unwrap();
    (0..doc.page_count().unwrap())
        .map(|i| doc.extract_text(i).unwrap())
        .collect()
}

#[test]
fn test_deeply_nested_html_keeps_its_content() {
    let html = format!("{}deep text{}", "<div>".repeat(100_000), "</div>".repeat(100_000));
    let pdf = Pdf::from_html_css(&html, "", DEJAVU.to_vec()).expect("deep HTML converts");
    assert!(text_of(pdf).contains("deep text"));
}

#[test]
fn test_deeply_nested_css_is_refused() {
    let css = format!("div {{ width: calc({}1px{}) }}", "(".repeat(100_000), ")".repeat(100_000));
    assert!(Pdf::from_html_css("<div>x</div>", &css, DEJAVU.to_vec()).is_err());
}

/// **The control.** Nesting of a real document's depth is kept as nesting:
/// the innermost element still inherits from the outermost.
#[test]
fn test_ordinary_nesting_is_unchanged() {
    let html = format!("{}inner{}", "<div>".repeat(40), "</div>".repeat(40));
    let css = "div { width: calc(((100px + 20px) * 2)) }";
    let pdf = Pdf::from_html_css(&html, css, DEJAVU.to_vec()).expect("ordinary nesting");
    assert!(text_of(pdf).contains("inner"));
}
