//! A line of text that does not fit at the foot of a page goes to the next
//! page whole, and what follows it moves down with it: none is painted across
//! the page's edge or lost.

use pdf_oxide::api::Pdf;
use pdf_oxide::PdfDocument;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

#[test]
fn test_no_line_is_cut_by_the_foot_of_a_page() {
    // A page 250px tall with no margin and lines 30px tall: eight lines fit
    // (240px) and the ninth would cross the foot.
    let mut html = String::from("<p style='margin: 0; line-height: 30px'>");
    for i in 0..30 {
        html.push_str(&format!("LINE{i:02}<br>"));
    }
    html.push_str("</p>");
    let css = "@page { size: 300px 250px; margin: 0 }";
    let pdf = Pdf::from_html_css(&html, css, FONT.to_vec()).expect("convert");
    let doc = PdfDocument::from_bytes(pdf.into_bytes()).expect("reopen");
    let mut seen = Vec::new();
    for page in 0..doc.page_count().unwrap() {
        let page_h = 250.0 * 0.75;
        for s in doc.extract_spans(page).unwrap() {
            assert!(
                s.bbox.y >= -0.5 && s.bbox.y + s.bbox.height <= page_h + 0.5,
                "page {page}: {:?} at y {} h {} crosses the page's edge",
                s.text,
                s.bbox.y,
                s.bbox.height
            );
            for word in s.text.split_whitespace() {
                seen.push(word.to_string());
            }
        }
    }
    for i in 0..30 {
        let w = format!("LINE{i:02}");
        assert_eq!(seen.iter().filter(|s| **s == w).count(), 1, "{w} in {seen:?}");
    }
}

#[test]
fn test_what_follows_a_pushed_line_moves_down_with_it() {
    let mut html =
        String::from("<div style='background: #eee'><p style='margin: 0; line-height: 30px'>");
    for i in 0..9 {
        html.push_str(&format!("LINE{i}<br>"));
    }
    html.push_str("</p></div><p style='margin: 0'>AFTERWORD</p>");
    let css = "@page { size: 300px 250px; margin: 0 }";
    let pdf = Pdf::from_html_css(&html, css, FONT.to_vec()).expect("convert");
    let doc = PdfDocument::from_bytes(pdf.into_bytes()).expect("reopen");
    // The ninth line is pushed to page two; the paragraph after it comes
    // below that line, not over it.
    let mut found = (None, None);
    for page in 0..doc.page_count().unwrap() {
        for s in doc.extract_spans(page).unwrap() {
            if s.text.contains("LINE8") {
                found.0 = Some((page, s.bbox.y));
            }
            if s.text.contains("AFTERWORD") {
                found.1 = Some((page, s.bbox.y));
            }
        }
    }
    let (Some((lp, ly)), Some((ap, ay))) = found else {
        panic!("both are on the pages: {found:?}");
    };
    assert!(ap > lp || (ap == lp && ay < ly - 5.0), "{found:?}");
}
