//! `strip_running_headers_footers` is a policy over one classification of the
//! page's chrome: what the file declares as a pagination artifact is chrome
//! whether or not its text repeats on most pages.

mod layout_support;

use layout_support::pages_from_streams;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn document() -> PdfDocument {
    let page = |p: usize| {
        let declared = if p == 1 {
            "/Artifact <</Type /Pagination /Subtype /Header>> BDC \
             BT /F1 10 Tf 1 0 0 1 72 760 Tm (Declared once only) Tj ET EMC\n"
        } else {
            ""
        };
        format!("{declared}BT /F1 10 Tf 1 0 0 1 72 600 Tm (Body words of page {p} go here) Tj ET\n")
    };
    let contents: Vec<String> = (0..4).map(page).collect();
    PdfDocument::from_bytes(pages_from_streams(&contents)).unwrap()
}

#[test]
fn test_a_declared_pagination_artifact_is_stripped_though_it_stands_on_one_page() {
    let doc = document();
    let strip = ConversionOptions {
        strip_running_headers_footers: true,
        ..ConversionOptions::default()
    };
    let md = doc.to_markdown(1, &strip).unwrap();
    assert!(md.contains("Body words of page 1"), "{md:?}");
    assert!(!md.contains("Declared once only"), "{md:?}");
}

#[test]
fn test_a_declared_pagination_artifact_stays_when_stripping_is_not_asked_for() {
    // Guard: the option is opt-in.
    let doc = document();
    let md = doc.to_markdown(1, &ConversionOptions::default()).unwrap();
    assert!(md.contains("Declared once only"), "{md:?}");
}
