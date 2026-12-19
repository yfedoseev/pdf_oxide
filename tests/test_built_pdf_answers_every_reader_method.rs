//! A `Pdf` built from markdown or text answers its reading methods.
//!
//! `Pdf::from_markdown`, `from_text` and `from_html` hold the built bytes and
//! open an editor over them on first use. Some methods opened it
//! (`extract_spans`, `extract_tables`); thirty-five others looked for it,
//! found none, and failed with *No document loaded. Use Pdf::open() to load a
//! PDF.* — so `Pdf::from_text("…").page_count()` was an error on a document
//! that has a page. Every method now opens the editor first.

use pdf_oxide::api::Pdf;

fn built() -> Pdf {
    Pdf::from_markdown("# Quarterly Report\n\nRevenue grew in every region.").unwrap()
}

#[test]
fn test_built_pdf_counts_its_pages() {
    assert_eq!(built().page_count().unwrap(), 1);
}

#[test]
fn test_built_pdf_converts_to_text_markdown_and_html() {
    let mut pdf = built();
    assert!(pdf.to_text(0).unwrap().contains("Revenue grew"));
    assert!(pdf.to_markdown(0).unwrap().contains("Quarterly Report"));
    assert!(pdf.to_html(0).unwrap().contains("Revenue grew"));
}

#[test]
fn test_built_pdf_reports_its_page_geometry() {
    let mut pdf = built();
    assert_eq!(pdf.page_rotation(0).unwrap(), 0);
    let mb = pdf.page_media_box(0).unwrap();
    assert!(mb[2] > mb[0] && mb[3] > mb[1], "{mb:?}");
}

#[test]
fn test_built_pdf_takes_metadata_edits() {
    let mut pdf = Pdf::from_text("Body").unwrap();
    pdf.set_title("A title").unwrap();
    assert_eq!(pdf.page_count().unwrap(), 1);
}
