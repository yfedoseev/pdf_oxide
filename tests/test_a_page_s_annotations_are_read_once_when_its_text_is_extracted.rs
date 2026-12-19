//! A page's annotations are read once when its text is extracted.
//!
//! Text extraction reads the page's /Annots array (ISO 32000-1:2008 §12.5.2)
//! for the form fields' values (§12.7), for the text an annotation's
//! appearance draws, and for the non-widget annotations' contents. Each read
//! walked and resolved the array again. The work is counted, not timed: the
//! walks of /Annots.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

/// One page with body text, a Link and a filled text field.
fn page_with_a_link_and_a_field() -> Vec<u8> {
    let content = b"BT /F1 12 Tf 72 700 Td (body text of the page) Tj ET";
    let field_ap = b"/Tx BMC BT /F1 10 Tf 2 4 Td (field value) Tj ET EMC";
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [7 0 R] >> >>".to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /Annots [6 0 R 7 0 R] >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content)),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (
            6,
            0,
            b"<< /Type /Annot /Subtype /Link /Rect [72 650 200 664] /Border [0 0 0] \
              /A << /S /URI /URI (https://example.org/) >> >>"
                .to_vec(),
        ),
        (
            7,
            0,
            b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (field value) \
              /Rect [72 600 200 616] /P 3 0 R /AP << /N 8 0 R >> >>"
                .to_vec(),
        ),
        (
            8,
            0,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 128 16] \
                 /Resources << /Font << /F1 5 0 R >> >>",
                field_ap,
            ),
        ),
    ];
    common::build_pdf_from_objects(&objects)
}

#[test]
fn test_extracting_a_page_s_text_walks_its_annotations_once() {
    for read in ["text", "markdown", "html"] {
        // A fresh document for each, so no read finds another's annotations.
        let doc = PdfDocument::from_bytes(page_with_a_link_and_a_field()).expect("open");
        pdf_oxide::work::reset();
        let out = match read {
            "text" => doc.extract_text(0),
            "markdown" => doc.to_markdown(0, &pdf_oxide::converters::ConversionOptions::default()),
            _ => doc.to_html(0, &pdf_oxide::converters::ConversionOptions::default()),
        }
        .expect("read");
        assert!(out.contains("body text of the page"), "{read}: the page is read: {out:?}");
        let walks = pdf_oxide::work::count(pdf_oxide::work::Work::AnnotsWalks);
        assert!(walks >= 1, "{read}: the annotations are read");
        // Text reads the entries once, for every reader of their dictionaries.
        // Markdown and HTML also read the page's links as typed annotations
        // (`get_annotations`, with its own budget and reports): one walk more.
        let allowed = if read == "text" { 1 } else { 2 };
        assert!(walks <= allowed, "{read}: {walks} walks of the page's /Annots");
    }
}
