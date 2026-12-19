//! Text painted CMYK black carries no explicit colour on `.html` or in the IR.
//!
//! `0 0 0 1 k` converts through the process-ink model to the measured 000K
//! corner, a dark grey near `(35, 31, 32)`, not to `(0, 0, 0)`. That is the
//! right colour to paint and the wrong one to hand a destination as an
//! explicit text colour: it is the document's black, and black is what a
//! converter leaves unset so the destination's default applies. The
//! DOCX/PPTX/XLSX layout writers already ask `color::is_document_black`; the
//! HTML writer and the office IR builder tested for exact zero, so every
//! print-origin page came out of layout-mode `to_html` styled `color:#231f20`
//! on every run, and into the IR with an explicit grey on every run.
//!
//! The HTML writer carries colour in its layout mode (`preserve_layout`),
//! which positions every run and styles it. The controls keep a real colour:
//! slate-blue text (`0.2 0.4 0.6 rg`) is still slate blue on both. Pure red
//! would not do for the IR, which drops a rare canonical annotation colour
//! on purpose.

mod common;

use pdf_oxide::PdfDocument;

fn page(paint: &str) -> PdfDocument {
    let pdf =
        common::one_page(&format!("BT /F1 12 Tf {paint} 1 0 0 1 72 700 Tm (Body text) Tj ET\n"));
    PdfDocument::from_bytes(pdf).expect("open")
}

/// The IR span carrying `Body text`, as its `Debug` rendering — the IR types
/// live in `office_oxide` and derive `Debug`, and the span's fields are all
/// this needs.
#[cfg(feature = "office")]
fn ir_span(doc: &PdfDocument) -> String {
    let ir = pdf_oxide::converters::pdf_to_ir::pdf_to_ir(
        doc,
        office_oxide::format::DocumentFormat::Docx,
        &Default::default(),
    )
    .expect("ir");
    let dbg = format!("{ir:?}");
    let at = dbg
        .find("text: \"Body text\"")
        .expect("the run is in the IR");
    let end = dbg[at..].find('}').map(|e| at + e).unwrap_or(dbg.len());
    dbg[at..end].to_string()
}

fn layout_html(doc: &PdfDocument) -> String {
    let options = pdf_oxide::converters::ConversionOptions {
        preserve_layout: true,
        ..Default::default()
    };
    doc.to_html(0, &options).expect("html")
}

#[test]
fn test_cmyk_black_text_has_no_html_colour() {
    let html = layout_html(&page("0 0 0 1 k"));
    assert!(html.contains("Body text"), "{html}");
    assert!(
        !html.contains("color:"),
        "CMYK black text was given an explicit colour:\n{html}"
    );
}

#[test]
fn test_a_real_colour_is_kept_on_html() {
    let html = layout_html(&page("0.2 0.4 0.6 rg"));
    assert!(html.contains("color:#336699"), "{html}");
}

#[cfg(feature = "office")]
#[test]
fn test_cmyk_black_text_has_no_ir_colour() {
    let span = ir_span(&page("0 0 0 1 k"));
    assert!(span.contains("color: None"), "{span}");
}

#[cfg(feature = "office")]
#[test]
fn test_a_real_colour_is_kept_in_the_ir() {
    let span = ir_span(&page("0.2 0.4 0.6 rg"));
    assert!(span.contains("color: Some([51, 102, 153])"), "{span}");
}
