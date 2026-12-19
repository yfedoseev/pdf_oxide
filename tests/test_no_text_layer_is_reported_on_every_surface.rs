//! A page with no extractable text reports that fact whichever surface asked.
//!
//! ISO 32000-1:2008 does not govern this: a scanned page is a valid document
//! that simply carries no text objects, and the standard says nothing about how
//! a consumer should report the absence. The invariant is ours, and it is a
//! consistency one — **the same page must diagnose the same way through every
//! entry point**.
//!
//! It did not. The emit sat inline in `to_markdown_inner`, so a scanned page
//! reported itself through `to_markdown` and stayed silent through
//! `extract_text`, `to_plain_text` and `to_html`. A caller got an empty string
//! and no reason, and which of those two happened depended purely on the method
//! they called.
//!
//! The report behind it blamed dead `WarningCategory` variants. That was wrong:
//! only two of twelve are never constructed, and `NoTextLayer` is one of the
//! raised ones — raised on a single surface. Adding emits for the dead variants
//! would not have fixed this.
//!
//! **Why a diagnostic and not text in the output.** A sentence spliced into the
//! extracted text is indistinguishable from text the page actually contains, so
//! every consumer indexes, embeds and searches it as though the document said
//! it. MuPDF, poppler, pypdf and pdfminer all return nothing for such a page and
//! carry the reason out of band.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// A one-page document whose only content is a large image — no text objects at
/// all. This is the shape `classify_page` reports as `Scanned`/`ImageText`, and
/// it is what a scan actually looks like: ink on the page, nothing to extract.
fn scanned_page_pdf() -> Vec<u8> {
    // 8x8 mid-grey, so the page is unambiguously inked rather than blank.
    let samples = vec![0x80u8; 64];
    let content = b"q 560 740 0 0 cm Q\nq 560 0 0 740 16 26 cm /Im1 Do Q\n".to_vec();

    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 592 792] /Contents 4 0 R \
          /Resources << /XObject << /Im1 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(&content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);

    let mut o5 = format!(
        "<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /Length {} >>\nstream\n",
        samples.len()
    )
    .into_bytes();
    o5.extend_from_slice(&samples);
    o5.extend_from_slice(b"\nendstream");
    objs.push(o5);

    assemble(objs)
}

/// The counter-case document: ordinary text, nothing to report.
fn text_page_pdf() -> Vec<u8> {
    let content =
        b"BT /F1 12 Tf 72 700 Td (This page has a perfectly good text layer.) Tj ET\n".to_vec();
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 592 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(&content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);
    objs.push(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );
    assemble(objs)
}

fn assemble(objs: Vec<Vec<u8>>) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// Did the surface report a missing text layer? A fresh document per call, so
/// one surface cannot inherit another's warning.
fn reports_no_text_layer(pdf: Vec<u8>, surface: &str) -> bool {
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let opts = ConversionOptions::default();
    match surface {
        "extract_text" => {
            let _ = doc.extract_text(0);
        },
        "to_plain_text" => {
            let _ = doc.to_plain_text(0, &opts);
        },
        "to_markdown" => {
            let _ = doc.to_markdown(0, &opts);
        },
        "to_html" => {
            let _ = doc.to_html(0, &opts);
        },
        other => panic!("unknown surface {other}"),
    }
    doc.structured_warnings()
        .iter()
        .any(|w| w.category.as_str() == "no_text_layer")
}

const SURFACES: [&str; 4] = ["extract_text", "to_plain_text", "to_markdown", "to_html"];

#[test]
fn test_every_surface_reports_a_page_with_no_text_layer() {
    let mut silent = Vec::new();
    for surface in SURFACES {
        if !reports_no_text_layer(scanned_page_pdf(), surface) {
            silent.push(surface);
        }
    }
    assert!(
        silent.is_empty(),
        "these surfaces returned nothing and said nothing about why: {silent:?} — \
         the same page must diagnose the same way through every entry point"
    );
}

#[test]
fn test_no_surface_reports_a_page_that_has_text() {
    // The counter-case. Without it "warn unconditionally" would pass the test
    // above, and every ordinary page would carry a spurious scan diagnostic.
    let mut noisy = Vec::new();
    for surface in SURFACES {
        if reports_no_text_layer(text_page_pdf(), surface) {
            noisy.push(surface);
        }
    }
    assert!(
        noisy.is_empty(),
        "these surfaces reported a missing text layer on a page that has one: {noisy:?}"
    );
}
