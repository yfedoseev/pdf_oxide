//! A text run whose `Tf` names a font absent from `/Resources` is still
//! extracted, and the missing resource is reported (case 2).
//!
//! `BT /F1 24 Tf 20 100 Td (EDGECASE) Tj ET` under `/Resources << >>`
//! extracted `""` with no warning.
//!
//! The file is malformed — §7.8.3 makes `/Font` the dictionary a `Tf`
//! operand is looked up in, and this one has no `/Font` at all — but the
//! string operand is unambiguously present in the content stream, and
//! recovering it is what a text extractor is for. The loss was not in the
//! extractor: `page_cannot_have_text` treats "no `/Font` resources and no
//! form XObjects" as proof that a page has no text and skips its content
//! stream unread, an optimisation for scanned pages that is only sound for
//! a conforming file. The content stream is now scanned for a `BT` before
//! the page is written off, which costs one decode of what is, on an
//! image-only page, a few dozen bytes.
//!
//! The controls: a genuinely image-only page still yields nothing and no
//! warning, and the recovered run is reported so the loss of positioning
//! is not silent.

use pdf_oxide::document::PdfDocument;
use pdf_oxide::extractors::warnings::WarningCategory;

fn page(resources: &[u8], content: &[u8]) -> Vec<u8> {
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        [
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources ".as_ref(),
            resources,
            b" /Contents 4 0 R >>".as_ref(),
        ]
        .concat(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(),
            content,
            b"endstream".as_ref(),
        ]
        .concat(),
        // A 1 x 1 gray image for the image-only control.
        b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
          /BitsPerComponent 8 /Length 1 >>\nstream\n\x80\nendstream"
            .to_vec(),
    ];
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

#[test]
fn test_a_run_in_an_unnamed_font_is_extracted() {
    let doc = PdfDocument::from_bytes(page(b"<< >>", b"BT /F1 24 Tf 20 100 Td (EDGECASE) Tj ET\n"))
        .expect("open");
    let text = doc.extract_text(0).unwrap_or_default();
    assert!(
        text.contains("EDGECASE"),
        "the string operand is in the content stream; a missing /Font resource loses \
         the glyph widths, not the characters.\nGot: {text:?}"
    );
    let warnings = doc.take_structured_warnings();
    assert!(
        warnings.iter().any(|w| w.category == WarningCategory::Font),
        "a Tf naming a font the resources do not carry is a structured Font warning, \
         not a silent recovery; got {warnings:?}"
    );
}

#[test]
fn test_the_run_also_reaches_the_span_surface() {
    let doc = PdfDocument::from_bytes(page(b"<< >>", b"BT /F1 24 Tf 20 100 Td (EDGECASE) Tj ET\n"))
        .expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let joined: String = spans.iter().map(|s| s.text.as_str()).collect();
    assert!(joined.contains("EDGECASE"), "Got spans: {joined:?}");
}

#[test]
fn test_an_image_only_page_still_yields_nothing_and_no_font_warning() {
    // The control: the shortcut this loosens exists for scanned pages, and
    // one of those must still read as empty without inventing a warning.
    let doc = PdfDocument::from_bytes(page(
        b"<< /XObject << /Im1 5 0 R >> >>",
        b"q 612 0 0 792 0 0 cm /Im1 Do Q\n",
    ))
    .expect("open");
    let text = doc.extract_text(0).unwrap_or_default();
    assert!(text.trim().is_empty(), "Got: {text:?}");
    let warnings = doc.take_structured_warnings();
    assert!(
        !warnings.iter().any(|w| w.category == WarningCategory::Font),
        "an image-only page names no font and must not be reported as missing one; \
         got {warnings:?}"
    );
}
