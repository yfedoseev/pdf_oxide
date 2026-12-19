//! Span extraction stamps each run's glyph origins from the characters the
//! one walk of the content stream draws (ISO 32000-1:2008 §9.4.3, §9.4.4:
//! `Tc`, `Tw` and the `TJ` numbers place the glyphs, so a sum of nominal
//! widths drifts from them). A page whose optional-content group is off in
//! the document's default configuration (§8.11.4.3) leaves that group's text
//! out of the spans, and the caller's own layer and ink filters leave theirs
//! out; neither is a reason to interpret the page a second time in character
//! mode for its glyph origins. The origins are the ones the page's own
//! characters give.
#![cfg(feature = "test-support")]

use pdf_oxide::PdfDocument;
use std::collections::HashSet;

fn pdf_of_objects(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for at in &offsets {
        pdf.extend_from_slice(format!("{at:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn stream_object(data: &[u8]) -> Vec<u8> {
    let mut o = format!("<< /Length {} >>\nstream\n", data.len()).into_bytes();
    o.extend_from_slice(data);
    o.extend_from_slice(b"\nendstream");
    o
}

/// One page: a line inside an optional-content group, off by default when
/// `off` is set, and a visible line whose glyphs `Tc`, `Tw` and a `TJ`
/// number place apart from their nominal widths.
fn layered_page(off: bool) -> Vec<u8> {
    let catalog = if off {
        "<< /Type /Catalog /Pages 2 0 R \
         /OCProperties << /OCGs [6 0 R] /D << /OFF [6 0 R] >> >> >>"
    } else {
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] /D << >> >> >>"
    };
    pdf_of_objects(&[
        catalog.as_bytes().to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> /Properties << /L1 6 0 R >> >> >>"
            .to_vec(),
        stream_object(
            b"/OC /L1 BDC BT /F1 12 Tf 72 700 Td (Layer words) Tj ET EMC\n\
              BT /F1 12 Tf 1.5 Tc 3 Tw 72 650 Td [(Spaced line) -400 (of words)] TJ ET",
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /OCG /Name (Layer) >>".to_vec(),
    ])
}

/// Each glyph of `spans` (its stamped origin) stands where
/// the page's own character with that glyph's text stands, on its line.
fn assert_origins_are_the_characters(doc: &PdfDocument, spans: &[pdf_oxide::layout::TextSpan]) {
    let chars = doc.extract_chars(0).expect("chars");
    let mut checked = 0;
    for span in spans {
        let text: Vec<char> = span.text.chars().collect();
        assert_eq!(span.char_x_offsets.len(), text.len(), "{:?} is stamped", span.text);
        for (c, off) in text.iter().zip(&span.char_x_offsets) {
            if c.is_whitespace() {
                continue;
            }
            let x = *off;
            assert!(
                chars
                    .iter()
                    .any(|g| g.char == *c && (g.origin_x - x).abs() < 0.01),
                "{c:?} of {:?} at {x}: no character of the page stands there",
                span.text
            );
            checked += 1;
        }
    }
    assert!(checked > 10, "the glyphs were checked: {checked}");
}

#[test]
fn test_spans_of_a_page_with_a_layer_off_by_default_walk_its_stream_once() {
    let doc = PdfDocument::from_bytes(layered_page(true)).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let text: String = spans.iter().map(|s| s.text.as_str()).collect();
    assert!(!text.contains("Layer"), "the layer is off: {text}");
    assert!(text.contains("Spaced"), "{text}");
    assert_eq!(doc.stamp_char_walk_count(), 0, "no second walk for the glyph origins");
    assert_origins_are_the_characters(&doc, &spans);
}

#[test]
fn test_spans_read_through_a_callers_layer_filter_walk_the_stream_once() {
    let doc = PdfDocument::from_bytes(layered_page(false)).expect("open");
    let excluded: HashSet<String> = ["Layer".to_string()].into_iter().collect();
    let text = doc
        .extract_text_filtered(0, excluded, HashSet::new())
        .expect("filtered text");
    assert!(!text.contains("Layer"), "the caller left the layer out: {text}");
    assert!(text.contains("Spaced"), "{text}");
    assert_eq!(doc.stamp_char_walk_count(), 0, "no second walk for the glyph origins");
}

#[test]
fn test_spans_of_a_page_with_every_layer_on_still_walk_its_stream_once() {
    let doc = PdfDocument::from_bytes(layered_page(false)).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let text: String = spans.iter().map(|s| s.text.as_str()).collect();
    assert!(text.contains("Layer"), "the layer is on: {text}");
    assert_eq!(doc.stamp_char_walk_count(), 0);
    assert_origins_are_the_characters(&doc, &spans);
}
