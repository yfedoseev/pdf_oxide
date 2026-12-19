//! A span reports the text rendering mode it was shown with.
//!
//! §9.3.6, Table 106: Tr 3 and 7 neither fill nor stroke the text, so the
//! text has no ink (an OCR layer under a scan, or hidden text). Extraction
//! keeps such text, as pdftotext and PyMuPDF do, but a caller could not tell
//! it from inked text: on a fifth of a measured corpus, reported spans had no
//! ink under them. Each span now carries its mode: an invisible mode only
//! when all its text is invisible.

use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let content =
        "BT /F1 12 Tf 72 700 Td (Shown) Tj 0 -40 Td 3 Tr (hidden) Tj 0 -40 Td 0 Tr (again) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_each_span_carries_its_render_mode() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let modes: Vec<(String, u8)> = spans
        .iter()
        .map(|s| (s.text.trim().to_string(), s.render_mode))
        .collect();
    assert_eq!(
        modes,
        [
            ("Shown".to_string(), 0),
            ("hidden".to_string(), 3),
            ("again".to_string(), 0)
        ],
        "{modes:?}"
    );
}

#[test]
fn test_invisible_text_is_still_extracted() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("hidden"), "{text:?}");
}

/// A one-page document showing `content`.
fn page_with(content: &str) -> PdfDocument {
    let content = format!("{content}\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(out).unwrap()
}

/// The inked modes (fill, stroke, both, and each adding to the clip) only lay
/// ink differently: a run changing between them is one run.
#[test]
fn test_a_change_between_inked_modes_does_not_split_a_run() {
    let doc = page_with("BT /F1 12 Tf 72 700 Td 0 Tr (01) Tj 1 Tr (23) Tj 2 Tr (45) Tj ET");
    let spans = doc.extract_spans(0).unwrap();
    assert_eq!(spans.len(), 1, "{spans:?}");
    assert_eq!(spans[0].text, "012345");
}

/// Invisible text beside inked text on a line joins the inked span, as its
/// reading order does: the span is inked. An invisible space between two
/// inked words (a common producer pattern) does not double the space.
#[test]
fn test_an_invisible_space_between_words_is_one_run() {
    let doc = page_with("BT /F1 12 Tf 72 700 Td (Hello) Tj 3 Tr ( ) Tj 0 Tr (world) Tj ET");
    let md = doc
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .unwrap();
    assert!(md.contains("Hello world") && !md.contains("Hello  world"), "{md:?}");
    let spans = doc.extract_spans(0).unwrap();
    assert_eq!(spans.len(), 1, "{spans:?}");
    assert_eq!(spans[0].render_mode, 0);
}
