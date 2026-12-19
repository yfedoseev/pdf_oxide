//! A link to a page of the same document links to that page in HTML.
//!
//! ISO 32000-1 §12.3.2 and Table 173: a link's target may be a destination
//! (explicit, or named and looked up in the document) or a GoTo action. Only
//! URI targets reached the output, so a table of contents linked nowhere.
//! HTML now links such text to the target page's anchor, as poppler's
//! `pdftohtml` does; markdown has no page anchors and keeps the text plain.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Two pages; page 1 shows `Chapter` under a link with target `target`.
/// Named destination `ch2` is page 2.
fn pdf(target: &str) -> Vec<u8> {
    let content = "BT /F1 12 Tf 102 705 Td (Chapter) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Names << /Dests << /Names [(ch2) [4 0 R /Fit]] >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 5 0 R \
         /Resources << /Font << /F1 6 0 R >> >> /Annots [7 0 R] >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!("<< /Type /Annot /Subtype /Link /Rect [100 700 180 720] {target} >>"),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn html(target: &str) -> String {
    PdfDocument::from_bytes(pdf(target))
        .unwrap()
        .to_html_all(&ConversionOptions::default())
        .unwrap()
}

#[test]
fn test_explicit_destination_links_to_the_page() {
    let out = html("/Dest [4 0 R /Fit]");
    assert!(out.contains("href=\"#page-2\""), "{out}");
    assert!(out.contains("id=\"page-2\""), "the anchor exists: {out}");
}

#[test]
fn test_goto_action_and_named_destination_link_to_the_page() {
    assert!(html("/A << /S /GoTo /D [4 0 R /Fit] >>").contains("href=\"#page-2\""));
    assert!(html("/Dest (ch2)").contains("href=\"#page-2\""));
}

/// **The control.** Markdown has no page anchors, so the text stays plain.
#[test]
fn test_markdown_keeps_an_internal_link_plain() {
    let md = PdfDocument::from_bytes(pdf("/Dest [4 0 R /Fit]"))
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    assert!(md.contains("Chapter") && !md.contains("]("), "{md}");
}
