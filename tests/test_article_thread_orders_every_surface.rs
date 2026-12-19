//! An article thread orders a page's text on every surface.
//!
//! ISO 32000-1:2008 §12.4.3 lets a document declare the order in which a
//! reader follows an article across columns (beads, `/N` chained). The
//! reading-order pipeline honoured a thread only for `extract_words` and
//! `extract_text_lines`; `to_markdown`, `to_html` and `extract_text` read the
//! same page in geometric order, so one document gave two reading orders
//! depending on the method.
//!
//! The page has two columns; its thread reads the right one first.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn thread_right_before_left_pdf() -> Vec<u8> {
    // Left column word at x≈60/y=700; right column word at x≈340/y=680 (a
    // different baseline so the two stay distinct words). Geometric order reads
    // LEFTWORD (higher) first; the thread reads the right column (RIGHTWORD) first.
    let content = b"BT /F1 11 Tf 1 0 0 1 60 700 Tm (LEFTWORD) Tj ET\n\
        BT /F1 11 Tf 1 0 0 1 340 680 Tm (RIGHTWORD) Tj ET\n";

    let mut buf: Vec<u8> = Vec::new();
    let mut off = vec![0usize; 9];
    let obj = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    let stream = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, data: &[u8]| {
        off[id] = buf.len();
        buf.extend_from_slice(
            format!("{id} 0 obj\n<< /Length {} >>\nstream\n", data.len()).as_bytes(),
        );
        buf.extend_from_slice(data);
        buf.extend_from_slice(b"\nendstream\nendobj\n");
    };

    buf.extend_from_slice(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R /Threads [6 0 R] >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /B [7 0 R 8 0 R] >>",
    );
    stream(&mut buf, &mut off, 4, content);
    obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    // Thread: /F → bead A (the RIGHT column, read first).
    obj(&mut buf, &mut off, 6, "<< /Type /Thread /F 7 0 R >>");
    // Bead A — right column (read first per the thread).
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Bead /T 6 0 R /N 8 0 R /V 8 0 R /P 3 0 R /R [320 60 560 740] >>",
    );
    // Bead B — left column (read second).
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Bead /T 6 0 R /N 7 0 R /V 7 0 R /P 3 0 R /R [40 60 300 740] >>",
    );

    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 9\n0000000000 65535 f \n");
    for id in 1..=8 {
        buf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    buf.extend_from_slice(b"trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n");
    buf.extend_from_slice(format!("{xref}\n%%EOF\n").as_bytes());
    buf
}

fn right_before_left(surface: &str, text: &str) {
    let right = text
        .find("RIGHTWORD")
        .unwrap_or_else(|| panic!("{surface}: {text}"));
    let left = text
        .find("LEFTWORD")
        .unwrap_or_else(|| panic!("{surface}: {text}"));
    assert!(right < left, "{surface} must follow the article thread: {text:?}");
}

#[test]
fn test_markdown_follows_the_article_thread() {
    let doc = PdfDocument::from_bytes(thread_right_before_left_pdf()).unwrap();
    right_before_left("markdown", &doc.to_markdown(0, &ConversionOptions::default()).unwrap());
}

#[test]
fn test_html_follows_the_article_thread() {
    let doc = PdfDocument::from_bytes(thread_right_before_left_pdf()).unwrap();
    right_before_left("html", &doc.to_html(0, &ConversionOptions::default()).unwrap());
}

#[test]
fn test_extract_text_follows_the_article_thread() {
    let doc = PdfDocument::from_bytes(thread_right_before_left_pdf()).unwrap();
    right_before_left("text", &doc.extract_text(0).unwrap());
}
