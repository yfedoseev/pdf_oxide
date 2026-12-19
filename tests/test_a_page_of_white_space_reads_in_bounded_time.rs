//! A page whose content stream is one long run of null bytes, which the file
//! format counts as white space, holds no operators. Reading it must take time
//! in proportion to its length on every surface, including the check for a
//! missing text layer that an empty page goes through.

use std::sync::mpsc;
use std::time::Duration;

/// A one-page document whose content stream is `content`.
fn one_page_pdf(content: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let objects: [Vec<u8>; 3] = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_vec(),
    ];
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    offsets.push(pdf.len());
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for offset in &offsets {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_page_of_white_space_reads_in_bounded_time_on_every_surface() {
    let pdf = one_page_pdf(&vec![0u8; 8 * 1024 * 1024]);
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let doc = pdf_oxide::PdfDocument::from_bytes(pdf).expect("open");
        let options = pdf_oxide::converters::ConversionOptions::default();
        let text = doc.extract_text(0).expect("extract_text");
        let markdown = doc.to_markdown(0, &options).expect("to_markdown");
        let html = doc.to_html(0, &options).expect("to_html");
        let classified = doc.classify_page(0).is_ok();
        let _ = tx.send((text, markdown, html, classified));
    });
    let (text, markdown, _html, classified) = rx
        .recv_timeout(Duration::from_secs(120))
        .expect("a page of null bytes was not read within 120 s");
    assert!(text.trim().is_empty(), "a page with no operators has no text: {text:?}");
    assert!(markdown.trim().is_empty(), "a page with no operators has no text: {markdown:?}");
    assert!(classified, "the page could not be classified");
}
