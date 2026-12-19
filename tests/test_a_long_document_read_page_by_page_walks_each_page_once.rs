//! Text extraction of a long document read a page at a time interprets each
//! page's content stream once. The document-wide running-artifact pass reads
//! the pages before the first one is returned and keeps their spans; it also
//! keeps the glyph origins the same walk draws (ISO 32000-1:2008 §9.4.4), so
//! no page is walked a second time, in character mode, for them, whichever
//! page a caller asks for first.
#![cfg(feature = "test-support")]

use pdf_oxide::PdfDocument;

/// `pages` pages, each a body line and a running footer.
fn text_pages(pages: usize) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets: Vec<usize> = Vec::new();
    let mut push = |pdf: &mut Vec<u8>, body: Vec<u8>| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(&body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    push(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    let kids: Vec<String> = (0..pages).map(|i| format!("{} 0 R", 4 + 2 * i)).collect();
    push(
        &mut pdf,
        format!("<< /Type /Pages /Kids [{}] /Count {pages} >>", kids.join(" ")).into_bytes(),
    );
    push(
        &mut pdf,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );
    for i in 0..pages {
        push(
            &mut pdf,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
                5 + 2 * i
            )
            .into_bytes(),
        );
        let content = format!(
            "BT /F1 12 Tf 0.5 Tc 72 400 Td [(Body line) -250 (of page {i})] TJ ET \
             BT /F1 9 Tf 72 30 Td (Running footer {}) Tj ET",
            i + 1
        );
        let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
        stream.extend_from_slice(content.as_bytes());
        stream.extend_from_slice(b"\nendstream");
        push(&mut pdf, stream);
    }
    let xref = pdf.len();
    let size = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for at in &offsets {
        pdf.extend_from_slice(format!("{at:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_long_document_read_page_by_page_walks_no_page_again_for_its_glyphs() {
    let pages = 90;
    let doc = PdfDocument::from_bytes(text_pages(pages)).expect("open");
    for page in 0..pages {
        let text = doc.extract_text(page).expect("text");
        assert!(text.contains(&format!("of page {page}")), "page {page}: {text}");
    }
    assert_eq!(doc.stamp_char_walk_count(), 0, "no page walked again for its glyph origins");
}

#[test]
fn test_a_long_document_read_from_a_middle_page_walks_no_page_again_for_its_glyphs() {
    let pages = 90;
    let doc = PdfDocument::from_bytes(text_pages(pages)).expect("open");
    for page in (0..pages).rev() {
        doc.extract_text(page).expect("text");
    }
    assert_eq!(doc.stamp_char_walk_count(), 0);
}
