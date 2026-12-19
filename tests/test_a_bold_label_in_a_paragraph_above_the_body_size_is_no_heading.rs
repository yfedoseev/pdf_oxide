//! A bold label opening a paragraph set a size above the page's most common
//! size reads as a run-in label, not a heading. A form sets its notes in 7 pt
//! and its instructions in 8.5 pt; the label's line was taken for a heading
//! because the text after the label was not at the page's 7 pt body size,
//! and the paragraph was split at a `###` line.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F1 7 Tf 72 740 Td 9 TL (Line 01 of the notes set small on this page for the record and the reader.) Tj T* (Line 02 of the notes set small on this page for the record and the reader.) Tj T* (Line 03 of the notes set small on this page for the record and the reader.) Tj T* (Line 04 of the notes set small on this page for the record and the reader.) Tj T* (Line 05 of the notes set small on this page for the record and the reader.) Tj T* (Line 06 of the notes set small on this page for the record and the reader.) Tj T* (Line 07 of the notes set small on this page for the record and the reader.) Tj T* (Line 08 of the notes set small on this page for the record and the reader.) Tj T* (Line 09 of the notes set small on this page for the record and the reader.) Tj T* (Line 10 of the notes set small on this page for the record and the reader.) Tj T* (Line 11 of the notes set small on this page for the record and the reader.) Tj T* (Line 12 of the notes set small on this page for the record and the reader.) Tj T* (Line 13 of the notes set small on this page for the record and the reader.) Tj T* (Line 14 of the notes set small on this page for the record and the reader.) Tj T* (Line 15 of the notes set small on this page for the record and the reader.) Tj T* (Line 16 of the notes set small on this page for the record and the reader.) Tj T* (Line 17 of the notes set small on this page for the record and the reader.) Tj T* (Line 18 of the notes set small on this page for the record and the reader.) Tj T* (Line 19 of the notes set small on this page for the record and the reader.) Tj T* (Line 20 of the notes set small on this page for the record and the reader.) Tj T* (Line 21 of the notes set small on this page for the record and the reader.) Tj T* (Line 22 of the notes set small on this page for the record and the reader.) Tj T* ET BT /F2 8.5 Tf 72 520 Td (Lead phrase. ) Tj /F1 8.5 Tf (The office has opened a page for news about this form and its) Tj 0 -11 Td (instructions, where changes made after it was printed are listed.) Tj 0 -11 Td (Readers are asked to look there before they file it this year.) Tj ET BT /F1 7 Tf 72 470 Td 9 TL (Line 01 of the notes set small on this page for the record and the reader.) Tj T* (Line 02 of the notes set small on this page for the record and the reader.) Tj T* (Line 03 of the notes set small on this page for the record and the reader.) Tj T* (Line 04 of the notes set small on this page for the record and the reader.) Tj T* (Line 05 of the notes set small on this page for the record and the reader.) Tj T* (Line 06 of the notes set small on this page for the record and the reader.) Tj T* (Line 07 of the notes set small on this page for the record and the reader.) Tj T* (Line 08 of the notes set small on this page for the record and the reader.) Tj T* (Line 09 of the notes set small on this page for the record and the reader.) Tj T* (Line 10 of the notes set small on this page for the record and the reader.) Tj T* (Line 11 of the notes set small on this page for the record and the reader.) Tj T* (Line 12 of the notes set small on this page for the record and the reader.) Tj T* (Line 13 of the notes set small on this page for the record and the reader.) Tj T* (Line 14 of the notes set small on this page for the record and the reader.) Tj T* ET";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 7];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, CONTENT);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_bold_label_in_a_paragraph_above_the_body_size_is_no_heading() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    let md = doc.to_markdown(0, &options).expect("markdown");
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("Lead phrase")),
        "the label's line is no heading: {md}"
    );
    let html = doc.to_html(0, &options).expect("html");
    assert!(
        !html
            .lines()
            .any(|l| l.starts_with("<h") && l.contains("Lead phrase")),
        "the label's line is no heading in html: {html}"
    );
}
