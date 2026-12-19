//! Integration test: full-width lines above a two-column section are read whole
//! and first, then the left column, then the right column - on the plain-text
//! and the markdown surface alike. The column gutter exists only over the lower
//! part of the page, so it must be looked for within the band that holds the
//! columns, not across the whole page.
//!
//! Hand-built untagged PDF (no third-party fixture).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// A one-page untagged PDF: a centred title and two full-width lines over a
/// six-line two-column body whose columns are separated by a wide gutter.
fn title_and_full_width_lines_over_two_columns_pdf() -> Vec<u8> {
    let mut content = String::from("BT /F1 12 Tf\n");
    content.push_str("1 0 0 1 150 750 Tm (A Title Centred Across The Whole Page) Tj\n");
    content.push_str(
        "1 0 0 1 80 720 Tm (A lead line that runs across both columns of the page below it, edge to edge.) Tj\n",
    );
    content.push_str(
        "1 0 0 1 80 706 Tm (A second line that is also wider than either column underneath it on this page.) Tj\n",
    );
    let mut y = 670;
    for n in ["one", "two", "three", "four", "five", "six"] {
        content.push_str(&format!("1 0 0 1 80 {y} Tm (Left col line {n}) Tj\n"));
        content.push_str(&format!("1 0 0 1 330 {} Tm (Right col line {n}) Tj\n", y - 7));
        y -= 20;
    }
    content.push_str("ET\n");
    let content = content.into_bytes();

    let mut pdf: Vec<u8> = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");
    let mut off = [0usize; 6];
    off[1] = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    off[2] = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    off[3] = pdf.len();
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]\
         /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
    );
    off[4] = pdf.len();
    pdf.extend_from_slice(
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica\
         /Encoding /WinAnsiEncoding >>\nendobj\n",
    );
    off[5] = pdf.len();
    pdf.extend_from_slice(format!("5 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(&content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let xref_off = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in &off[1..6] {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n");
    pdf.extend_from_slice(format!("{xref_off}\n%%EOF\n").as_bytes());
    pdf
}

fn pos(haystack: &str, needle: &str) -> usize {
    haystack
        .find(needle)
        .unwrap_or_else(|| panic!("output is missing {needle:?}; got:\n{haystack}"))
}

fn assert_whole_lines_then_columns(out: &str) {
    for line in [
        "A Title Centred Across The Whole Page",
        "A lead line that runs across both columns of the page below it, edge to edge.",
        "A second line that is also wider than either column underneath it on this page.",
    ] {
        assert!(out.contains(line), "full-width line was cut: {line:?}; got:\n{out}");
    }
    assert!(
        pos(out, "A Title") < pos(out, "A lead line"),
        "order of the full-width lines; got:\n{out}"
    );
    assert!(
        pos(out, "A lead line") < pos(out, "A second line"),
        "order of the full-width lines; got:\n{out}"
    );
    assert!(
        pos(out, "A second line") < pos(out, "Left col line one"),
        "full-width lines first; got:\n{out}"
    );
    assert!(
        pos(out, "Left col line six") < pos(out, "Right col line one"),
        "columns interleaved; got:\n{out}"
    );
}

#[test]
fn test_full_width_lines_over_two_columns_are_read_whole_and_first_in_plain_text() {
    let doc =
        PdfDocument::from_bytes(title_and_full_width_lines_over_two_columns_pdf()).expect("parse");
    assert_whole_lines_then_columns(&doc.extract_text(0).expect("text"));
}

#[test]
fn test_full_width_lines_over_two_columns_are_read_whole_and_first_in_markdown() {
    let doc =
        PdfDocument::from_bytes(title_and_full_width_lines_over_two_columns_pdf()).expect("parse");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert_whole_lines_then_columns(&md);
}
