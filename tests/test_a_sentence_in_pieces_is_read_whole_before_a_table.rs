//! Integration test: a sentence drawn in pieces (text, then smaller raised
//! or lowered symbols, then text again) above a table is read whole before the
//! table, on the plain-text, markdown and HTML surfaces. The pieces end where
//! the next begins, so no gutter lies between them even when a table column's
//! edge falls on a piece boundary.
//!
//! Hand-built untagged PDF (no third-party fixture).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

const SENTENCE_START: &str = "(VDD = 1.8V, VLED = 5.0V, FR_CLK_DIV = 32 (F";
const SENTENCE_END: &str = "unless otherwise noted.)";

/// One page: a conditions sentence in one text object (9 pt text with 6 pt
/// subscripts set by text rise), then a six-column table of five rows.
fn sentence_over_a_six_column_table_pdf() -> Vec<u8> {
    let parts: [(&str, u32, f32); 7] = [
        (SENTENCE_START, 9, 0.0),
        ("FRAME", 6, -1.5),
        (" = 1kfps), MEASx_TINT = 14.6us, MEASx_LED_RGE = 128mA, C", 9, 0.0),
        ("PD", 6, -1.5),
        (" = 65pF, T", 9, 0.0),
        ("A", 6, -1.5),
        (" = +25C, unless otherwise noted.)", 9, 0.0),
    ];
    let mut content = String::from("BT 40 700 Td\n");
    for (text, size, rise) in parts {
        let escaped = text.replace('(', "\\(").replace(')', "\\)");
        content.push_str(&format!("/F1 {size} Tf {rise} Ts ({escaped}) Tj\n"));
    }
    content.push_str("ET\n");
    let columns = [40, 130, 220, 330, 400, 470];
    let headers = ["PARAMETER", "SYMBOL", "CONDITIONS", "MIN", "TYP", "MAX"];
    for (x, header) in columns.iter().zip(headers) {
        content.push_str(&format!("BT /F1 9 Tf 0 Ts {x} 650 Td ({header}) Tj ET\n"));
    }
    for row in 0..5 {
        for (col, x) in columns.iter().enumerate() {
            let y = 630 - 16 * row;
            content.push_str(&format!("BT /F1 9 Tf 0 Ts {x} {y} Td (c{row}{col}) Tj ET\n"));
        }
    }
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

fn assert_sentence_whole_and_before_the_table(out: &str) {
    let start = out
        .find(SENTENCE_START)
        .unwrap_or_else(|| panic!("sentence start missing:\n{out}"));
    let end = out
        .find(SENTENCE_END)
        .unwrap_or_else(|| panic!("sentence end missing:\n{out}"));
    let first_cell = out
        .find("PARAMETER")
        .unwrap_or_else(|| panic!("table missing:\n{out}"));
    assert!(start < end, "sentence out of order:\n{out}");
    assert!(
        end < first_cell,
        "the sentence was cut and its tail read after table cells:\n{out}"
    );
}

#[test]
fn test_a_sentence_in_pieces_is_read_whole_before_a_table_in_plain_text() {
    let doc = PdfDocument::from_bytes(sentence_over_a_six_column_table_pdf()).expect("parse");
    assert_sentence_whole_and_before_the_table(&doc.extract_text(0).expect("text"));
}

#[test]
fn test_a_sentence_in_pieces_is_read_whole_before_a_table_in_markdown() {
    let doc = PdfDocument::from_bytes(sentence_over_a_six_column_table_pdf()).expect("parse");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert_sentence_whole_and_before_the_table(&md);
}

#[test]
fn test_a_sentence_in_pieces_is_read_whole_before_a_table_in_html() {
    let doc = PdfDocument::from_bytes(sentence_over_a_six_column_table_pdf()).expect("parse");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert_sentence_whole_and_before_the_table(&html);
}
