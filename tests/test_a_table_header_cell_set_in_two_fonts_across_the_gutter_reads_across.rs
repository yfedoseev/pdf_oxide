//! A table over a two-column page whose header cell `(n = 5)` is set in two
//! fonts, its `(` roman and its `n` italic, the two runs touching where the
//! page's gutter runs. The header row is a row of the table and reads
//! across; it is not cut at the gutter into a left half read with the
//! table's left column and a right half read after it.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut c = String::new();
    let mut text = |font: &str, x: f32, y: f32, s: &str| {
        let s = s.replace('(', "\\(").replace(')', "\\)");
        c.push_str(&format!("BT /{font} 10 Tf 1 0 0 1 {x} {y} Tm ({s}) Tj ET\n"));
    };
    text("F1", 54.0, 744.0, "Table 1. Findings");
    for (x, s) in [(180.0, "Group A"), (305.0, "Group B"), (385.0, "Group C")] {
        text("F1", x, 730.0, s);
    }
    text("F1", 54.0, 718.0, "Measure");
    text("F1", 180.0, 718.0, "(n = 5)");
    // `(` is 3.33 pt wide in Helvetica at 10 pt: it ends where `n` begins.
    text("F1", 283.6, 718.0, "(");
    text("F2", 286.93, 718.0, "n");
    text("F1", 292.49, 718.0, " = 5)");
    text("F1", 385.0, 718.0, "p-value");
    text("F1", 54.0, 706.0, "A section label of the rows");
    for (j, row) in ["a", "b", "c", "d"].iter().enumerate() {
        let y = 694.0 - 12.0 * j as f32;
        text("F1", 54.0, y, &format!("Row {row}"));
        for (x, v) in [(180.0, "11"), (230.0, "12"), (305.0, "13"), (385.0, "14")] {
            text("F1", x, y, v);
        }
    }
    for i in 0..14 {
        let y = 620.0 - 12.0 * i as f32;
        text("F1", 54.0, y, &format!("left column prose line number {i:02} of text"));
        text("F1", 302.0, y, &format!("right column prose line number {i:02} of text"));
    }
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
    stream(&mut buf, &mut off, 4, c.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_table_header_cell_set_in_two_fonts_across_the_gutter_reads_across() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        flat.contains("Measure (n = 5) (n = 5) p-value"),
        "the header row was cut at the gutter: {text:?}"
    );
}
