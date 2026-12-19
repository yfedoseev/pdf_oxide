//! A hairline design grid drawn over the page is not a table.
//!
//! A journal page keeps the layout grid of its template on the page: faint
//! hairlines a few points apart, running past the page's edges, the
//! verticals drawn through a form XObject. They cross the prose of both
//! columns and the ruled table at the foot of the page. Read as rules, they
//! joined the lines above the table into its first row, fragments of both
//! columns run together, and split the table's columns into empty ones. A
//! rule of a table runs between the cells' text; these run through the
//! middle of the words on every line they cross.
//! The page: two columns of prose, a ruled table of five rows and four
//! columns across the foot, and a hairline grid — horizontals across the
//! top of the page, verticals through a form XObject over the left column.
//! Expected: the table's rows hold only its own cells, with no empty
//! columns; text and Markdown give every prose line whole, the left column
//! before the right.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const WORDS: [&str; 8] = [
    "amber", "basalt", "cobalt", "dune", "ember", "fjord", "garnet", "harbor",
];

/// The prose line `k` of a column: a tag and six words, different on
/// every line.
fn prose(column: &str, k: usize) -> String {
    let words: Vec<&str> = (0..6).map(|i| WORDS[(k + i * 3) % WORDS.len()]).collect();
    format!("{column}{k:02} {}", words.join(" "))
}

const CELLS: [[&str; 4]; 5] = [
    ["Ratio", "Thrust", "Impulse", "Loss"],
    ["3.55", "62.53", "2958", "1.97"],
    ["5.59", "54.18", "2841", "0.49"],
    ["6.66", "50.06", "2709", "2.04"],
    ["7.11", "49.29", "2727", "1.28"],
];

fn page() -> Vec<u8> {
    let mut c = String::new();
    // The layout grid's horizontals, past both edges of the page.
    c.push_str("q 0.67 0.88 0.98 RG 0.1 w\n");
    for k in 0..10 {
        let y = 700.0 - 7.1 * k as f32;
        c.push_str(&format!("-14 {y} m 626 {y} l S\n"));
    }
    c.push_str("Q\n");
    // Its verticals, through a form XObject.
    c.push_str("q /Fm0 Do Q\n");
    // Two columns of prose, 10 pt on a 12 pt leading.
    for k in 0..30 {
        let y = 690.0 - 12.0 * k as f32;
        c.push_str(&format!("BT /F1 10 Tf 36 {y} Td ({}) Tj ET\n", prose("L", k)));
        c.push_str(&format!("BT /F1 10 Tf 300 {y} Td ({}) Tj ET\n", prose("R", k)));
    }
    // A ruled table across the foot.
    let cols = [36.0f32, 160.0, 290.0, 410.0, 536.0];
    let (top, pitch) = (300.0f32, 15.0f32);
    c.push_str("0.5 w\n");
    for k in 0..=CELLS.len() {
        let y = top - pitch * k as f32;
        c.push_str(&format!("36 {y} m 536 {y} l S\n"));
    }
    let bottom = top - pitch * CELLS.len() as f32;
    for x in cols {
        c.push_str(&format!("{x} {bottom} m {x} {top} l S\n"));
    }
    for (r, row) in CELLS.iter().enumerate() {
        let y = top - pitch * (r + 1) as f32 + 4.0;
        for (x, t) in cols.iter().zip(row) {
            c.push_str(&format!("BT /F1 9 Tf {} {y} Td ({t}) Tj ET\n", x + 4.0));
        }
    }

    let mut form = String::from("0.67 0.88 0.98 RG 0.1 w\n");
    for k in 0..20 {
        let x = 71.0 + 7.1 * k as f32;
        form.push_str(&format!("{x} -40 m {x} 830 l S\n"));
    }

    let mut buf = Vec::new();
    let mut off = vec![0usize; 7];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> /XObject << /Fm0 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, c.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    off[6] = buf.len();
    buf.extend_from_slice(
        format!(
            "6 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] /Length {} >>\nstream\n",
            form.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(form.as_bytes());
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_hairline_design_grid_is_not_read_as_a_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let rows: Vec<&str> = md.lines().filter(|l| l.starts_with('|')).collect();
    for line in &rows {
        assert!(
            !WORDS.iter().any(|w| line.contains(w)),
            "a table row holds prose: `{line}` in {md}"
        );
        assert!(!line.contains("|  |"), "a table row has an empty column: `{line}` in {md}");
    }
    for row in CELLS {
        assert!(
            rows.iter().any(|l| row.iter().all(|c| l.contains(c))),
            "the table's row {row:?} is a row: {md}"
        );
    }
    let text = doc.extract_text(0).expect("text");
    for (surface, out) in [("text", &text), ("markdown", &md)] {
        let mut last = 0;
        for column in ["L", "R"] {
            for k in 0..30 {
                let line = prose(column, k);
                let at = out
                    .find(&line)
                    .unwrap_or_else(|| panic!("{surface}: `{line}` is not whole: {out}"));
                assert!(at >= last, "{surface}: `{line}` is out of order: {out}");
                last = at;
            }
        }
    }
}
