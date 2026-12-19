//! A ruled table keeps a one-digit value at the start of a cell.
//!
//! A form numbers its lines with a digit at the left of each row's first
//! cell, and the ruled-grid reader drops that number. It took any cell
//! opening with a lone digit and a gap — a range "2 5.5" set as two runs,
//! minimum and maximum — for a numbered line, dropped the "2", and then
//! cleared every other one-digit cell of the row, a typical value "4" among
//! them. Only content marked as an artifact may be left out of extracted
//! text (ISO 32000-1:2008 §14.8.2.2); a digit the page shows is content.
//! The page: a ruled table of four columns — parameter, minimum and maximum
//! as one cell, typical, unit — under a header band of shaded cells, its
//! rows holding ranges, one-digit values and units.
//! Expected: every value is read in text, Markdown and HTML.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Rows: parameter, minimum, maximum, typical, unit.
const ROWS: [(&str, &str, &str, &str, &str); 3] = [
    ("Supply voltage", "2", "5.5", "3.3", "V"),
    ("Input current", "1", "9", "4", "mA"),
    ("Clock rate", "8", "16", "12", "MHz"),
];

fn page() -> Vec<u8> {
    let cols = [72.0f32, 220.0, 320.0, 390.0, 450.0];
    let (top, pitch) = (700.0f32, 16.0f32);
    let mut c = String::from("0.5 w\n");
    // Header band: one shaded cell per column, then the grid's rules.
    for w in cols.windows(2) {
        c.push_str(&format!("0.85 g {} {} {} {pitch} re f 0 g\n", w[0], top - pitch, w[1] - w[0]));
    }
    for (x, h) in cols.iter().zip(["Parameter", "Min Max", "Typ", "Unit"]) {
        c.push_str(&format!("BT /F1 8 Tf {} {} Td ({h}) Tj ET\n", x + 4.0, top - pitch + 4.0));
    }
    let rows = ROWS.len() + 1;
    for k in 0..=rows {
        let y = top - pitch * k as f32;
        c.push_str(&format!("{} {y} m {} {y} l S\n", cols[0], cols[4]));
    }
    for x in cols {
        c.push_str(&format!("{x} {} m {x} {top} l S\n", top - pitch * rows as f32));
    }
    for (k, (name, min, max, typ, unit)) in ROWS.iter().enumerate() {
        let y = top - pitch * (k + 2) as f32 + 4.0;
        c.push_str(&format!("BT /F1 8 Tf 76 {y} Td ({name}) Tj ET\n"));
        // Minimum and maximum, two runs a gap apart in one cell.
        c.push_str(&format!("BT /F1 8 Tf 228 {y} Td ({min}) Tj ET\n"));
        c.push_str(&format!("BT /F1 8 Tf 280 {y} Td ({max}) Tj ET\n"));
        c.push_str(&format!("BT /F1 8 Tf 328 {y} Td ({typ}) Tj ET\n"));
        c.push_str(&format!("BT /F1 8 Tf 398 {y} Td ({unit}) Tj ET\n"));
    }
    common::one_page(&c)
}

#[test]
fn test_a_ruled_table_keeps_a_one_digit_value_at_the_start_of_a_cell() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    let outs = [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ];
    for (surface, out) in outs {
        for (name, min, max, typ, unit) in ROWS {
            // The row's text: its line in text and Markdown, its `<tr>` in HTML.
            let at = out
                .find(name)
                .unwrap_or_else(|| panic!("{surface}: no row for {name}: {out}"));
            let rest = &out[at..];
            let end = if surface == "html" {
                rest.find("</tr>").unwrap_or(rest.len())
            } else {
                rest.find('\n').unwrap_or(rest.len())
            };
            let line = &rest[..end];
            for v in [min, max, typ, unit] {
                let tokens: Vec<&str> = line
                    .split(|c: char| c.is_whitespace() || c == '|' || c == '<' || c == '>')
                    .collect();
                assert!(tokens.contains(&v), "{surface}: {name} lost {v}: `{line}`");
            }
        }
    }
}
