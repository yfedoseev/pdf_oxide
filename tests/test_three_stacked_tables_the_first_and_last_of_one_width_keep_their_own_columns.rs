//! Three tables stacked on a page, each ruled with three rules across its
//! width (top, under its head, bottom) and one divider drawn row by row.
//! The first and the last are ruled across nearly one width, the second,
//! wider, between them. The first's and the last's rules line up, but the
//! second's rules between them part them: each table is its own grid,
//! closed at its own rules' ends, and the first keeps its head's first cell
//! whole though the last table's divider stands within it.

use pdf_oxide::document::PdfDocument;

const H: f32 = 792.0;

/// A table: its rules' x-range, its rules' heights (top, under the head,
/// bottom; from the page top), its divider's x, and its rows (two cells).
struct Ruled {
    x: (f32, f32),
    rules: [f32; 3],
    divider: f32,
    rows: &'static [(&'static str, &'static str)],
}

const TABLES: [Ruled; 3] = [
    Ruled {
        x: (137.6, 474.4),
        rules: [110.2, 124.6, 179.6],
        divider: 273.1,
        rows: &[
            ("Source of record", "Part 1 6386"),
            ("Kestrel archive", "Part 1 800"),
            ("Plover ledger", "Part 1 120"),
            ("Shrike notes", "Part 2 450"),
            ("Wren index", "Part 2 247"),
            ("Linnet sheets", "Part 3 64"),
        ],
    },
    Ruled {
        x: (83.3, 528.7),
        rules: [303.0, 319.1, 330.1],
        divider: 158.1,
        rows: &[
            ("Source of record", "Kestrel Plover"),
            ("Share (%)", "73.4 13.0"),
        ],
    },
    Ruled {
        x: (151.3, 460.7),
        rules: [498.9, 513.3, 557.3],
        divider: 385.9,
        rows: &[
            ("Source of record", "Share (%)"),
            ("Kestrel archive high", "66.5"),
            ("Plover ledger extra", "15.0"),
            ("Shrike notes core", "4.6"),
            ("Wren index long", "0.5"),
        ],
    },
];

fn page() -> Vec<u8> {
    let mut c = String::from("0 G 0.5 w\n");
    let mut text = String::from("0 g BT /F1 8 Tf\n");
    for t in &TABLES {
        for y in t.rules {
            c.push_str(&format!("{} {} m {} {} l S\n", t.x.0, H - y, t.x.1, H - y));
        }
        // Rows 11 pt apart from the head's rule down; the divider drawn a
        // row at a time, a little off the rules.
        let head = t.rules[0];
        for (k, (a, b)) in t.rows.iter().enumerate() {
            let top = if k == 0 {
                head
            } else {
                t.rules[1] + 11.0 * (k - 1) as f32
            };
            let bottom = if k == 0 { t.rules[1] } else { top + 11.0 };
            c.push_str(&format!(
                "{x} {} m {x} {} l S\n",
                H - top - 0.3,
                H - bottom + 0.3,
                x = t.divider
            ));
            let base = H - bottom + 3.0;
            text.push_str(&format!("1 0 0 1 {} {base} Tm ({a}) Tj\n", t.x.0 + 6.0));
            text.push_str(&format!("1 0 0 1 {} {base} Tm ({b}) Tj\n", t.divider + 6.0));
        }
    }
    text.push_str("ET");
    c.push_str(&text);
    pdf(c.as_bytes())
}

fn pdf(content: &[u8]) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
        [format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(), content, b"\nendstream"].concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec(),
    ];
    for (n, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", n + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f\r\n", offsets.len()).as_bytes());
    for off in &offsets[1..] {
        out.extend_from_slice(format!("{off:010} 00000 n\r\n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", offsets.len())
            .as_bytes(),
    );
    out
}

#[test]
fn test_three_stacked_tables_the_first_and_last_of_one_width_keep_their_own_columns() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let rows: Vec<Vec<String>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
        .collect();
    for (a, b) in TABLES[0].rows {
        let want = vec![a.to_string(), b.to_string()];
        assert!(rows.contains(&want), "the first table's row {want:?}: {rows:?}");
    }
}
