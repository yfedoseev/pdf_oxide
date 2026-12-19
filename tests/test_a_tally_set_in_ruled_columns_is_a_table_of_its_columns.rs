//! A tally page set in four columns, each column's side drawn as a rule
//! inside a frame, the columns' lines set row by row across the page: a
//! heading and its counts in every column, each count set flush against the
//! column's right rule with a space glyph after it. The four columns are the
//! columns of one table, row by row, as the page sets them; the space after
//! a count reaches the next column, and a cell running on to its rule is
//! still a cell of its column. The page's head stands inside the frame
//! above the columns, one column holds text on few lines, and a blank line
//! parts two groups: no column is full and the pitch is not even, yet the
//! lines are rows, most of them shared by two columns or more and all on
//! one pitch (ISO 32000-1:2008 §14.8.4.3.4: a table is rows of cells).

use pdf_oxide::document::PdfDocument;

const TOP: f32 = 612.0;
const COLUMNS: [f32; 4] = [33.1, 216.7, 400.3, 583.9];
const RULES: [f32; 3] = [212.4, 396.0, 579.6];
const RIGHT: f32 = 761.2;

/// One row: the text at each column's left, and the count set flush right.
type Row = [(&'static str, &'static str); 4];

const ROWS: [Row; 16] = [
    [
        ("WARDEN", ""),
        ("BENCH SEAT-K. ORVAL", ""),
        ("APPEAL SEAT-T. MIRE", ""),
        ("QUESTION 12", ""),
    ],
    [
        ("OPEN LIST", ""),
        ("AYE", "90"),
        ("AYE", "109"),
        ("AYE", "96"),
    ],
    [
        ("TAVIN ROSK  BLU", "247"),
        ("NAY", "142"),
        ("NAY", "105"),
        ("NAY", "216"),
    ],
    [("MERA DUNST  RED", "69"), ("", ""), ("", ""), ("", "")],
    [
        ("", ""),
        ("BENCH SEAT-P. LOWE", ""),
        ("APPEAL SEAT-H. VANT", ""),
        ("", ""),
    ],
    [
        ("DEPUTY WARDEN", ""),
        ("AYE", "86"),
        ("AYE", "98"),
        ("", ""),
    ],
    [("OPEN LIST", ""), ("NAY", "148"), ("NAY", "117"), ("", "")],
    [("ODIL FARR  RED", "64"), ("", ""), ("", ""), ("", "")],
    // A blank line between two groups.
    [("", ""), ("", ""), ("", ""), ("", "")],
    [
        ("KASPER NUI  BLU", "247"),
        ("BENCH SEAT-R. TELL", ""),
        ("COURT SEAT 61", ""),
        ("", ""),
    ],
    [("TREASURER", ""), ("AYE", "77"), ("AYE", "70"), ("", "")],
    [("OPEN LIST", ""), ("NAY", "120"), ("NAY", "131"), ("", "")],
    [("LIRA HOLT  BLU", "230"), ("", ""), ("", ""), ("", "")],
    [
        ("PIM SADE  RED", "88"),
        ("BENCH SEAT-V. OKKO", ""),
        ("COURT SEAT 62", ""),
        ("", ""),
    ],
    [("CONTROLLER", ""), ("AYE", "101"), ("AYE", "93"), ("", "")],
    [("OPEN LIST", ""), ("NAY", "99"), ("NAY", "104"), ("", "")],
];

/// The page's head inside the frame: three lines above the band, two in it.
const HEAD: [(f32, f32, &str); 7] = [
    (34.6, 16.4, "TALLY  RUN 03/04/2031 09:10:11"),
    (262.2, 16.4, "COUNTING HOUSE          DISTRICT SHEETS"),
    (34.6, 26.5, "SHEET 0007  OPEN ROUND"),
    (399.5, 26.5, "TO BE HELD 04/05/31"),
    (34.6, 36.5, "DISTRICT 0040001B  MARROW"),
    (41.4, 48.8, "212 SLIPS CAST"),
    (39.1, 63.2, "900 LISTED VOTERS"),
];

/// Helvetica widths in thousandths of the size, for digits and capitals.
fn width(t: &str, size: f32) -> f32 {
    t.chars()
        .map(|c| if c.is_ascii_digit() { 556.0 } else { 667.0 })
        .sum::<f32>()
        * size
        / 1000.0
}

fn page() -> Vec<u8> {
    let mut c =
        String::from("0 G 2.16 w 28.8 28.8 734.4 568.8 re S\n0.72 w 28.8 536.4 734.4 28.8 re S\n");
    for x in RULES {
        c.push_str(&format!("{x} 28.8 m {x} 536.4 l S\n"));
    }
    c.push_str("BT /F1 8 Tf\n");
    for (x, y, t) in HEAD {
        c.push_str(&format!("1 0 0 1 {x} {} Tm ({t}) Tj\n", TOP - y - 6.5));
    }
    for (k, row) in ROWS.iter().enumerate() {
        let y = TOP - 86.2 - 10.1 * k as f32 - 6.5;
        for (col, (text, count)) in row.iter().enumerate() {
            if !text.is_empty() {
                c.push_str(&format!("1 0 0 1 {} {y} Tm ({text}) Tj\n", COLUMNS[col]));
            }
            if !count.is_empty() {
                let right = if col < 3 { RULES[col] - 2.4 } else { RIGHT };
                c.push_str(&format!("1 0 0 1 {} {y} Tm ({count}) Tj\n", right - width(count, 8.0)));
                if col < 3 {
                    // A space glyph from the count to the next column's text.
                    c.push_str(&format!("1 0 0 1 {right} {y} Tm 4.08 Tw ( ) Tj 0 Tw\n"));
                }
            }
        }
    }
    c.push_str("ET");
    pdf(c.as_bytes())
}

fn pdf(content: &[u8]) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 792 612] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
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
fn test_a_tally_set_in_ruled_columns_is_a_table_of_its_columns() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let table = tables
        .iter()
        .find(|t| {
            t.rows
                .iter()
                .any(|r| r.cells.iter().any(|c| c.text.contains("WARDEN")))
        })
        .unwrap_or_else(|| panic!("a table holds the tally: {tables:?}"));
    assert_eq!(table.col_count, 4, "{tables:?}");
    let head = table
        .rows
        .iter()
        .find(|r| r.cells.iter().any(|c| c.text.contains("WARDEN")))
        .unwrap();
    assert!(
        head.cells
            .get(3)
            .is_some_and(|c| c.text.trim() == "QUESTION 12"),
        "{tables:?}"
    );
    assert!(
        table
            .rows
            .iter()
            .any(|r| r.cells.get(1).is_some_and(|c| c.text.trim() == "NAY 142")),
        "a count stays in its column: {tables:?}"
    );
    assert!(
        table.rows.iter().any(|r| r.cells.first().is_some_and(|c| {
            c.text.split_whitespace().collect::<Vec<_>>().join(" ") == "MERA DUNST RED 69"
        })),
        "each line is a row: {tables:?}"
    );
}
