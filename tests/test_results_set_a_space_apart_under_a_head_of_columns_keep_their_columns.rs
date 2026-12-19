//! A results table set with rules only: each row a method's name and ten
//! scores, five to a TJ with a gap of about a word space between scores, so
//! the values of a row stand a word space apart; above them a head row of the
//! settings, one short label over each score, at the scores' places, under
//! a label centred over each group of five; dividers drawn a row at a time
//! part the names from the head and the two groups from each other. The
//! head sets the columns apart, and each column starts at one place on
//! every row: the rows are a table's, one cell a score (ISO 32000-1:2008
//! §14.8.4.3.4), not lines of words.

use pdf_oxide::document::PdfDocument;

const H: f32 = 792.0;
const FIRST: f32 = 198.82;
const PITCH: f32 = 28.39;
/// Each row's TJ offset from its name to its first score at `FIRST`.
const NAME_GAPS: [u32; 3] = [3842, 4119, 4119];

const ROWS: [(&str, [&str; 10]); 3] = [
    (
        "Kestrel",
        [
            "0.7941", "0.8824", "0.9118", "0.9118", "0.9118", "0.2000", "0.5429", "0.7143",
            "0.8571", "0.9429",
        ],
    ),
    (
        "Plover",
        [
            "0.9412", "0.9412", "0.9412", "0.9412", "0.9412", "0.7429", "0.7429", "0.7714",
            "0.8857", "0.9143",
        ],
    ),
    (
        "Shrike",
        [
            "0.7647", "1.0000", "0.9706", "0.9853", "0.9853", "0.9143", "1.0000", "0.9714",
            "1.0000", "1.0000",
        ],
    ),
];

fn page() -> Vec<u8> {
    let mut c = String::from("0 G 0.5 w\n");
    // Rules across the table: its top, under its head, its bottom.
    for y in [439.9f32, 466.8, 504.7] {
        c.push_str(&format!("134.8 {y} m 481.7 {y} l S\n", y = H - y));
    }
    // Dividers drawn a row at a time: after the names down the head, and
    // between the two groups of scores down the head and every row.
    let piece = |c: &mut String, x: f32, y0: f32, y1: f32| {
        c.push_str(&format!("{x} {} m {x} {} l S\n", H - y0, H - y1));
    };
    piece(&mut c, 197.6, 443.0, 453.9);
    piece(&mut c, 197.2, 453.9, 464.9);
    for (y0, y1) in [
        (443.0, 453.9),
        (453.9, 464.9),
        (469.9, 480.8),
        (480.8, 491.8),
        (491.8, 502.8),
    ] {
        piece(&mut c, 339.5, y0, y1);
    }
    // Times-Roman at 9.31: a score is 25.6 wide, the gap a TJ offset.
    c.push_str("0 g BT /F1 9.31 Tf\n");
    let at = |c: &mut String, x: f32, base: f32, tj: &str| {
        c.push_str(&format!("1 0 0 1 {x} {} Tm [{tj}] TJ\n", H - base));
    };
    // The head: a label over the names and one centred over each group of
    // five, then a short label over each score, one TJ a group.
    at(&mut c, 146.6, 450.64, "(Setting)");
    at(&mut c, 246.35, 450.64, "(Pine-Groves)");
    at(&mut c, 387.38, 450.64, "(Reed-Banks)");
    at(&mut c, FIRST, 461.59, "(5)-2549(6)-2549(7)-2549(8)-2549(9)");
    at(&mut c, FIRST + PITCH * 5.0, 461.59, "(6)-2549(7)-2549(8)-2549(9)-2549(10)");
    // A row: its name and its first five scores in one TJ, the name's gap
    // to the first score an offset, then the other five in a second TJ.
    for (r, (name, values)) in ROWS.iter().enumerate() {
        let base = 477.55 + 10.96 * r as f32;
        let gap = NAME_GAPS[r];
        let first: Vec<String> = values[..5].iter().map(|v| format!("({v})")).collect();
        let second: Vec<String> = values[5..].iter().map(|v| format!("({v})")).collect();
        at(&mut c, 136.16, base, &format!("({name})-{gap}{}", first.join("-300")));
        at(&mut c, FIRST + PITCH * 5.0, base, &second.join("-300"));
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
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
        [format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(), content, b"\nendstream"].concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>".to_vec(),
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
fn test_results_set_a_space_apart_under_a_head_of_columns_keep_their_columns() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let rows: Vec<Vec<String>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| {
            r.cells
                .iter()
                .map(|c| c.text.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect()
        })
        .collect();
    for (name, values) in ROWS {
        let mut want = vec![name.to_string()];
        want.extend(values.iter().map(|v| v.to_string()));
        assert!(rows.contains(&want), "a row reads {want:?}: {rows:?}");
    }
}
