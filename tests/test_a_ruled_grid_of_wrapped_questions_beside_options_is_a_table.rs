//! A matching exercise set as a ruled grid: a head row and three rows, each
//! a box closed by rules drawn as thin filled bars (ISO 32000-1:2008 §8.5.3:
//! a fill paints its area), the left box a numbered question wrapped over
//! several lines, the right box its three lettered options, one a line. Each
//! box is a cell (§14.8.4.3.4): a row holds the whole question beside its
//! options, not a piece of the question beside each option.

use pdf_oxide::document::PdfDocument;

const H: f32 = 842.0;

/// Rows by their rules' tops (from the top of the page): the head row, then
/// the three question rows.
const RULES: [f32; 5] = [587.3, 605.0, 668.9, 732.9, 781.1];

const QUESTIONS: [[&str; 4]; 3] = [
    [
        "1. The harbour keepers of the old town",
        "everything they kept after the rivers, while",
        "neighbouring boats from the far coasts",
        "retained the names they arrived with",
    ],
    [
        "2. In the dry year the village gathers its",
        "neighbourhood singers to the square to",
        "performing traditional songs rewritten",
        "everywhere",
    ],
    [
        "3. The craft that the valley learnt last of",
        "everything from its neighbourhood villages",
        "afterwards",
        "",
    ],
];

const OPTIONS: [[&str; 3]; 3] = [
    ["a. lantern.", "b. orchard.", "c. meadow."],
    ["a. the potter.", "b. the weaver.", "c. the mason."],
    ["a. the glass trade.", "b. the dyeing.", "c. the brewing."],
];

fn page() -> Vec<u8> {
    let (l, m, r) = (84.8f32, 318.7f32, 538.4f32);
    let mut c = String::from("0 g\n");
    for w in RULES.windows(2) {
        let (top, bottom) = (w[0], w[1]);
        // The rule across the top of the row, then a bar down each side and
        // the middle.
        c.push_str(&format!("{l} {} {} 0.5 re f\n", H - top - 0.5, r + 0.5 - l));
        for x in [l, m, r] {
            c.push_str(&format!("{x} {} 0.5 {} re f\n", H - bottom, bottom - top - 0.5));
        }
    }
    let last = RULES[RULES.len() - 1];
    c.push_str(&format!("{l} {} {} 0.5 re f\n", H - last - 0.5, r + 0.5 - l));
    c.push_str("BT /F1 11 Tf\n");
    let mut text = |x: f32, top: f32, t: &str| {
        if !t.is_empty() {
            c.push_str(&format!("1 0 0 1 {x} {} Tm ({t}) Tj\n", H - top - 11.0));
        }
    };
    text(181.0, 589.0, "Column A");
    text(400.0, 589.0, "Column B");
    for (k, (q, o)) in QUESTIONS.iter().zip(OPTIONS.iter()).enumerate() {
        let top = RULES[k + 1] + 1.0;
        for (n, line) in q.iter().enumerate() {
            let x = if n == 0 { 92.1 } else { 106.3 };
            text(x, top + 15.9 * n as f32, line);
        }
        for (n, line) in o.iter().enumerate() {
            text(324.0, top + 15.9 * n as f32, line);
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
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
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

fn words(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
#[ignore = "a ruled row read as wrapped cells is left out: on other pages it merged rows under a spanning name"]
fn test_a_ruled_grid_of_wrapped_questions_beside_options_is_a_table() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let rows: Vec<Vec<String>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| r.cells.iter().map(|c| words(&c.text)).collect())
        .collect();
    for (q, o) in QUESTIONS.iter().zip(OPTIONS.iter()) {
        let want = vec![words(&q.join(" ")), words(&o.join(" "))];
        assert!(rows.contains(&want), "a row reads {want:?}: {rows:?}");
    }
}
