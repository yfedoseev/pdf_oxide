//! An unruled table of figures reads row by row on `.text`.
//!
//! A statistics table set without rules — a label column and eight columns
//! of quantities and values — has columns in the sense that its cells share
//! x positions, and `is_multi_column_page` took them for columns of a
//! multi-column page: the page went to the XY-cut, which cut it between the
//! labels and the numbers and read the label column first (`Thailand 5490`,
//! then, a screen later, `150 236 732,661 …`). v0.3.78 read `Thailand 5490
//! 150 236 732,661 1,672,850` and so do all six engines of the panel; the
//! change came with an earlier report, whose corrected gutter geometry made the
//! classifier decline the page the old geometry had let through.
//!
//! A table of figures is not multi-column: most of its rows hold four or
//! more cells a gap apart, the cells are a word or two, and half of them are
//! numbers. A newspaper's rows also hold several runs a gutter apart, but
//! those are lines of prose.

use pdf_oxide::document::PdfDocument;

const SIZE: f32 = 8.0;
const LEADING: f32 = 10.0;

/// The sixteen row labels: a word and a code, as a country and its
/// schedule number are set — the words generated, distinct, letters only.
fn labels() -> Vec<String> {
    (0..16)
        .map(|i| {
            let mut n = i + 1;
            let mut w = String::new();
            while n > 0 {
                w.push((b'a' + (n % 26) as u8) as char);
                n /= 26;
            }
            while w.chars().count() < 5 + i % 4 {
                w.push('x');
            }
            format!("{w} {}", 5000 + 30 * i)
        })
        .collect()
}

/// The eight figures of a row: quantities and values that grow with the
/// row so that no two rows read alike.
fn figures(row: usize) -> [String; 8] {
    let r = row as u64 + 1;
    [
        format!("{}", 150 * r),
        format!("{}", 236 * r),
        format!("{}", 732_661 * r),
        format!("{}", 1_672_850 * r),
        format!("{}", 25 * r),
        format!("{}", 44 * r),
        format!("{}", 137_674 * r),
        format!("{}", 263_864 * r),
    ]
}

/// The columns' right edges, the figures being right-aligned as a table
/// sets them.
const RIGHT_EDGES: [f32; 8] = [250.0, 310.0, 385.0, 460.0, 515.0, 570.0, 640.0, 710.0];

fn run(x: f32, y: f32, text: &str) -> String {
    format!("BT /F1 {SIZE} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
}

/// Helvetica figures are 556/1000 em wide, a comma 278.
fn width(s: &str) -> f32 {
    s.chars()
        .map(|c| if c == ',' { 278.0 } else { 556.0 } / 1000.0 * SIZE)
        .sum()
}

/// The codes and descriptions listed under the table, as the page sets
/// them: a code column and a description column, which give the page two
/// more clusters of line starts.
fn codes() -> Vec<(String, String)> {
    (0..8)
        .map(|i| (format!("X{:010}", 100_010 * (i + 1)), format!("ITEM {} DESCRIPTION", i + 1)))
        .collect()
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    c.push_str(&run(40.0, 560.0, "EXPORTS BY DESTINATION"));
    c.push_str(&run(40.0, 550.0, "STATISTICAL RELEASE"));
    c.push_str(&run(40.0, 540.0, "VALUES IN DOLLARS, QUANTITIES IN UNITS"));
    // Two-line column headings over the figures.
    for (k, right) in RIGHT_EDGES.iter().enumerate() {
        let head = if k % 4 < 2 { "QUANTITY" } else { "VALUE" };
        let period = ["01/2000-10/2000", "01/2001-10/2001"][k % 2];
        c.push_str(&run(right - 40.0, 522.0, head));
        c.push_str(&run(right - 55.0, 512.0, period));
    }
    for (i, label) in labels().iter().enumerate() {
        let y = 500.0 - LEADING * i as f32;
        c.push_str(&run(40.0, y, label));
        for (f, right) in figures(i).iter().zip(RIGHT_EDGES) {
            c.push_str(&run(right - width(f), y, f));
        }
    }
    c.push_str(&run(40.0, 300.0, "GROUPS AND MEMBER CODES"));
    for (i, (code, desc)) in codes().iter().enumerate() {
        let y = 285.0 - LEADING * i as f32;
        c.push_str(&run(250.0, y, code));
        c.push_str(&run(330.0, y, desc));
    }
    build_page(&c)
}

#[test]
fn test_every_row_reads_across_on_text() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    for (i, label) in labels().iter().enumerate() {
        let row = format!("{label} {}", figures(i).join(" "));
        assert!(flat.contains(&row), "the row {row:?} was read down its columns; got\n{text}");
    }
}

/// Minimal single-content-stream page writer, landscape.
fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 792 612] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}
