//! Two tables one above the other, each drawn with its rules a segment per
//! column at the same column edges and its outer sides drawn, a caption
//! between them. Where segments of a rule meet marks a column only between
//! the rules of one table: the space between the two tables, where only the
//! caption stands, joins them into no grid, and each stays a table of its
//! own rows (ISO 32000-1:2008 §14.8.4.3.4: a table is rows of cells).

use pdf_oxide::document::PdfDocument;

const EDGES: [f32; 4] = [80.0, 180.0, 280.0, 380.0];

fn page() -> Vec<u8> {
    let top = 842.0f32;
    let mut c = String::from("0 G 0.5 w\n");
    let table = |rules: [f32; 4], rows: [[&str; 3]; 3], c: &mut String| {
        for y in rules {
            for w in EDGES.windows(2) {
                c.push_str(&format!("{} {} m {} {} l S\n", w[0], top - y, w[1], top - y));
            }
        }
        for x in [EDGES[0], EDGES[3]] {
            c.push_str(&format!("{x} {} m {x} {} l S\n", top - rules[0], top - rules[3]));
        }
        for (k, row) in rows.iter().enumerate() {
            for (i, t) in row.iter().enumerate() {
                c.push_str(&format!(
                    "BT /F1 9 Tf 1 0 0 1 {} {} Tm ({t}) Tj ET\n",
                    EDGES[i] + 4.0,
                    top - rules[k] - 11.0
                ));
            }
        }
    };
    table(
        [100.0, 115.0, 130.0, 145.0],
        [
            ["Alder", "12", "thin"],
            ["Aspen", "15", "fine"],
            ["Ash", "18", "even"],
        ],
        &mut c,
    );
    c.push_str(&format!("BT /F1 9 Tf 1 0 0 1 80 {} Tm (Plate 2) Tj ET\n", top - 168.0));
    table(
        [185.0, 200.0, 215.0, 230.0],
        [
            ["Birch", "21", "pale"],
            ["Beech", "24", "dense"],
            ["Box", "27", "hard"],
        ],
        &mut c,
    );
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

#[test]
#[ignore = "rows are not divided where rule segments meet: on other pages it cut tables into one-line rows"]
fn test_two_segment_ruled_tables_parted_by_a_caption_stay_two_tables() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let holds = |t: &pdf_oxide::structure::table_extractor::Table, w: &str| {
        t.rows
            .iter()
            .any(|r| r.cells.iter().any(|c| c.text.contains(w)))
    };
    let upper = tables
        .iter()
        .find(|t| holds(t, "Alder"))
        .unwrap_or_else(|| panic!("a table holds the upper rows: {tables:?}"));
    assert!(!holds(upper, "Birch"), "the tables stay apart: {tables:?}");
    assert!(!holds(upper, "Plate 2"), "the caption is no cell: {tables:?}");
    assert!(
        tables
            .iter()
            .any(|t| holds(t, "Birch") && !holds(t, "Alder")),
        "{tables:?}"
    );
}
