//! Two tables stacked on a page, each set with rules only — a top rule, a
//! rule under its head, a bottom rule — across its own width, and each with
//! one divider stroked row by row a little short of its top rule. The rules
//! and dividers do not cross, so each table's grid is read from its own
//! rules and its own divider: a stroke paints its own extent (ISO
//! 32000-1:2008 §8.5.3), and one table's divider is no column of the other.
//! The lower table keeps its rows of a source beside its figures
//! (§14.8.4.3.4).

use pdf_oxide::document::PdfDocument;

const H: f32 = 792.0;

const SOURCES: [(&str, &str, &str, &str); 6] = [
    ("Alder corpus (Web Data)", "Stage 1", "6386", "4404"),
    ("Birch archive (Web Data)", "Stage 1", "800", "780"),
    ("Cedar pretrain", "Stage 1", "450", "450"),
    ("Dogwood math", "Stage 2", "64", "64"),
    ("Elm code set", "Stage 2", "210", "210"),
    ("Fir long context", "Stage 3", "20", "20"),
];

fn page() -> Vec<u8> {
    let mut c = String::from("0 G 0.5 w\n");
    let rule = |c: &mut String, x0: f32, x1: f32, y: f32| {
        c.push_str(&format!("{x0} {y} m {x1} {y} l S\n", y = H - y));
    };
    // The upper table: rules across 83.3..511.0, a divider at 300.
    for y in [70.0, 84.0, 140.0] {
        rule(&mut c, 83.3, 511.0, y);
    }
    for k in 0..4 {
        let (top, bottom) = (73.2 + 14.0 * k as f32, 73.2 + 14.0 * (k + 1) as f32 - 0.2);
        c.push_str(&format!("300 {} m 300 {} l S\n", H - top, H - bottom.min(137.0)));
    }
    // The lower table: rules across 137.6..474.4, a divider at 273.1.
    for y in [160.2, 174.6, 260.0] {
        rule(&mut c, 137.6, 474.4, y);
    }
    let mut top = 163.4f32;
    for _ in 0..7 {
        let bottom = (top + 12.0).min(257.0);
        c.push_str(&format!("273.1 {} m 273.1 {} l S\n", H - top, H - bottom));
        top += 12.2;
    }
    c.push_str("0 g BT /F1 8 Tf\n");
    let text = |c: &mut String, x: f32, centre: f32, t: &str| {
        c.push_str(&format!("1 0 0 1 {x} {} Tm ({t}) Tj\n", H - centre - 2.8));
    };
    text(&mut c, 88.0, 77.0, "Phase");
    text(&mut c, 305.0, 77.0, "Note");
    for (k, (a, b)) in [
        ("Warm start", "short runs only"),
        ("Main run", "full mixture"),
        ("Cool down", "best sources"),
        ("Long context", "extended windows"),
    ]
    .iter()
    .enumerate()
    {
        let y = 92.0 + 12.0 * k as f32;
        text(&mut c, 88.0, y, a);
        text(&mut c, 305.0, y, b);
    }
    text(&mut c, 143.6, 167.4, "Data Source");
    text(&mut c, 278.0, 167.4, "Stage");
    text(&mut c, 330.0, 167.4, "# Tokens (B)");
    text(&mut c, 388.4, 167.4, "# Used Tokens (B)");
    for (k, (a, b, t, u)) in SOURCES.iter().enumerate() {
        let y = 182.0 + 12.2 * k as f32;
        text(&mut c, 143.6, y, a);
        text(&mut c, 278.0, y, b);
        text(&mut c, 345.0, y, t);
        text(&mut c, 410.0, y, u);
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
fn test_tables_stacked_with_their_own_rules_keep_their_own_columns() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let rows: Vec<Vec<String>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| {
            r.cells
                .iter()
                .map(|c| c.text.split_whitespace().collect::<Vec<_>>().join(" "))
                .collect()
        })
        .collect();
    for (a, b, t, u) in SOURCES {
        let rest = format!("{b} {t} {u}");
        assert!(
            rows.iter().any(|r| r.first().is_some_and(|c| c == a)
                && r[1..]
                    .join(" ")
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    == rest),
            "a row reads the source {a:?} beside {rest:?}: {rows:?}"
        );
    }
}
