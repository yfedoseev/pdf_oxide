//! A lattice drawn a rule under every band and down every column, its
//! cells mostly short lower-case phrases, one band holding two cells that
//! each wrap to two lines. The band is cut into its lines, but every cell
//! still stands in a box of the page's rules, so the grid is a table
//! whatever its cells say.

use pdf_oxide::document::PdfDocument;

const H: f32 = 792.0;

/// Each band's cells, a cell's lines top to bottom.
const BANDS: [[&[&str]; 4]; 6] = [
    [&["Quarrel"], &["Tamsin"], &["Loward"], &["Clause"]],
    [
        &["broad tolling"],
        &["outer wharf"],
        &["not mended"],
        &["4.2"],
    ],
    [
        &["spare tolling", "of the brook"],
        &["outer wharf of", "the far reach"],
        &["mended"],
        &["4.3"],
    ],
    [
        &["soft tolling"],
        &["inner wharf"],
        &["not mended"],
        &["4.4"],
    ],
    [
        &["broad keening"],
        &["inner wharf"],
        &["not mended"],
        &["4.5"],
    ],
    [&["dull keening"], &["low wharf"], &["mended"], &["4.6"]],
];

const XS: [f32; 5] = [72.0, 192.0, 312.0, 432.0, 512.0];
const LINE: f32 = 12.0;

fn content() -> String {
    let mut c = String::from("0 G 0.5 w\n");
    let mut words = String::from("0 g BT /F1 9 Tf\n");
    let mut y = 100.0f32;
    let mut rules = vec![y];
    for band in BANDS {
        let lines = band.iter().map(|c| c.len()).max().unwrap() as f32;
        for (k, cell) in band.iter().enumerate() {
            for (l, t) in cell.iter().enumerate() {
                let base = H - (y + 3.0 + LINE * (l as f32 + 1.0) - 3.0);
                words.push_str(&format!("1 0 0 1 {} {base} Tm ({t}) Tj\n", XS[k] + 4.0));
            }
        }
        y += 6.0 + LINE * lines;
        rules.push(y);
    }
    for r in &rules {
        c.push_str(&format!("{} {y} m {} {y} l S\n", XS[0], XS[4], y = H - r));
    }
    let (top, foot) = (rules[0], *rules.last().unwrap());
    for x in XS {
        c.push_str(&format!("{x} {} m {x} {} l S\n", H - top, H - foot));
    }
    words.push_str("ET");
    c + &words
}

fn pdf() -> Vec<u8> {
    let content = content();
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    for (n, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", n + 1).as_bytes());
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
fn test_a_lattice_band_wrapped_in_two_columns_keeps_its_table() {
    let doc = PdfDocument::from_bytes(pdf()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    // One table holds every band, the wrapped band's lines in its first
    // column and the values down its last, in band order.
    let table = tables
        .iter()
        .find(|t| {
            t.rows
                .iter()
                .flat_map(|r| r.cells.iter())
                .any(|c| c.text.trim() == "4.6")
        })
        .unwrap_or_else(|| panic!("no table holds the last band: {tables:?}"));
    let column = |k: usize| -> Vec<String> {
        table
            .rows
            .iter()
            .filter_map(|r| r.cells.get(k))
            .map(|c| c.text.trim().to_string())
            .filter(|t| !t.is_empty())
            .collect()
    };
    let first = column(0).join(" ");
    for want in [
        "broad tolling",
        "spare tolling",
        "of the brook",
        "soft tolling",
        "dull keening",
    ] {
        assert!(first.contains(want), "first column reads {want:?}: {first:?}");
    }
    assert!(
        first.find("spare tolling") < first.find("of the brook"),
        "wrapped lines in order: {first:?}"
    );
    let last: Vec<String> = column(3)
        .into_iter()
        .filter(|t| t.starts_with("4."))
        .collect();
    assert_eq!(last, ["4.2", "4.3", "4.4", "4.5", "4.6"], "values down the last column");
}
