//! On a tagged page whose table is drawn outside any marked content, the
//! table's rows stand closer than the same-line band: a row's last cell,
//! far right, and the next row's label, back at the left margin, are two
//! lines, not one fused word. Every cell still appears once, and ordinary
//! joins (a kerned pair, a superscript, a wrapped line) are unchanged.

use pdf_oxide::PdfDocument;

fn build(objs: &[String]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objs.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn runs(size: f32, runs: &[(&str, f32, f32)]) -> String {
    runs.iter()
        .map(|(t, x, y)| format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n"))
        .collect()
}

const FONT: &str =
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";

/// A tagged page: one paragraph claims marked content 0; `body` is drawn
/// after it with no marked content.
fn tagged(body: &str) -> Vec<u8> {
    let content = format!(
        "/P <</MCID 0>> BDC\nBT /F1 11 Tf 1 0 0 1 60 760 Tm (A note set above the table) Tj ET\nEMC\n{body}"
    );
    build(&[
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> >>"
            .into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /StructParents 0 \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        FONT.into(),
        "<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 8 0 R >>".into(),
        "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [0] >>".into(),
        "<< /Nums [0 [7 0 R]] >>".into(),
    ])
}

fn untagged(body: &str) -> Vec<u8> {
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{body}endstream", body.len()),
        FONT.into(),
    ])
}

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .expect("open")
        .extract_text(0)
        .expect("text")
}

/// 9 pt rows 10 pt apart: inside the 1.2 em same-line band. The value
/// column ends near the right margin; the next row's label starts at 60.
const ROWS: &[(&str, f32, f32)] = &[
    ("Ratio", 500.0, 713.0),
    ("north-pier", 60.0, 703.0),
    ("2.40x", 510.0, 703.0),
    ("south-pier", 60.0, 693.0),
];

#[test]
fn test_a_cell_at_a_rows_end_is_not_fused_to_the_next_rows_label() {
    let got = text(tagged(&runs(9.0, ROWS)));
    assert!(!got.contains("Rationorth-pier"), "{got:?}");
    assert!(!got.contains("2.40xsouth-pier"), "{got:?}");
    for cell in ["Ratio", "north-pier", "2.40x", "south-pier"] {
        assert_eq!(got.matches(cell).count(), 1, "{cell}: {got:?}");
    }
    let untagged = text(untagged(&runs(9.0, ROWS)));
    assert!(!untagged.contains("2.40xsouth-pier"), "{untagged:?}");
}

#[test]
fn test_ordinary_joins_are_unchanged() {
    let got = text(untagged(&runs(11.0, &[("Wa", 60.0, 700.0), ("ter", 71.0, 700.0)])));
    assert!(got.contains("Water"), "a kerned pair: {got:?}");
    let got = text(untagged(
        "BT /F1 11 Tf 1 0 0 1 60 700 Tm (x) Tj ET\nBT /F1 7 Tf 1 0 0 1 66 704 Tm (2) Tj ET\n",
    ));
    assert!(got.contains("x2") || got.contains("x 2"), "a superscript: {got:?}");
    let got = text(untagged(&runs(
        11.0,
        &[
            ("the small boat sailed out past the", 60.0, 700.0),
            ("harbour wall and into the bay", 60.0, 689.0),
        ],
    )));
    let flat = got.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains("past the harbour wall"), "a wrapped line: {got:?}");
}
