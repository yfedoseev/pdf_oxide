//! A table ruled cell by cell, every rule a thin filled rectangle: a two-line
//! head with one heading over three columns, then rows whose first two cells
//! wrap their words over two or three centred lines beside one-line values.
//! A row is the band between two drawn rules (ISO 32000-1:2008 §8.5.3: each
//! rule is a fill; §14.8.4.3.4: a table is rows of cells), so a wrapped
//! cell's lines stay one cell, and the table stays a table.

use pdf_oxide::document::PdfDocument;

/// The rules, as the page draws them: (x, y from the top, width, height).
const RULES: [(f32, f32, f32, f32); 76] = [
    (58.4, 338.32, 0.72, 0.72),
    (58.4, 338.32, 478.44, 0.72),
    (536.12, 338.32, 0.72, 0.72),
    (58.4, 339.04, 0.72, 10.44),
    (129.32, 339.04, 0.72, 10.44),
    (211.28, 339.04, 0.72, 10.44),
    (466.4, 339.04, 0.72, 10.44),
    (536.12, 339.04, 0.72, 10.44),
    (58.4, 349.48, 0.72, 0.72),
    (129.32, 349.48, 0.72, 0.72),
    (211.28, 349.48, 171.0, 0.72),
    (466.4, 349.48, 0.72, 0.72),
    (536.12, 349.48, 0.72, 0.72),
    (58.4, 350.2, 0.72, 10.32),
    (129.32, 350.2, 0.72, 10.32),
    (211.28, 350.2, 0.72, 10.32),
    (290.24, 350.2, 0.72, 10.32),
    (381.56, 350.2, 0.72, 10.32),
    (466.4, 350.2, 0.72, 10.32),
    (536.12, 350.2, 0.72, 10.32),
    (58.4, 360.52, 478.44, 0.48),
    (58.52, 361.0, 0.48, 20.76),
    (129.44, 361.0, 0.48, 20.76),
    (211.4, 361.0, 0.48, 20.76),
    (290.36, 361.0, 0.48, 20.76),
    (381.68, 361.0, 0.48, 20.76),
    (466.52, 361.0, 0.48, 20.76),
    (536.24, 361.0, 0.48, 20.76),
    (58.52, 381.76, 478.2, 0.48),
    (58.52, 382.24, 0.48, 20.76),
    (129.44, 382.24, 0.48, 20.76),
    (211.4, 382.24, 0.48, 20.76),
    (290.36, 382.24, 0.48, 20.76),
    (381.68, 382.24, 0.48, 20.76),
    (466.52, 382.24, 0.48, 20.76),
    (536.24, 382.24, 0.48, 20.76),
    (58.52, 403.0, 478.2, 0.48),
    (58.52, 403.48, 0.48, 20.64),
    (129.44, 403.48, 0.48, 20.64),
    (211.4, 403.48, 0.48, 20.64),
    (290.36, 403.48, 0.48, 20.64),
    (381.68, 403.48, 0.48, 20.64),
    (466.52, 403.48, 0.48, 20.64),
    (536.24, 403.48, 0.48, 20.64),
    (58.52, 424.12, 478.2, 0.48),
    (58.52, 424.6, 0.48, 20.76),
    (129.44, 424.6, 0.48, 20.76),
    (211.4, 424.6, 0.48, 20.76),
    (290.36, 424.6, 0.48, 20.76),
    (381.68, 424.6, 0.48, 20.76),
    (466.52, 424.6, 0.48, 20.76),
    (536.24, 424.6, 0.48, 20.76),
    (58.52, 445.36, 478.2, 0.48),
    (58.52, 445.84, 0.48, 31.08),
    (129.44, 445.84, 0.48, 31.08),
    (211.4, 445.84, 0.48, 31.08),
    (290.36, 445.84, 0.48, 31.08),
    (381.68, 445.84, 0.48, 31.08),
    (466.52, 445.84, 0.48, 31.08),
    (536.24, 445.84, 0.48, 31.08),
    (58.52, 476.92, 478.2, 0.48),
    (58.52, 477.4, 0.48, 21.24),
    (58.52, 498.16, 70.92, 0.48),
    (129.44, 477.4, 0.48, 21.24),
    (129.92, 498.16, 81.48, 0.48),
    (211.4, 477.4, 0.48, 21.24),
    (211.88, 498.16, 78.48, 0.48),
    (290.36, 477.4, 0.48, 21.24),
    (290.84, 498.16, 90.84, 0.48),
    (381.68, 477.4, 0.48, 21.24),
    (382.16, 498.16, 84.36, 0.48),
    (466.52, 477.4, 0.48, 21.24),
    (467.0, 498.16, 69.24, 0.48),
    (536.24, 477.4, 0.48, 21.24),
    (536.24, 498.16, 0.48, 0.48),
    (382.28, 349.48, 84.12, 0.72),
];

/// The text, centred in its cell: (x, top of the line, text).
const TEXT: [(f32, f32, &str); 53] = [
    (78.4, 340.6, "Kindred"),
    (158.3, 340.6, "Outlet"),
    (325.8, 340.6, "Reach"),
    (480.0, 340.6, "Reckoning"),
    (484.0, 350.9, "segment"),
    (230.3, 351.6, "Fixed-Rim"),
    (312.4, 351.6, "Wagon Rim"),
    (404.0, 351.6, "Hand Rim"),
    (78.6, 362.5, "glowing"),
    (76.6, 372.9, "shimmer"),
    (140.0, 362.5, "casing outlet of"),
    (139.0, 372.9, "helper gadgetry"),
    (240.0, 362.5, "fitting"),
    (325.1, 362.5, "fitting"),
    (413.2, 362.5, "fitting"),
    (495.0, 362.5, "4.2"),
    (80.1, 383.7, "carried"),
    (76.6, 394.1, "shimmer"),
    (148.5, 383.7, "DC current"),
    (140.8, 394.1, "inlet/outlet port"),
    (240.0, 383.7, "fitting"),
    (325.1, 383.7, "fitting"),
    (405.7, 383.7, "not fitting"),
    (495.0, 383.7, "4.3"),
    (80.1, 404.9, "carried"),
    (76.6, 415.2, "shimmer"),
    (148.8, 404.9, "AC current"),
    (140.8, 415.2, "inlet/outlet port"),
    (240.0, 404.9, "fitting"),
    (317.6, 404.9, "not fitting"),
    (405.7, 404.9, "not fitting"),
    (495.0, 404.9, "4.4"),
    (68.8, 426.1, "tonal current"),
    (74.4, 436.5, "shimmers"),
    (136.8, 426.1, "AC grid inlet port"),
    (240.0, 426.1, "fitting"),
    (317.6, 426.1, "not fitting"),
    (405.7, 426.1, "not fitting"),
    (495.0, 426.1, "4.5"),
    (76.4, 447.3, "pressure"),
    (71.4, 457.6, "swings and"),
    (82.6, 468.0, "flutter"),
    (136.8, 447.3, "AC grid inlet port"),
    (240.0, 447.3, "fitting"),
    (317.6, 447.3, "not fitting"),
    (405.7, 447.3, "not fitting"),
    (495.0, 447.3, "4.6"),
    (80.1, 478.8, "carried"),
    (139.5, 478.8, "wired relay port"),
    (240.0, 478.8, "fitting"),
    (317.6, 478.8, "not fitting"),
    (405.7, 478.8, "not fitting"),
    (495.0, 478.8, "4.7"),
];

fn page() -> Vec<u8> {
    let top = 842.0f32;
    let mut content = String::from("0 g\n");
    for (x, y, w, h) in RULES {
        content.push_str(&format!("{x} {} {w} {h} re f\n", top - y - h));
    }
    content.push_str("BT /F1 9 Tf\n");
    for (x, y, t) in TEXT {
        content.push_str(&format!("1 0 0 1 {x} {} Tm ({t}) Tj\n", top - y - 7.5));
    }
    content.push_str("ET");
    pdf(content.as_bytes())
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
#[ignore = "a ruled row read as wrapped cells is left out: on other pages it merged rows under a spanning name"]
fn test_a_table_ruled_cell_by_cell_keeps_its_wrapped_cells_whole() {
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
    // Each wrapped cell is one cell of one row, beside its row's reference.
    for (first, second, reference) in [
        ("glowing shimmer", "casing outlet of helper gadgetry", "4.2"),
        ("carried shimmer", "DC current inlet/outlet port", "4.3"),
        ("pressure swings and flutter", "AC grid inlet port", "4.6"),
    ] {
        assert!(
            rows.iter().any(|r| r.iter().any(|c| c == first)
                && r.iter().any(|c| c == second)
                && r.iter().any(|c| c == reference)),
            "a row holds {first:?}, {second:?} and {reference:?}: {rows:?}"
        );
    }
    assert!(
        rows.iter()
            .any(|r| r.first().is_some_and(|c| c == "carried")
                && r.iter().any(|c| c == "wired relay port")),
        "{rows:?}"
    );
}
