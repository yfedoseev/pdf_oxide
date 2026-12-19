//! Guard: a tagged page whose structure tree has no table elements, with a
//! ruled data table whose every row is one paragraph's run, its words set
//! into the cells by `TJ` offsets. The grid parts each run only between the
//! words the cells hold, so it parts no paragraph's text and stays a table.
//!
//! The text is invented.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    for y in [700, 680, 660, 640, 620] {
        c.push_str(&format!("72 {y} m 460 {y} l S\n"));
    }
    for x in [72, 200, 330, 460] {
        c.push_str(&format!("{x} 620 m {x} 700 l S\n"));
    }
    let mut mcid = 0;
    c.push_str(&format!(
        "/P <</MCID {mcid}>> BDC BT /F1 10 Tf 72 720 Td (A table of the parts and their weights.) Tj ET EMC\n"
    ));
    mcid += 1;
    let rows = [
        ("Item", "Count", "Weight"),
        ("Alpha", "12", "3.5"),
        ("Beta", "40", "7.25"),
        ("Gamma", "7", "1.75"),
    ];
    for ((a, b, w), y) in rows.iter().zip([686, 666, 646, 626]) {
        // The second and third words are moved into their cells by TJ
        // offsets: one run per row.
        let to_b = (128 - a.len() as i32 * 6) * 100;
        let to_w = (130 - b.len() as i32 * 6) * 100;
        c.push_str(&format!(
            "/P <</MCID {mcid}>> BDC BT /F1 10 Tf 76 {y} Td [({a}) -{to_b} ({b}) -{to_w} ({w})] TJ ET EMC\n"
        ));
        mcid += 1;
    }
    c.push_str(&format!(
        "/P <</MCID {mcid}>> BDC BT /F1 10 Tf 72 590 Td (The text goes on below the table.) Tj ET EMC\n"
    ));
    mcid += 1;
    let elems: Vec<String> = (0..mcid).map(|i| format!("{} 0 R", 7 + i)).collect();
    let mut objs: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /StructParents 0 >>".into(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
        format!(
            "<< /Type /StructTreeRoot /K [{}] /ParentTree << /Nums [0 [{}]] >> >>",
            elems.join(" "),
            elems.join(" ")
        ),
    ];
    for i in 0..mcid {
        objs.push(format!("<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [{i}] >>"));
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_a_tagged_data_table_set_one_run_per_row_stays_a_markdown_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    for row in [
        "| Item | Count | Weight |",
        "| Alpha | 12 | 3.5 |",
        "| Gamma | 7 | 1.75 |",
    ] {
        assert!(md.lines().any(|l| l.trim() == row), "row {row} kept:\n{md}");
    }
}
