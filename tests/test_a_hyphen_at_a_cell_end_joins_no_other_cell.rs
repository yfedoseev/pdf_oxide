//! A borderless table whose cells sit on staggered baselines: a cell in the
//! last column ends its line with a hyphen (`sam-`), and the next run read
//! after it is a cell of the first column, lower and far to the left. The
//! hyphen joins no word across the cells. Invented text.

use pdf_oxide::PdfDocument;

/// A header row `Arguments`, `Required?` at y 451.4; under it the last
/// column's `For non-weighted sam-` at 428.3 (x 393.6), the first column's
/// `cell_score()` in Courier at 421.6 (x 96.7), and a third column of three
/// stacked words from 418.2 down (x 304.8), under a few lines of code.
fn page() -> Vec<u8> {
    let run = |font: &str, x: f32, y: f32, text: &str| {
        format!("BT /{font} 10.91 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut content = String::new();
    for (k, y) in [655.72f32, 600.93, 589.97, 579.01, 568.05]
        .iter()
        .enumerate()
    {
        content.push_str(&format!(
            "BT /F2 8.97 Tf 1 0 0 1 99.79 {y} Tm (value_{k} = compute\\(item_{k}, scale=2\\)) Tj ET\n"
        ));
    }
    content.push_str(&run("F1", 316.93, 451.44, "Arguments"));
    content.push_str(&run("F1", 393.55, 451.44, "Required?"));
    content.push_str(&run("F1", 393.55, 428.32, "For non-weighted sam-"));
    content.push_str(&run("F2", 96.72, 421.55, "cell_score\\(\\)"));
    content.push_str(&run("F1", 304.83, 418.17, "time"));
    content.push_str(&run("F1", 304.83, 404.62, "control"));
    content.push_str(&run("F1", 304.83, 391.07, "series"));
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>".to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
#[ignore = "open: a hyphen at a table cell's end joins the next cell read after it"]
fn test_a_hyphen_at_a_cell_end_joins_no_other_cell() {
    let t = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(!t.contains("samcell_score"), "no word across the cells: {t:?}");
    assert!(t.contains("cell_score()"), "the first column's cell reads whole: {t:?}");
}
