//! A results table whose header row is ruled only between its first columns
//! and whose figures stand in five evenly spaced columns: each figure keeps
//! a cell of its own. The short rules beside the row labels do not make the
//! five figures one cell. Invented figures.

use pdf_oxide::PdfDocument;

const FIRST_ROW: [&str; 5] = ["0.4312", "0.9165", "0.9047", "0.9733", "0.9581"];
const LAST_ROW: [&str; 5] = ["0.2286", "0.8424", "0.8319", "0.7562", "0.7038"];

/// Short vertical rules at x 161.3, 219.8 and 284.3 beside each row label,
/// full-width horizontal rules below the header and the first row, and two
/// rows of five 7.97 pt figures starting at x 292.5, 333.4, 378.8, 424.0
/// and 464.9; each row label is `Mean` at x 226.
fn page() -> Vec<u8> {
    let mut content = String::new();
    for (x1, y1, x2, y2, w) in [
        (219.8, 685.9, 219.8, 695.4, 0.398),
        (284.3, 685.9, 284.3, 695.4, 0.398),
        (100.4, 683.9, 494.8, 683.9, 0.498),
        (161.3, 652.3, 161.3, 661.8, 0.398),
        (219.8, 652.3, 219.8, 661.8, 0.398),
        (284.3, 652.3, 284.3, 661.8, 0.398),
        (100.4, 650.3, 494.8, 650.3, 0.498),
        (161.3, 585.3, 161.3, 594.8, 0.398),
        (219.8, 585.3, 219.8, 594.8, 0.398),
        (284.3, 585.3, 284.3, 594.8, 0.398),
        (161.5, 583.4, 494.8, 583.4, 0.299),
    ] {
        content.push_str(&format!("{w} w {x1} {y1} m {x2} {y2} l S\n"));
    }
    let run =
        |x: f32, y: f32, text: &str| format!("BT /F1 7.97 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n");
    let xs = [292.50, 333.41, 378.75, 424.03, 464.87];
    for (x, v) in xs.iter().zip(FIRST_ROW) {
        content.push_str(&run(*x, 674.07, v));
    }
    content.push_str(&run(225.96, 655.14, "Mean"));
    content.push_str(&run(225.96, 588.15, "Mean"));
    for (x, v) in xs.iter().zip(LAST_ROW) {
        content.push_str(&run(*x, 588.15, v));
    }
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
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

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(page()).expect("open")
}

#[test]
#[ignore = "open: five ruled-table figures are merged into one Markdown cell"]
fn test_figures_under_a_ruled_header_keep_their_own_cells_in_markdown() {
    let md = doc()
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    for row in [FIRST_ROW, LAST_ROW] {
        for pair in row.windows(2) {
            assert!(
                !md.contains(&format!("{} {}", pair[0], pair[1])),
                "{} and {} stay in cells of their own: {md:?}",
                pair[0],
                pair[1]
            );
        }
    }
}

#[test]
#[ignore = "open: five ruled-table figures are merged into one HTML cell"]
fn test_figures_under_a_ruled_header_keep_their_own_cells_in_html() {
    let html = doc()
        .to_html(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("html");
    for v in FIRST_ROW.iter().chain(LAST_ROW.iter()) {
        assert!(html.contains(&format!("<td>{v}</td>")), "{v} has a cell of its own: {html:?}");
    }
}

/// Plain text reads every figure; this guards it.
#[test]
fn test_figures_under_a_ruled_header_read_in_text() {
    let t = doc().extract_text(0).expect("text");
    for v in FIRST_ROW.iter().chain(LAST_ROW.iter()) {
        assert!(t.contains(v), "{v} reads: {t:?}");
    }
}
