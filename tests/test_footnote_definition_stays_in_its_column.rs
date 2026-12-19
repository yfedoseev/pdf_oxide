//! A footnote definition at the foot of one column does not take in the
//! other column's line on the same baseline.
//!
//! Footnote definitions are read from the bottom band of the page, grouped
//! into lines by baseline. On a two-column page the left column's affiliation
//! footnote and a small-print line at the foot of the right column share a
//! baseline, so they were one "line", and the definition read across the
//! gutter: `Department of Physics … and the results confirm the model`.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    build(&footnote_runs())
}

fn footnote_runs() -> Vec<(f32, f32, f32, &'static str)> {
    let mut runs: Vec<(f32, f32, f32, &'static str)> = vec![
        // (size, x, y, text)
        (10.0, 72.0, 700.0, "Jane Author"),
        (7.0, 131.0, 704.0, "1"),
    ];
    let body = [
        "The left column carries the introduction of the paper in body type.",
        "It runs down the page in lines of ordinary length and ordinary size.",
        "Nothing here is small print, so the body size is the ten point type.",
    ];
    for (i, line) in body.iter().enumerate() {
        runs.push((10.0, 72.0, 680.0 - 14.0 * i as f32, line));
    }
    runs.push((7.0, 72.0, 60.0, "1"));
    runs.push((8.0, 78.0, 60.0, "Dept. of Physics, Univ. X."));
    runs.push((8.0, 330.0, 60.0, "and the results confirm the model."));
    runs
}

/// A body line with a raised `3`, and at the foot of the page a display
/// equation whose wide gaps leave a fragment that opens with a `3`.
fn equation_page() -> Vec<u8> {
    let mut runs = footnote_runs();
    runs.truncate(5); // the heading, its mark and the body lines
    runs.push((10.0, 72.0, 630.0, "the energy density scales as"));
    runs.push((7.0, 206.0, 634.0, "3"));
    runs.push((8.0, 150.0, 60.0, "H ge"));
    runs.push((8.0, 260.0, 60.0, "3 sw alpha"));
    runs.push((8.0, 420.0, 60.0, "(12)"));
    build(&runs)
}

/// A small-print matrix at the foot of the page, its rows indented from the
/// body margin and set in two parts either side of the page's middle; the
/// right part of the last row opens with a small `2`. And a raised `2` in
/// the body. (The shape of a q-series matrix at the foot of an arXiv page.)
fn matrix_page() -> Vec<u8> {
    let mut runs = footnote_runs();
    runs.truncate(5);
    runs.push((10.0, 72.0, 630.0, "the series begins"));
    runs.push((7.0, 160.0, 634.0, "2"));
    runs.push((8.0, 82.0, 84.0, "Irot q 1 = 1 + q"));
    runs.push((8.0, 325.2, 84.0, "q + 1 + 3 q2 + 4 q3 + 9 q4"));
    runs.push((8.0, 80.8, 72.0, "1 - 8 q - 9 q2 + 18 q3 + 46 q4"));
    runs.push((8.0, 325.2, 72.0, "q + 6 q2 + 20 q3 + 29 q4 + 25 q5"));
    runs.push((8.0, 81.5, 60.0, "- q + q - q + 6 q + 20 q +"));
    runs.push((7.0, 325.2, 60.0, "2"));
    runs.push((8.0, 329.4, 60.0, "q + 2 q2 + 7 q3 + 8 q4 + 3 q5 - 22 q6 - 67 q7"));
    build(&runs)
}

fn build(runs: &[(f32, f32, f32, &str)]) -> Vec<u8> {
    let content: String = runs
        .iter()
        .map(|(fs, x, y, t)| format!("BT /F1 {fs} Tf {x} {y} Td ({t}) Tj ET\n"))
        .collect();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

#[test]
fn test_the_definition_ends_at_the_gutter() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc.to_markdown(0, &Default::default()).expect("markdown");
    let def = md
        .lines()
        .find(|l| l.starts_with("[^1]:"))
        .unwrap_or_else(|| {
            panic!("the footnote was not recognised:\n{md}");
        });
    assert!(def.contains("Dept. of Physics"), "{def}");
    assert!(!def.contains("results confirm"), "the definition crossed the gutter: {def}");
    assert!(md.contains("results confirm"), "the right column's line was lost:\n{md}");
}

#[test]
fn test_an_equation_fragment_is_not_a_definition() {
    // A display equation and its number, across the page's middle.
    let doc = PdfDocument::from_bytes(equation_page()).expect("open");
    let md = doc.to_markdown(0, &Default::default()).expect("markdown");
    assert!(!md.contains("[^3]"), "an equation fragment became a footnote:\n{md}");
}

#[test]
fn test_an_indented_matrix_row_is_not_cut_into_a_definition() {
    let doc = PdfDocument::from_bytes(matrix_page()).expect("open");
    let md = doc.to_markdown(0, &Default::default()).expect("markdown");
    assert!(!md.contains("[^2]"), "an equation became a footnote:\n{md}");
}
