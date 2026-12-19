//! A two-column page whose right column holds a ruled table reads its left
//! column's display equations whole.
//!
//! Whether a page is laid out in side-by-side blocks is a question about the
//! page. The runs a table re-emits leave the flow, not the page: asked of
//! the flow's remainder alone, the answer turned on which runs the table
//! took. Once a matrix's counts — each set low in its cell, its glyph box
//! reaching under the cell's rule — were taken by the cells they were dealt
//! to, the page read as blocks instead of column by column, and each
//! fraction of a display equation was cut into its numerator's,
//! denominator's and bar's rows (`Precision =` / `TP` / `TP + FP`).

use pdf_oxide::PdfDocument;

/// Helvetica's advance widths (per 1000 em) for the letters of the filler.
fn helvetica_width(c: char) -> f32 {
    match c {
        'f' | 't' => 278.0,
        'i' | 'l' => 222.0,
        'm' => 833.0,
        'r' => 333.0,
        'c' | 's' | 'x' | 'y' => 500.0,
        'w' => 722.0,
        _ => 556.0,
    }
}

const WORDS: [&str; 22] = [
    "the", "model", "reads", "each", "line", "of", "the", "column", "in", "order", "and", "the",
    "next", "one", "after", "it", "so", "that", "a", "reader", "can", "follow",
];

/// One justified line of whole filler words from `WORDS[k..]`, 10 pt, one
/// run per word, filling `x .. x + 251`.
fn prose_line(x: f32, y: f32, k: usize) -> String {
    let size = 10.0;
    let width = |w: &str| w.chars().map(helvetica_width).sum::<f32>() * size / 1000.0;
    let mut words: Vec<&str> = Vec::new();
    let mut i = k;
    loop {
        let next = WORDS[i % WORDS.len()];
        let used: f32 = words.iter().map(|w| width(w)).sum::<f32>()
            + width(next)
            + 0.28 * size * words.len() as f32;
        if used > 251.0 {
            break;
        }
        words.push(next);
        i += 1;
    }
    let ink: f32 = words.iter().map(|w| width(w)).sum();
    let gap = (251.0 - ink) / (words.len() - 1) as f32;
    let mut out = String::new();
    let mut at = x;
    for w in words {
        out.push_str(&format!("BT /F1 10 Tf 1 0 0 1 {at:.2} {y:.2} Tm ({w}) Tj ET\n"));
        at += width(w) + gap;
    }
    out
}

fn run(x: f32, y: f32, size: f32, text: &str) -> String {
    format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

fn two_column_page() -> Vec<u8> {
    let mut c = String::new();
    // Left column: prose down to two display equations.
    let mut y = 733.0;
    let mut i = 0;
    while y > 135.0 {
        if (y - 229.0f32).abs() < 1.0 {
            c.push_str(&run(49.0, y, 10.0, "C. Evaluation"));
        } else {
            c.push_str(&prose_line(49.0, y, i * 3));
        }
        y -= 12.0;
        i += 1;
    }
    c.push_str(&run(100.5, 116.6, 10.0, "Accuracy ="));
    c.push_str(&run(181.0, 123.2, 10.0, "TP + TN"));
    c.push_str(&run(155.2, 109.6, 10.0, "TP + TN + FP + FN"));
    c.push_str(&run(288.5, 116.6, 10.0, "\\(1\\)"));
    c.push_str(&run(76.0, 77.3, 10.0, "Precision ="));
    c.push_str(&run(142.8, 83.9, 10.0, "TP"));
    c.push_str(&run(130.1, 70.3, 10.0, "TP + FP"));
    c.push_str(&run(190.6, 77.3, 10.0, "Recall ="));
    c.push_str(&run(244.8, 83.9, 10.0, "TP"));
    c.push_str(&run(231.8, 70.3, 10.0, "TP + FN"));
    c.push_str(&run(288.5, 77.3, 10.0, "\\(2\\)"));
    c.push_str("0.4 w\n155.2 119 m 247.3 119 l S\n130.1 79.7 m 169.4 79.7 l S\n");
    c.push_str("231.8 79.7 m 271.8 79.7 l S\n");
    // Right column: prose, a ruled 2 x 2 matrix, prose.
    for k in 0..20 {
        c.push_str(&prose_line(312.0, 733.0 - 12.0 * k as f32, k * 5 + 1));
    }
    c.push_str("0.5 w\n364.7 325.5 165.6 129.9 re S\n");
    c.push_str("447.5 325.5 m 447.5 455.4 l S\n364.7 390.4 m 530.3 390.4 l S\n");
    // Each count set low in its cell: its glyph box reaches under the rule.
    c.push_str(&run(396.2, 389.5, 7.1, "38366"));
    c.push_str(&run(481.0, 389.5, 7.1, "1068"));
    c.push_str(&run(400.2, 324.6, 7.1, "760"));
    c.push_str(&run(479.0, 324.6, 7.1, "20290"));
    for k in 0..16 {
        c.push_str(&prose_line(312.0, 255.3 - 12.0 * k as f32, k * 7 + 2));
    }
    one_page_pdf(&c)
}

fn one_page_pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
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
fn test_display_equations_beside_a_table_are_read_whole() {
    let doc = PdfDocument::from_bytes(two_column_page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let line_of = |needle: &str| {
        text.lines()
            .find(|l| l.contains(needle))
            .unwrap_or_else(|| panic!("{needle} is read: {text}"))
    };
    // Each equation's left-hand sides and its number share their row.
    let second = line_of("Precision =");
    assert!(second.contains("Recall =") && second.contains("(2)"), "{text}");
    assert!(line_of("Accuracy =").contains("(1)"), "{text}");
    // The left column is read before the right one.
    assert!(text.find("(2)").unwrap() < text.find("38366").unwrap(), "{text}");
    // The table's counts are emitted once.
    for count in ["38366", "1068", "760", "20290"] {
        assert_eq!(text.matches(count).count(), 1, "{count}: {text}");
    }
}
