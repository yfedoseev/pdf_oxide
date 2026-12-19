//! Two runs a full line apart stay on two lines when the lower one starts a
//! little left of where the upper one ends.
//!
//! The same-line test admits two runs of one size whose baselines are up to
//! 1.2 em apart, so a tightly leaded pair of lines falls inside it; a drop of
//! a full em then separates them again. That check sat behind the one for a
//! run starting left of the previous run's end, so a lower line overlapping
//! the upper one by less than an em — a chart legend entry over an axis
//! label — was glued to it: `Llama-3.1-8BCoherence`.

use pdf_oxide::PdfDocument;

/// A page drawing `runs` (text, x, baseline) in Helvetica at `size`.
fn page(runs: &[(&str, f32, f32)], size: f32) -> Vec<u8> {
    let content: String = runs
        .iter()
        .map(|(t, x, y)| format!("BT /F1 {size} Tf {x} {y} Td ({t}) Tj ET\n"))
        .collect();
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
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_a_lower_line_overlapping_the_upper_one_is_a_new_line() {
    // 6.88 pt labels: baselines 9.74 and 8.16 pt apart (1.42 and 1.19 em);
    // the last label starts 3.2 pt left of the end of the one above it.
    let t = text(page(
        &[
            ("Qwen3-8B-Base", 426.76, 510.55),
            ("Llama-3.1-8B", 426.76, 500.81),
            ("Coherence", 464.82, 492.65),
        ],
        6.88,
    ));
    assert!(!t.contains("8BCoherence"), "{t:?}");
    let lines: Vec<&str> = t.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    assert_eq!(lines, ["Qwen3-8B-Base", "Llama-3.1-8B", "Coherence"], "{t:?}");
}

#[test]
fn test_a_superscript_overlapping_its_base_stays_on_the_line() {
    // A raised run 0.4 em up that overlaps the end of its base by 1 pt is a
    // superscript, not a new line.
    let t = text(page(&[("x", 100.0, 700.0), ("2", 104.0, 704.0)], 10.0));
    assert_eq!(t.lines().filter(|l| !l.trim().is_empty()).count(), 1, "{t:?}");
}

/// A tagged page whose one paragraph draws `runs` (text, x, baseline, size)
/// in order inside a single marked-content sequence, so they reach the
/// line assembler in drawing order.
fn tagged_paragraph(runs: &[(&str, f32, f32, f32)]) -> Vec<u8> {
    let body: String = runs
        .iter()
        .map(|(t, x, y, size)| format!("BT /F1 {size} Tf {x} {y} Td ({t}) Tj ET\n"))
        .collect();
    let content = format!("/P << /MCID 0 >> BDC\n{body}EMC");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /StructTreeRoot /K 7 0 R /ParentTree 9 0 R /ParentTreeNextKey 1 >>".to_string(),
        "<< /Type /StructElem /S /Document /P 6 0 R /K [8 0 R] >>".to_string(),
        "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Nums [0 [8 0 R]] >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
fn test_a_stacked_fraction_stays_on_its_line() {
    // `a0 = 1/(2+wL) and`, drawn as a paper draws it: the denominator `2+`
    // in a small size, then the numerator `1` raised above it, then `and`.
    // The numerator sits a full em ABOVE the run before it; a new line only
    // ever goes down the page, so no break falls inside the fraction.
    let t = text(tagged_paragraph(&[
        ("motion. Denoting a =", 89.29, 746.74, 10.91),
        ("2+", 461.10, 742.98, 7.97),
        ("1", 470.05, 751.04, 7.97),
        ("and", 488.51, 746.74, 10.91),
    ]));
    let lines: Vec<&str> = t.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    assert!(!lines.contains(&"1"), "the numerator is not a line of its own: {t:?}");
}

#[test]
fn test_a_denominator_inside_its_numerator_stays_on_its_line() {
    // Numerator `X` then denominator `2` a full em lower, within the
    // numerator's extent: a stack, not a new line.
    let t = text(tagged_paragraph(&[
        ("such that |N| >= |", 100.0, 700.0, 10.0),
        ("X", 190.0, 705.0, 7.0),
        ("2", 190.5, 697.0, 7.0),
        ("|+1 . Let U", 197.0, 700.0, 10.0),
    ]));
    let lines: Vec<&str> = t.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    assert!(!lines.iter().any(|l| l.starts_with("|+1") || *l == "2"), "{t:?}");
}

#[test]
fn test_a_wider_denominator_stays_on_its_line() {
    // `sqrt(k-1)/(1+e^eps)`: the denominator, wider than the numerator and
    // centred under it, starts left of it and ends past it.
    let t = text(tagged_paragraph(&[
        ("so the bound is", 100.0, 700.0, 10.0),
        ("k-1", 180.0, 705.0, 8.0),
        ("1+e", 176.0, 695.0, 8.0),
        ("-zCDP.", 200.0, 700.0, 10.0),
    ]));
    let lines: Vec<&str> = t.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    assert!(!lines.iter().any(|l| l.starts_with("1+e")), "{t:?}");
}
