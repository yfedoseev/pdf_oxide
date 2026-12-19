//! A `/Rotate 90` page whose every run is drawn sideways reads upright on
//! `.text`, line by line, left to right.
//!
//! A drawing tool authors a landscape sheet by drawing each label with a
//! 90° text matrix on a portrait media box and setting `/Rotate 90` so the
//! viewer turns it upright (ISO 32000-1:2008 §7.7.3.3). `extract_spans`
//! maps such runs into the displayed frame and orders them correctly, but
//! `extract_text` assembles from each span's stored box — a rotated
//! convention box whose `y` is the run's position *along* the displayed
//! line — banded onto a 3 pt grid. Two runs of one label whose across-line
//! positions differ by 1.1 pt straddled a band boundary and came out as two
//! lines, the tail first: `lding 1010A` / `Service Bui`.
//!
//! When the page's dominant text rotation and its `/Rotate` compose to
//! upright text, the plain-text assembler now reads the page in the
//! displayed frame — each span's displayed box, rotation cleared — the way
//! it already reads a landscape table typeset sideways on an unrotated page.

use pdf_oxide::PdfDocument;

const SIZE: f32 = 10.6;

/// Six labels of a wiring sheet, each drawn as two or three runs the way a
/// CAD export breaks a string at a kerning change.
fn labels() -> Vec<Vec<&'static str>> {
    vec![
        vec!["Service Bui", "lding 1010A"],
        vec!["Blue Ring ", "= Deuterons"],
        vec!["Yellow Ring", " = Gold"],
        vec!["To Magnet", " Y10D0", " B10DR2"],
        vec!["From Power", " Supply"],
        vec!["LinkBox101", "0A-r1"],
    ]
}

/// Helvetica advance widths (AFM, 1000/em) for the characters the labels
/// use, so consecutive runs of one label abut as the producer set them.
fn advance(s: &str) -> f32 {
    s.chars()
        .map(|c| match c {
            'i' | 'l' | 'I' | '1' => 222.0,
            ' ' | 'f' | 't' | '-' => 278.0,
            'r' => 333.0,
            'k' | 's' | 'v' | 'x' | 'y' | 'z' => 500.0,
            '=' => 584.0,
            'L' | 'T' => 611.0,
            'A' | 'B' | 'F' | 'P' | 'R' | 'S' | 'X' | 'Y' => 667.0,
            'D' | 'G' | 'w' => 722.0,
            'M' => 833.0,
            _ => 556.0,
        })
        .map(|w| w / 1000.0 * SIZE)
        .sum()
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    // Each label reads up the portrait page (writing axis +y) at raw x = x0;
    // under /Rotate 90 it displays as a horizontal line at displayed
    // y = 612 - x0. Consecutive runs of one label drift 1.1 pt across the
    // line, and x0 is chosen so the drift straddles a 3 pt band boundary.
    for (i, runs) in labels().iter().enumerate() {
        let x0 = 141.9 + 40.0 * i as f32;
        let mut y = 60.0;
        for (k, run) in runs.iter().enumerate() {
            let x = x0 + 1.1 * k as f32;
            c.push_str(&format!("BT /F1 {SIZE} Tf 0 1 -1 0 {x:.2} {y:.2} Tm ({run}) Tj ET\n"));
            y += advance(run);
        }
    }
    build_page(&c)
}

fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate 90 /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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
fn test_every_label_is_one_line_read_left_to_right() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect();
    for runs in labels() {
        let label = runs
            .concat()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            lines.iter().any(|l| l == &label),
            "the label {label:?} must be one line of .text; got:\n{text}"
        );
    }
    assert_eq!(lines.len(), labels().len(), "six labels are six lines; got:\n{text}");
}
