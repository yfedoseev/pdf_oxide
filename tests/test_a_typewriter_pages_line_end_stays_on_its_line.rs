//! An OCR'd typewriter page whose lines sit inside the same-line threshold
//! keeps each line's last words on their own line.
//!
//! A typewritten report scanned and OCR'd sets 14 pt lines on a 15 pt
//! leading — inside the plain-text assembler's same-line threshold of
//! 1.2 em, 16.8 pt — and the OCR layer breaks a line into runs whose
//! baselines differ by half a point, the line's end sitting a touch higher
//! than its start. `reorder_same_line_runs` collected three such lines into
//! one run, saw two stacked lines, and de-interleaved them by raw baseline:
//! the half-point put `worked on the` ahead of the line it ends, so it was
//! emitted at the end of the line above — `evaluated in combination with
//! the worked on the` / `three item banks mentioned above. Hence 8000
//! examinees (draftees)`. The stacked lines are now ordered by the row each
//! run is printed on.

use pdf_oxide::PdfDocument;

const SIZE: f32 = 14.0;
const LEADING: f32 = 15.1;

/// Each line as (first run, last run); the last run is set half a point
/// higher, as the OCR layer fitted it.
const LINES: [(&str, &str); 4] = [
    (
        "In a later week the new tide table was tried out on the boats together with the",
        "",
    ),
    (
        "three ferry lines named above. Hence eight hundred harbour hands",
        "worked on the",
    ),
    ("usual lock and weir timetable. In addition, they were given one of the", ""),
    (
        "three charts which matched one chart in the timetable, handed out to",
        "each crew in turn.",
    ),
];

fn page() -> Vec<u8> {
    let mut c = String::new();
    for (i, (head, tail)) in LINES.iter().enumerate() {
        let y = 540.0 - LEADING * i as f32;
        c.push_str(&format!("BT /F1 {SIZE} Tf 1 0 0 1 53 {y:.2} Tm ({head}) Tj ET\n"));
        if !tail.is_empty() {
            c.push_str(&format!("BT /F1 {SIZE} Tf 1 0 0 1 444 {:.2} Tm ({tail}) Tj ET\n", y + 0.5));
        }
    }
    build_page(&c)
}

fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>".to_vec(),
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
fn test_each_lines_tail_follows_its_head() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut expected = String::new();
    for (head, tail) in LINES {
        expected.push_str(head);
        if !tail.is_empty() {
            expected.push(' ');
            expected.push_str(tail);
        }
        expected.push(' ');
    }
    assert_eq!(flat, expected.trim(), "the lines read in order; got:\n{text}");
}
