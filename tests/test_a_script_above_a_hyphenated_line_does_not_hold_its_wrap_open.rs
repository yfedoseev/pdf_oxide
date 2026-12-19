//! A column's line ends on a wrap hyphen beside a figure caption whose last
//! line ends in a symbol with a small subscript. The subscript sits under its
//! base, but still above the hyphenated line's baseline: it is no note in the
//! margin beside the next line, and the word the line broke reads whole. A
//! run of another size beside the next line still continues no word.
//! Invented text.

use pdf_oxide::PdfDocument;

/// A body column at x 108 and a caption at x 286, both 9.96 pt Times; the
/// caption's line ends in `L` with a 6.97 pt `sc` at baseline `script_y`.
fn page(script_y: f32) -> Vec<u8> {
    let run = |font: &str, size: f32, x: f32, y: f32, text: &str| {
        format!("BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut c = String::new();
    c += &run("F1", 9.96, 108.0, 307.24, "fairly mend the faults our planned");
    c += &run("F1", 9.96, 286.2, 300.67, "between the drawn tile and the base set");
    c += &run("F1", 9.96, 108.0, 296.33, "rule sets. The late checker eval-");
    c += &run("F1", 9.96, 286.2, 289.76, "during the long run of the rule with");
    c += &run("F2", 9.96, 478.25, 289.76, "L");
    c += &run("F1", 9.96, 495.43, 289.76, ".");
    c += &run("F1", 9.96, 108.0, 285.42, "uates whether the drawn output con-");
    c += &run("F2", 6.97, 487.61, script_y, "sc");
    c += &run(
        "F1",
        9.96,
        108.0,
        274.52,
        "tains any odd marks by comparing the parts of the drawn tile with the known set",
    );
    c += &run("F1", 9.96, 108.0, 263.61, "of marks in the hidden space.");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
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

fn text(script_y: f32) -> String {
    PdfDocument::from_bytes(page(script_y))
        .expect("open")
        .extract_text(0)
        .expect("text")
}

/// The subscript 2.84 pt above the hyphenated line's baseline.
#[test]
fn test_a_script_above_the_hyphenated_line_lets_the_word_close() {
    let t = text(288.26);
    assert!(t.contains("output contains any"), "the word reads whole: {t:?}");
}

/// The same run on the next line's baseline; this guards the closed wrap.
#[test]
fn test_a_run_on_the_next_lines_baseline_beside_the_wrap_keeps_the_word() {
    let t = text(274.52);
    assert!(t.contains("output contains any"), "the word reads whole: {t:?}");
}
