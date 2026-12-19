//! A two-column ruled form: a label column and a value column, each row
//! closed by rules drawn as thin filled boxes, every cell shaded. One label
//! cell spans two rows of the value column: the rule between those rows
//! runs across the value column only, and the label's one line stands
//! level with the lower value's first line. The form is still one table,
//! each label beside its value, and the spanning label stays one cell
//! beside both of its values. Invented labels and values.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const LEFT: f32 = 50.4;
const MID: f32 = 193.6;
const RIGHT: f32 = 560.1;

/// The single rows, top first: (label, value, bottom of the row, top).
const ROWS: [(&str, &str, f32, f32); 3] = [
    ("Holder Name", "Sample Works", 713.5, 727.8),
    ("Code", "AB-11, AB-12 and AB-13", 698.6, 713.0),
    ("Model Name", "M11, M12 and M13", 683.8, 698.1),
];

fn rule(c: &mut String, x1: f32, x2: f32, y: f32) {
    c.push_str(&format!("{x1} {y} {} 0.5 re f\n", x2 - x1));
}

fn sides(c: &mut String, y1: f32, y2: f32) {
    for (x, w) in [(LEFT, 1.5f32), (MID, 0.5), (RIGHT, 1.5)] {
        c.push_str(&format!("{x} {y1} {w} {} re f\n", y2 - y1));
    }
}

fn text(c: &mut String, x: f32, y: f32, s: &str) {
    c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm ({s}) Tj ET\n"));
}

fn page() -> Vec<u8> {
    page_with(&[("Exposure Class", 619.5)])
}

/// The page with the spanning label set as `label` lines (text, baseline).
fn page_with(label: &[(&str, f32)]) -> Vec<u8> {
    let mut c = String::new();
    // The shading of every cell, then the rules over it.
    c.push_str("0.77 0.74 0.59 rg\n");
    for (_, _, y1, y2) in ROWS {
        c.push_str(&format!("51.9 {y1} 141.7 {} re f\n", y2 - y1));
    }
    c.push_str(
        "51.9 602.2 141.7 41.5 re f\n194.1 629.3 366 14.4 re f\n194.1 602.2 366 26.7 re f\n",
    );
    c.push_str("51.9 577.0 141.7 24.7 re f\n");
    c.push_str("0.5 0.5 0.5 rg\n");
    rule(&mut c, LEFT, RIGHT + 1.5, 727.8);
    for (_, _, y1, y2) in ROWS {
        rule(&mut c, LEFT, RIGHT + 1.5, y1 - 0.5);
        sides(&mut c, y1, y2);
    }
    // The spanning label's rows: the rule between them runs across the
    // value column only.
    sides(&mut c, 602.2, 643.7);
    rule(&mut c, MID + 0.5, RIGHT + 1.5, 628.9);
    rule(&mut c, LEFT, RIGHT + 1.5, 601.7);
    sides(&mut c, 577.0, 601.7);
    rule(&mut c, LEFT, RIGHT + 1.5, 576.5);
    c.push_str("0 g\n");
    for (label, value, y1, _) in ROWS {
        text(&mut c, 56.5, y1 + 3.5, label);
        text(&mut c, 199.3, y1 + 3.5, value);
    }
    for &(line, y) in label {
        text(&mut c, 56.5, y, line);
    }
    text(&mut c, 341.1, 633.3, "Limits (units)");
    text(&mut c, 302.4, 618.5, "Limbs (hands, wrists, ankles)");
    text(&mut c, 348.8, 606.1, "(per gram)");
    text(&mut c, 56.5, 591.3, "General group");
    text(&mut c, 371.1, 585.1, "4.0");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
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

#[test]
fn test_a_label_cell_spanning_two_value_rows_keeps_its_ruled_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    let table: Vec<&str> = md.lines().filter(|l| l.starts_with('|')).collect();
    for (label, value, _, _) in ROWS {
        assert!(
            table.iter().any(|l| l.contains(label) && l.contains(value)),
            "{label} is a row of the table beside {value}:\n{md}"
        );
    }
    assert!(
        table
            .iter()
            .any(|l| l.contains("General group") && l.contains("4.0")),
        "the row under the spanning label keeps its value:\n{md}"
    );
    // The spanning label is a cell of the table, beside one of its values.
    assert!(
        table
            .iter()
            .any(|l| l.contains("Exposure Class") && (l.contains("Limits") || l.contains("Limbs"))),
        "the spanning label stands beside its values:\n{md}"
    );
    assert_eq!(md.matches("Exposure Class").count(), 1, "read once:\n{md}");
}

/// The spanning label wrapped over two lines, each level with a line of the
/// values beside it — the line pitch of the label equal to the value rows'
/// pitch: the label is still one cell spanning both rows, its two lines one
/// cell's text.
#[test]
fn test_a_wrapped_label_cell_spanning_two_value_rows_stays_one_cell() {
    let doc = PdfDocument::from_bytes(page_with(&[("Exposure", 633.3), ("Class Group", 618.5)]))
        .expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    let table: Vec<&str> = md.lines().filter(|l| l.starts_with('|')).collect();
    assert!(
        table
            .iter()
            .any(|l| l.contains("Exposure") && l.contains("Class Group")),
        "the label's two lines are one cell:\n{md}"
    );
    assert!(
        table
            .iter()
            .any(|l| l.contains("General group") && l.contains("4.0")),
        "the row under the spanning label keeps its value:\n{md}"
    );
}
