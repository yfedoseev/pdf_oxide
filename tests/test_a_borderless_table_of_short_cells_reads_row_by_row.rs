//! A borderless specification table (symbol, description, min, typ, max,
//! unit; some rows with only a typical value) reads row by row, each value
//! under its column; scattered labels, a line of numbers and mirrored text
//! are no table.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// `lines`: (x, y, font size, bold, text).
fn pdf(lines: &[(f32, f32, f32, bool, &str)]) -> Vec<u8> {
    let mut c = String::new();
    for (x, y, size, bold, text) in lines {
        let f = if *bold { "F2" } else { "F1" };
        c.push_str(&format!("BT /{f} {size} Tf {x} {y} Td ({text}) Tj ET\n"));
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn md(lines: &[(f32, f32, f32, bool, &str)]) -> String {
    let doc = PdfDocument::from_bytes(pdf(lines)).expect("open");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("md")
}

type Line = (f32, f32, f32, bool, &'static str);

fn spec_table() -> Vec<Line> {
    let mut v: Vec<Line> = vec![(72.0, 740.0, 12.0, true, "Electrical characteristics")];
    let rows: [(&str, &str, &str, &str, &str, &str); 5] = [
        ("VIN", "Input voltage", "2.7", "", "5.5", "V"),
        ("IQ", "Quiescent current", "", "35", "", "uA"),
        ("fSW", "Switching frequency", "1.8", "2.2", "2.6", "MHz"),
        ("TA", "Operating temperature", "-40", "", "85", "C"),
        ("RDS", "On resistance", "", "120", "", "mohm"),
    ];
    for (k, (sym, desc, min, typ, max, unit)) in rows.iter().enumerate() {
        let y = 716.0 - 14.0 * k as f32;
        v.push((72.0, y, 10.0, false, sym));
        v.push((130.0, y, 10.0, false, desc));
        if !min.is_empty() {
            v.push((300.0, y, 10.0, false, min));
        }
        if !typ.is_empty() {
            v.push((350.0, y, 10.0, false, typ));
        }
        if !max.is_empty() {
            v.push((400.0, y, 10.0, false, max));
        }
        v.push((450.0, y, 10.0, false, unit));
    }
    v
}

#[test]
fn test_each_spec_row_keeps_its_values_on_its_own_row() {
    let out = md(&spec_table());
    let row = |sym: &str| {
        out.lines()
            .find(|l| l.contains(sym))
            .unwrap_or("")
            .to_string()
    };
    let vin = row("Input voltage");
    assert!(vin.contains("2.7") && vin.contains("5.5") && vin.contains('V'), "{out}");
    let iq = row("Quiescent current");
    assert!(iq.contains("35") && iq.contains("uA"), "{out}");
    let fsw = row("Switching frequency");
    assert!(
        fsw.contains("1.8") && fsw.contains("2.2") && fsw.contains("2.6") && fsw.contains("MHz"),
        "{out}"
    );
}

#[test]
fn test_a_line_of_numbers_under_a_title_is_no_table() {
    let out = md(&[
        (72.0, 740.0, 12.0, true, "Pages"),
        (72.0, 716.0, 10.0, false, "1"),
        (140.0, 716.0, 10.0, false, "2"),
        (210.0, 716.0, 10.0, false, "3"),
        (280.0, 716.0, 10.0, false, "4"),
    ]);
    assert!(!out.contains("|---"), "no table: {out}");
}

#[test]
fn test_scattered_form_labels_are_no_table() {
    let out = md(&[
        (72.0, 720.0, 10.0, false, "Name"),
        (330.0, 700.0, 10.0, false, "Date"),
        (140.0, 660.0, 10.0, false, "Signature"),
        (400.0, 620.0, 10.0, false, "Page"),
    ]);
    assert!(!out.contains("|---"), "no table: {out}");
}
