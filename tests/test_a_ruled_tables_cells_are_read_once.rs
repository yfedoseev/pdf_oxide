//! Each cell of a ruled table is read once.
//!
//! A table claims the text it writes, and the rest of the page is written
//! in reading order. Where a value cell is set vertically centred beside a
//! two-line label, or the cell rules cross the lower part of each line of
//! text, part of the cells' text was written twice: the rows in the table,
//! then single values or whole rows again as loose lines after it.
//! Two pages: a ruled table drawn with thin filled bars whose label lines
//! each sit on a shaded box of their own, set in from the column rules, and
//! one of whose labels runs to two lines with its values centred beside
//! it; and a ruled table whose row rules cross each line 2 pt above its
//! baseline.
//! Expected: every cell's text appears once in Markdown and HTML.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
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
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// A ruled table whose rules are thin filled bars: a header row, then four
/// rows, one with a label of two lines and its values centred beside it.
/// Each line of a label is shaded by a box of its own, set in from the
/// column rules.
fn centred_values() -> (Vec<u8>, Vec<&'static str>) {
    let cols = [96.0_f32, 278.0, 350.0, 431.0, 498.0];
    let rows: [(&str, Option<&str>, &str); 4] = [
        ("Alpha compounds", None, "100"),
        ("Bravo compounds", None, "250"),
        ("Charlie oxides", Some("of nitrogen"), "3000"),
        ("Delta oxides", None, "150"),
    ];
    let mut c = String::new();
    let text = |c: &mut String, t: &str, x: f32, y: f32| {
        c.push_str(&format!("0 g BT /F1 8 Tf {x} {y} Td ({t}) Tj ET\n"));
    };
    let ruled_row = |c: &mut String, top: f32, h: f32| {
        c.push_str(&format!("0.5 0 0 rg {} {top} 402.5 0.5 re f\n", cols[0]));
        for x in cols {
            c.push_str(&format!("0.5 0 0 rg {x} {} 0.5 {h} re f\n", top - h));
        }
    };
    let mut top = 600.0_f32;
    ruled_row(&mut c, top, 10.0);
    for (x, t) in cols[1..4].iter().zip(["to air", "to water", "to land"]) {
        text(&mut c, t, x + 20.0, top - 8.0);
    }
    top -= 10.0;
    for (first, second, value) in rows {
        let lines: Vec<&str> = std::iter::once(first).chain(second).collect();
        let h = 10.0 * lines.len() as f32;
        ruled_row(&mut c, top, h);
        for (k, line) in lines.iter().enumerate() {
            let y = top - 10.0 * (k + 1) as f32;
            c.push_str(&format!("1 0.8 0.6 rg 101 {} 172 9.7 re f\n", y + 0.3));
            text(&mut c, line, 101.0, y + 2.0);
        }
        let mid = top - h / 2.0 - 3.0 + if second.is_some() { 0.5 } else { 0.0 };
        text(&mut c, value, 300.0, mid);
        text(&mut c, "-", 385.0, mid);
        text(&mut c, "-", 460.0, mid);
        top -= h;
    }
    c.push_str(&format!("0.5 0 0 rg {} {top} 402.5 0.5 re f\n", cols[0]));
    let words = vec![
        "to air", "Alpha", "Bravo", "Charlie", "nitrogen", "Delta", "3000", "250", "150",
    ];
    (pdf(&c), words)
}

/// Three rows whose row rules cross each line of text 2 pt above its baseline.
fn rules_through_lines() -> (Vec<u8>, Vec<&'static str>) {
    let rows = [("Alpha", "7300"), ("Bravo", "8400"), ("Charlie", "9500")];
    let mut c =
        String::from("0.5 w\n72 620 m 372 620 l 372 690 l 72 690 l h S\n222 620 m 222 690 l S\n");
    for (k, (a, v)) in rows.iter().enumerate() {
        let base = 675 - 20 * k;
        c.push_str(&format!("BT /F1 10 Tf 76 {base} Td ({a}) Tj ET\n"));
        c.push_str(&format!("BT /F1 10 Tf 226 {base} Td ({v}) Tj ET\n"));
        if k > 0 {
            c.push_str(&format!("72 {} m 372 {} l S\n", base + 2 + 20, base + 2 + 20));
        }
    }
    let words = rows.iter().flat_map(|(a, v)| [*a, *v]).collect();
    (pdf(&c), words)
}

#[test]
fn test_a_value_centred_beside_a_two_line_label_stays_in_its_row() {
    let (bytes, _) = centred_values();
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let row = md
        .lines()
        .find(|l| l.contains("nitrogen"))
        .unwrap_or_default();
    assert!(row.starts_with('|') && row.contains("Charlie") && row.contains("3000"), "{md}");
    let header = md
        .lines()
        .find(|l| l.contains("to air"))
        .unwrap_or_default();
    assert!(header.starts_with('|') && header.contains("to land"), "{md}");
}

#[test]
fn test_every_cell_of_a_ruled_table_is_written_once() {
    for (name, (bytes, words)) in [
        ("centred values", centred_values()),
        ("rules through lines", rules_through_lines()),
    ] {
        let doc = PdfDocument::from_bytes(bytes).expect("open");
        let opts = ConversionOptions::default();
        for (surface, out) in [
            ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
            ("html", doc.to_html(0, &opts).expect("html")),
        ] {
            for w in &words {
                assert_eq!(
                    out.matches(w).count(),
                    1,
                    "{name} {surface}: `{w}` not written once: {out}"
                );
            }
        }
    }
}
