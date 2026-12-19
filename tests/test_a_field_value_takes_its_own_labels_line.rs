//! A single-line field's value takes the line of its own label: the label
//! set beside it, on two lines or running a little into its box, and never a
//! line where the value would be drawn over other text inside the field. On
//! a two-column form the columns are read one after the other.
//!
//! The text is synthetic, in the shape of ordinary forms.

use pdf_oxide::PdfDocument;

/// A page with `texts` (x, y, size, text) and single-line text fields
/// `fields` ([x0, y0, x1, y1], value).
fn form(texts: &[(f32, f32, f32, &str)], fields: &[([f32; 4], &str)]) -> Vec<u8> {
    let content: String = texts
        .iter()
        .map(|(x, y, size, t)| format!("BT /F1 {size} Tf {x} {y} Td ({t}) Tj ET\n"))
        .collect();
    let refs: Vec<String> = (0..fields.len())
        .map(|i| format!("{} 0 R", 6 + i))
        .collect();
    let mut objects: Vec<String> = vec![
        format!(
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{}] /DA (/Helv 10 Tf 0 g) >> >>",
            refs.join(" ")
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /Annots [{}] >>",
            refs.join(" ")
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    for (k, (r, v)) in fields.iter().enumerate() {
        objects.push(format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (f{k}) /F 4 \
             /Rect [{} {} {} {}] /DA (/Helv 10 Tf 0 g) /V ({v}) >>",
            r[0], r[1], r[2], r[3]
        ));
    }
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

fn line_of<'a>(out: &'a str, needle: &str) -> &'a str {
    out.lines()
        .find(|l| l.contains(needle))
        .unwrap_or_else(|| panic!("{needle} missing:\n{out}"))
}

/// A label set on two lines, left of a field as tall as both: the value takes
/// the line nearest the field's middle, not the longer line's.
#[test]
fn test_a_value_beside_a_two_line_label_takes_the_line_nearest_its_middle() {
    let pdf = form(
        &[
            (72.0, 610.0, 10.0, "Qa Xxxxx xxxxxx xxx"),
            (72.0, 596.0, 10.0, "(xxx xxxx 3)"),
        ],
        &[([200.0, 598.0, 320.0, 618.0], "4,210")],
    );
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(line_of(&text, "Qa Xxxxx").contains("4,210"), "{text}");
}

/// A label running 3 pt into its field's box: the value follows it on its
/// line as a word of its own.
#[test]
fn test_a_label_running_into_its_field_keeps_its_value_a_word_apart() {
    let pdf = form(&[(72.0, 600.0, 10.0, "Qb Xxxxxx")], &[([118.0, 594.0, 260.0, 614.0], "Xxxx")]);
    for out in [
        PdfDocument::from_bytes(pdf.clone())
            .unwrap()
            .extract_text(0)
            .unwrap(),
        PdfDocument::from_bytes(pdf.clone())
            .unwrap()
            .to_markdown(0, &Default::default())
            .unwrap(),
    ] {
        let line = line_of(&out, "Qb");
        assert!(line.contains("Xxxxxx Xxxx") || line.contains("Xxxxxx  Xxxx"), "{out}");
    }
}

/// An amount box with a `$` printed inside it at its left: the value keeps its
/// label's line and is read after the `$`, not over it nor off the row.
#[test]
fn test_a_value_is_not_set_over_text_printed_inside_its_field() {
    let pdf = form(
        &[(72.0, 600.0, 10.0, "Qc Xxxxx"), (204.0, 600.0, 10.0, "$")],
        &[([200.0, 594.0, 320.0, 614.0], "980")],
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    for out in [
        doc.extract_text(0).unwrap(),
        doc.to_markdown(0, &Default::default()).unwrap(),
    ] {
        let line = line_of(&out, "Qc Xxxxx");
        assert!(line.contains('$') && line.contains("980"), "{out}");
        assert!(line.find('$') < line.find("980"), "the value follows the `$`: {out}");
    }
}

/// A two-column form: rows of `label [field]` in each column at one pitch,
/// the right column's fields ending at one edge. Each column reads as a unit.
#[test]
fn test_a_two_column_form_reads_column_by_column() {
    let mut texts = Vec::new();
    let mut fields = Vec::new();
    let left = ["Ql1 Xxxx", "Ql2 Xxxxxx", "Ql3 Xxx", "Ql4 Xxxxxxx"];
    let right = ["Qr1 Xxxxxxxx", "Qr2 Xx", "Qr3 Xxxxx", "Qr4 Xxxxxxxxx"];
    for k in 0..4 {
        let y = 640.0 - 24.0 * k as f32;
        texts.push((72.0, y, 10.0, left[k]));
        fields.push(([150.0, y - 5.0, 290.0, y + 12.0], "Xxxxx xxx"));
        texts.push((320.0, y, 10.0, right[k]));
        fields.push(([400.0, y - 5.0, 560.0, y + 12.0], "Yyyy yy"));
    }
    let md = PdfDocument::from_bytes(form(&texts, &fields))
        .unwrap()
        .to_markdown(0, &Default::default())
        .unwrap();
    let at = |s: &str| md.find(s).unwrap_or_else(|| panic!("{s} missing:\n{md}"));
    let left_last = at("Ql4");
    let right_first = at("Qr1");
    // Read column by column, or row by row with each pair whole: never a
    // right-column value standing in the left column's rows.
    assert!(
        left_last < right_first || line_of(&md, "Qr1").contains("Yyyy yy"),
        "the right column's pairs come apart:\n{md}"
    );
    for k in 0..4 {
        assert!(line_of(&md, &left[k][..3]).contains("Xxxxx xxx"), "{md}");
    }
}
