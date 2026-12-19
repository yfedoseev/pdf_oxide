//! A ruled key/value block whose rows are not ruled apart is read as rows,
//! even where one key has no value.
//!
//! A form-like report draws a frame around two columns of `Key: value`
//! pairs, with the column rules and the outer border but no rule between
//! rows; the rows come from the text. The rows were split only where both
//! columns had text at every line, so a block with one empty value (a key
//! with nothing beside it) stayed one row holding every key and every value
//! run together. Rows are where the lines are mostly shared across the
//! columns; a wrapped cell, whose continuation lines are its own alone, is
//! still not split (`test_a_ruled_row_is_not_split_at_a_wrapped_cell`).
//!
//! The page: a frame 28..567 × 671..757 with a rule at x = 298, six lines
//! 14.2 pt apart, `Key N:` and `value N` in the left column and `Other N:`
//! and `more N` in the right, the right column empty on line 5.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // The frame as a report generator draws it: a top rule, and for each row
    // band only vertical segments — left, centre (drawn twice) and right —
    // then a rule under the fields and a description area with side rules.
    let mut content = String::from(
        "0.57 w 28.4 756.8 m 127.6 756.8 l S 127.6 756.8 m 297.6 756.8 l S \
         297.6 756.8 m 396.9 756.8 l S 396.9 756.8 m 566.9 756.8 l S\n",
    );
    for k in 0..6 {
        let (lo, hi) = (742.7 - 14.2 * k as f32, 756.8 - 14.2 * k as f32);
        for x in [28.4f32, 297.6, 297.6, 566.9] {
            content.push_str(&format!("{x} {lo} m {x} {hi} l S\n"));
        }
        let y = 747.1 - 14.2 * k as f32;
        content.push_str(&format!(
            "BT /F1 9 Tf 1 0 0 1 31 {y} Tm (Key {k}:) Tj 1 0 0 1 130 {y} Tm (value {k}) Tj ET\n"
        ));
        if k != 4 {
            content.push_str(&format!(
                "BT /F1 9 Tf 1 0 0 1 300 {y} Tm (Other {k}:) Tj 1 0 0 1 400 {y} Tm (more {k}) Tj ET\n"
            ));
        }
    }
    content.push_str("28.4 671.8 m 566.9 671.8 l S\n");
    content.push_str(
        "28.4 600 m 28.4 671.8 l S 566.9 600 m 566.9 671.8 l S 28.4 600 m 566.9 600 l S\n",
    );
    for (k, line) in [
        "The description paragraph runs across the whole width of the frame",
        "and wraps onto a second line, then a third, under the fields.",
        "It has no column rule of its own.",
    ]
    .iter()
    .enumerate()
    {
        let y = 655.0 - 12.0 * k as f32;
        content.push_str(&format!("BT /F1 9 Tf 1 0 0 1 31 {y} Tm ({line}) Tj ET\n"));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R \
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

#[test]
fn test_a_ruled_key_value_block_with_an_empty_value_is_still_rows() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(
        md.contains("The description paragraph runs across the whole width"),
        "the description stays a paragraph, whole: {md}"
    );
    for k in 0..6 {
        let line = md
            .lines()
            .find(|l| l.contains(&format!("Key {k}:")))
            .unwrap_or_else(|| panic!("Key {k}: {md}"));
        assert!(
            !line.contains(&format!("Key {}:", (k + 1) % 6)),
            "each key is a row of its own: {md}"
        );
    }
}
