//! A column of values is read with the rows it stands on, in Markdown: a
//! receipt's prices and a form's amounts, right-aligned at one edge, each on
//! the baseline of its label.
//!
//! The values stand at one right edge, each on its label's baseline. Read as
//! a column of their own, they came after every label. The content draws all
//! the labels first, then all the values, so a reading that kept the drawing
//! order would fail too.
//!
//! Expected: each label's line holds its own value, and no value shares a
//! line with the next label.

use pdf_oxide::PdfDocument;

/// A one-page PDF of the content `c`, Helvetica as /F1.
fn page(c: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

/// The page's rows as content: every label from x = 72, then every value
/// right-aligned at x = 540, 16 pt apart.
fn rows(rows: &[(&str, &str)]) -> String {
    let mut c = String::new();
    for (k, (label, _)) in rows.iter().enumerate() {
        let y = 700 - 16 * k as i32;
        c += &format!("BT /F1 10 Tf 72 {y} Td ({label}) Tj ET\n");
    }
    for (k, (_, value)) in rows.iter().enumerate() {
        let y = 700 - 16 * k as i32;
        // 10 pt Helvetica: a digit or a dollar sign 5.56 pt, a point or a
        // comma 2.78 pt.
        let width: f32 = value
            .chars()
            .map(|c| if c == '.' || c == ',' { 2.78 } else { 5.56 })
            .sum();
        c += &format!("BT /F1 10 Tf {} {y} Td ({value}) Tj ET\n", 540.0 - width);
    }
    c
}

/// The page's rows as content, each label then its value, the value
/// right-aligned at x = 540 at 5.5 pt a character.
fn rows_in_turn(rows: &[(&str, &str)]) -> String {
    let mut c = String::new();
    for (k, (label, value)) in rows.iter().enumerate() {
        let y = 700 - 16 * k as i32;
        c += &format!("BT /F1 10 Tf 72 {y} Td ({label}) Tj ET\n");
        let x = 540.0 - value.len() as f32 * 5.5;
        c += &format!("BT /F1 10 Tf {x} {y} Td ({value}) Tj ET\n");
    }
    c
}

fn assert_rows_kept(rows_: &[(&str, &str)]) {
    assert_kept(rows_, &rows(rows_));
}

fn assert_kept(rows_: &[(&str, &str)], content: &str) {
    let md = PdfDocument::from_bytes(page(content))
        .unwrap()
        .to_markdown(0, &Default::default())
        .unwrap();
    for (k, (label, value)) in rows_.iter().enumerate() {
        let key = label.split(" ....").next().unwrap();
        let line = md
            .lines()
            .find(|l| l.contains(key))
            .unwrap_or_else(|| panic!("{key:?} read: {md}"));
        assert!(line.contains(value), "{key:?} keeps its value {value:?}: {md}");
        if let Some((next, _)) = rows_.get(k + 1) {
            let next_key = next.split(" ....").next().unwrap();
            let between = &md[md.find(value).unwrap()..md.find(next_key).unwrap()];
            assert!(between.contains('\n'), "{value:?} stays off {next_key:?}'s line: {md}");
        }
    }
}

#[test]
fn test_a_receipt_row_keeps_its_price_whatever_the_gap() {
    assert_rows_kept(&[
        ("Ground coffee beans 500g", "$12.50"),
        ("Milk 2L", "$13.20"),
        ("Brown wholemeal bread", "$14.10"),
        ("Eggs dozen", "$16.80"),
        ("Tea", "$12.40"),
    ]);
}

#[test]
fn test_a_form_row_keeps_its_amount_after_its_dot_leaders() {
    assert_rows_kept(&[
        ("Line one of the return ..........................", "4,318.75"),
        ("Line two of the return ..........................", "4,402.10"),
        ("Line three of the return ........................", "5,512.00"),
        ("Line four of the return .........................", "1,199.99"),
    ]);
}

/// Amounts of differing widths, one with a currency code, drawn row by row:
/// read as a column of their own before the change, they came after every
/// label.
#[test]
fn test_form_rows_keep_amounts_of_differing_widths_after_their_dot_leaders() {
    let form = [
        ("Line one of the return .....................", "25,432.00"),
        ("Line two of the return .......................", "EUR 1,204.50"),
        ("Line three of the return ....................", "318.75"),
        ("Line four of the return .....................", "1,980.00"),
    ];
    assert_kept(&form, &rows_in_turn(&form));
}
