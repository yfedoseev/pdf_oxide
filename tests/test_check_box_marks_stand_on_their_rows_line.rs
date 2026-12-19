//! Each check box's or radio button's mark is written on the line of the row
//! the widget stands in, after that row's label.
//!
//! ISO 32000-1:2008 §12.5.2: a widget is drawn at its `/Rect`. A box level
//! with a label is part of that label's line; the marks of several rows of
//! boxes drifted onto other rows' lines, two after one label and none after
//! the next.
//!
//! The page: three rows 25 pt apart, `Alpha`, `Beta`, `Gamma`, each with
//! four check boxes level with it to its right (18 pt boxes, 12 pt text),
//! off; one row's boxes are kids of a radio group.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const ROWS: [&str; 3] = ["Alpha", "Beta", "Gamma"];

fn page() -> Vec<u8> {
    let mut content = String::new();
    for (r, label) in ROWS.iter().enumerate() {
        let y = 700 - 25 * r;
        content.push_str(&format!("BT /F1 12 Tf 1 0 0 1 72 {y} Tm ({label}) Tj ET\n"));
    }
    // Objects: 6.. widgets (4 per row), the radio group after them.
    let first = 6usize;
    let per_row = 4usize;
    let group = first + ROWS.len() * per_row;
    let total = group + 1;
    let mut annots = String::new();
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; total + 1];
    for r in 0..ROWS.len() {
        let y = 700.0 - 25.0 * r as f32 - 6.0;
        for c in 0..per_row {
            let id = first + r * per_row + c;
            let x = 170.0 + 24.0 * c as f32;
            annots.push_str(&format!("{id} 0 R "));
            let ap = "/AP << /N << /Yes 3 0 R /Off 3 0 R >> >> /AS /Off";
            let dict = if r == 1 {
                // Kids of a radio group: no /T of their own.
                format!(
                    "<< /Type /Annot /Subtype /Widget /Parent {group} 0 R /P 4 0 R \
                     /Rect [{x} {y} {} {}] {ap} >>",
                    x + 18.0,
                    y + 18.0
                )
            } else {
                format!(
                    "<< /Type /Annot /Subtype /Widget /FT /Btn /T (box{r}{c}) /P 4 0 R \
                     /Rect [{x} {y} {} {}] {ap} >>",
                    x + 18.0,
                    y + 18.0
                )
            };
            obj(&mut buf, &mut off, id, &dict);
        }
    }
    let kids: String = (0..per_row)
        .map(|c| format!("{} 0 R ", first + per_row + c))
        .collect();
    obj(
        &mut buf,
        &mut off,
        group,
        &format!("<< /FT /Btn /Ff 49152 /T (group) /Kids [{kids}] >>"),
    );
    let fields: String = (0..per_row)
        .flat_map(|c| [first + c, first + 2 * per_row + c])
        .map(|id| format!("{id} 0 R "))
        .collect();
    obj(
        &mut buf,
        &mut off,
        1,
        &format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{fields}{group} 0 R] >> >>"),
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [4 0 R] /Count 1 >>");
    stream(&mut buf, &mut off, 3, b"");
    obj(
        &mut buf,
        &mut off,
        4,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 {total} 0 R >> >> /Annots [{annots}] >>"
        ),
    );
    stream(&mut buf, &mut off, 5, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        total,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off[..=total]);
    buf
}

#[test]
fn test_check_box_marks_stand_on_their_rows_line() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    let md = doc.to_markdown(0, &opts).unwrap();
    for label in ROWS {
        let line = md
            .lines()
            .find(|l| l.contains(label))
            .unwrap_or_else(|| panic!("{label}: {md}"));
        assert_eq!(
            line.matches("[ ]").count(),
            4,
            "the row's four boxes follow `{label}` on its line: {md}"
        );
        assert!(line.starts_with(label), "nothing of another row before `{label}`: {line:?}");
    }
}

/// A box set on a line of its own under its caption, in the left column of
/// a two-column form, does not join the right column's text level with it
/// across the gutter: level text counts only within a row of marks' reach.
#[test]
fn test_a_box_does_not_join_text_across_a_gutter() {
    let content = "BT /F1 12 Tf 1 0 0 1 72 700 Tm (Accept the terms) Tj ET\n\
                   BT /F1 12 Tf 1 0 0 1 400 676 Tm (Right column text) Tj ET";
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R] >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [4 0 R] /Count 1 >>");
    stream(&mut buf, &mut off, 3, b"");
    obj(
        &mut buf,
        &mut off,
        4,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
         /Resources << /Font << /F1 7 0 R >> >> /Annots [6 0 R] >>",
    );
    stream(&mut buf, &mut off, 5, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (accept) /P 4 0 R \
         /Rect [72 670 90 688] /AP << /N << /Yes 3 0 R /Off 3 0 R >> >> /AS /Off >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    let doc = PdfDocument::from_bytes(buf).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let right = md
        .lines()
        .find(|l| l.contains("Right column text"))
        .unwrap_or_default();
    assert!(!right.contains("[ ]"), "the box is not read with the right column: {md}");
}
