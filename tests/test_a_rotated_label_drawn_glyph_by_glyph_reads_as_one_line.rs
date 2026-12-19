//! A label rotated a quarter turn and drawn one glyph per run reads as one
//! line, in its own direction.
//!
//! A drawing's title block sets short labels up its left margin, rotated
//! 90° (§9.4.2: the text matrix turns the line), each glyph a run of its own.
//! Consecutive glyphs of such a label share their x extent and step up the
//! page, which the tests for a new upright line — a right-aligned column's
//! next row above all — read as a line break between every glyph or two.
//! Those tests are about upright lines; two runs that share a rotation are
//! ordered in their own frame.
//!
//! The page: `Margin label` rotated 90° at x = 40 from y = 300, one glyph per
//! text object, 10 pt; and a line of body text.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    page_with(&["Margin label"], false)
}

/// The labels stacked up the margin from y = 100, 120 pt apart, each in a
/// ruled box when `boxed` (a drawing's title block: the boxes make a table
/// whose cells hold the labels).
fn page_with(labels: &[&str], boxed: bool) -> Vec<u8> {
    let mut content =
        String::from("BT /F1 10 Tf 1 0 0 1 120 700 Tm (Body text of the page.) Tj ET\n");
    // A title block's margin column: rules at x = 24, 38.2 and 58.1 down to
    // y = 15.8, rows cut at the ys below; each label in its row's narrow
    // left cell, turned up the page.
    let rows = [15.8f32, 86.9, 186.0, 256.8, 327.6, 427.0];
    if boxed {
        content.push_str(
            "1.68 w 24 15.8 m 24 427 l S 38.2 15.8 m 38.2 427 l S 58.1 15.8 m 58.1 427 l S\n",
        );
        for y in rows {
            content.push_str(&format!("24 {y} m 58.1 {y} l S\n"));
        }
    }
    for (k, label) in labels.iter().enumerate() {
        let y0 = if boxed {
            rows[k] + 5.0
        } else {
            100.0 + 120.0 * k as f32
        };
        let mut y = y0;
        for c in label.chars() {
            let font = if boxed { "F2" } else { "F1" };
            content.push_str(&format!("BT /{font} 10 Tf 0 1 -1 0 36 {y} Tm ({c}) Tj ET\n"));
            // Courier advances exactly 6 pt at 10 pt; Helvetica by each
            // glyph's own width (its AFM widths, in thousandths of the size).
            y += if boxed {
                6.0
            } else {
                match c {
                    'M' => 8.33,
                    'r' => 3.33,
                    'i' | 'l' => 2.22,
                    ' ' => 2.78,
                    _ => 5.56,
                }
            };
        }
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"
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
fn test_a_rotated_label_drawn_glyph_by_glyph_reads_as_one_line() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let line = text
        .lines()
        .find(|l| l.contains('M') || l.contains('l'))
        .filter(|l| !l.contains("Body"));
    let joined: String = text
        .lines()
        .filter(|l| !l.contains("Body"))
        .collect::<Vec<_>>()
        .join("|");
    assert!(
        line.is_some_and(|l| l.split_whitespace().collect::<String>() == "Marginlabel"),
        "the rotated label is one line, read in its direction: {joined:?}"
    );
}

/// Markdown and HTML read the margin label as the text surface does: whole,
/// in its own direction, after the page's body — not top down a glyph at a
/// time with a space between every two.
#[test]
fn test_markdown_and_html_read_a_rotated_margin_label_whole() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let squeezed: String = out.split_whitespace().collect();
        assert!(squeezed.contains("Marginlabel"), "{surface}: {out}");
        assert!(out.contains("Margin label"), "{surface}: one word gap only: {out}");
    }
}

#[test]
fn test_rotated_labels_in_ruled_boxes_read_whole() {
    let labels = ["Signed", "Inventory", "Replaces", "Dated", "Original"];
    let doc = PdfDocument::from_bytes(page_with(&labels, true)).unwrap();
    let text = doc.extract_text(0).unwrap();
    for label in labels {
        assert!(
            text.lines()
                .any(|l| l.split_whitespace().any(|w| w == label)),
            "`{label}` reads whole, in its direction: {text:?}"
        );
    }
    let tables = doc.extract_tables(0).unwrap();
    let cells: Vec<String> = tables
        .iter()
        .flat_map(|t| {
            t.rows
                .iter()
                .flat_map(|r| r.cells.iter().map(|c| c.text.clone()))
        })
        .collect();
    for label in labels {
        assert!(
            cells.iter().any(|c| c == label),
            "the cell holding `{label}` reads it whole: {cells:?}"
        );
    }
}

/// The label reads with its own spaces only: a glyph of a turned run is not
/// "drawn over" the one before it.
#[test]
fn test_a_rotated_label_keeps_its_spacing() {
    let doc = PdfDocument::from_bytes(page_with(&["Margin label"], false)).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Margin label"), "{text:?}");
}
