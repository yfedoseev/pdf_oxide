//! The captions of a figure's panels stand side by side because the pictures
//! over them do. They describe the pictures (ISO 32000-1 §14.8.4.2) and are
//! read as text, not as the cells of a table (§14.8.4.3.4).

use pdf_oxide::PdfDocument;

fn page(content: &str) -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /XObject << /I 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /Length 1 >>\nstream\n@\nendstream"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for o in offsets {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("a well-formed page")
}

fn text(x: f32, y: f32, s: &str) -> String {
    format!("BT /F1 9 Tf {x} {y} Td ({s}) Tj ET\n")
}

fn line(x0: f32, y0: f32, x1: f32, y1: f32) -> String {
    format!("{x0} {y0} m {x1} {y1} l S\n")
}

fn tables(doc: &PdfDocument) -> Vec<Vec<Vec<String>>> {
    let tables = doc.extract_tables(0).expect("tables");
    tables
        .iter()
        .map(|t| {
            t.rows
                .iter()
                .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
                .collect()
        })
        .collect()
}

fn picture(x: f32, y: f32) -> String {
    format!("q 200 0 0 90 {x} {y} cm /I Do Q\n")
}

/// `rows` rows of two pictures, under a rule each, with `under` as the lines
/// below every picture.
fn panels(rows: usize, heads: bool, under: [&str; 2]) -> PdfDocument {
    let mut content = "0.5 w\n".to_string();
    if heads {
        content += &text(150.0, 698.0, "First run");
        content += &text(362.0, 698.0, "Second run");
    }
    for row in 0..rows {
        let y = 600.0 - 120.0 * row as f32;
        for (x, says) in [(72.0, under[0]), (284.0, under[1])] {
            content += &picture(x, y);
            content += &text(x, y - 11.0, says);
        }
        content += &line(72.0, y - 24.0, 484.0, y - 24.0);
    }
    content += &text(72.0, 200.0, "Figure 2. What the filter makes of two scenes at dawn.");
    page(&content)
}

#[test]
fn test_captions_under_rows_of_pictures_are_text() {
    for rows in 1..=3 {
        for heads in [false, true] {
            let doc = panels(rows, heads, ["Input scene at dawn", "After ten steps"]);
            assert_eq!(tables(&doc), Vec::<Vec<Vec<String>>>::new(), "{rows} rows, {heads}");
            let text = doc.extract_text(0).expect("text");
            assert_eq!(text.matches("Input scene at dawn").count(), rows, "{text}");
            assert_eq!(text.matches("After ten steps").count(), rows, "{text}");
        }
    }
}

#[test]
fn test_a_ruled_table_with_pictures_over_its_columns_is_a_table() {
    let mut content = "0.5 w\n".to_string() + &picture(72.0, 600.0) + &picture(284.0, 600.0);
    for k in 0..5 {
        let y = 598.0 - 16.0 * k as f32;
        content += &line(72.0, y, 484.0, y);
        if k < 4 {
            content += &text(76.0, y - 11.0, ["Pump", "Valve", "Hose", "Seal"][k]);
            content += &text(290.0, y - 11.0, ["12.50", "8.10", "3.75", "0.90"][k]);
        }
    }
    for x in [72.0, 278.0, 484.0] {
        content += &line(x, 534.0, x, 598.0);
    }
    let found = tables(&page(&content));
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0][3], ["Seal", "0.90"]);
}

#[test]
fn test_captions_with_a_rule_drawn_between_them_are_a_tables() {
    let mut content = "0.5 w\n".to_string() + &picture(72.0, 600.0) + &picture(284.0, 600.0);
    for (x, head, note) in [
        (90.0, "Panel 1. Valve closed", "Key 1"),
        (300.0, "Panel 2. Valve open", "Key 4"),
    ] {
        content += &text(x, 588.0, head);
        content += &text(x + 30.0, 576.0, note);
    }
    // One frame round both, and one rule between them.
    for x in [66.0, 278.0, 490.0] {
        content += &line(x, 570.0, x, 696.0);
    }
    for y in [570.0, 696.0] {
        content += &line(66.0, y, 490.0, y);
    }
    let found = tables(&page(&content));
    assert_eq!(found.len(), 1, "{found:?}");
    let cells = found[0].concat().join(" ");
    for says in ["Valve closed", "Key 1", "Valve open", "Key 4"] {
        assert!(cells.contains(says), "{found:?}");
    }
}

/// A frame round each picture and its caption borders the two panels; no rule
/// parts one caption from the other.
#[test]
fn test_captions_in_frames_of_their_own_are_text() {
    let mut content = "0.5 w\n".to_string() + &picture(72.0, 600.0) + &picture(300.0, 600.0);
    for (x, head, note) in [
        (90.0, "Panel 1. Valve closed", "Key 1"),
        (316.0, "Panel 2. Valve open", "Key 4"),
    ] {
        content += &text(x, 588.0, head);
        content += &text(x + 30.0, 576.0, note);
    }
    for (x0, x1) in [(66.0, 278.0), (294.0, 506.0)] {
        content += &line(x0, 570.0, x0, 696.0);
        content += &line(x1, 570.0, x1, 696.0);
        content += &line(x0, 570.0, x1, 570.0);
        content += &line(x0, 696.0, x1, 696.0);
    }
    assert_eq!(tables(&page(&content)), Vec::<Vec<Vec<String>>>::new());
}
