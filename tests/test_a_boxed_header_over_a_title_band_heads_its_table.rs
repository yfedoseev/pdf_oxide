//! A table drawn cell by cell whose first row is a row of header boxes and
//! whose second is a title band across the table is one table: the header's
//! columns run on below the band (ISO 32000-1:2008 §14.8.4.3.4).

use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, object) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend(format!("{} 0 obj\n{object}\nendobj\n", i + 1).bytes());
    }
    let xref = pdf.len();
    pdf.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).bytes());
    for offset in offsets {
        pdf.extend(format!("{offset:010} 00000 n \n").bytes());
    }
    pdf.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF",
            objects.len() + 1
        )
        .bytes(),
    );
    pdf
}

/// A box from `x0` to `x1` and `y0` to `y1`, its four sides stroked, with
/// `text` in it.
fn cell(x0: f32, x1: f32, y0: f32, y1: f32, text: &str) -> String {
    format!(
        "{x0} {y0} m {x1} {y0} l S {x1} {y0} m {x1} {y1} l S {x1} {y1} m {x0} {y1} l S \
         {x0} {y1} m {x0} {y0} l S BT /F1 8 Tf 1 0 0 1 {} {} Tm ({text}) Tj ET\n",
        x0 + 4.0,
        y0 + 4.0
    )
}

const ROW: f32 = 14.0;

/// The header's boxes at `header`, a band under it, and three groups of two
/// rows whose name, note and unit span both.
fn sheet(header: &[f32]) -> String {
    let labels = ["PARAMETER", "CONDITIONS", "LOW", "MID", "HIGH", "UNIT"];
    let mut c = String::from("0.35 w\n");
    let mut y = 640.0;
    for (k, w) in header.windows(2).enumerate() {
        c += &cell(w[0], w[1], y, y + ROW, labels[k % labels.len()]);
    }
    y -= ROW;
    c += &cell(57.0, 555.0, y, y + ROW, "DRIFT AND NOISE");
    for (g, (name, unit)) in [("Drift", "mV"), ("Bias", "nA"), ("Noise", "dB")]
        .iter()
        .enumerate()
    {
        let foot = y - 2.0 * ROW;
        c += &cell(57.0, 93.0, foot, y, &format!("V{g}"));
        c += &cell(93.0, 175.0, foot, y, name);
        c += &cell(518.0, 555.0, foot, y, unit);
        for r in 0..2 {
            let q = y - ROW * (r + 1) as f32;
            c += &cell(175.0, 290.0, q, q + ROW, &format!("At {g}{r} C"));
            c += &cell(290.0, 381.0, q, q + ROW, &format!("Grade {r}"));
            for (k, x) in [381.0, 427.0, 473.0].iter().enumerate() {
                let to = if k == 2 { 518.0 } else { x + 46.0 };
                c += &cell(*x, to, q, q + ROW, &format!("{g}.{r}{k}"));
            }
        }
        y = foot;
    }
    c
}

fn tables(content: &str) -> Vec<Vec<Vec<String>>> {
    let doc = PdfDocument::from_bytes(page(content)).expect("open");
    doc.extract_tables(0)
        .expect("tables")
        .iter()
        .map(|t| {
            t.rows
                .iter()
                .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
                .collect()
        })
        .collect()
}

#[test]
fn test_the_header_the_band_and_the_body_are_one_table() {
    let found = tables(&sheet(&[57.0, 175.0, 381.0, 427.0, 473.0, 518.0, 555.0]));
    assert_eq!(found.len(), 1, "{found:?}");
    let rows = &found[0];
    assert_eq!(rows[0], ["PARAMETER", "CONDITIONS", "LOW", "MID", "HIGH", "UNIT"]);
    assert_eq!(rows[1], ["DRIFT AND NOISE"]);
    assert_eq!(rows.len(), 8, "{rows:?}");
    assert_eq!(rows[2][0], "V0");
}

#[test]
fn test_boxes_on_columns_of_their_own_head_no_table() {
    // The same page with the upper boxes at lines the table does not have: a
    // row of a form over a table of another make.
    let found = tables(&sheet(&[57.0, 140.0, 240.0, 330.0, 450.0, 555.0]));
    assert!(
        found
            .iter()
            .all(|t| !(t[0].contains(&"PARAMETER".to_string())
                && t.iter().any(|r| r.contains(&"V0".to_string())))),
        "{found:?}"
    );
}

#[test]
fn test_a_header_that_shares_no_column_side_with_the_body_still_heads_it() {
    // Three boxes, each over two columns or more of the body.
    let found = tables(&sheet(&[57.0, 175.0, 381.0, 555.0]));
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0][0], ["PARAMETER", "CONDITIONS", "LOW"]);
    assert_eq!(found[0].len(), 8, "{found:?}");
}
