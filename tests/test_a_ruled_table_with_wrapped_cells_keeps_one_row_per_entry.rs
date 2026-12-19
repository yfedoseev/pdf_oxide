//! A ruled table whose cells wrap over several lines reads as one row per
//! entry with each cell's text once, in its own column; a header cell that
//! spans two rows or two columns is written once.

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

/// Cell text drawn at 9 pt Helvetica: `(x, y, text)`, and a set of ruling
/// lines `(x0, y0, x1, y1)`.
fn pdf(texts: &[(f32, f32, &str)], rules: &[(f32, f32, f32, f32)]) -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    for (x0, y0, x1, y1) in rules {
        c.push_str(&format!("{x0} {y0} m {x1} {y1} l S\n"));
    }
    for (x, y, t) in texts {
        c.push_str(&format!("BT /F1 9 Tf {x} {y} Td ({t}) Tj ET\n"));
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn md(texts: &[(f32, f32, &str)], rules: &[(f32, f32, f32, f32)]) -> String {
    let doc = PdfDocument::from_bytes(pdf(texts, rules)).expect("open");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("md")
}

/// A grid of columns at `xs` and row boundaries at `ys` (top to bottom).
fn grid(xs: &[f32], ys: &[f32]) -> Vec<(f32, f32, f32, f32)> {
    let mut r = Vec::new();
    for &y in ys {
        r.push((xs[0], y, *xs.last().unwrap(), y));
    }
    for &x in xs {
        r.push((x, ys[0], x, *ys.last().unwrap()));
    }
    r
}

#[test]
fn test_a_revision_table_has_one_row_per_revision() {
    let xs = [72.0, 150.0, 230.0, 540.0];
    let ys = [700.0, 686.0, 650.0, 614.0, 590.0];
    let texts = [
        (76.0, 690.0, "Revision"),
        (154.0, 690.0, "Date"),
        (234.0, 690.0, "Comments"),
        (76.0, 676.0, "D05r00"),
        (154.0, 676.0, "2015-08-21"),
        (234.0, 676.0, "Initial draft based on the User"),
        (234.0, 666.0, "Data Service."),
        (76.0, 640.0, "D05r01"),
        (154.0, 640.0, "2015-09-02"),
        (234.0, 640.0, "Document aligned with the last"),
        (234.0, 630.0, "changes made in the definitions."),
        (234.0, 620.0, "Comments have been addressed."),
        (76.0, 604.0, "D05r02"),
        (154.0, 604.0, "2015-09-18"),
        (234.0, 604.0, "Accepted all changes."),
    ];
    let out = md(&texts, &grid(&xs, &ys));
    let row = |v: &str| {
        out.lines()
            .find(|l| l.contains(v))
            .unwrap_or("")
            .to_string()
    };
    let r0 = row("D05r00");
    assert!(
        r0.contains("2015-08-21") && r0.contains("Initial draft") && r0.contains("Data Service"),
        "{out}"
    );
    let r1 = row("D05r01");
    assert!(
        r1.contains("2015-09-02")
            && r1.contains("Document aligned")
            && r1.contains("have been addressed"),
        "{out}"
    );
    let r2 = row("D05r02");
    assert!(r2.contains("2015-09-18") && r2.contains("Accepted all changes"), "{out}");
    assert_eq!(out.matches("Initial draft").count(), 1, "each cell once: {out}");
}

#[test]
fn test_a_header_spanning_two_rows_and_two_columns_is_written_once() {
    // Header: "Bit name" spans both header rows; "Value" spans the two middle
    // columns, with "When 0" and "When 1" under it.
    let rules = vec![
        (72.0, 700.0, 540.0, 700.0),
        (72.0, 684.0, 72.0, 612.0),
        (72.0, 640.0, 540.0, 640.0),
        (72.0, 612.0, 540.0, 612.0),
        (200.0, 700.0, 200.0, 612.0),
        (400.0, 700.0, 400.0, 612.0),
        (540.0, 700.0, 540.0, 612.0),
        (300.0, 668.0, 300.0, 612.0),
        (200.0, 684.0, 400.0, 684.0),
        (72.0, 700.0, 72.0, 612.0),
        (200.0, 668.0, 540.0, 668.0),
    ];
    let texts = [
        (76.0, 678.0, "Bit name"),
        (204.0, 690.0, "Value"),
        (404.0, 678.0, "Feature bit"),
        (204.0, 654.0, "When 0"),
        (304.0, 654.0, "When 1"),
        (76.0, 626.0, "More Data"),
        (204.0, 626.0, "Speed present"),
        (304.0, 626.0, "Speed absent"),
        (404.0, 626.0, "None"),
    ];
    let out = md(&texts, &rules);
    for once in ["Bit name", "Value", "Feature bit"] {
        assert_eq!(out.matches(once).count(), 1, "{once} once: {out}");
    }
    let row = out.lines().find(|l| l.contains("More Data")).unwrap_or("");
    assert!(
        row.contains("Speed present") && row.contains("Speed absent") && row.contains("None"),
        "{out}"
    );
}
