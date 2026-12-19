//! The boxes of a flowchart are no table.
//!
//! A flowchart draws its nodes as framed boxes, in columns, some set in,
//! joined by arrows and dashed connectors. The boxes' corners line up into
//! rows and columns, and the gaps between neighbouring boxes were taken for
//! cells: the lower nodes of three columns came out as a table, and the
//! other nodes scattered through the page. A cell's sides are rules; no
//! rule runs across the gap between two boxes.
//! The page draws a trial-profile flowchart: two boxes on top, a dashed
//! connector to a box beside them, then three columns of three boxes each,
//! with arrows between them.
//! Expected: no table, and each node's text read once in text and Markdown.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut c = String::from("0.6 w\n");
    let framed = |c: &mut String, x: f32, y: f32, w: f32, lines: [&str; 2]| {
        c.push_str(&format!("{x} {y} {w} 34 re S\n"));
        for (k, t) in lines.iter().enumerate() {
            c.push_str(&format!(
                "BT /F1 8 Tf {} {} Td ({t}) Tj ET\n",
                x + 4.0,
                y + 23.0 - 10.0 * k as f32
            ));
        }
    };
    let arrow = |c: &mut String, x: f32, from: f32, to: f32| {
        c.push_str(&format!("{x} {from} m {x} {} l S\n", to + 4.0));
        c.push_str(&format!(
            "{} {} m {} {} l {x} {to} l h f\n",
            x - 2.5,
            to + 4.0,
            x + 2.5,
            to + 4.0
        ));
    };
    framed(&mut c, 220.0, 700.0, 170.0, ["Patients assessed", "for eligibility (n=420)"]);
    arrow(&mut c, 305.0, 700.0, 668.0);
    framed(&mut c, 220.0, 634.0, 170.0, ["Patients enrolled", "(n=300)"]);
    c.push_str("[2 2] 0 d 390 651 m 430 651 l S [] 0 d\n");
    framed(&mut c, 430.0, 634.0, 140.0, ["Excluded (n=120)", "declined to take part"]);
    c.push_str("120 620 m 490 620 l S\n");
    for x in [120.0, 305.0, 490.0] {
        arrow(&mut c, x, 620.0, 598.0);
    }
    for (x, assigned) in [
        (60.0, "Assigned to group one"),
        (245.0, "Assigned to group two"),
        (430.0, "Assigned to group three"),
    ] {
        framed(&mut c, x, 564.0, 140.0, [assigned, "(n=100)"]);
        arrow(&mut c, x + 70.0, 564.0, 532.0);
        framed(&mut c, x + 10.0, 498.0, 130.0, ["Received the dose", "(n=96)"]);
        arrow(&mut c, x + 70.0, 498.0, 466.0);
        framed(&mut c, x, 432.0, 140.0, ["Analysed", "(n=94)"]);
    }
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

#[test]
fn test_the_boxes_of_a_flowchart_are_no_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    assert!(
        doc.extract_tables(0).expect("tables").is_empty(),
        "the boxes were read as a table"
    );
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(!md.contains('|'), "a table was written: {md}");
    let text = doc.extract_text(0).expect("text");
    for out in [&md, &text] {
        for node in [
            "Patients enrolled",
            "Excluded (n=120)",
            "group one",
            "group two",
            "group three",
        ] {
            assert_eq!(out.matches(node).count(), 1, "`{node}` not read once: {out}");
        }
        assert_eq!(out.matches("Received the dose").count(), 3, "{out}");
        assert_eq!(out.matches("Analysed").count(), 3, "{out}");
    }
}
