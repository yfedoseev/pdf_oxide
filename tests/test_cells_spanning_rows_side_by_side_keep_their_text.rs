//! Two columns whose cells each span a block of rows, side by side, keep
//! their text in their cells, and the pieces of a cell's text marked as
//! content sequences of their own are printed once.
//!
//! The page: a ruled table of two blocks of four rows. The rows are ruled in
//! the middle columns only; the last two columns are ruled at the blocks'
//! edges, so each of their cells spans its block, with its text in the
//! block's first row. A cell spanning rows is one whose inner row lines are
//! drawn by the cells beside it; the last column's are drawn two columns
//! away, past the other spanning column, and its text was printed after the
//! page's last line instead of in its cells. In the marked variant the last
//! cell's text is three marked-content runs (a subscript between two pieces),
//! and the two the cell took into its first run were printed again after
//! the table.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Column edges, left to right.
const XS: [f32; 7] = [56.7, 115.1, 153.0, 303.0, 375.2, 452.4, 555.5];

fn page(marked: bool) -> Vec<u8> {
    let row_height = 13.95f32;
    let ys: Vec<f32> = (0..10).map(|i| 700.0 - row_height * i as f32).collect();
    let mut content = String::from("0.35 w\n");
    for (i, y) in ys.iter().enumerate() {
        // Block edges run across; rows inside a block stop before the last
        // two columns.
        let (x0, x1) = if [0, 1, 5, 9].contains(&i) {
            (XS[0], XS[6])
        } else {
            (XS[1], XS[4])
        };
        content += &format!("{x0} {y} m {x1} {y} l S\n");
    }
    for x in XS {
        content += &format!("{x} {} m {x} {} l S\n", ys[0], ys[9]);
    }
    let mut runs = String::new();
    let mut mcid = 0;
    let mut run = |runs: &mut String, x: f32, y: f32, size: f32, text: &str| {
        if marked {
            *runs += &format!(
                "/P <</MCID {mcid}>> BDC BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET EMC\n"
            );
            mcid += 1;
        } else {
            *runs += &format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n");
        }
    };
    for (j, head) in [
        "Mode",
        "Button",
        "Description",
        "Actuator",
        "Location",
        "Interface",
    ]
    .iter()
    .enumerate()
    {
        run(&mut runs, XS[j] + 2.0, ys[0] - 10.0, 8.0, head);
    }
    for block in 0..2 {
        for r in 0..4 {
            let y = ys[1 + block * 4 + r] - 10.0;
            if r == 0 {
                run(&mut runs, XS[0] + 2.0, y, 8.0, &format!("Group {block}"));
            }
            run(&mut runs, XS[1] + 2.0, y, 8.0, &format!("K{r}"));
            run(&mut runs, XS[2] + 2.0, y, 8.0, &format!("Item {block}{r}"));
            run(&mut runs, XS[3] + 2.0, y, 8.0, "Kind A");
        }
        let y = ys[1 + block * 4] - 10.0;
        run(&mut runs, XS[4] + 2.0, y, 8.0, "Store");
        // Serial link (I2C), the 2 a subscript run of its own.
        run(&mut runs, XS[5] + 2.0, y, 8.0, "Serial link \\(I");
        run(&mut runs, XS[5] + 53.0, y - 0.9, 6.0, "2");
        run(&mut runs, XS[5] + 56.4, y, 8.0, "C\\)");
    }
    run(&mut runs, 56.7, 500.0, 8.0, "The last line of the page");
    content += &runs;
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

fn markdown(marked: bool) -> String {
    PdfDocument::from_bytes(page(marked))
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap()
}

#[test]
fn test_two_columns_of_cells_spanning_rows_side_by_side_keep_their_text() {
    let md = markdown(false);
    for block in 0..2 {
        assert!(
            md.lines()
                .any(|l| l.starts_with(&format!("| Group {block} |"))
                    && l.contains("| Store |")
                    && l.contains("Serial link")),
            "block {block}'s first row holds both spanning cells: {md}"
        );
    }
    let after = &md[md.find("The last line of the page").unwrap()..];
    assert!(!after.contains("Serial link"), "nothing of the table after the page: {md}");
}

#[test]
fn test_pieces_of_a_cell_marked_apart_are_printed_once() {
    let md = markdown(true);
    let after = &md[md.find("The last line of the page").unwrap()..];
    assert!(!after.contains("C)") && !after.contains("Serial"), "{md}");
    assert_eq!(md.matches("C)").count(), 2, "one per spanning cell: {md}");
}
