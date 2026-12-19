//! A register block reads as its tables, in page order, with each field row
//! in its table and the next register's heading outside it.
//!
//! The page: two register blocks one under the other. Each is a heading, an
//! offset line and a description, then a bit grid of filled cells (a label
//! cell and one narrow cell per bit, for the bit numbers, the field ids and
//! the reset value), a field header of filled cells, and one field row set
//! under it without a box. The field row was left out of its table, its
//! description printed at the end of the page.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// (heading, offset, description, reset, bits, field, field description)
const BLOCKS: &[(&str, &str, &str, &str, &str, &str, &str)] = &[
    (
        "1.1 LEVELA",
        "0x13",
        "Threshold of the first band",
        "0xA4",
        "10100100",
        "LEVELHIGH",
        "Upper level of the band",
    ),
    (
        "1.2 LEVELB",
        "0x14",
        "Threshold of the second band",
        "0x54",
        "01010100",
        "LEVELLOW",
        "Lower level of the band",
    ),
];

fn page() -> Vec<u8> {
    let mut fills = String::new();
    let mut runs = String::new();
    let fill = |out: &mut String, g: f32, x: f32, y: f32, w: f32| {
        *out += &format!("{g} {g} {g} rg {x} {y} {w} 13.5 re f\n");
    };
    let run = |out: &mut String, size: f32, x: f32, y: f32, text: &str| {
        *out += &format!("/F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj\n");
    };
    let mut top = 760.0f32;
    for (name, offset, description, reset, bits, field, field_description) in BLOCKS {
        run(&mut runs, 14.0, 85.0, top, name);
        run(&mut runs, 10.5, 85.0, top - 24.0, &format!("Address offset: {offset}"));
        run(&mut runs, 10.5, 85.0, top - 43.0, description);
        let grid = top - 80.0;
        let rows = [
            ("Bit number".to_string(), "76543210"),
            ("ID".to_string(), "AAAAAAAA"),
            (format!("Reset {reset}"), *bits),
        ];
        for (r, (label, values)) in rows.iter().enumerate() {
            let y = grid - r as f32 * 14.0;
            fill(&mut fills, 0.87, 85.0, y, 380.0);
            for (i, v) in values.chars().enumerate() {
                let x = 465.0 + 9.12 * i as f32;
                fill(&mut fills, if r < 2 { 0.87 } else { 0.95 }, x, y, 9.12);
                run(&mut runs, 7.0, x + 2.0, y + 4.0, &v.to_string());
            }
            run(&mut runs, 7.0, 87.0, y + 4.0, label);
        }
        let header = grid - 3.0 * 14.0;
        for (x, w, text) in [
            (85.0f32, 21.28f32, "ID"),
            (106.32, 18.24, "R/W"),
            (124.56, 60.8, "Field"),
            (185.36, 60.8, "Value ID"),
            (246.16, 72.96, "Value"),
            (319.12, 218.88, "Description"),
        ] {
            fill(&mut fills, 0.64, x, header, w);
            run(&mut runs, 7.0, x + 2.0, header + 4.0, text);
        }
        let row = header - 13.5 + 4.0;
        for (x, text) in [
            (87.04f32, "A"),
            (108.32, "RW"),
            (126.56, field),
            (321.12, field_description),
        ] {
            run(&mut runs, 7.0, x, row, text);
        }
        top = header - 13.5 - 30.0;
    }
    let content = format!("{fills}0 g\nBT\n{runs}ET\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] /Contents 4 0 R \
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

#[test]
fn test_a_field_row_set_under_its_header_is_a_row_of_its_table() {
    let md = PdfDocument::from_bytes(page())
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    for (_, _, _, _, _, field, field_description) in BLOCKS {
        assert!(
            md.lines().any(|l| l.starts_with("| A | RW | ")
                && l.contains(field)
                && l.contains(field_description)),
            "{field} is a row of its table with its description: {md}"
        );
    }
}

#[test]
fn test_a_register_block_reads_in_page_order_with_its_reset_label_in_its_row() {
    let md = PdfDocument::from_bytes(page())
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    let at = |needle: &str| {
        md.find(needle)
            .unwrap_or_else(|| panic!("{needle} in {md}"))
    };
    // First block's field row, then the second block's heading, then its grid.
    assert!(at("LEVELHIGH") < at("1.2 LEVELB"), "{md}");
    assert!(at("1.2 LEVELB") < at("Reset 0x54"), "{md}");
    assert!(at("Upper level of the band") < at("1.2 LEVELB"), "{md}");
    // The heading is not a table's row, and the reset label is in its row.
    assert!(
        !md.lines()
            .any(|l| l.starts_with('|') && l.contains("1.2 LEVELB")),
        "{md}"
    );
    for reset in ["Reset 0xA4", "Reset 0x54"] {
        assert!(
            md.lines()
                .any(|l| l.starts_with('|') && l.contains(reset) && l.matches('|').count() >= 9),
            "{reset} heads its row of bits: {md}"
        );
    }
}

#[test]
fn test_the_tables_of_a_register_page_come_top_first() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 4, "a bit grid and a field table per block");
    let tops: Vec<f32> = tables
        .iter()
        .map(|t| t.bbox.map_or(f32::NAN, |b| b.y + b.height))
        .collect();
    assert!(tops.windows(2).all(|w| w[0] > w[1]), "top to bottom: {tops:?}");
}
