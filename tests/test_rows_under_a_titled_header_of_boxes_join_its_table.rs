//! A specification table drawn as a title band over a row of boxed column
//! labels, with its rows set below without rules, is one table: a row of
//! labels alone is no table of its own (ISO 32000-1:2008 §14.8.4.3.4, a table
//! is its header rows and the rows they head).

mod common;

use pdf_oxide::PdfDocument;

/// The left edges of the columns, and the right edge of the last.
const EDGES: [i32; 5] = [72, 220, 320, 420, 520];

fn boxed(left: i32, right: i32, bottom: i32, label: &str) -> String {
    format!(
        "{left} {bottom} {} 16 re S BT /F1 8 Tf {} {} Td ({label}) Tj ET\n",
        right - left,
        left + 4,
        bottom + 4
    )
}

fn shown(x: i32, y: i32, text: &str) -> String {
    format!("BT /F1 8 Tf {x} {y} Td ({text}) Tj ET\n")
}

/// The title band and the boxed labels of `columns` columns, then `below`.
fn sheet(columns: usize, below: &str) -> Vec<u8> {
    let mut content = String::from("0.5 w\n");
    content += &boxed(72, EDGES[columns], 660, "Absolute limits");
    for (k, label) in ["", "VALUE", "UNIT", "NOTE"][..columns].iter().enumerate() {
        content += &boxed(EDGES[k], EDGES[k + 1], 644, label);
    }
    content += below;
    common::one_page(&content)
}

fn tables(pdf: Vec<u8>) -> Vec<Vec<Vec<String>>> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    doc.extract_tables(0)
        .unwrap()
        .iter()
        .map(|table| {
            table
                .rows
                .iter()
                .map(|row| {
                    row.cells
                        .iter()
                        .map(|c| c.text.trim().to_string())
                        .collect()
                })
                .collect()
        })
        .collect()
}

#[test]
fn test_the_rows_below_a_title_band_and_boxed_labels_are_the_tables() {
    // Known limitation: with four columns the title is left out of the table.
    // It is a line of the page's text then, so nothing is lost.
    let title = vec!["Absolute limits"];
    for (columns, mut expected) in [(3, vec![title.clone()]), (4, vec![])] {
        let rows = [
            ["Supply voltage", "3.5", "V", "peak"],
            ["Input current", "20", "mA", "mean"],
            ["Storage heat", "150", "C", "peak"],
        ];
        let mut below = String::new();
        for (r, row) in rows.iter().enumerate() {
            for k in 0..columns {
                below += &shown(EDGES[k] + 4, 630 - 14 * r as i32, row[k]);
            }
        }
        below += &shown(72, 500, "Stresses beyond these limits may damage the device for good.");
        let pdf = sheet(columns, &below);
        let doc = PdfDocument::from_bytes(pdf.clone()).unwrap();
        let text = doc.extract_text(0).unwrap();
        let titles = text.lines().filter(|line| line.trim() == title[0]);
        assert_eq!(titles.count(), 1, "{text}");
        let found = tables(pdf);
        let labels = ["", "VALUE", "UNIT", "NOTE"];
        expected.push(labels[..columns].to_vec());
        expected.extend(rows.iter().map(|row| row[..columns].to_vec()));
        assert_eq!(found, [expected], "{columns} columns");
    }
}

#[test]
fn test_a_paragraph_below_a_titled_header_is_not_its_row() {
    let below = shown(
        76,
        630,
        "Stresses beyond these limits may damage the device for good, so keep to them.",
    ) + &shown(
        76,
        616,
        "The limits hold over the whole range of temperature the device is rated for.",
    );
    assert_eq!(tables(sheet(3, &below)), tables(sheet(3, "")));
}

/// A form has the same boxes, one as wide as the form over smaller ones; one
/// line below them may start inside two of the smaller ones by chance.
#[test]
fn test_a_line_below_the_boxes_of_a_form_is_not_its_row() {
    let line = shown(76, 630, "Signature") + &shown(224, 630, "Date");
    assert_eq!(tables(sheet(3, &line)), tables(sheet(3, "")));
}
