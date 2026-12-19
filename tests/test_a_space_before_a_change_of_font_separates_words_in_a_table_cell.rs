//! A ruled table whose cells read `… in Z3 ` in a regular face and then a
//! bold label in the same text object keeps the word space between them.
//! The run is condensed, so its space advances less than the kerning floor
//! and the next run starts at the space's far edge with no gap: the space
//! glyph the producer drew is the word boundary, not the gap.
//!
//! ISO 32000-1:2008 §9.4.3: the glyphs shown are the text; a space shown is
//! a separator between words.

use pdf_oxide::PdfDocument;

const XS: [f32; 4] = [72.0, 112.0, 292.0, 472.0];
const YS: [f32; 4] = [700.0, 680.0, 660.0, 640.0];
const ROWS: [(&str, &str, &str); 2] = [
    ("Mon", "Run 15mins in Z3 ", "20mins in Z2"),
    ("Tue", "Bike 30mins in Z2 ", "10mins in Z1"),
];

fn page() -> Vec<u8> {
    page_with(0)
}

/// The page, the label drawn `pull` thousandths of an em back into the space
/// before it (a TJ adjustment), as producers that kern into a word space do.
fn page_with(pull: u32) -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    for y in YS {
        c.push_str(&format!("{} {y} m {} {y} l S\n", XS[0], XS[3]));
    }
    for x in XS {
        c.push_str(&format!("{x} {} m {x} {} l S\n", YS[0], YS[3]));
    }
    c.push_str("BT /F1 7 Tf 76 686 Td (Day) Tj ET\n");
    c.push_str("BT /F1 7 Tf 116 686 Td (Week one) Tj ET\n");
    c.push_str("BT /F1 7 Tf 296 686 Td (Week two) Tj ET\n");
    for (k, (day, before, after)) in ROWS.iter().enumerate() {
        let y = 666.0 - 20.0 * k as f32;
        c.push_str(&format!("BT /F1 7 Tf 76 {y} Td ({day}) Tj ET\n"));
        for x in [XS[1] + 4.0, XS[2] + 4.0] {
            c.push_str(&format!(
                "BT 50 Tz /F1 7 Tf {x} {y} Td ({before}) Tj /F2 7 Tf [{pull} (WD)] TJ /F1 7 Tf ( {after}) Tj ET\n"
            ));
        }
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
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
fn test_the_label_after_the_space_is_a_word_of_its_own() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        for glued in ["Z3WD", "Z2WD"] {
            assert!(!out.contains(glued), "{surface}: {out}");
        }
    }
}

#[test]
fn test_the_cell_keeps_the_space_before_the_label() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "one table");
    let cells: Vec<String> = tables[0]
        .rows
        .iter()
        .flat_map(|r| {
            r.cells
                .iter()
                .map(|c| c.text.split_whitespace().collect::<Vec<_>>().join(" "))
        })
        .collect();
    assert!(cells.contains(&"Run 15mins in Z3 WD 20mins in Z2".to_string()), "{cells:?}");
}

#[test]
fn test_a_label_starting_inside_the_space_is_still_a_word_of_its_own() {
    let doc = PdfDocument::from_bytes(page_with(60)).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        for glued in ["Z3WD", "Z2WD"] {
            assert!(!out.contains(glued), "{surface}: {out}");
        }
    }
}
