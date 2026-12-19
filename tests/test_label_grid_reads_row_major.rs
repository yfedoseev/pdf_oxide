//! A grid of short labels reads row by row on `extract_text`, whatever order
//! the content stream drew its columns in.
//!
//! No clause governs this: §14.8.2.3 asks a *conforming writer* for reading
//! order in a *tagged* file, and this page is untagged. The claim rests on
//! what the page is — twenty rows of three labels each, every cell a single
//! word, rows five line-heights apart — and on the fact that poppler, MuPDF
//! and pdfium all emit it row-major, byte for byte alike. The
//! converters already agreed with them: `to_markdown` found the grid and
//! wrote it as a table, row-major, while `extract_text` kept the column-major
//! stream order because the x-centre histogram in `is_multi_column_page` read
//! three aligned columns of labels as three columns of prose.
//!
//! What separates a label grid from a three-column body is not the gutters —
//! both have them — but the rows: a grid row is several short cells with
//! wide gaps between them, and its rows sit far apart; a prose row is one run
//! per column at ordinary leading. The counter-case pins that.

use pdf_oxide::PdfDocument;

/// Three columns of single-word labels, drawn column by column as the
/// producer did; the intended reading is across each row.
const COLS: [f32; 3] = [10.0, 210.0, 410.0];
const ROWS: usize = 20;
const TOP: f32 = 1150.0;
const PITCH: f32 = 60.0;

/// Sixty invented plant-cultivar names, row-major.
fn labels() -> Vec<String> {
    let stems = [
        "Amber", "Birch", "Cedar", "Dune", "Ember", "Fjord", "Gale", "Heath", "Iris", "Jade",
        "Kelp", "Lark", "Moss", "Nettle", "Opal", "Pine", "Quill", "Reed", "Sage", "Thorn",
    ];
    let tails = ["leaf", "wood", "vale"];
    (0..ROWS * 3)
        .map(|i| format!("{}{}", stems[i / 3], tails[i % 3]))
        .collect()
}

fn pdf_with(content: String, height: f32) -> Vec<u8> {
    let content = content.into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {height}] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
        )
        .into_bytes(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// The label grid, each label under a small grey swatch, drawn one column
/// at a time.
fn label_grid_page() -> Vec<u8> {
    let labels = labels();
    let mut c = String::new();
    for (ci, x) in COLS.iter().enumerate() {
        for r in 0..ROWS {
            let y = TOP - r as f32 * PITCH;
            c.push_str(&format!("0.6 g {x} {} 40 30 re f 0 g\n", y + 16.0));
            c.push_str(&format!("BT /F1 12 Tf {x} {y} Td ({}) Tj ET\n", labels[r * 3 + ci]));
        }
    }
    pdf_with(c, 1200.0)
}

/// The counter-case: three columns of prose lines at ordinary leading, drawn
/// column by column. This must stay column-major.
fn three_column_prose_page() -> Vec<u8> {
    let lines = [
        "The orchard rows were planted in",
        "the spring of that year and the",
        "first fruit came after three long",
        "seasons of patient pruning by the",
        "gardener who kept the ledger for",
        "every tree along the low wall by",
        "the lane and noted each blossom",
        "in a hand that grew smaller with",
        "the years until the entries were",
        "barely legible to anyone but her",
        "and the ledger itself became the",
        "record of the orchard as much as",
        "the trees were and when the wall",
        "fell in the storm the pages were",
        "what told the family where each",
        "cultivar had stood and which had",
        "borne well in the dry years and",
        "which had needed the extra water",
        "carried up from the brook in the",
        "long buckets that hung in the shed",
    ];
    let mut c = String::new();
    for x in [36.0, 216.0, 396.0] {
        for (r, line) in lines.iter().enumerate() {
            let y = 700.0 - r as f32 * 12.0;
            c.push_str(&format!("BT /F1 9 Tf {x} {y} Td ({line}) Tj ET\n"));
        }
    }
    pdf_with(c, 792.0)
}

fn words(pdf: Vec<u8>) -> Vec<String> {
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    doc.extract_text(0)
        .expect("extracts")
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

#[test]
fn test_label_grid_reads_row_major_in_extract_text() {
    let got = words(label_grid_page());
    let want = labels();
    assert_eq!(got.len(), want.len(), "every label is present once: {got:?}");
    assert_eq!(
        &got[..6],
        &want[..6],
        "the first two rows read across, not down the first column"
    );
    assert_eq!(got, want, "the whole grid reads row by row");
}

#[test]
fn test_three_column_prose_still_reads_column_by_column() {
    let got = words(three_column_prose_page());
    let text = got.join(" ");
    assert!(
        text.starts_with("The orchard rows were planted in the spring of that year"),
        "the first column's second line follows its first: {}",
        &text[..120.min(text.len())]
    );
}
