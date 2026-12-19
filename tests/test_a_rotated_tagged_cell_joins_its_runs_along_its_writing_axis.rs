//! A tagged table cell on a `/Rotate 270` page joins its runs along the
//! cell's writing axis — a guard.
//!
//! A landscape table authored sideways on a portrait media box and turned
//! upright by `/Rotate 270`: every run is drawn with a 90° clockwise text
//! matrix and reads down the raw page, which the display rotation turns
//! into left to right. A producer emits a cell's right-hand run first, and
//! the cell must still read in the order a reader sees. ISO 32000-2
//! §14.8.2.5.1 asks producers for logical order within a marked-content
//! sequence; where one does not give it, the runs' displayed positions do.
//!
//! This passes on the tree it was written against: `postprocess_spans` maps a
//! rotated run's box into the displayed frame as a rectangle, and for every
//! quadrant rotation that map carries the run's advance onto the mapped
//! box's x, so `extract_cell`'s x-order join walks the cell's writing axis.
//! The issue's own reproducer is not in reach; this pins the shape it
//! describes so a change to the mapping or the join is caught.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A two-by-two tagged table drawn sideways. Reading runs down the raw
/// page (`Tm [0 -1 1 0]`), so a run further along the line has a smaller
/// raw y. Cell B1 (MCID 1) is emitted `second` first, `first` after it.
fn tagged_table() -> Vec<u8> {
    let content = b"/TD <</MCID 0>> BDC\n\
        BT /F1 10 Tf 0 -1 1 0 150 280 Tm (Hello) Tj ET\n\
        BT /F1 10 Tf 0 -1 1 0 150 248 Tm (World) Tj ET\n\
        EMC\n\
        /TD <</MCID 1>> BDC\n\
        BT /F1 10 Tf 0 -1 1 0 150 135 Tm (second) Tj ET\n\
        BT /F1 10 Tf 0 -1 1 0 150 175 Tm (first) Tj ET\n\
        EMC\n\
        /TD <</MCID 2>> BDC\n\
        BT /F1 10 Tf 0 -1 1 0 120 280 Tm (A2) Tj ET\n\
        EMC\n\
        /TD <</MCID 3>> BDC\n\
        BT /F1 10 Tf 0 -1 1 0 120 175 Tm (B2) Tj ET\n\
        EMC\n"
        .to_vec();

    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 7 0 R \
           /MarkInfo << /Marked true >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 300] /Rotate 270 /Contents 4 0 R \
           /StructParents 0 /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /Nums >>".to_vec(),
        b"<< /Type /StructTreeRoot /K [8 0 R] >>".to_vec(),
        b"<< /Type /StructElem /S /Table /P 7 0 R /K [9 0 R 10 0 R] >>".to_vec(),
        b"<< /Type /StructElem /S /TR /P 8 0 R /K [11 0 R 12 0 R] >>".to_vec(),
        b"<< /Type /StructElem /S /TR /P 8 0 R /K [13 0 R 14 0 R] >>".to_vec(),
        b"<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K [0] >>".to_vec(),
        b"<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K [1] >>".to_vec(),
        b"<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K [2] >>".to_vec(),
        b"<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K [3] >>".to_vec(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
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

/// Every cell's text, row by row, read back out of the Markdown table.
fn cells() -> Vec<Vec<String>> {
    let doc = PdfDocument::from_bytes(tagged_table()).expect("the fixture must parse");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    md.lines()
        .filter(|l| l.trim_start().starts_with('|'))
        .filter(|l| {
            !l.trim()
                .trim_matches('|')
                .chars()
                .all(|c| matches!(c, '-' | ':' | '|' | ' '))
        })
        .map(|l| {
            l.trim()
                .trim_matches('|')
                .split('|')
                .map(|c| c.trim().to_string())
                .collect()
        })
        .collect()
}

#[test]
fn test_the_cells_runs_read_along_the_writing_axis() {
    let rows = cells();
    assert!(!rows.is_empty(), "the tagged table is emitted");
    let all: Vec<String> = rows.iter().flatten().cloned().collect();
    let a1 = all
        .iter()
        .find(|c| c.contains("Hello"))
        .cloned()
        .unwrap_or_default();
    let b1 = all
        .iter()
        .find(|c| c.contains("first"))
        .cloned()
        .unwrap_or_default();
    assert_eq!(a1, "Hello World", "cell A1 reads along its writing axis; cells: {all:?}");
    assert_eq!(
        b1, "first second",
        "cell B1's runs, emitted out of order, read along its writing axis; cells: {all:?}"
    );
}
