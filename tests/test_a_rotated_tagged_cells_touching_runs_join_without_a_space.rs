//! The runs of one tagged table cell on a `/Rotate 270` page that touch are
//! joined without a space in Markdown and HTML, as in the page's text.
//!
//! A landscape spreadsheet printed sideways sets a cell as several show
//! strings that abut: `G` then `R`, each run drawn with a quarter-turned text
//! matrix that the page's `/Rotate` turns upright. The cell's runs are already
//! in the displayed frame when the table is built (`page_rotation_applied`
//! records it). Mapping the finished table into the page's reading frame a
//! second time rotated those runs again, so each one stood on a line of its
//! own and the renderer put a space between them: `G R` and `(1 0 )` where the
//! page, `extract_text`, pdftotext and MuPDF read `GR` and `(10)`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A two-by-two tagged table drawn sideways (`Tm [0 -1 1 0]`, reading down
/// the raw page). Cell A1 is `G` and `R`, B1 is `(1`, `0` and `)`, each run
/// starting where the previous one's Helvetica advance ends.
fn tagged_table() -> Vec<u8> {
    let content = b"/TD <</MCID 0>> BDC\n\
        BT /F1 10 Tf 0 -1 1 0 150 280 Tm (G) Tj ET\n\
        BT /F1 10 Tf 0 -1 1 0 150 272.22 Tm (R) Tj ET\n\
        EMC\n\
        /TD <</MCID 1>> BDC\n\
        BT /F1 10 Tf 0 -1 1 0 150 175 Tm (\\(1) Tj ET\n\
        BT /F1 10 Tf 0 -1 1 0 150 166.11 Tm (0) Tj ET\n\
        BT /F1 10 Tf 0 -1 1 0 150 160.55 Tm (\\)) Tj ET\n\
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

#[test]
fn test_a_rotated_tagged_cells_touching_runs_join_without_a_space() {
    let doc = PdfDocument::from_bytes(tagged_table()).expect("the fixture must parse");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("markdown");
    let html = doc.to_html(0, &opts).expect("html");
    for (surface, out) in [("markdown", &md), ("html", &html)] {
        assert!(out.contains("GR"), "{surface} split the cell `GR`: {out}");
        assert!(out.contains("(10)"), "{surface} split the cell `(10)`: {out}");
    }
}
