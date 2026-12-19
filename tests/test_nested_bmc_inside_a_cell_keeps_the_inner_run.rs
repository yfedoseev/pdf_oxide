//! A nested `/Span BMC` inside a cell's MCID-bearing BDC is still cell text.
//!
//! ISO 32000-1:2008 §14.7.4.2: the marked-content sequence that declared
//! `/MCID` is the unit of association. Nested `BMC`/`BDC` without their own
//! `/MCID` inherit that sequence; they are not a later recycle of the number.
//! Filtering the cell to `min(innermost bdc_seq)` keeps `INNERHELLO` and
//! drops `NESTEDWORLD`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// 2×2 tagged table. Cell (0,0) draws `INNERHELLO` then a nested `/Span BMC`
/// with `NESTEDWORLD`. The other cells are one show each, so the structure
/// tree is the same shape as the first-sequence fixture.
fn nested_bmc_cell_pdf() -> Vec<u8> {
    let content = b"\
/P <</MCID 0>> BDC
BT /F1 10 Tf 60 700 Td (INNERHELLO) Tj ET
/Span BMC
BT /F1 10 Tf 140 700 Td (NESTEDWORLD) Tj ET
EMC
EMC
/P <</MCID 1>> BDC BT /F1 10 Tf 150 700 Td (r0c1) Tj ET EMC
/P <</MCID 2>> BDC BT /F1 10 Tf 60 680 Td (r1c0) Tj ET EMC
/P <</MCID 3>> BDC BT /F1 10 Tf 150 680 Td (r1c1) Tj ET EMC
";

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs = vec![0usize; 16];
    let put = |pdf: &mut Vec<u8>, offs: &mut [usize], id: usize, body: &[u8]| {
        offs[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    put(
        &mut pdf,
        &mut offs,
        1,
        b"<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R >>",
    );
    put(&mut pdf, &mut offs, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    put(
        &mut pdf,
        &mut offs,
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>",
    );
    offs[4] = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    put(
        &mut pdf,
        &mut offs,
        5,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    );
    put(&mut pdf, &mut offs, 6, b"<< /Type /StructTreeRoot /K [7 0 R] >>");
    put(&mut pdf, &mut offs, 7, b"<< /Type /StructElem /S /Table /K [8 0 R 9 0 R] >>");
    put(&mut pdf, &mut offs, 8, b"<< /Type /StructElem /S /TR /K [10 0 R 11 0 R] >>");
    put(&mut pdf, &mut offs, 9, b"<< /Type /StructElem /S /TR /K [12 0 R 13 0 R] >>");
    put(&mut pdf, &mut offs, 10, b"<< /Type /StructElem /S /TD /K 0 /Pg 3 0 R >>");
    put(&mut pdf, &mut offs, 11, b"<< /Type /StructElem /S /TD /K 1 /Pg 3 0 R >>");
    put(&mut pdf, &mut offs, 12, b"<< /Type /StructElem /S /TD /K 2 /Pg 3 0 R >>");
    put(&mut pdf, &mut offs, 13, b"<< /Type /StructElem /S /TD /K 3 /Pg 3 0 R >>");

    let xref = pdf.len();
    let n = 14;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for id in 1..n {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", offs[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn nested_span_inside_a_cell_stays_in_the_cell() {
    let doc = PdfDocument::from_bytes(nested_bmc_cell_pdf()).expect("fixture parses");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let table: Vec<&str> = md.lines().filter(|l| l.starts_with('|')).collect();
    assert!(!table.is_empty(), "the fixture must produce a table: {md}");
    assert!(
        table
            .iter()
            .any(|l| l.contains("INNERHELLO") && l.contains("NESTEDWORLD")),
        "a nested BMC without its own /MCID is the same sequence, not a later \
         recycle — both shows belong in the cell: {md}"
    );

    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("INNERHELLO"), "outer show must appear in extract_text: {text}");
    assert!(text.contains("NESTEDWORLD"), "nested show must appear in extract_text: {text}");
}
