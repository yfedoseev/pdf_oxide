//! A tagged scan whose text layer is unmarked reads by column on `.text`.
//!
//! A digitisation producer tags each page's image as a `/Figure` and leaves
//! the OCR text layer unmarked. The plain-text assembler took the document
//! for tagged and assembled the page in structure order — but the structure
//! tree names none of the page's text, so every run fell into the "spans
//! without MCID" appendix, which sorts by row. A four-column newspaper page
//! read straight across its columns, line by line, while every reference
//! engine reads it column by column.
//!
//! A structure tree that claims none of a page's text says nothing about
//! its reading order (ISO 32000-1:2008 §14.8.2.3.1 makes the tree the
//! order of the content it contains); such a page is assembled
//! geometrically, as an untagged page is.

use pdf_oxide::PdfDocument;

const LEFT: [&str; 8] = [
    "The council met at ten in the",
    "morning and heard the petition",
    "of the harbour board for a new",
    "pier at the eastern quay. The",
    "surveyor reported that the old",
    "timbers were unsound and that",
    "the cost of repair would exceed",
    "the cost of building anew.",
];
const RIGHT: [&str; 8] = [
    "Prices at the corn exchange",
    "were steady through the week,",
    "wheat holding at last month's",
    "figure while barley eased by a",
    "shilling. Oats were scarce and",
    "dearer, the northern crop having",
    "come in light. Wool remained",
    "unsold for want of buyers.",
];

fn page() -> Vec<u8> {
    let mut c = String::new();
    for i in 0..8 {
        let y = 700.0 - 12.0 * i as f32;
        c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 60 {y:.1} Tm ({}) Tj ET\n", LEFT[i]));
        c.push_str(&format!("BT /F1 10 Tf 1 0 0 1 320 {y:.1} Tm ({}) Tj ET\n", RIGHT[i]));
    }
    build_page(&c)
}

/// A tagged document whose structure tree holds one `/Figure` for the page
/// scan, marked-content id 0; the OCR text layer is not marked.
fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /StructParents 0 /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /StructTreeRoot /K [7 0 R] /ParentTree << /Nums [0 [7 0 R]] >> >>".to_vec(),
        b"<< /Type /StructElem /S /Figure /P 6 0 R /Pg 3 0 R /K 0 >>".to_vec(),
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

#[test]
fn test_the_columns_read_one_after_the_other() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let left = LEFT.join(" ");
    let right = RIGHT.join(" ");
    assert!(
        flat.contains(&left) && flat.contains(&right),
        "each column reads whole, one after the other; got:\n{text}"
    );
}
