//! A word hyphenated at the foot of one column and finished at the head of
//! the next is rejoined.
//!
//! Every wrap closer required the continuation about one line below, so a
//! word broken across a column break — `govern-` at the bottom of the left
//! column, `ment` at the top of the right — stayed broken, with the column
//! break between its halves, on every surface.

use pdf_oxide::PdfDocument;

/// Two columns of ten lines; the left one ends `the govern-`, the right one
/// begins `ment of the day`.
fn page() -> Vec<u8> {
    let left: Vec<String> = (0..9)
        .map(|i| format!("Left column line {i} of steady running text"))
        .chain(["and so the policy of the govern-".to_string()])
        .collect();
    let right: Vec<String> = ["ment of the day was kept in place".to_string()]
        .into_iter()
        .chain((1..10).map(|i| format!("Right column line {i} of more running text")))
        .collect();
    let mut content = String::new();
    for (x, lines) in [(72, &left), (320, &right)] {
        for (i, line) in lines.iter().enumerate() {
            content
                .push_str(&format!("BT /F1 10 Tf {x} {} Td ({line}) Tj ET\n", 700 - 14 * i as i32));
        }
    }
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

#[test]
fn test_a_word_broken_across_a_column_break_reads_whole_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let flat = out.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(flat.contains("government of the day"), "{surface}: {flat}");
    }
}
