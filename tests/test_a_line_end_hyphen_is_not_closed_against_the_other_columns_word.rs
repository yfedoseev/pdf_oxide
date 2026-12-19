//! A two-column page whose rows are read across, one column's wrapped line
//! next to the other's, must not close a line-end hyphen against the next
//! row's first word when that word belongs to the other column.

use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// Row `k` of column one and of column two, each ending in a wrap hyphen.
/// On the first row the second column's baseline sits a fraction of a point off.
fn page() -> Vec<u8> {
    let left = [
        "Protection Agency, 345 Courtland",
        "Street NE., Atlanta, GA 30365. \\(Ala-",
        "bama, Florida, Georgia, Kentucky,",
        "Mississippi, North Carolina, South",
        "Carolina, and Tennessee.\\)",
    ];
    let right = [
        "EPA's interface with other national",
        "and international governmental or-",
        "ganizations; the Office provides",
        "advice to the Administrator on",
        "the programs of the Agency.",
    ];
    let mut c = String::new();
    let mut y = 600.0_f32;
    for k in 0..5 {
        // The columns keep different line pitches, so on some rows their
        // baselines fall within a point of each other.
        let drift = if k == 0 { 0.7 } else { 0.0 };
        c.push_str(&format!("BT /F1 8 Tf 132 {y} Td ({}) Tj ET\n", left[k]));
        c.push_str(&format!("BT /F1 8 Tf 312 {} Td ({}) Tj ET\n", y + drift, right[k]));
        y -= 9.0;
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

#[test]
fn test_a_line_end_hyphen_is_not_closed_against_the_other_columns_word() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(
        !text.contains("orbama") && !text.contains("orgabama"),
        "no word joined across columns: {text}"
    );
    assert!(
        !text.contains("or-bama") && !text.contains("orbama,"),
        "the hyphen is not closed against the other column: {text}"
    );
}
