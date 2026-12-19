//! A comment between drawing blocks does not move the text after it.
//!
//! A comment runs from `%` to the end of the line and is read as white space
//! (ISO 32000-1:2008 §7.2.3), whatever it holds. The page has two labels,
//! each in its own `q … cm … BT … ET Q` block and each preceded by a comment
//! holding `<`, which outside a comment opens a hex string. Read as tokens,
//! the comment swallowed the `q` and `cm` after it, so the second label was
//! drawn where the first is and the two were glued on one line. Expected:
//! two lines, in order, each label whole.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // Each block draws a framed box under its own matrix, then its label.
    let block = |comment: &str, y: u32, label: &str| {
        format!(
            "%% {comment}\nq\n1 0 0 1 20 {y} cm\nq\n0.654 w\n5.3 0 0 -0.13 0 0 cm\n\
             0 0 20 200 re S\nQ\nBT /F1 20 Tf 120 -20 TD ({label})Tj\nET\nQ\n\n"
        )
    };
    let content = format!(
        "BT /F1 30 Tf 200 620 TD (Heading)Tj ET\n\n{}{}",
        block("a>1 & -1<d<0", 570, "Alpha label"),
        block("a>1 & d<-1", 510, "Beta label")
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_labels_after_comments_keep_their_own_lines() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = pdf_oxide::converters::ConversionOptions::default();
    for (surface, out) in [
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(
            !out.contains("labelBeta") && !out.contains("label Beta"),
            "{surface}: glued: {out:?}"
        );
        let a = out
            .find("Alpha label")
            .unwrap_or_else(|| panic!("{surface}: {out:?}"));
        let b = out
            .find("Beta label")
            .unwrap_or_else(|| panic!("{surface}: {out:?}"));
        assert!(a < b, "{surface}: out of order: {out:?}");
    }
    let text = doc.extract_text(0).expect("text");
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(lines, ["Heading", "Alpha label", "Beta label"], "{text:?}");
}
