//! A footnote tagged inside a heading is not itself a heading.
//!
//! ISO 32000-1:2008 §14.8.4.5: a `Note` holds an explanatory note such as a
//! footnote; word processors tag it where its reference sits, which for a
//! reference in a heading is inside the `H1`. Every element under a heading
//! inherited the heading's level, so the footnote's paragraph, drawn at the
//! foot of the page, was written as `# …` — and each wrapped line of it as
//! another heading.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A tagged page: `H1` (`General Specifications`, with a footnote reference)
/// whose kids are its text and a `Note > P` holding the footnote drawn at the
/// foot of the page; then a body paragraph.
fn page() -> Vec<u8> {
    let content = "/H1 << /MCID 0 >> BDC BT /F2 16 Tf 72 700 Td (General Specifications) Tj ET EMC\n\
                   /Span << /MCID 1 >> BDC BT /F1 9 Tf 262 708 Td (1) Tj ET EMC\n\
                   /P << /MCID 2 >> BDC BT /F1 10 Tf 72 670 Td (The antenna operates from 2.4 to 2.5 GHz.) Tj ET EMC\n\
                   /P << /MCID 3 >> BDC BT /F1 8 Tf 72 80 Td (1 Typical values are averaged at 25 C.) Tj ET EMC";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 7 0 R /MarkInfo << /Marked true >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        // 7 root, 8 Document, 9 H1, 10 Reference, 11 Note, 12 P (note body),
        // 13 P (body), 14 ParentTree.
        "<< /Type /StructTreeRoot /K 8 0 R /ParentTree 14 0 R /ParentTreeNextKey 1 >>".to_string(),
        "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 13 0 R] >>".to_string(),
        "<< /Type /StructElem /S /H1 /P 8 0 R /Pg 3 0 R /K [0 10 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Reference /P 9 0 R /Pg 3 0 R /K [1 11 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Note /P 10 0 R /K [12 0 R] >>".to_string(),
        "<< /Type /StructElem /S /P /P 11 0 R /Pg 3 0 R /K 3 >>".to_string(),
        "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 >>".to_string(),
        "<< /Nums [0 [9 0 R 10 0 R 13 0 R 12 0 R]] >>".to_string(),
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
fn test_markdown_writes_the_footnote_as_text_not_a_heading() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("Typical values are averaged"), "{md}");
    for line in md.lines() {
        if line.contains("Typical values") {
            assert!(!line.trim_start().starts_with('#'), "the footnote is not a heading:\n{md}");
        }
    }
    // The heading itself stays a heading.
    assert!(
        md.lines()
            .any(|l| l.trim_start().starts_with('#') && l.contains("General Specifications")),
        "{md}"
    );
}

#[test]
fn test_html_writes_the_footnote_outside_a_heading_element() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    for tag in ["h1", "h2", "h3", "h4", "h5", "h6"] {
        let open = format!("<{tag}");
        let mut rest = html.as_str();
        while let Some(i) = rest.find(&open) {
            let close = format!("</{tag}>");
            let end = rest[i..].find(&close).map_or(rest.len(), |e| i + e);
            assert!(!rest[i..end].contains("Typical values"), "{html}");
            rest = &rest[end..];
        }
    }
}
