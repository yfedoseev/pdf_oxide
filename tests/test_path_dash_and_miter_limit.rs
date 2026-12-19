//! Path extraction keeps the dash pattern and the miter limit.
//!
//! ISO 32000-1:2008 §8.4.3.6 (`d`) and §8.4.3.5 (`M`) set the line dash
//! pattern and the miter limit in the graphics state, and `q`/`Q` save and
//! restore them like the other line parameters. Extraction never read
//! either operator, so a dashed rule came out solid and every path carried
//! no miter limit.

use pdf_oxide::PdfDocument;

/// A one-page document whose content stream is `content`.
fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_string(),
        format!(
            "<< /Length {} >>
stream
{content}
endstream",
            content.len()
        ),
    ];
    let mut pdf = b"%PDF-1.4
"
    .to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            format!(
                "{} 0 obj
{o}
endobj
",
                i + 1
            )
            .as_bytes(),
        );
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(
        format!(
            "xref
0 {n}
0000000000 65535 f 
"
        )
        .as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(
            format!(
                "{off:010} 00000 n 
"
            )
            .as_bytes(),
        );
    }
    pdf.extend_from_slice(
        format!(
            "trailer
<< /Size {n} /Root 1 0 R >>
startxref
{xref}
%%EOF
"
        )
        .as_bytes(),
    );
    pdf
}

fn paths(content: &str) -> Vec<pdf_oxide::elements::PathContent> {
    PdfDocument::from_bytes(page(content))
        .unwrap()
        .extract_paths(0)
        .unwrap()
}

#[test]
fn test_dash_pattern_is_recorded() {
    let p = paths("[3 1] 0 d 0 0 m 100 0 l S");
    assert_eq!(p[0].dash_pattern, Some((vec![3.0, 1.0], 0.0)));
}

#[test]
fn test_dash_pattern_is_restored_by_q_and_q() {
    let p = paths("q [3 1] 2 d 0 0 m 100 0 l S Q 0 10 m 100 10 l S");
    assert_eq!(p[0].dash_pattern, Some((vec![3.0, 1.0], 2.0)));
    assert_eq!(p[1].dash_pattern, None, "a solid line after Q");
}

#[test]
fn test_miter_limit_is_recorded() {
    let p = paths("1 M 1 w 0 0 m 20 0 l 21 40 l S 0 50 m 10 50 l S");
    assert_eq!(p[0].miter_limit, 1.0);
    let p = paths("0 0 m 10 0 l S");
    assert_eq!(p[0].miter_limit, 10.0, "Table 52 default");
}
