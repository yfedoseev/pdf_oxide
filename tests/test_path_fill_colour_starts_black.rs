//! A fill before any colour operator is black.
//!
//! ISO 32000-1:2008 Table 52: the nonstroking colour starts as DeviceGray
//! black. Path extraction started it as no colour, so a path filled before
//! any `g`/`rg`/`k` came out with no fill colour, as if it were not filled.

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
fn test_fill_without_a_colour_operator_is_black() {
    let p = paths("0 0 50 50 re f");
    assert_eq!(p.len(), 1);
    let c = p[0].fill_color.expect("filled");
    assert_eq!((c.r, c.g, c.b), (0.0, 0.0, 0.0));
}

#[test]
fn test_a_set_fill_colour_is_kept() {
    let p = paths("1 0 0 rg 0 0 50 50 re f");
    let c = p[0].fill_color.expect("filled");
    assert_eq!((c.r, c.g, c.b), (1.0, 0.0, 0.0));
}
