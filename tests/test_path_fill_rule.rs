//! Path extraction records the fill rule.
//!
//! ISO 32000-1:2008 §8.5.3.3: `f` fills by the nonzero winding rule and
//! `f*` by the even-odd rule, which paint different areas for the same
//! path: two nested rectangles drawn the same way fill both interiors under
//! nonzero, only the frame between them under even-odd. Extraction kept no
//! rule, so the two came out identical.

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
fn test_even_odd_fill_is_distinguished_from_nonzero() {
    let nonzero = paths("0 g 0 0 100 100 re 20 20 60 60 re f");
    let even_odd = paths("0 g 0 0 100 100 re 20 20 60 60 re f*");
    assert!(!nonzero[0].even_odd_fill);
    assert!(even_odd[0].even_odd_fill);
}

#[test]
fn test_even_odd_fill_and_stroke_is_distinguished() {
    assert!(paths("0 0 100 100 re B*")[0].even_odd_fill);
    assert!(!paths("0 0 100 100 re B")[0].even_odd_fill);
}
