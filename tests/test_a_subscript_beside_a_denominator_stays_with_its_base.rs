//! A subscript is lowered from the base it starts at the end of (ISO 32000-1
//! §9.4.4). Beside a fraction, the index set of the term that follows stands
//! over the denominator's baseline as an exponent would, and is still the
//! term's: read with the denominator, it left its term and its own second
//! half behind.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// `P(k) = 1/(n - k + 1) I_{{1,...,n}\{s_1,...,s_k}}(s) (6)` between two lines
/// of text, each piece shown where TeX sets it.
fn page() -> Vec<u8> {
    let pieces: &[(&str, f32, f32, f32)] = &[
        (
            "the share of each unit that is left is the same for all of them",
            72.0,
            580.0,
            11.0,
        ),
        ("P\\(k\\) =", 240.0, 545.3, 11.0),
        ("1", 361.0, 552.8, 11.0),
        ("n", 343.1, 537.9, 11.0),
        ("- k + 1", 351.4, 537.9, 11.0),
        ("I", 386.2, 545.3, 11.0),
        ("{", 389.6, 543.0, 8.0),
        ("1", 392.3, 543.0, 8.0),
        (",...,n", 396.8, 543.0, 8.0),
        ("}\\\\{", 412.8, 543.0, 8.0),
        ("s", 420.5, 543.0, 8.0),
        ("1", 424.6, 541.9, 6.0),
        (",...,s", 428.1, 543.0, 8.0),
        ("k", 448.4, 541.6, 6.0),
        ("}", 451.6, 543.0, 8.0),
        ("\\(s\\)", 454.6, 545.3, 11.0),
        ("\\(6\\)", 505.0, 545.3, 11.0),
        (
            "as many units are left as there are places to be filled at the end",
            72.0,
            510.0,
            11.0,
        ),
    ];
    let content: String = pieces
        .iter()
        .map(|(text, x, y, size)| format!("BT /F1 {size} Tf {x} {y} Td ({text}) Tj ET\n"))
        .collect();
    common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ])
}

fn letters(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '\\' | '*' | '_'))
        .map(|c| if c == '₁' { '1' } else { c })
        .collect()
}

#[test]
fn test_an_index_set_beside_a_denominator_is_its_terms() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let options = ConversionOptions::default();
    for text in [
        doc.extract_text(0).expect("text"),
        doc.to_markdown(0, &options).expect("markdown"),
    ] {
        let read = letters(&text);
        assert!(read.contains("I{1,...,n}{s1,...,sk}(s)(6)"), "{text}");
        assert!(read.contains("n-k+1"), "{text}");
    }
}
