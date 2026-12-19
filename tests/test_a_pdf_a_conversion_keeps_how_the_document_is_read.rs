//! Converting a document to PDF/A in place replaces it with the converted
//! one; the replacement keeps how the caller asked the document to be read.
//! It used to come back with the default options, so a document opened in
//! strict mode was read leniently after the conversion.

use pdf_oxide::compliance::{convert_to_pdf_a, PdfALevel};
use pdf_oxide::parser_config::ParserOptions;
use pdf_oxide::PdfDocument;

fn one_page() -> Vec<u8> {
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>",
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_a_document_read_strictly_stays_strict_after_a_pdf_a_conversion() {
    let mut doc = PdfDocument::from_bytes(one_page()).expect("open");
    doc.set_parser_options(ParserOptions::strict());
    assert!(doc.parser_options().strict);
    convert_to_pdf_a(&mut doc, PdfALevel::A2b).expect("convert");
    assert!(doc.parser_options().strict, "the converted document is read leniently");
}
