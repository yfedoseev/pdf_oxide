//! A word broken at a line-end hyphen keeps the hyphen only where the
//! document draws that compound with its hyphen inside a line — its own
//! spelling. Halves that are words of the document elsewhere are no such
//! evidence (`every-` / `one` is `everyone`), and a syllable break closes.

use pdf_oxide::converters::ConversionOptions;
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

fn page() -> Vec<u8> {
    let lines = [
        "The minimum-energy state of the field stays low for every one of the runs of the test,",
        "so the ground state sits at the minimum-",
        "energy point of the system and the controllers keep it there with the long con-",
        "trollers that the plant needs, and every-",
        "one of the controllers settles again after the end of the run of the test.",
    ];
    let mut c = String::new();
    for (k, l) in lines.iter().enumerate() {
        let y = 700 - 14 * k;
        c.push_str(&format!("BT /F1 10 Tf 54 {y} Td ({l}) Tj ET\n"));
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ])
}

#[test]
fn test_a_line_end_hyphen_is_kept_only_for_a_compound_the_document_draws() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    let text = doc.extract_text(0).expect("text");
    for (name, out) in [("markdown", &md), ("text", &text)] {
        assert!(
            out.contains("at the minimum-energy point"),
            "{name}: the drawn compound keeps its hyphen: {out}"
        );
        assert!(
            out.contains("with the long controllers"),
            "{name}: a syllable break is closed: {out}"
        );
        assert!(
            out.contains("and everyone of the controllers"),
            "{name}: halves that are words join: {out}"
        );
    }
}
