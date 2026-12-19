//! A smaller run set right after a word on a tagged page is read once.
//!
//! A service mark set small and raised right after its word (`Web` + `SM`)
//! matched the small-caps glue, which appended its text to the word's run.
//! The merge itself was then refused — the two are separate marked-content
//! sequences — so the word's run carried the mark's text and the mark was
//! emitted again on its own: `WebSMSM`.

use pdf_oxide::PdfDocument;

/// A tagged page: one paragraph of three marked-content sequences — `Web`
/// at 12 pt, `SM` at 7 pt raised where `Web` ends (its Helvetica advances,
/// 944 + 556 + 556 per 1000 em), and the rest of the sentence.
fn document() -> Vec<u8> {
    let content = "/P <</MCID 0>> BDC BT /F1 12 Tf 72 700 Td (Web) Tj ET EMC \
                   /P <</MCID 1>> BDC BT /F1 7 Tf 96.672 705 Td (SM) Tj ET EMC \
                   /P <</MCID 2>> BDC BT /F1 12 Tf 110 700 Td (is a service.) Tj ET EMC";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /StructParents 0 /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /StructTreeRoot /K 7 0 R /ParentTree 8 0 R >>".to_string(),
        "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [0 1 2] >>".to_string(),
        "<< /Nums [0 [7 0 R 7 0 R 7 0 R]] >>".to_string(),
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

fn flat(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_a_raised_mark_after_its_word_is_read_once() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", flat(&doc.extract_text(0).unwrap())),
        ("markdown", flat(&doc.to_markdown(0, &opts).unwrap())),
        ("html", flat(&doc.to_html(0, &opts).unwrap())),
    ] {
        assert_eq!(out.matches("SM").count(), 1, "{surface}: {out}");
    }
}
