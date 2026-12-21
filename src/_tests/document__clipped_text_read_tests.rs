use super::*;

/// One page with `content`, Helvetica as `/F1`.
fn page(content: &str) -> Vec<u8> {
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offs = Vec::new();
    for (i, o) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for o in offs {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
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
fn test_spans_of_a_page_with_clipped_text_cost_one_more_read_and_others_none() {
    let clipped = PdfDocument::from_bytes(page(
        "q 72 600 200 40 re W n BT /F1 12 Tf 80 610 Td (Shown) Tj ET \
             BT /F1 12 Tf 80 500 Td (Hidden) Tj ET Q",
    ))
    .unwrap();
    clipped.extract_text(0).unwrap();
    let before = clipped.content_interpretations();
    let spans = clipped.extract_spans(0).unwrap();
    assert!(spans.iter().any(|s| s.clipped && s.text.contains("Hidden")));
    assert_eq!(clipped.content_interpretations() - before, 1, "one read keeping it");

    let plain = PdfDocument::from_bytes(page("BT /F1 12 Tf 80 610 Td (Shown) Tj ET")).unwrap();
    plain.extract_text(0).unwrap();
    let before = plain.content_interpretations();
    plain.extract_spans(0).unwrap();
    assert_eq!(plain.content_interpretations(), before, "served from the page's reading");
}
