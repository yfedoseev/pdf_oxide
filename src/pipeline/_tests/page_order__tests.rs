use super::*;

/// A one-page PDF drawing `content` in Helvetica, its objects at the
/// offsets the cross-reference table gives.
fn page_with(content: &str) -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for o in offsets {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("the page parses")
}

fn texts(ordered: &[OrderedTextSpan]) -> Vec<&str> {
    ordered
        .iter()
        .map(|s| s.span.text.trim())
        .filter(|t| !t.is_empty())
        .collect()
}

#[test]
fn test_an_untagged_page_is_ordered_top_down_whatever_order_it_is_drawn_in() {
    // The body line is drawn first, the title above it last.
    let doc = page_with(
        "BT /F1 11 Tf 72 600 Td (the body line under the title) Tj ET \
             BT /F1 18 Tf 72 700 Td (A Plain Title) Tj ET",
    );
    let ordered = page_reading_order(&doc, 0).expect("ordering succeeds");
    let t = texts(&ordered);
    let title = t
        .iter()
        .position(|s| s.contains("Plain Title"))
        .expect("title read");
    let body = t
        .iter()
        .position(|s| s.contains("body line"))
        .expect("body read");
    assert!(title < body, "{t:?}");
}

#[test]
fn test_a_page_without_text_orders_no_spans() {
    let doc = page_with("0 0 1 rg 72 72 100 100 re f");
    assert!(page_reading_order(&doc, 0)
        .expect("ordering succeeds")
        .is_empty());
}

#[test]
fn test_marked_artifacts_are_left_out_only_when_asked() {
    let doc = page_with(
        "BT /F1 11 Tf 72 700 Td (a line of the page) Tj ET \
             /Artifact BMC BT /F1 9 Tf 72 40 Td (a running foot) Tj ET EMC",
    );
    let all = page_reading_order(&doc, 0).expect("ordering succeeds");
    assert!(texts(&all).iter().any(|s| s.contains("running foot")), "{:?}", texts(&all));
    let content = page_reading_order_no_artifacts(&doc, 0).expect("ordering succeeds");
    let t = texts(&content);
    assert!(t.iter().any(|s| s.contains("line of the page")), "{t:?}");
    assert!(!t.iter().any(|s| s.contains("running foot")), "{t:?}");
}
