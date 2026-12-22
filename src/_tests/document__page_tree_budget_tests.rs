use super::*;

/// A root `/Pages` with no `/Count` over `depth` levels, each listing the
/// next three times; the last lists one page: `3^(depth + 1)` paths.
fn shared_levels(depth: usize) -> Vec<u8> {
    let mut objects = vec![
        (1, "<< /Type /Catalog /Pages 2 0 R >>".to_string()),
        (2, "<< /Type /Pages /Kids [3 0 R 3 0 R 3 0 R] >>".to_string()),
    ];
    for level in 0..depth {
        let child = if level + 1 < depth {
            4 + level
        } else {
            3 + depth
        };
        objects.push((
            3 + level,
            format!("<< /Type /Pages /Kids [{child} 0 R {child} 0 R {child} 0 R] >>"),
        ));
    }
    objects.push((3 + depth, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".into()));
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (id, body) in &objects {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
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

/// Within the walk budget each path is a page; past it the count is an
/// error, not the pages reached before the walk stopped.
#[test]
fn test_a_page_count_past_the_walk_budget_is_an_error() {
    let small = PdfDocument::from_bytes(shared_levels(5)).expect("open");
    assert_eq!(small.page_count().expect("count"), 3usize.pow(6));
    let large = PdfDocument::from_bytes(shared_levels(13)).expect("open");
    assert!(
        matches!(large.page_count(), Err(Error::RecursionLimitExceeded(_))),
        "3^14 paths exceed the walk budget"
    );
}
