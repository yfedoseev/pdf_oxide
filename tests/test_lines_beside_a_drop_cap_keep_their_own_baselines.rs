//! Lines set beside a drop cap keep their own baselines.
//!
//! A paragraph opened by an initial several lines deep runs its first lines
//! beside the initial, each on its own baseline. The superscript pass took
//! the initial as a base and every line within half its em above it as a
//! script raised over it, and moved them all onto the initial's baseline:
//! four lines at one y, read as runs drawn over one another, so a word
//! hyphenated at a line end came out with a space after its hyphen.
//!
//! The page: a 60 pt `T` at (42, 344) and four 9 pt lines at x = 82 on
//! baselines 377, 366, 355 and 344, the first ending `read-` and the second
//! starting `ing`.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /F1 60 Tf 1 0 0 1 42 344 Tm (T) Tj ET\n\
                   BT /F1 9 Tf 1 0 0 1 82 377 Tm (he quiet art of slow read-) Tj ET\n\
                   BT /F1 9 Tf 1 0 0 1 82 366 Tm (ing and calm study lets us) Tj ET\n\
                   BT /F1 9 Tf 1 0 0 1 82 355 Tm (see a little further into) Tj ET\n\
                   BT /F1 9 Tf 1 0 0 1 82 344 Tm (the minds of others) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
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

#[test]
fn test_lines_beside_a_drop_cap_keep_their_own_baselines() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let mut ys: Vec<i32> = doc
        .extract_spans(0)
        .unwrap()
        .iter()
        .map(|s| s.bbox.y.round() as i32)
        .collect();
    ys.sort_unstable();
    ys.dedup();
    assert_eq!(
        ys.len(),
        4,
        "four lines, four baselines (the last shared with the initial): {ys:?}"
    );
    let opts = Default::default();
    for (surface, out) in [
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
        ("text", doc.extract_text(0).unwrap()),
    ] {
        assert!(!out.contains("read- ing"), "{surface}: {out}");
        assert!(
            out.contains("The quiet art"),
            "{surface}: the initial begins the first line: {out}"
        );
        assert!(out.find("read-") < out.find("see a little"), "{surface}: line order: {out}");
    }
}
