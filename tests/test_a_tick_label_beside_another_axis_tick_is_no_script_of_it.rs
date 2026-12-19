//! A chart's axes meet at the origin: the vertical axis's `0` ends a little
//! past where the horizontal axis's first tick, `10` with a raised `-3`,
//! begins, the tick 5.5 pt under it in the same size. A run that size, that
//! far off the other's baseline, is no script of it: the two are separate
//! labels. HTML read the tick as raised on the `0`'s line and glued them
//! (`010-3`). A script is set smaller than its base. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const HELVETICA: &str =
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";

fn chart() -> Vec<u8> {
    build(
        "BT /F1 8.77 Tf 1 0 0 1 107.73 249.82 Tm (20) Tj ET\n         BT /F1 8.77 Tf 1 0 0 1 107.73 214.00 Tm (15) Tj ET\n         BT /F1 8.77 Tf 1 0 0 1 107.73 178.00 Tm (10) Tj ET\n         BT /F1 8.77 Tf 1 0 0 1 112.64 143.39 Tm (0) Tj ET\n         BT /F1 8.77 Tf 1 0 0 1 116.34 137.88 Tm (10) Tj ET\n         BT /F1 6.57 Tf 1 0 0 1 126.03 141.11 Tm (-3) Tj ET\n         BT /F1 8.77 Tf 1 0 0 1 178.00 137.88 Tm (0.01) Tj ET\n         BT /F1 8.77 Tf 1 0 0 1 242.27 137.88 Tm (0.1) Tj ET\n         BT /F1 8.77 Tf 1 0 0 1 300.00 137.88 Tm (1) Tj ET\n",
        &[HELVETICA],
    )
}

fn build(content: &str, fonts: &[&str]) -> Vec<u8> {
    let font_refs: String = (0..fonts.len())
        .map(|i| format!("/F{} {} 0 R ", i + 1, i + 5))
        .collect();
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << {font_refs}>> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    objects.extend(fonts.iter().map(|f| f.to_string()));
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_the_origin_tick_and_the_first_axis_tick_stay_apart() {
    let doc = PdfDocument::from_bytes(chart()).expect("open");
    let options = ConversionOptions::default();
    let html = doc.to_html(0, &options).expect("html");
    assert!(!html.contains("010"), "html glued the origin to the tick: {html:?}");
    let md = doc.to_markdown(0, &options).expect("markdown");
    assert!(!md.contains("010"), "markdown glued the origin to the tick: {md:?}");
}
