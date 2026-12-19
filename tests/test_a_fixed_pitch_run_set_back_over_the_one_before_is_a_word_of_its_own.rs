//! A chart's labels set in a fixed-pitch face, so that HTML writes their lines
//! as a block of code. An axis title ends past where a tick label beside it
//! begins, the tick a little under the title's baseline: the two share a code
//! line, and the tick, starting back over the title, is a word of its own.
//! Fixed-pitch glyphs never overlap, so a run that starts before the last one
//! ends is no continuation of it. Read with no gap it glued the title's last
//! word to the tick. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const COURIER: &str =
    "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>";

/// `FLOWRATE,` runs from 69.60 to 107.18 (nine 4.176 pt cells); `2000`
/// starts at 102.12, 2.16 pt under its baseline.
fn chart() -> Vec<u8> {
    build(
        "BT /F1 6.96 Tf 1 0 0 1 102.12 440.00 Tm (20,000) Tj ET\n         BT /F1 6.96 Tf 1 0 0 1 102.12 417.60 Tm (5000) Tj ET\n         BT /F1 6.96 Tf 1 0 0 1 69.60 380.40 Tm (FLOWRATE,) Tj ET\n         BT /F1 6.96 Tf 1 0 0 1 102.12 378.24 Tm (2000) Tj ET\n         BT /F1 6.96 Tf 1 0 0 1 76.80 352.86 Tm (IN LITRES PER HOUR) Tj ET\n         BT /F1 6.96 Tf 1 0 0 1 102.12 348.54 Tm (1000) Tj ET\n         BT /F1 6.96 Tf 1 0 0 1 102.12 320.00 Tm (500) Tj ET\n",
        &[COURIER],
    )
}

/// One line of a fixed-pitch report: its right-hand label drawn first, the
/// left-hand one after it, on one baseline.
fn report_row() -> Vec<u8> {
    build(
        "BT /F1 8 Tf 1 0 0 1 14 700 Tm (Report Header Line) Tj ET\n         BT /F1 8 Tf 1 0 0 1 136 678 Tm (Group Name) Tj ET\n         BT /F1 8 Tf 1 0 0 1 14 678 Tm (Group No.) Tj ET\n         BT /F1 8 Tf 1 0 0 1 14 656 Tm (------------------------) Tj ET\n",
        &[COURIER],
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
fn test_a_tick_set_back_over_an_axis_title_is_a_word_of_its_own() {
    let doc = PdfDocument::from_bytes(chart()).expect("open");
    let options = ConversionOptions::default();
    let html = doc.to_html(0, &options).expect("html");
    assert!(!html.contains("FLOWRATE,2000"), "html glued the tick: {html:?}");
    assert!(html.contains("FLOWRATE,") && html.contains("2000"), "{html:?}");
    let md = doc.to_markdown(0, &options).expect("markdown");
    assert!(!md.contains("FLOWRATE,2000"), "markdown glued the tick: {md:?}");
}

#[test]
fn test_two_labels_of_a_fixed_pitch_row_drawn_right_first_stay_apart() {
    let doc = PdfDocument::from_bytes(report_row()).expect("open");
    let options = ConversionOptions::default();
    let html = doc.to_html(0, &options).expect("html");
    assert!(
        !html.contains("NameGroup") && !html.contains("No.Group"),
        "html glued the labels: {html:?}"
    );
}
