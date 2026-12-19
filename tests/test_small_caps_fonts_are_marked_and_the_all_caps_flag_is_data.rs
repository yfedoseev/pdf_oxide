//! A run set in a small-caps font (the font descriptor's `/Flags`, ISO
//! 32000-1:2008 Table 123: `SmallCap` bit 18) is marked as such by the
//! converters (§14.8.2.4.3, Table 332: an HTML conversion's `FontVariant`
//! "shall be SmallCaps if the SmallCap flag is set"), when it has a lowercase
//! letter to show as a small capital. The text stays as its codes map it:
//!
//! * HTML: `font-variant: small-caps`; Markdown: the text alone, with no
//!   inline HTML (Markdown has no small caps, and producers set the flag on
//!   faces that are not small caps);
//! * a run of capitals or digits looks the same either way and is not marked;
//! * a heading is styled as a heading and takes no caps markup;
//! * the `AllCap` flag (bit 17) is data on the span only: Table 332 gives it
//!   no conversion, and producers set it on faces that draw lowercase.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Body text here) Tj \
                   0 -20 Td /F2 12 Tf (Lorem Ipsum) Tj \
                   0 -20 Td /F3 12 Tf (Title words) Tj \
                   0 -20 Td /F3 12 Tf (UPPER CASE) Tj \
                   0 -20 Td /F2 12 Tf (2024) Tj \
                   0 -20 Td /F1 12 Tf (More body text after the numbers.) Tj \
                   1 0 0 1 72 760 Tm /F2 24 Tf (Heading Words) Tj \
                   1 0 0 1 72 540 Tm /F3 24 Tf [(Spaced) -400 (title) -400 (line)] TJ ET";
    let font = |name: &str, descriptor: u32| {
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /{name} /Encoding /WinAnsiEncoding \
             /FontDescriptor {descriptor} 0 R >>"
        )
    };
    let descriptor = |name: &str, flags: u32| {
        format!(
            "<< /Type /FontDescriptor /FontName /{name} /Flags {flags} \
             /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 \
             /CapHeight 700 /StemV 80 >>"
        )
    };
    let objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        font("Plain", 8),
        font("PlainSC", 9),
        font("PlainTitling", 10),
        descriptor("Plain", 32),
        descriptor("PlainSC", 32 | (1 << 17)),
        descriptor("PlainTitling", 32 | (1 << 16)),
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
fn test_a_small_caps_run_is_marked_in_html_and_plain_in_markdown() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(
        html.contains("<span style=\"font-variant: small-caps\">Lorem Ipsum</span>"),
        "{html}"
    );
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("Lorem Ipsum") && !md.contains("<span"), "{md}");
    // The text itself is unchanged, and plain text carries no mark.
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Lorem Ipsum") && !text.contains("small-caps"), "{text}");
}

#[test]
fn test_the_all_caps_flag_marks_nothing() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.contains("Title words") && !html.contains("uppercase"), "{html}");
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("Title words") && !md.contains("uppercase"), "{md}");
}

#[test]
fn test_a_small_caps_run_without_lowercase_or_in_a_heading_is_not_marked() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("2024") && !md.contains("small-caps\">2024"), "{md}");
    assert!(md.contains("# Heading Words"), "{md}");
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(!html.contains("small-caps\">2024"), "{html}");
}

#[test]
fn test_a_plain_run_is_not_marked() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("Body text here") && !md.contains(">Body"), "{md}");
}

/// The word spaces a producer sets by wide `TJ` offsets are spaces of the
/// run's own font: they take its caps flags and join the run, instead of
/// standing as runs of their own that break a heading into one per word.
#[test]
fn test_spaces_set_by_offsets_in_a_caps_font_join_their_run() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let texts: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    assert!(texts.iter().any(|t| t.starts_with("Spaced")), "{texts:?}");
    assert!(!texts.contains(&" "), "{texts:?}");
}
