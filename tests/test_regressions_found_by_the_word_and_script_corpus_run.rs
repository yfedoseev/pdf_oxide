//! Cases a corpus run found while the word, spacing and script rules were
//! reworked, each kept as a synthetic page so the next change meets them in
//! seconds rather than in a corpus run.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A one-page PDF of `content` with the given font objects as F1, F2, …;
/// `extra` objects follow the fonts and may be referenced from them.
fn page(content: &str, fonts: &[String], extra: &[String]) -> Vec<u8> {
    let font_refs: String = (0..fonts.len())
        .map(|k| format!("/F{} {} 0 R ", k + 1, 5 + k))
        .collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << {font_refs}>> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
    ];
    objects.extend(fonts.iter().cloned());
    objects.extend(extra.iter().cloned());
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn helvetica(bold: bool) -> String {
    let face = if bold { "Helvetica-Bold" } else { "Helvetica" };
    format!("<< /Type /Font /Subtype /Type1 /BaseFont /{face} /Encoding /WinAnsiEncoding >>")
}

/// A report's bold label and the value set beside it in the label's size,
/// regular weight, read as one heading line: HTML kept the label as the
/// heading and the value as a paragraph after it, where Markdown, judging
/// the whole line, kept both.
#[test]
fn test_a_heading_line_keeps_the_value_set_beside_its_label() {
    let content = "BT /F1 16 Tf 193 610 Td (Report Number :) Tj ET\n\
                   BT /F2 16 Tf 329 610 Td (R14956064-EP2) Tj ET\n\
                   BT /F2 10 Tf 72 560 Td (The body of the report follows in its own size.) Tj ET\n\
                   BT /F2 10 Tf 72 546 Td (A second line of the body sets the size the heading stands out from.) Tj ET\n";
    let doc =
        PdfDocument::from_bytes(page(content, &[helvetica(true), helvetica(false)], &[])).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    for (surface, out) in [("html", &html), ("markdown", &md)] {
        let line = out
            .lines()
            .find(|l| l.contains("Report Number"))
            .unwrap_or_default();
        assert!(
            line.contains("R14956064-EP2"),
            "{surface}: the value left its heading line: {out}"
        );
    }
}

/// A character chart: a row of single glyphs set an even 0.44 em apart,
/// each its own cell. Letter-spaced text joins glyphs at most 0.4 em apart;
/// these are cells and keep their spaces.
#[test]
fn test_a_character_charts_cells_keep_their_spaces() {
    let mut content = String::new();
    for (k, c) in ["A", "B", "C", "D", "E", "F"].iter().enumerate() {
        // Helvetica capitals are 0.667–0.722 em; a pitch of 1.15 em leaves
        // about 0.44 em between them.
        content
            .push_str(&format!("BT /F1 16 Tf {:.1} 700 Td ({c}) Tj ET\n", 72.0 + 18.4 * k as f32));
    }
    let doc = PdfDocument::from_bytes(page(&content, &[helvetica(false)], &[])).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("A B C D E F"), "{text:?}");
}

/// An OCR'd page set in Courier, its words placed one by one with gaps of a
/// little under a whole cell: each gap is a word space.
#[test]
fn test_ocr_words_in_courier_a_cell_apart_keep_their_spaces() {
    // Courier at 34.17 pt: a cell is 20.5 pt; `in` ends at 850, `use.` at 870.
    let content = "BT /F1 30 Tf 700 700 Td (Still) Tj ET\n\
                   BT /F1 34.17 Tf 809 700 Td (in) Tj ET\n\
                   BT /F1 34.17 Tf 870 700 Td (use.) Tj ET\n";
    let courier = "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_string();
    let bytes = String::from_utf8(page(content, &[courier], &[]))
        .unwrap()
        .replace("/MediaBox [0 0 612 792]", "/MediaBox [0 0 1200 792]");
    let doc = PdfDocument::from_bytes(bytes.into_bytes()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Still in use."), "{text:?}");
}

/// A two-line sentence set in a banner's size over the body, the first line
/// running to the measure: Markdown writes no heading for it.
#[test]
fn test_a_sentence_set_large_over_two_lines_is_no_heading() {
    let content = "BT /F1 16 Tf 72 700 Td (For the clearest view, open this sample bundle in) Tj ET\n\
                   BT /F1 16 Tf 72 680 Td (a recent reader or its tablet edition, or later.) Tj ET\n\
                   BT /F2 10 Tf 72 640 Td (The body of the page follows in its own smaller size, line after line.) Tj ET\n\
                   BT /F2 10 Tf 72 626 Td (A second line of the body sets the size the banner stands out from.) Tj ET\n";
    let doc =
        PdfDocument::from_bytes(page(content, &[helvetica(true), helvetica(false)], &[])).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("clearest")),
        "the banner became a heading: {md}"
    );
    assert!(md.contains("or later."), "{md}");
}
