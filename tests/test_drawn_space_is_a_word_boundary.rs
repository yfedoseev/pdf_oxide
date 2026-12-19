//! A space the producer drew is a word boundary, however narrow its advance.
//!
//! ISO 32000-1:2008 §9.4.3: a show operator paints the glyphs it is given.
//! When one of them is a space, the producer has said where the word ends,
//! and the geometric word merge must not glue the two words back together
//! because the space happens to be narrow. A condensed 5.5 pt magazine face
//! advances its space 0.99 pt, leaving 0.43 pt between `Run` and `60mins` —
//! under the 0.15 em kerning floor the merge uses when it has no better
//! evidence — and `extract_words` returned `Run60mins`; the table built from
//! those words read `Run60minsWU25minsinZ2` on `.text`, `.md` and `.html`.
//!
//! Two producer shapes carry the same statement: a space glyph inside the
//! show string, and a whitespace-only show string of its own between two
//! words. Both are covered, in `extract_words` and in the table cell built
//! from them.

use pdf_oxide::PdfDocument;

/// Helvetica with a narrow space: `/Widths` gives code 32 an advance of
/// 100/1000 em, so at 10 pt a space is 1 pt wide and the gap it leaves
/// between two words is well under the 1.5 pt kerning floor.
fn page(content: &str) -> Vec<u8> {
    // WinAnsi codes 32..=122; every glyph 556 except the space.
    let mut widths = String::from("[100");
    for _ in 33..=122 {
        widths.push_str(" 556");
    }
    widths.push(']');
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
             /FirstChar 32 /LastChar 122 /Widths {widths} /FontDescriptor 6 0 R >>"
        )
        .into_bytes(),
        b"<< /Type /FontDescriptor /FontName /Helvetica /Flags 32 /FontBBox [-166 -225 1000 931] \
           /ItalicAngle 0 /Ascent 718 /Descent -207 /CapHeight 718 /StemV 88 >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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

fn words_of(pdf: Vec<u8>) -> Vec<String> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.extract_words(0)
        .expect("words")
        .into_iter()
        .map(|w| w.text)
        .collect()
}

#[test]
fn test_a_narrow_space_glyph_inside_the_string_ends_the_word() {
    let words = words_of(page("BT /F1 10 Tf 40 100 Td (Run 60mins WU) Tj ET"));
    assert_eq!(
        words,
        vec!["Run", "60mins", "WU"],
        "a 1 pt space is still a space; the words are not re-glued by the kerning floor"
    );
}

#[test]
fn test_a_whitespace_only_string_between_two_words_ends_the_word() {
    // `Run` 3 glyphs at 5.56 pt = 16.68 pt; the space string sits right
    // after it and the next word right after the 1 pt space.
    let words =
        words_of(page("BT /F1 10 Tf 40 100 Td (Run) Tj 16.68 0 Td ( ) Tj 1 0 Td (60mins) Tj ET"));
    assert_eq!(words, vec!["Run", "60mins"]);
}

#[test]
fn test_a_kerned_seam_with_no_space_still_joins() {
    // The control: two show strings 0.3 pt apart with no space glyph between
    // them are one word split at a kerning seam, and must still be joined.
    let words = words_of(page("BT /F1 10 Tf 40 100 Td (Cre) Tj 16.98 0 Td (dit) Tj ET"));
    assert_eq!(words, vec!["Credit"]);
}

#[test]
fn test_the_table_cell_built_from_those_words_keeps_the_spaces() {
    // A ruled 2x2 grid whose cells hold space-separated words drawn with the
    // narrow space; the cell text must read as the page does.
    let content = "0.5 w 40 60 m 360 60 l S 40 120 m 360 120 l S 40 180 m 360 180 l S \
                   40 60 m 40 180 l S 200 60 m 200 180 l S 360 60 m 360 180 l S\n\
                   BT /F1 10 Tf 45 150 Td (Run 60mins WU) Tj ET\n\
                   BT /F1 10 Tf 205 150 Td (Bike 2hr ride) Tj ET\n\
                   BT /F1 10 Tf 45 90 Td (Swim 500m easy) Tj ET\n\
                   BT /F1 10 Tf 205 90 Td (Rest day) Tj ET";
    let doc = PdfDocument::from_bytes(page(content)).expect("open");
    let tables = doc.extract_tables(0).expect("tables");
    let cells: Vec<String> = tables
        .iter()
        .flat_map(|t| {
            t.rows
                .iter()
                .flat_map(|r| r.cells.iter().map(|c| c.text.trim().to_string()))
        })
        .filter(|t| !t.is_empty())
        .collect();
    assert!(
        cells.contains(&"Run 60mins WU".to_string()),
        "the cell keeps the drawn spaces; cells were {cells:?}"
    );
    assert!(!cells.iter().any(|c| c.contains("Run60mins")), "no re-glued cell: {cells:?}");
}
