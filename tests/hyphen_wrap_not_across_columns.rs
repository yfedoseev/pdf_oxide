//! A line ending on a wrap hyphen is rejoined only to its own continuation.
//!
//! A word hyphenated at a line end continues at the left edge of the same
//! column. When the reading order instead reaches a run from another column
//! that starts well left of where the hyphenated line began, the two are
//! different words, and closing the hyphen across that seam invents a token
//! neither column has — ISO 32000-1:2008 §14.8.2.2.3 says text
//! discontinuities shall not be run together.
//!
//! Each page's lines are drawn in a standard font, in the order the reading
//! order visits them. The evidence of another column is a gutter on the
//! hyphenated line's own row that the row above continues; a lone hyphenated
//! line followed by one further left is a short wrap as often as a column
//! change, and is left to join.
//!
//! The pages are tagged, and a tagged page keeps a line-end hyphen unless its
//! document shows it divides words at U+002D; a page whose wrap is an
//! ordinary word also draws that word whole, as the documents these come
//! from do.

use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman \
         /Encoding /WinAnsiEncoding >>"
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

fn text(lines: &[(f32, f32, &str)]) -> String {
    let content: String = lines
        .iter()
        .map(|(x, y, t)| format!("BT /F1 10 Tf {x} {y} Td ({t}) Tj ET\n"))
        .collect();
    let doc = PdfDocument::from_bytes(page(&content)).unwrap();
    doc.extract_text(0).unwrap()
}

#[test]
fn test_hyphen_wrap_in_one_column_still_joins() {
    let t = text(&[
        (72.0, 700.0, "the panel asked how the com-"),
        (72.0, 688.0, "mittee met to agree"),
    ]);
    assert!(t.contains("committee"), "{t:?}");
}

#[test]
fn test_hyphen_wrap_after_an_indented_first_line_still_joins() {
    // A paragraph's first line is indented 2 em; its wrap returns to the margin.
    let t = text(&[
        (92.0, 700.0, "The panel asked how the com-"),
        (72.0, 688.0, "mittee met to agree"),
    ]);
    assert!(t.contains("committee"), "{t:?}");
}

/// A tagged page whose structure order visits the lines as given, each line
/// its own marked-content sequence under one `P`.
fn tagged_text(lines: &[(f32, f32, &str)]) -> String {
    let sized: Vec<(f32, f32, f32, &str)> =
        lines.iter().map(|&(x, y, t)| (x, y, 10.0, t)).collect();
    tagged_text_sized(&sized)
}

/// [`tagged_text`] with each line's font size given.
fn tagged_text_sized(lines: &[(f32, f32, f32, &str)]) -> String {
    let content: String = lines
        .iter()
        .enumerate()
        .map(|(i, (x, y, size, t))| {
            format!("/P <</MCID {i}>> BDC BT /F1 {size} Tf {x} {y} Td ({t}) Tj ET EMC\n")
        })
        .collect();
    let kids: String = (0..lines.len()).map(|i| format!("{i} ")).collect();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman \
         /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /StructTreeRoot /K [7 0 R] >>".to_string(),
        format!("<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [{kids}] >>"),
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
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_hyphen_line_in_a_mixed_row_is_not_closed_onto_the_other_column() {
    // The structure order reads the two columns row by row, so the output
    // line that ends `com-` began in the left column; the gutter between the
    // columns runs down from the rows above, the hyphenated run's own line
    // began at 320, and the next run read starts at 72.
    let t = tagged_text(&[
        (72.0, 724.0, "the panel looked at how"),
        (320.0, 724.0, "and in the end its parts"),
        (72.0, 712.0, "sets of pairs with simple"),
        (320.0, 712.0, "objects in a whole and its"),
        (72.0, 700.0, "lengths, simple structures, and"),
        (320.0, 700.0, "the old panel and the com-"),
        (72.0, 688.0, "values listed in this sheet and"),
        (320.0, 688.0, "mittee agreed on all of it."),
    ]);
    assert!(!t.contains("comvalues"), "{t:?}");
}

#[test]
fn test_hyphen_line_beside_a_narrow_gutter_is_not_closed_onto_the_other_column() {
    // Two columns of a slide a little over an em apart: the gutter is a gap
    // no line's own word spacing explains, between runs that space their own
    // words.
    let t = tagged_text(&[
        (72.0, 724.0, "the panel looked at how"),
        (210.0, 724.0, "and in the end its parts"),
        (72.0, 712.0, "sets of pairs with simple"),
        (210.0, 712.0, "objects in a whole and its"),
        (72.0, 700.0, "lengths, simple structures, and"),
        (210.0, 700.0, "the old panel and the com-"),
        (72.0, 688.0, "values listed in this sheet and"),
        (210.0, 688.0, "mittee agreed on all of it."),
    ]);
    assert!(!t.contains("comvalues"), "{t:?}");
}

#[test]
fn test_hyphen_wrap_after_a_loose_lines_wide_gap_still_joins() {
    // A loose justified line set in two runs whose gap is over an em: not a
    // gutter, because the continuation runs on under the hyphenated run.
    let t = tagged_text(&[
        (48.0, 182.6, "while at room"),
        (122.2, 182.6, "temperature it was tempera-"),
        (48.0, 171.1, "ture could be observed directly in the samples taken"),
        (48.0, 100.0, "the temperature log was kept by hand"),
    ]);
    assert!(t.contains("temperature could"), "{t:?}");
}

#[test]
fn test_hyphen_wrap_in_another_ocr_size_still_joins() {
    // An OCR text layer fits each line's size to its scan: the hyphenated
    // line at 8.3 pt, its continuation at 10.4 pt, a line's pitch below.
    let t = tagged_text_sized(&[
        (26.9, 72.3, 8.3, "they shared a great disappoint-"),
        (26.3, 55.4, 10.4, "ment when the news arrived"),
        (26.9, 300.0, 10.4, "a disappointment to all of them"),
    ]);
    assert!(t.contains("disappointment"), "{t:?}");
}

#[test]
fn test_hyphen_wrap_after_a_dictionary_headword_still_joins() {
    // A headword and its entry, a little over an em apart, under another
    // headword whose gap happens to line up: one line above shares the gap,
    // the line above that does not, so it is no corridor between columns.
    let t = tagged_text(&[
        (32.0, 724.0, "noted as a term of the old trade in the region and"),
        (25.0, 712.0, "ANVIL."),
        (75.0, 712.0, "A heavy block a smith works metal on."),
        (25.0, 700.0, "ARBOURS."),
        (75.0, 700.0, "Shaded seats in a garden; some-"),
        (32.0, 688.0, "times."),
        (32.0, 600.0, "it was sometimes said of them"),
    ]);
    assert!(t.contains("sometimes"), "{t:?}");
}
