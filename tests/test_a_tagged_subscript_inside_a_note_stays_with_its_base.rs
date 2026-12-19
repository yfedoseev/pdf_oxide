//! A tagged note a reference in the body cites is a footnote. Its subscripts
//! are `Span` elements of their own, each set where its base ends: a
//! subscript and its base are one word on every surface, as the page draws
//! them.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// A body paragraph citing note 1, and the note at the foot of the page: its
/// label, then base text, a lowered `4`, more text, a lowered `6` and a
/// closing parenthesis. Each script is a `Span` whose class lowers it; each
/// is drawn right where the text before it ends.
fn page() -> Vec<u8> {
    build(&Doc {
        content: "/P <</MCID 5>> BDC BT /F1 10 Tf 1 0 0 1 72 700 Tm \
            (A body sentence that cites a note.) Tj ET EMC\n\
            /Span <</MCID 6>> BDC BT /F1 6 Tf 1 0 0 1 230 704 Tm (1) Tj ET EMC\n\
            /Lbl <</MCID 7>> BDC BT /F1 5 Tf 1 0 0 1 59.5 100 Tm (1) Tj ET EMC\n\
            /P <</MCID 0>> BDC BT /F1 7 Tf 1 0 0 1 72 100 Tm \
            (Sample readings in that batch were: 42 units per litre \\(upl\\) QZ) Tj ET EMC\n\
            /P <</MCID 1>> BDC BT /F1 4.08 Tf 1 0 0 1 263.053 99.67 Tm (4) Tj ET EMC\n\
            /P <</MCID 2>> BDC BT /F1 7 Tf 1 0 0 1 265.321 100 Tm \
            ( equivalent; a second agent \\(WK) Tj ET EMC\n\
            /P <</MCID 3>> BDC BT /F1 4.08 Tf 1 0 0 1 366.515 99.67 Tm (6) Tj ET EMC\n\
            /P <</MCID 4>> BDC BT /F1 7 Tf 1 0 0 1 368.784 100 Tm (\\).) Tj ET EMC\n",
        root: "/K [8 0 R] /ClassMap << /Lowered << /O /Layout /BaselineShift -0.33 >> >> \
               /RoleMap << /NoteText /P >>",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 14 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [5 15 0 R] >>".into()),
            (15, "<< /Type /StructElem /S /Reference /P 9 0 R /Pg 3 0 R /K 6 >>".into()),
            (14, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [10 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /Note /P 14 0 R /K [16 0 R 11 0 R] >>".into()),
            (16, "<< /Type /StructElem /S /Lbl /P 10 0 R /Pg 3 0 R /K 7 >>".into()),
            (
                11,
                "<< /Type /StructElem /S /NoteText /P 10 0 R /Pg 3 0 R \
                 /K [0 12 0 R 2 13 0 R 4] >>"
                    .into(),
            ),
            (
                12,
                "<< /Type /StructElem /S /Span /C /Lowered /P 11 0 R /Pg 3 0 R /K 1 >>".into(),
            ),
            (
                13,
                "<< /Type /StructElem /S /Span /C /Lowered /P 11 0 R /Pg 3 0 R /K 3 >>".into(),
            ),
        ],
        ..Doc::default()
    })
}

/// The base and its script read as one word: `QZ4`, or `QZ<sub>4</sub>` where
/// the surface marks scripts.
fn joined(out: &str, base: &str, script: &str) -> bool {
    out.contains(&format!("{base}{script}")) || out.contains(&format!("{base}<sub>{script}</sub>"))
}

#[test]
fn test_a_tagged_subscript_inside_a_note_stays_with_its_base_in_markdown() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("[^1]: "), "the note is a footnote: {md:?}");
    assert!(joined(&md, "QZ", "4") && joined(&md, "(WK", "6"), "{md:?}");
    assert!(md.contains("6)."), "the closing parenthesis stays: {md:?}");
    assert!(!md.contains("QZ 4") && !md.contains("WK 6"), "{md:?}");
}

#[test]
fn test_a_tagged_subscript_inside_a_note_stays_with_its_base_in_html() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(joined(&html, "QZ", "4") && joined(&html, "(WK", "6"), "{html:?}");
    assert!(!html.contains("QZ 4") && !html.contains("WK 6"), "{html:?}");
}

#[test]
fn test_a_tagged_subscript_inside_a_note_stays_with_its_base_in_text() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(joined(&text, "QZ", "4") && joined(&text, "(WK", "6"), "{text:?}");
}
