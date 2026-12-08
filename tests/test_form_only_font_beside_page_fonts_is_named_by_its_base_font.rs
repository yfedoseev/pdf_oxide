//! A span drawn inside a form XObject with a font that only the form's own
//! `/Resources` define is named by that font's `/BaseFont`, as `extract_chars`
//! names its glyphs, never by the form's resource name.
//!
//! A resource name is local to its content stream (ISO 32000-1:2008 §7.8.3),
//! and `/BaseFont` is the PostScript name of the font (Table 111).
//!
//! The shape: the page draws text in its own font, then two forms. The first
//! form draws text with a font only it defines. The second form defines no
//! font and draws a nested form that does. The document has two pages that
//! share one content stream, so the second page reads each form's text from
//! the cache of what the first page's walk drew.

use pdf_oxide::PdfDocument;

/// Two pages, both `BT /F1 … ET q … /Fm1 Do Q q … /Fm2 Do Q`. The page's
/// `/F1` is Helvetica; `/Fm1` draws in its own `/F7` (Courier); `/Fm2` draws
/// `/Fm3`, which draws in its own `/F9` (Times-Roman).
fn page_font_beside_form_only_fonts() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Pagetext) Tj ET \
                   q 1 0 0 1 72 650 cm /Fm1 Do Q q 1 0 0 1 72 600 cm /Fm2 Do Q";
    let stream = |dict: &str, body: &str| {
        format!("<< {dict}/Length {} >>\nstream\n{body}\nendstream", body.len())
    };
    let page = |contents: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contents} 0 R \
             /Resources << /Font << /F1 6 0 R >> /XObject << /Fm1 7 0 R /Fm2 8 0 R >> >> >>"
        )
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        page(5),
        page(5),
        stream("", content),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 300 20] \
             /Resources << /Font << /F7 10 0 R >> >> ",
            "BT /F7 12 Tf 0 0 Td (Formtext) Tj ET",
        ),
        stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 300 20] \
             /Resources << /XObject << /Fm3 9 0 R >> >> ",
            "/Fm3 Do",
        ),
        stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 300 20] \
             /Resources << /Font << /F9 11 0 R >> >> ",
            "BT /F9 12 Tf 0 0 Td (Nestedtext) Tj ET",
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_string(),
    ];

    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in offsets {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

/// Each run of the fixture with the base font that draws it.
const RUN_FONTS: [(&str, &str); 3] = [
    ("Pagetext", "Helvetica"),
    ("Formtext", "Courier"),
    ("Nestedtext", "Times-Roman"),
];

/// Selects items by the run their text contains, so the check holds however
/// the extractor groups the runs into items.
fn assert_named_by_base_font(what: &str, items: &[(String, String)]) {
    for (run, font) in RUN_FONTS {
        let fonts: Vec<&str> = items
            .iter()
            .filter(|(text, _)| text.contains(run))
            .map(|(_, font)| font.as_str())
            .collect();
        assert!(!fonts.is_empty(), "{what}: no item contains {run:?} in {items:?}");
        assert!(fonts.iter().all(|f| *f == font), "{what}: {run:?} in {fonts:?}, want {font}");
    }
}

#[test]
fn test_form_only_font_beside_page_fonts_is_named_by_its_base_font() {
    let doc = PdfDocument::from_bytes(page_font_beside_form_only_fonts()).unwrap();
    for page in 0..2 {
        let spans: Vec<(String, String)> = doc
            .extract_spans(page)
            .unwrap()
            .into_iter()
            .map(|s| (s.text, s.font_name))
            .collect();
        assert_named_by_base_font(&format!("page {page} extract_spans"), &spans);

        let words: Vec<(String, String)> = doc
            .extract_words(page)
            .unwrap()
            .into_iter()
            .map(|w| (w.text, w.dominant_font))
            .collect();
        assert_named_by_base_font(&format!("page {page} extract_words"), &words);
    }
}
