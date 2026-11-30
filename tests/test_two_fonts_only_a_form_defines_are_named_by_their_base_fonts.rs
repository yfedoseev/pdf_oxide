//! Text drawn inside a form XObject is named by its font's `/BaseFont`, not by
//! the resource key the form's own `/Resources` happen to give that font.
//!
//! ISO 32000-1:2008 §7.8.3 (`docs/spec/pdf.md`:6033):
//!
//! > The scope of a resource name shall be local to a particular content
//! > stream and shall be unrelated to externally known identifiers for objects
//! > such as fonts.
//!
//! So a key such as `/F10` is private to the form's content stream. The name
//! to report is the font dictionary's `/BaseFont`, which Table 111
//! (docs/spec/pdf.md:17606) defines as:
//!
//! > The PostScript name of the font.
//!
//! The fixture is the shape that exposed the defect: the page declares no
//! fonts at all, and one text object inside the form switches between two
//! fonts that only the form defines. One of the two font dictionaries carries
//! a `/ToUnicode` CMap and the other does not.

use pdf_oxide::PdfDocument;

/// A one-page PDF whose only content is `/Fm1 Do`. The form draws `x = ` in
/// Helvetica (`/F10`, no ToUnicode) and `a + b` in Symbol (`/F11`, with a
/// ToUnicode CMap mapping `a` and `b` to alpha and beta) inside one `BT … ET`.
fn form_switching_between_two_form_only_fonts() -> Vec<u8> {
    let page = "q 1 0 0 1 72 650 cm /Fm1 Do Q";
    let form = "BT /F10 12 Tf (x = ) Tj /F11 12 Tf (a + b) Tj ET";
    let cmap = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
        /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
        1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
        4 beginbfchar\n<20> <0020>\n<2B> <002B>\n<61> <03B1>\n<62> <03B2>\nendbfchar\n\
        endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend";
    let stream = |dict: &str, body: &str| {
        format!("<< {dict}/Length {} >>\nstream\n{body}\nendstream", body.len())
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        // No /Font on the page: both fonts are reachable only through the form.
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /XObject << /Fm1 7 0 R >> >> >>"
            .to_string(),
        stream("", page),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol /ToUnicode 8 0 R >>".to_string(),
        stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 200 20] \
             /Resources << /Font << /F10 5 0 R /F11 6 0 R >> >> ",
            form,
        ),
        stream("", cmap),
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

/// Every glyph of the fixture with the base font that draws it.
const GLYPH_FONTS: [(&str, &str); 5] = [
    ("x", "Helvetica"),
    ("=", "Helvetica"),
    ("α", "Symbol"),
    ("+", "Symbol"),
    ("β", "Symbol"),
];

/// Selects items by the glyph their text contains rather than by position, so
/// the check holds however the extractor groups glyphs into items.
fn assert_named_by_base_font<'a>(what: &str, items: impl Iterator<Item = (&'a str, &'a str)>) {
    let items: Vec<_> = items.collect();
    for (glyph, font) in GLYPH_FONTS {
        let fonts: Vec<&str> = items
            .iter()
            .filter(|(text, _)| text.contains(glyph))
            .map(|&(_, font)| font)
            .collect();
        assert!(!fonts.is_empty(), "{what}: no item contains {glyph:?} in {items:?}");
        assert!(fonts.iter().all(|f| *f == font), "{what}: {glyph:?} in {fonts:?}, want {font}");
    }
}

#[test]
fn test_two_fonts_only_a_form_defines_are_named_by_their_base_fonts() {
    let doc = PdfDocument::from_bytes(form_switching_between_two_form_only_fonts()).unwrap();

    // Control: the per-character path already reports the base fonts.
    let chars = doc.extract_chars(0).unwrap();
    let chars: Vec<(String, &str)> = chars
        .iter()
        .map(|c| (c.char.to_string(), c.font_name.as_str()))
        .collect();
    assert_named_by_base_font("extract_chars", chars.iter().map(|(t, f)| (t.as_str(), *f)));

    let spans = doc.extract_spans(0).unwrap();
    assert_named_by_base_font(
        "extract_spans",
        spans
            .iter()
            .map(|s| (s.text.as_str(), s.font_name.as_str())),
    );

    let words = doc.extract_words(0).unwrap();
    assert_named_by_base_font(
        "extract_words",
        words
            .iter()
            .map(|w| (w.text.as_str(), w.dominant_font.as_str())),
    );
}
