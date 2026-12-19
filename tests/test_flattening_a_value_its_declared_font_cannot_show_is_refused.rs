//! A field value is drawn in the `/DA` font the form's `/DR` declares, or not at
//! all (ISO 32000-1:2008 §12.7.3.3): a declared font that has no glyph for a
//! character of the value is not replaced by a Helvetica stand-in when the form
//! is flattened. The field keeps the appearance it had, and the flatten says
//! why. A subset font's widths do not say which glyphs it kept (§9.6.4), so a
//! character whose code has a width but whose glyph the embedded program lacks
//! is refused as well.

use pdf_oxide::editor::{DocumentEditor, FormFieldValue};
use pdf_oxide::PdfDocument;

const PROGRAM: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// A one-field form whose `/DA` names `/Tt`, the default resources' font
/// `font` (with `extra` objects 8.. after it).
fn form(font: &str, extra: &[Vec<u8>]) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] \
          /DR << /Font << /Tt 5 0 R >> >> >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 7 0 R \
          /Annots [4 0 R] >>"
            .to_vec(),
        b"<< /FT /Tx /T (f) /Type /Annot /Subtype /Widget /Rect [20 100 200 124] \
          /DA (/Tt 12 Tf 0 g) /AP << /N 6 0 R >> >>"
            .to_vec(),
        font.as_bytes().to_vec(),
        b"<< /Type /XObject /Subtype /Form /BBox [0 0 180 24] /Length 12 >>\nstream\n/Tx BMC\nEMC\n\nendstream"
            .to_vec(),
        b"<< /Length 4 >>\nstream\nq Q\n\nendstream".to_vec(),
    ];
    objects.extend(extra.iter().cloned());
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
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

/// Fill `value` (the set itself may leave the field for the reader to draw),
/// flatten, save; the flatten's warnings and the fonts the page's text is drawn in.
fn flatten(pdf: Vec<u8>, value: &str) -> (Vec<String>, Vec<(char, String)>) {
    let mut ed = DocumentEditor::from_bytes(pdf).unwrap();
    let _ = ed.set_form_field_value("f", FormFieldValue::Text(value.into()));
    ed.flatten_forms().unwrap();
    let bytes = ed.save_to_bytes().unwrap();
    let warnings = ed.flatten_warnings().to_vec();
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let chars = doc
        .extract_chars(0)
        .unwrap()
        .into_iter()
        .map(|c| (c.char, c.font_name))
        .collect();
    (warnings, chars)
}

/// A TrueType `/DR` font with a glyph for 'i' only: the value "iM" is not drawn
/// in Helvetica in its place.
#[test]
fn test_a_value_the_declared_truetype_font_cannot_show_is_not_drawn_in_a_stand_in() {
    let font = "<< /Type /Font /Subtype /TrueType /BaseFont /Arial /FirstChar 105 \
                /LastChar 105 /Widths [500] /Encoding /WinAnsiEncoding >>";
    let (warnings, chars) = flatten(form(font, &[]), "iM");
    assert!(
        !chars
            .iter()
            .any(|(c, f)| *c == 'M' && f.contains("Helvetica")),
        "the value is drawn in a stand-in: {chars:?}"
    );
    assert!(
        warnings.iter().any(|w| w.contains("U+004D")),
        "the refusal is reported: {warnings:?}"
    );
}

/// A subset TrueType font with DejaVu Sans embedded whose `/Differences` put the
/// ideograph uni4E2D (absent from the program) at code 70 with a width: the
/// value U+4E2D is refused, not drawn as the program's missing glyph.
#[test]
fn test_a_value_whose_glyph_the_subset_program_lacks_is_refused() {
    let mut program =
        format!("<< /Length {} /Length1 {} >>\nstream\n", PROGRAM.len(), PROGRAM.len())
            .into_bytes();
    program.extend_from_slice(PROGRAM);
    program.extend_from_slice(b"\nendstream");
    let descriptor = b"<< /Type /FontDescriptor /FontName /ABCDEF+Sans /Flags 32 \
        /FontBBox [-1021 -463 1793 1232] /ItalicAngle 0 /Ascent 928 /Descent -236 \
        /CapHeight 729 /StemV 80 /FontFile2 9 0 R >>"
        .to_vec();
    let font = "<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEF+Sans /FirstChar 65 \
                /LastChar 70 /Widths [684 686 698 770 632 1000] /FontDescriptor 8 0 R \
                /Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding \
                /Differences [70 /uni4E2D] >> >>";
    let (warnings, chars) = flatten(form(font, &[descriptor, program]), "\u{4E2D}");
    assert!(!chars.iter().any(|(c, _)| *c == '\u{4E2D}'), "drawn without a glyph: {chars:?}");
    assert!(
        warnings.iter().any(|w| w.contains("U+4E2D")),
        "the refusal is reported: {warnings:?}"
    );
}

/// With bundled fallback faces, a value only partly in the declared font is
/// still not set in a stand-in: the fallback path would write its Latin part
/// in Helvetica (the appearance cannot carry a TrueType font of `/DR` as it
/// is), so the field keeps its appearance and the flatten says why.
#[cfg(feature = "cjk-form-fonts")]
#[test]
fn test_a_value_partly_in_the_declared_font_is_not_mixed_with_a_stand_in() {
    let font = "<< /Type /Font /Subtype /TrueType /BaseFont /Arial /FirstChar 105 \
                /LastChar 105 /Widths [500] /Encoding /WinAnsiEncoding >>";
    let (warnings, chars) = flatten(form(font, &[]), "i\u{4E2D}");
    assert!(
        !chars.iter().any(|(_, f)| f.contains("Helvetica")),
        "part of the value is drawn in a stand-in: {chars:?}"
    );
    assert!(
        warnings.iter().any(|w| w.contains("U+4E2D")),
        "the refusal is reported: {warnings:?}"
    );
}
