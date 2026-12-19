//! A text field's value is flattened into the page in a font, and its position is
//! computed from that font's widths. When the field's `/DA` names a font the
//! form's default resources (`/AcroForm /DR /Font`) do not define, the value is
//! drawn in Helvetica, so it must be measured in Helvetica: measuring it at a flat
//! 500 units a character put a right-aligned value of narrow letters well to the
//! left of the margin it was aligned to (ISO 32000-1 12.7.3.3, `/Q` 2).

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn obj(buf: &mut Vec<u8>, offsets: &mut [usize], id: usize, body: &str) {
    offsets[id] = buf.len();
    buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
}

/// A one-field form: a right-aligned (`/Q 2`) text field whose rectangle ends at
/// x = 300, with `da` as its `/DA`. The default resources define `/Helv` only.
fn form(da: &str) -> Vec<u8> {
    form_with_fonts(da, "/Helv 5 0 R")
}

/// [`form`], with `dr_fonts` as the entries of the default resources' `/Font`.
fn form_with_fonts(da: &str, dr_fonts: &str) -> Vec<u8> {
    form_with_truetype(da, dr_fonts, "")
}

/// [`form_with_fonts`], with `descriptor` added to the TrueType font 8 and an
/// object 9, a font descriptor, that it may refer to.
fn form_with_truetype(da: &str, dr_fonts: &str, descriptor: &str) -> Vec<u8> {
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 10];
    obj(
        &mut buf,
        &mut off,
        1,
        &format!(
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] \
             /DR << /Font << {dr_fonts} >> >> >> >>"
        ),
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 7 0 R \
         /Resources << /Font << /Helv 5 0 R >> >> /Annots [4 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        &format!(
            "<< /FT /Tx /T (f) /Q 2 /Type /Annot /Subtype /Widget /Rect [72 700 300 720] \
             /DA ({da}) /AP << /N 6 0 R >> >>"
        ),
    );
    obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    off[6] = buf.len();
    buf.extend_from_slice(
        b"6 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 228 20] /Length 12 >>\n\
          stream\n/Tx BMC\nEMC\n\nendstream\nendobj\n",
    );
    off[7] = buf.len();
    buf.extend_from_slice(b"7 0 obj\n<< /Length 4 >>\nstream\nq Q\n\nendstream\nendobj\n");
    // A TrueType font some tests put in the default resources.
    obj(
        &mut buf,
        &mut off,
        8,
        &format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /Arial /FirstChar 105 /LastChar 105 \
             /Widths [1000] /Encoding /WinAnsiEncoding {descriptor} >>"
        ),
    );
    obj(
        &mut buf,
        &mut off,
        9,
        "<< /Type /FontDescriptor /FontName /Arial /Flags 32 /FontBBox [0 -200 1000 900] \
         /ItalicAngle 0 /Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 >>",
    );
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 10\n0000000000 65535 f \n");
    for id in 1..=9 {
        buf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 10 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

/// The left edge of the first drawn character after flattening the value "iiii".
fn first_char_x(da: &str) -> f32 {
    first_char_x_in(form(da))
}

fn first_char_x_in(pdf: Vec<u8>) -> f32 {
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor
        .set_form_field_value("f", FormFieldValue::Text("iiii".into()))
        .unwrap();
    editor.flatten_forms().unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    chars
        .iter()
        .find(|c| c.char == 'i')
        .expect("the flattened value is drawn")
        .bbox
        .x
}

#[test]
fn test_a_value_in_a_da_font_missing_from_the_resources_is_measured_in_helvetica() {
    // Four 'i' at 12 pt, 222 units each (Helvetica AFM): 10.656 pt, ending 2 pt
    // inside the rectangle's right edge at x = 300: the first starts at 287.344.
    let x = first_char_x("/Zz 12 Tf 0 g");
    assert!((x - 287.344).abs() < 0.6, "the value starts at {x}, want 287.34");
}

#[test]
fn test_a_value_in_a_da_font_the_resources_define_is_measured_in_that_font() {
    // Guard: with /Helv defined in the resources the same arithmetic holds.
    let x = first_char_x("/Helv 12 Tf 0 g");
    assert!((x - 287.344).abs() < 0.6, "the value starts at {x}, want 287.34");
}

/// A `/DR` font that is not a standard Type 1 font (here a TrueType font) is the
/// font the value is drawn in: the appearance refers to the font object of the
/// default resources instead of putting Helvetica in its place (§12.7.3.3: the
/// `/DA` font "shall be" a font of `/DR`), so the value is measured in the widths
/// that font declares. The font declares the letter 'i' a full em wide, so "iiii"
/// at 12 pt is 48 pt wide and starts 2 pt plus 48 pt inside the right edge, at
/// x = 250, and its characters are in that font.
#[test]
fn test_a_value_in_a_truetype_dr_font_is_drawn_and_measured_in_that_font() {
    let pdf = form_with_fonts("/Tt 12 Tf 0 g", "/Helv 5 0 R /Tt 8 0 R");
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor
        .set_form_field_value("f", FormFieldValue::Text("iiii".into()))
        .unwrap();
    editor.flatten_forms().unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let first = chars
        .iter()
        .find(|c| c.char == 'i')
        .expect("the flattened value is drawn");
    assert!(
        (first.bbox.x - 250.0).abs() < 0.6,
        "the value starts at {}, want 250",
        first.bbox.x
    );
    assert!(
        first.font_name.contains("Arial"),
        "drawn in {:?}, want the /DR font Arial",
        first.font_name
    );
}

/// A declared font that refers to other objects (here its font descriptor, where
/// an embedded program would hang) keeps them through the flatten and the save:
/// the flattened appearance carries the font, and the font's descriptor is still
/// in the saved file, so the reference does not dangle when the form is dropped.
#[test]
fn test_a_declared_font_keeps_its_descriptor_through_flatten_and_save() {
    let pdf = form_with_truetype("/Tt 12 Tf 0 g", "/Helv 5 0 R /Tt 8 0 R", "/FontDescriptor 9 0 R");
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor
        .set_form_field_value("f", FormFieldValue::Text("iiii".into()))
        .unwrap();
    editor.flatten_forms().unwrap();
    let saved = editor.save_to_bytes().unwrap();
    let doc = PdfDocument::from_bytes(saved.clone()).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let first = chars
        .iter()
        .find(|c| c.char == 'i')
        .expect("the flattened value is drawn");
    assert!(first.font_name.contains("Arial"), "drawn in {:?}", first.font_name);
    assert!((first.bbox.x - 250.0).abs() < 0.6, "the value starts at {}", first.bbox.x);
    let text = String::from_utf8_lossy(&saved);
    assert!(
        text.contains("/Type /FontDescriptor") || text.contains("/Type/FontDescriptor"),
        "the font descriptor is kept in the saved file"
    );
}
