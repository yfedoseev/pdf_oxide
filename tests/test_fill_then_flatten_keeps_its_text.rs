//! Fill-then-flatten keeps its text, on both surfaces.
//!
//! The reported symptom — a page mean of exactly 255.00, nothing painted — does
//! **not** reproduce on this tree. An earlier report was the hard dependency the analysis
//! says it is: once widgets carry real appearance streams the page renders
//! (measured 254.90). What survived was a text defect: the flattened file
//! rendered while `extract_text`, `extract_spans` **and** `extract_chars` all
//! returned nothing.
//!
//! ## The cause, and it is not about flattening at all
//!
//! `PdfDocument::is_form_xobject` peeks the first 1 KB of an object and takes
//! the **first** `/Subtype` it finds. A form XObject that draws text carries its
//! font inline:
//!
//! ```text
//! <</BBox[0 0 200 24]/Resources<</Font<</Helv<</Subtype /Type1 …>>>>>>
//!   /Subtype /Form /Type /XObject>>
//!                                    ^ the object's own — found second
//! ```
//!
//! so the nested font's `/Subtype /Type1` was read as the XObject's own. The
//! form was classified as an image, inserted into `image_xobject_cache`, and
//! skipped without ever being decoded — every glyph inside it silently dropped.
//!
//! **A serialiser that sorts dictionary keys puts `/Resources` before
//! `/Subtype` every time**, so this hit every text-bearing form written that
//! way, including this crate's own flatten output. The fix tracks `<<`/`>>`
//! depth and accepts only a `/Subtype` at the object's own level.
//!
//! That makes this a general text-extraction defect that flattening merely
//! exposed: any PDF whose form XObjects carry inline font resources lost the
//! text inside them.

use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::{DocumentEditor, FormFieldValue};
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::form_fields::TextFieldWidget;
use pdf_oxide::writer::PdfWriter;

fn a_form_with_one_text_field() -> Vec<u8> {
    let mut w = PdfWriter::new();
    w.add_page(612.0, 792.0)
        .add_text_field(TextFieldWidget::new("name", Rect::new(50.0, 700.0, 200.0, 24.0)));
    w.finish().expect("write")
}

fn fill_and_maybe_flatten(flatten: bool) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(a_form_with_one_text_field()).expect("open");
    let mut ed = DocumentEditor::from_document(doc).expect("editor");
    ed.set_form_field_value("name", FormFieldValue::Text("FILLEDVALUE".into()))
        .expect("fill");
    if flatten {
        ed.flatten_forms().expect("flatten");
    }
    ed.save_to_bytes().expect("save")
}

#[test]
fn test_flattened_field_value_survives_on_the_text_surface() {
    let doc = PdfDocument::from_bytes(fill_and_maybe_flatten(true)).expect("reopen");
    let got = doc.extract_text(0).unwrap_or_default();
    assert!(
        got.contains("FILLEDVALUE"),
        "the flattened value is drawn by a form XObject whose /Resources carry \
         its font; is_form_xobject read the nested font's /Subtype /Type1 as the \
         XObject's own and skipped the form entirely.\nGot: {got:?}"
    );
}

#[test]
fn test_intermediate_fill_is_unaffected() {
    // The control at the other end: the fill alone always worked, and must keep
    // working. If it ever stops, the defect is in `set_form_field_value`, not
    // in flattening.
    let doc = PdfDocument::from_bytes(fill_and_maybe_flatten(false)).expect("reopen");
    let got = doc.extract_text(0).unwrap_or_default();
    assert!(got.contains("FILLEDVALUE"), "Got: {got:?}");
}

#[test]
fn test_all_three_text_surfaces_agree_after_flattening() {
    // The differential. It encodes no expected count — only that the three
    // surfaces reach the same conclusion. All three returned nothing before the
    // fix, which is why "extract_text is empty" alone would not have located it.
    let doc = PdfDocument::from_bytes(fill_and_maybe_flatten(true)).expect("reopen");
    let text_has = doc
        .extract_text(0)
        .unwrap_or_default()
        .contains("FILLEDVALUE");
    let spans_has = !doc.extract_spans(0).unwrap_or_default().is_empty();
    let chars_has = !doc.extract_chars(0).unwrap_or_default().is_empty();
    assert_eq!(
        (text_has, spans_has, chars_has),
        (true, true, true),
        "text={text_has} spans={spans_has} chars={chars_has}"
    );
}

#[test]
fn test_flattening_removes_the_interactive_layer() {
    // Flattening is not just painting: the field must stop being a field.
    // Without this, "draw the value and leave the widget" would pass above.
    let flat = fill_and_maybe_flatten(true);
    let text = String::from_utf8_lossy(&flat);
    assert!(!text.contains("/AcroForm"), "the AcroForm must be removed");
    assert!(!text.contains("/Annots"), "the widget annotation must be removed");
}
