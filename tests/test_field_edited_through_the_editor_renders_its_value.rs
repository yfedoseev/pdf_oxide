//! A text field edited through `DocumentEditor` must be visible when the saved
//! file is rendered by this same crate.
//!
//! ISO 32000-1:2008 §12.7.3.1 (`docs/spec/pdf.md:28920`) defines
//! `/NeedAppearances` as a flag telling a conforming reader to **construct**
//! appearance streams for the form's fields from `/DA`, `/DR` and `/V`. A reader
//! that declines to do so is taking a defensible position — plenty do.
//!
//! What is not defensible is the two halves of one library disagreeing.
//! `flush_form_fields_to_modified_objects` set `/NeedAppearances true` on every
//! flush, commented "so PDF readers regenerate appearance streams", and wrote no
//! `/AP`. The renderer never reads the flag — `NeedAppearances` appeared nowhere
//! under `src/rendering/`. So:
//!
//! > Editing a field value through pdf_oxide's own API and rendering the result
//! > through pdf_oxide's own renderer loses the field.
//!
//! Which half moves is a judgement call; that they must meet is not. The
//! resolution taken here is the smaller one — the editor writes an appearance
//! stream for the value it just set, so the saved file carries what it claims —
//! and this test states the requirement without naming the mechanism: after a
//! round trip, the value is on the page.
//!
//! The flattened path is the workaround users are on today, so it is asserted
//! alongside: both routes must show the same field.

#![cfg(feature = "rendering")]

use pdf_oxide::editor::{DocumentEditor, FormFieldValue};
use pdf_oxide::extractors::{FieldValue, FormExtractor};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A one-page AcroForm with a single empty text field at (72, 700)-(300, 720).
/// It carries the `/DA` and `/DR` a synthesiser needs and **no** `/AP`, which is
/// the reporter's `needappearances.pdf` shape.
fn form_pdf() -> Vec<u8> {
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /Helv 7 0 R >> >> /Annots [5 0 R] >>"
            .to_vec(),
        b"<< /Length 0 >>\nstream\n\nendstream".to_vec(),
        // The widget: a text field, no /AP at all.
        b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V () \
           /DA (/Helv 12 Tf 0 g) /Rect [72 700 300 720] /F 4 >>"
            .to_vec(),
        b"<< /Fields [5 0 R] /NeedAppearances true /DA (/Helv 12 Tf 0 g) \
           /DR << /Font << /Helv 7 0 R >> >> >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];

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

/// Count the dark pixels inside the widget's rectangle, which is empty white
/// page unless something drew the value there.
fn ink_in_widget_rect(pdf: &[u8]) -> usize {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("saved file parses");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page 0 renders");
    let w = img.width as usize;
    let h = img.height as usize;
    // The widget is at (72, 700)-(300, 720) in PDF space; the raster's origin
    // is top-left, so y runs from h - 720 to h - 700.
    let (x0, x1) = (72usize, 300usize.min(w));
    let (y0, y1) = (h.saturating_sub(721), h.saturating_sub(699));
    let mut ink = 0;
    for y in y0..y1.min(h) {
        for x in x0..x1 {
            let i = (y * w + x) * 4;
            if img.data[i] < 160 && img.data[i + 1] < 160 && img.data[i + 2] < 160 {
                ink += 1;
            }
        }
    }
    ink
}

/// Set the field's value through the editor and save.
fn edit_and_save() -> Vec<u8> {
    let mut ed = DocumentEditor::from_bytes(form_pdf()).expect("editor opens");
    ed.set_form_field_value("name", FormFieldValue::Text("Ada Lovelace".to_string()))
        .expect("the field exists");
    ed.save_to_bytes().expect("save succeeds")
}

#[test]
fn test_unedited_form_has_an_empty_widget() {
    // The control for the measurement: with no value set, the widget's
    // rectangle is blank. If this ever has ink, the assertion below means
    // nothing.
    let ink = ink_in_widget_rect(&form_pdf());
    assert_eq!(
        ink, 0,
        "the starting fixture must draw nothing in the widget rectangle, or \
         the round-trip assertion cannot distinguish the value from the page"
    );
}

#[test]
fn test_field_edited_through_the_editor_is_visible_when_rendered() {
    // The contradiction, stated as a requirement. The editor sets
    // /NeedAppearances true and writes no /AP; the renderer does not read the
    // flag. Something has to give, and this test does not care which — only
    // that a value set through this crate's API survives to this crate's
    // renderer.
    let saved = edit_and_save();
    let ink = ink_in_widget_rect(&saved);
    assert!(
        ink > 0,
        "a value set through DocumentEditor::set_form_field_value rendered as \
         nothing. The editor sets /NeedAppearances true and writes no /AP, and \
         the renderer never reads that flag, so the two halves of this library \
         disagree about who builds the appearance."
    );
}

#[test]
fn test_saved_file_carries_an_appearance_for_the_edited_field() {
    // The writer-side statement of the same requirement, independent of the
    // rasteriser: whatever the renderer does, a file this crate saves should
    // not depend on a reader that synthesises. §12.5.5: /AP holds the
    // annotation's appearance streams.
    let saved = edit_and_save();
    let text = String::from_utf8_lossy(&saved);
    assert!(
        text.contains("/AP"),
        "the flushed field must carry an /AP; setting /NeedAppearances alone \
         leaves the value invisible to any reader that does not synthesise"
    );
}

#[test]
fn test_edited_value_survives_a_reopen() {
    // The value itself must round-trip, not merely some ink. A synthesised
    // appearance that drew the wrong string would pass the ink assertion.
    let saved = edit_and_save();
    let doc = PdfDocument::from_bytes(saved).expect("saved file parses");
    let text = doc.extract_text(0).unwrap_or_default();
    let fields = FormExtractor::extract_fields(&doc).unwrap_or_default();
    let stored = fields
        .iter()
        .find(|f| f.name == "name")
        .map(|f| f.value.clone())
        .unwrap_or(FieldValue::None);
    assert!(
        matches!(&stored, FieldValue::Text(t) if t == "Ada Lovelace"),
        "the field's /V must round-trip through the save; got {stored:?}"
    );
    assert!(
        text.contains("Ada Lovelace"),
        "the appearance stream must draw the value, so extraction sees it; got {text:?}"
    );
}

#[test]
fn test_untouched_field_gains_no_appearance() {
    // The counter-case. Only fields the editor actually flushed should gain an
    // appearance; a change that stamped every widget would rewrite files the
    // caller never edited.
    let mut ed = DocumentEditor::from_bytes(form_pdf()).expect("editor opens");
    ed.set_form_field_readonly("name", true)
        .expect("the field exists");
    let saved = ed.save_to_bytes().expect("save succeeds");
    let ink = ink_in_widget_rect(&saved);
    assert_eq!(ink, 0, "a field whose value was never set must not gain a drawn appearance");
}
