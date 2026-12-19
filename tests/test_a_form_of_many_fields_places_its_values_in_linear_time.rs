//! A form of many fields places its values among the page's text in time
//! close to proportional to the fields.
//!
//! Each field's value (§12.7.4.3 `/V` of a text field) is placed after the
//! page text it belongs to: the span above it, or the one beside it on its
//! line. Placing one value tested it against every span on the page, and
//! matching the values back to the page's spans compared every value with
//! every span, so a form of F fields among 3F labels cost O(F²).
//!
//! The work is counted, not timed: the page runs examined to place the
//! values. Eight times the fields is about eight times indexed work and
//! sixty-four times pairwise work.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

/// `fields` rows, each a label and two notes beside it and a text field with
/// a value under the label.
fn form(fields: usize) -> Vec<u8> {
    let height = 60.0 + 30.0 * fields as f64;
    let mut content = String::new();
    let mut widgets = Vec::new();
    for i in 0..fields {
        let y = height - 40.0 - 30.0 * i as f64;
        content.push_str(&format!("BT /F1 9 Tf 40 {y} Td (Label{i}) Tj ET\n"));
        content.push_str(&format!("BT /F1 7 Tf 260 {y} Td (note{i}a) Tj ET\n"));
        content.push_str(&format!("BT /F1 7 Tf 340 {y} Td (note{i}b) Tj ET\n"));
        widgets.push(format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (f{i}) /F 4 \
             /Rect [40 {} 240 {}] /DA (/Helv 9 Tf 0 g) /V (value{i}) >>",
            y - 20.0,
            y - 4.0
        ));
    }
    let refs: String = (0..fields).map(|i| format!("{} 0 R ", 6 + i)).collect();
    common::sized_page(
        &content,
        (420.0, height),
        &format!("/Annots [{refs}]"),
        &format!("/AcroForm << /Fields [{refs}] >>"),
        &widgets,
    )
}

fn cost(fields: usize) -> usize {
    let doc = PdfDocument::from_bytes(form(fields)).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    let spent = pdf_oxide::work::count(pdf_oxide::work::Work::FieldCandidates);
    for i in [0, fields / 2, fields - 1] {
        let label = text.find(&format!("Label{i}")).expect("label");
        let value = text.find(&format!("value{i}")).expect("value");
        assert!(value > label, "value{i} follows its label: {text:.300}");
    }
    spent
}

#[test]
fn test_a_form_of_eight_times_the_fields_is_read_with_about_eight_times_the_work() {
    let (small, large) = (cost(200), cost(1_600));
    assert!(small > 0, "the placement's work is counted");
    assert!(
        large <= 9 * small,
        "200 fields examined {small} runs, 1,600 examined {large}: {:.1}x",
        large as f64 / small as f64
    );
}
