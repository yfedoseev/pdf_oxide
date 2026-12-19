//! A written radio group is a connected field tree.
//!
//! `RadioButtonGroup` produced objects no conforming reader can read as a radio
//! group. Four faults, three reported and one not:
//!
//! 1. **No `/Kids`.** `build_parent_dict` inserts `FT`, `T`, `V`, `DV`, `Ff`,
//!    optionally `TU`, and returns.
//! 2. **No `/Parent`.** `build_widget_dict` inserts `Type`, `Subtype`, `Rect`,
//!    `P`, `F`, `AS`, `BS`, `MK`.
//! 3. **The parent in `/Annots`.** `add_radio_group` pushes it into the same
//!    `page.form_fields` vector as the widgets, and the serialiser puts every
//!    entry of that vector into `/Annots`.
//! 4. **Unreported:** the serialiser also stamped `/P <page>` onto the parent,
//!    so a non-annotation field claimed a page.
//!
//! Table 220 (`pdf.md:28677`): "In a terminal field, the **Kids** array
//! ordinarily shall refer to one or more separate widget annotations that are
//! associated with this field." Table 220 again (`pdf.md:28663`) and Table 188
//! (`pdf.md:27243`) require the `/Parent` back-reference. Table 30
//! (`pdf.md:5786`) says `/Annots` holds "annotation dictionaries" — a field
//! that is not one has no place there.
//!
//! **The merge exception does not apply and must not be used to "solve" this.**
//! `/Kids` may be omitted only when there is exactly one associated widget and
//! its contents are merged into the field dictionary. A radio group has two or
//! more by construction. `test_single_widget_field_still_omits_kids` is the
//! control that keeps a fix from over-applying.

use pdf_oxide::writer::PdfWriter;

/// Every `N 0 obj … endobj` body in the file, keyed by object number.
fn objects(pdf: &[u8]) -> Vec<(u32, String)> {
    let text = String::from_utf8_lossy(pdf);
    let mut out = Vec::new();
    let mut rest: &str = &text;
    let mut consumed = 0usize;
    while let Some(pos) = rest.find(" 0 obj") {
        // Walk back over the object number.
        let head = &rest[..pos];
        let num: String = head
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let after = &rest[pos + " 0 obj".len()..];
        let end = after.find("endobj").unwrap_or(after.len());
        if let Ok(n) = num.parse::<u32>() {
            out.push((n, after[..end].to_string()));
        }
        consumed += pos + " 0 obj".len() + end;
        let _ = consumed;
        rest = &after[end..];
    }
    out
}

fn find_object(pdf: &[u8], predicate: impl Fn(&str) -> bool) -> Option<(u32, String)> {
    objects(pdf).into_iter().find(|(_, body)| predicate(body))
}

fn two_option_group() -> Vec<u8> {
    use pdf_oxide::geometry::Rect;
    use pdf_oxide::writer::form_fields::RadioButtonGroup;

    let mut w = PdfWriter::new();
    let group = RadioButtonGroup::new("choice")
        .add_button("Opt1", Rect::new(50.0, 700.0, 20.0, 20.0), "First")
        .add_button("Opt2", Rect::new(50.0, 660.0, 20.0, 20.0), "Second");
    w.add_page(612.0, 792.0).add_radio_group(group);
    w.finish().expect("write")
}

/// The parent field: a `/Btn` with the group's `/T` and no `/Subtype /Widget`.
fn parent_object(pdf: &[u8]) -> (u32, String) {
    find_object(pdf, |b| b.contains("/T (choice)") || b.contains("/T(choice)"))
        .expect("the parent field must be written")
}

#[test]
fn test_radio_parent_lists_its_widgets_in_kids() {
    let pdf = two_option_group();
    let (_, parent) = parent_object(&pdf);
    assert!(
        parent.contains("/Kids"),
        "Table 220: a terminal field's /Kids shall refer to its widget \
         annotations.\nParent: {parent}"
    );
    let kids = parent
        .split("/Kids")
        .nth(1)
        .and_then(|s| s.split(']').next())
        .unwrap_or("");
    assert_eq!(
        kids.matches(" 0 R").count(),
        2,
        "two options means two /Kids entries.\nKids: {kids}"
    );
}

#[test]
fn test_each_radio_widget_points_back_through_parent() {
    let pdf = two_option_group();
    let (parent_id, _) = parent_object(&pdf);
    let widgets: Vec<(u32, String)> = objects(&pdf)
        .into_iter()
        .filter(|(_, b)| b.contains("/Subtype /Widget") || b.contains("/Subtype/Widget"))
        .collect();
    assert_eq!(widgets.len(), 2, "the two option widgets must be written");
    for (id, body) in &widgets {
        assert!(
            body.contains(&format!("/Parent {parent_id} 0 R")),
            "widget {id} must reference its parent field (Table 188, \
             pdf.md:27243).\nWidget: {body}"
        );
    }
}

#[test]
fn test_only_widget_annotations_reach_annots() {
    let pdf = two_option_group();
    let (parent_id, _) = parent_object(&pdf);
    let (_, page) = find_object(&pdf, |b| b.contains("/Type /Page") && b.contains("/Annots"))
        .expect("the page must carry /Annots");
    let annots = page
        .split("/Annots")
        .nth(1)
        .and_then(|s| s.split(']').next())
        .unwrap_or("");
    assert_eq!(
        annots.matches(" 0 R").count(),
        2,
        "/Annots holds annotation dictionaries (Table 30, pdf.md:5786); the \
         non-annotation parent must not be among them.\n/Annots: {annots}"
    );
    assert!(
        !annots.contains(&format!("{parent_id} 0 R")),
        "the parent field reached /Annots.\n/Annots: {annots}"
    );
}

#[test]
fn test_parent_field_carries_no_page_reference() {
    // The fourth, unreported fault: the serialiser stamped /P onto every entry
    // of form_fields, so a field that is not an annotation claimed a page.
    let pdf = two_option_group();
    let (_, parent) = parent_object(&pdf);
    assert!(
        !parent.contains("/P "),
        "a non-annotation field has no page to belong to.\nParent: {parent}"
    );
}

#[test]
fn test_single_widget_field_still_omits_kids() {
    // The control the analysis asks for. Table 220 permits omitting /Kids only
    // when one widget's contents are merged into the field dictionary — which
    // is exactly what a lone checkbox is. A fix must not start emitting /Kids
    // for those.
    use pdf_oxide::geometry::Rect;
    use pdf_oxide::writer::form_fields::CheckboxWidget;

    let mut w = PdfWriter::new();
    w.add_page(612.0, 792.0)
        .add_checkbox(CheckboxWidget::new("lonely", Rect::new(50.0, 700.0, 20.0, 20.0)));
    let pdf = w.finish().expect("write");

    let (_, field) = find_object(&pdf, |b| b.contains("/T (lonely)") || b.contains("/T(lonely)"))
        .expect("the checkbox must be written");
    assert!(
        !field.contains("/Kids"),
        "a single merged widget omits /Kids (pdf.md:28677).\nField: {field}"
    );
    assert!(
        field.contains("/P "),
        "and it *is* an annotation, so it keeps /P.\nField: {field}"
    );
}
