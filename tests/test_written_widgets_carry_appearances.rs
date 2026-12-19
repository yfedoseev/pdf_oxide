//! A written form widget carries a real `/AP`.
//!
//! A checkbox written checked and one written unchecked were the same picture.
//! `git grep '"AP"' -- src/writer/` found **no hit under
//! `src/writer/form_fields/`** — the widget builders wrote `/MK`, an *appearance
//! characteristics* dictionary from which a reader **may** construct an
//! appearance, and stopped. A non-interactive consumer does not synthesise from
//! `/MK`.
//!
//! §12.5.5 (`pdf.md:26235`): "**Each appearance stream is a form XObject** (see
//! 8.10, "Form XObjects"): a self-contained content stream that shall be
//! rendered inside the annotation rectangle."
//!
//! And the escape hatch was off: Table 218 (`pdf.md:28613`) gives
//! `/NeedAppearances` the **default value false**, and `AcroFormBuilder::build`
//! only emits it when a caller opts in. So the file asserted that its
//! appearances were complete while having none — the `false` default is what
//! turns "we did not set it" into a positive claim.
//!
//! §12.7.4.2.3's EXAMPLE 1 (`pdf.md:29131`) hands over the shape verbatim:
//! `/AP << /N << /Yes 2 0 R /Off 3 0 R >> >>`.
//!
//! **The generator already existed and was unreferenced.**
//! `form_fields/form_appearance.rs` has had `checkbox_on_appearance`,
//! `checkbox_off_appearance`, `radio_on_appearance` and `radio_off_appearance`
//! all along; nothing called them. Its own header note assumes
//! `/NeedAppearances`, which is why.

use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::form_fields::CheckboxWidget;
use pdf_oxide::writer::PdfWriter;

/// Every `N 0 obj … endobj` body, keyed by object number.
fn objects(pdf: &[u8]) -> Vec<(u32, String)> {
    let text = String::from_utf8_lossy(pdf);
    let mut out = Vec::new();
    let mut rest: &str = &text;
    while let Some(pos) = rest.find(" 0 obj") {
        let num: String = rest[..pos]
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
        rest = &after[end..];
    }
    out
}

fn a_checkbox() -> Vec<u8> {
    let mut w = PdfWriter::new();
    w.add_page(612.0, 792.0)
        .add_checkbox(CheckboxWidget::new("agree", Rect::new(50.0, 700.0, 20.0, 20.0)));
    w.finish().expect("write")
}

fn widget(pdf: &[u8]) -> String {
    objects(pdf)
        .into_iter()
        .find(|(_, b)| b.contains("/T (agree)") || b.contains("/T(agree)"))
        .map(|(_, b)| b)
        .expect("the checkbox must be written")
}

#[test]
fn test_written_checkbox_carries_an_ap_state_subdictionary() {
    let pdf = a_checkbox();
    let w = widget(&pdf);
    assert!(
        w.contains("/AP"),
        "the widget carried /MK and no /AP; §12.5.5 requires an appearance \
         *stream*, and a non-interactive consumer does not construct one from \
         /MK.\nWidget: {w}"
    );
    let ap = w.split("/AP").nth(1).unwrap_or("");
    assert!(ap.contains("/N"), "/AP must have a /N entry.\n/AP: {ap}");
    assert!(ap.contains("/Off"), "the off state is named /Off (§12.7.4.2.3).\n/AP: {ap}");
    assert!(
        ap.contains("/agree") || ap.contains("/Yes"),
        "the on state is named by the export value.\n/AP: {ap}"
    );
}

#[test]
fn test_appearance_states_reference_form_xobjects() {
    // §12.5.5: "Each appearance stream is a form XObject". A dictionary of
    // names pointing at nothing would satisfy the test above on its own.
    let pdf = a_checkbox();
    let forms: Vec<(u32, String)> = objects(&pdf)
        .into_iter()
        .filter(|(_, b)| b.contains("/Subtype /Form") || b.contains("/Subtype/Form"))
        .collect();
    assert!(forms.len() >= 2, "one form XObject per appearance state, got {}", forms.len());
    for (id, body) in &forms {
        assert!(
            body.contains("/BBox"),
            "appearance stream {id} must carry a /BBox — §12.5.5 says it is \
             rendered inside the annotation rectangle.\nStream: {body}"
        );
    }
}

#[test]
fn test_every_appearance_reference_resolves() {
    // The assertion that catches a dangling id: every `N 0 R` inside /AP must
    // name an object the file actually writes.
    let pdf = a_checkbox();
    let ids: Vec<u32> = objects(&pdf).into_iter().map(|(n, _)| n).collect();
    let w = widget(&pdf);
    let ap = w.split("/AP").nth(1).unwrap_or("").to_string();
    let mut refs = 0;
    for token in ap.split(" 0 R") {
        if let Some(num) = token
            .rsplit(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|d| d.parse::<u32>().ok())
        {
            if ap.contains(&format!("{num} 0 R")) {
                refs += 1;
                assert!(ids.contains(&num), "/AP references object {num}, which is never written");
            }
        }
    }
    assert!(refs >= 2, "expected at least two appearance references");
}

#[test]
fn test_document_with_no_widgets_writes_no_appearance_streams() {
    // The control: the appearance machinery must not fire for a page that has
    // no form fields at all.
    let mut w = PdfWriter::new();
    w.add_page(612.0, 792.0)
        .add_text("plain", 72.0, 700.0, "Helvetica", 12.0);
    let pdf = w.finish().expect("write");
    let forms = objects(&pdf)
        .into_iter()
        .filter(|(_, b)| b.contains("/Subtype /Form"))
        .count();
    assert_eq!(forms, 0, "no widgets means no appearance streams");
}

#[test]
fn test_written_radio_widget_carries_an_ap() {
    // The same wiring for radios. Each option gets its own on/off pair — the
    // on state named by the export value, `/Off` reserved (§12.7.4.2.3).
    use pdf_oxide::writer::form_fields::RadioButtonGroup;

    let mut w = PdfWriter::new();
    let group = RadioButtonGroup::new("payment")
        .add_button("credit", Rect::new(50.0, 700.0, 20.0, 20.0), "Credit")
        .add_button("debit", Rect::new(50.0, 660.0, 20.0, 20.0), "Debit");
    w.add_page(612.0, 792.0).add_radio_group(group);
    let pdf = w.finish().expect("write");

    let widgets: Vec<String> = objects(&pdf)
        .into_iter()
        .filter(|(_, b)| b.contains("/Subtype /Widget") || b.contains("/Subtype/Widget"))
        .map(|(_, b)| b)
        .collect();
    assert_eq!(widgets.len(), 2, "two options means two widgets");
    for body in &widgets {
        assert!(
            body.contains("/AP"),
            "each radio widget needs its own appearance dictionary \
            .\nWidget: {body}"
        );
        let ap = body.split("/AP").nth(1).unwrap_or("");
        assert!(ap.contains("/Off"), "/AP: {ap}");
    }

    // One on/off pair per option, so four form XObjects in total.
    let forms = objects(&pdf)
        .into_iter()
        .filter(|(_, b)| b.contains("/Subtype /Form") || b.contains("/Subtype/Form"))
        .count();
    assert_eq!(forms, 4, "two options, two states each");
}

#[test]
fn test_each_radio_option_names_its_own_on_state() {
    // The states must not collide: an option's on state is *its* export value,
    // so a viewer selecting /credit does not light up the debit widget.
    use pdf_oxide::writer::form_fields::RadioButtonGroup;

    let mut w = PdfWriter::new();
    let group = RadioButtonGroup::new("payment")
        .add_button("credit", Rect::new(50.0, 700.0, 20.0, 20.0), "Credit")
        .add_button("debit", Rect::new(50.0, 660.0, 20.0, 20.0), "Debit");
    w.add_page(612.0, 792.0).add_radio_group(group);
    let pdf = w.finish().expect("write");

    let aps: Vec<String> = objects(&pdf)
        .into_iter()
        .filter(|(_, b)| b.contains("/Subtype /Widget") || b.contains("/Subtype/Widget"))
        .map(|(_, b)| b.split("/AP").nth(1).unwrap_or("").to_string())
        .collect();
    assert!(
        aps.iter().any(|a| a.contains("/credit")),
        "one widget's /AP must name /credit: {aps:?}"
    );
    assert!(
        aps.iter().any(|a| a.contains("/debit")),
        "the other's must name /debit: {aps:?}"
    );
}
