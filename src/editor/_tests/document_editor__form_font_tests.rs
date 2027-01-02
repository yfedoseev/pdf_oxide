use super::*;
use crate::editor::form_fields::FormFieldValue;
use crate::work::Work;

/// A page with `widgets`, each given as the entries of a text field, and a form
/// with `form` besides its `/Fields`. Widget `i` is at the height `700 - 20 i`.
fn editor(form: &str, widgets: &[String]) -> DocumentEditor {
    let kids: String = (10..10 + widgets.len())
        .map(|id| format!("{id} 0 R "))
        .collect();
    let mut objects =
        vec![
        (1, format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{kids}] {form} >> >>")),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string()),
        (
            3,
            format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [{kids}] >>"),
        ),
        (
            4,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
                .to_string(),
        ),
    ];
    objects.extend(widgets.iter().enumerate().map(|(i, entries)| {
        let bottom = 700 - 20 * i as i32;
        let widget = format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /P 3 0 R \
             /Rect [100 {bottom} 300 {}] {entries} >>",
            bottom + 15
        );
        (10 + i, widget)
    }));
    let mut pdf = String::from("%PDF-1.7\n");
    let mut xref = String::from("xref\n0 1\n0000000000 65535 f \n");
    for (id, body) in &objects {
        xref += &format!("{id} 1\n{:010} 00000 n \n", pdf.len());
        pdf += &format!("{id} 0 obj\n{body}\nendobj\n");
    }
    let start = pdf.len();
    pdf += &format!(
        "{xref}trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n",
        10 + widgets.len()
    );
    DocumentEditor::from_bytes(pdf.into_bytes()).expect("fixture opens")
}

/// The words of the first page of a saved file, top to bottom.
fn words(saved: &[u8]) -> Vec<String> {
    let document = PdfDocument::from_bytes(saved.to_vec()).expect("reopen");
    let text = document.extract_text(0).expect("text");
    text.split_whitespace().map(str::to_string).collect()
}

fn count(haystack: &[u8], needle: &str) -> usize {
    haystack
        .windows(needle.len())
        .filter(|window| *window == needle.as_bytes())
        .count()
}

/// Flattened fields that name one font of the form have it read and written once
/// for all of them, whether by one name or by several (§12.7.3.3).
#[test]
fn test_a_form_font_is_read_and_written_once_for_all_fields() {
    let widgets: Vec<String> = (0..20)
        .map(|i| {
            let appearance = ["", "/DA (/Same 9 Tf)"][i % 2];
            format!("/T (f{i}) /V (value{i}) {appearance}")
        })
        .collect();
    let form = "/DA (/F 9 Tf 0 g) /DR << /Font << /F 4 0 R /Same 4 0 R >> >>";
    let mut editor = editor(form, &widgets);
    editor.flatten_forms().expect("flatten");
    for _ in 0..2 {
        crate::work::reset();
        let saved = editor.save_to_bytes().expect("save");
        assert_eq!(crate::work::count(Work::FontDictReads), 1);
        // The one the appearances share: the form, and its own, are gone.
        assert_eq!(count(&saved, "/Times-Roman"), 1);
        assert_eq!(words(&saved), (0..20).map(|i| format!("value{i}")).collect::<Vec<_>>());
    }
}

/// A default appearance longer than any string of a content stream is not read for
/// each field that inherits it: the values are drawn in the stand-in font, and the
/// document says so.
#[test]
fn test_an_endless_default_appearance_is_not_read() {
    let form = |length: usize| {
        let filler = " ".repeat(length - "/F 9 Tf".len());
        format!("/DA ({filler}/F 9 Tf) /DR << /Font << /F 4 0 R >> >>")
    };
    let widgets = ["/T (one) /V (Value)".to_string()];
    for (length, is_read) in [
        (MAX_DEFAULT_APPEARANCE_BYTES, true),
        (MAX_DEFAULT_APPEARANCE_BYTES + 1, false),
    ] {
        let mut editor = editor(&form(length), &widgets);
        editor.flatten_forms().expect("flatten");
        let saved = editor.save_to_bytes().expect("save");
        // That of an appearance drawn in it: the form, and its own, are gone.
        assert_eq!(count(&saved, "/Times-Roman"), usize::from(is_read), "{length}");
        assert_eq!(words(&saved), ["Value"]);
        let messages: Vec<String> = editor
            .source
            .structured_warnings()
            .into_iter()
            .map(|warning| warning.message)
            .collect();
        let expected = (!is_read)
            .then(|| "a default appearance of more than 32767 bytes was not read".to_string());
        assert_eq!(messages, Vec::from_iter(expected));
    }
}

/// The appearances of filled fields name one object with the form's default
/// resources instead of each having a copy of them.
#[test]
fn test_filled_fields_share_the_resources_of_the_form() {
    let widgets: Vec<String> = (0..10).map(|i| format!("/T (f{i})")).collect();
    let inside = "/DA (/F 9 Tf) /DR << /Marker true /Font << /F 4 0 R >> >>";
    let mut editor = editor(inside, &widgets);
    for i in 0..10 {
        editor
            .set_form_field_value(&format!("f{i}"), FormFieldValue::Text(format!("value{i}")))
            .expect("fill");
    }
    let saved = editor.save_to_bytes().expect("save");
    // In the form, and in the object the appearances share.
    assert_eq!(count(&saved, "/Marker"), 2);
    assert_eq!(words(&saved), (0..10).map(|i| format!("value{i}")).collect::<Vec<_>>());
}

/// An edit by name changes the first field of that name: the fields listed hold it
/// once, and a later field of the name has the value it has in the file.
#[test]
fn test_an_edited_field_is_listed_once_among_fields_of_its_name() {
    let widgets = ["/T (a) /V (old)", "/T (a) /V (other)", "/T (b)", "/T (a)"].map(str::to_string);
    let mut editor = editor("", &widgets);
    editor
        .set_form_field_value("a", FormFieldValue::Text("new".into()))
        .expect("fill");
    let listed: Vec<(String, FormFieldValue)> = editor
        .get_form_fields()
        .expect("fields")
        .iter()
        .map(|field| (field.name().to_string(), field.value()))
        .collect();
    let text = |value: &str| FormFieldValue::Text(value.to_string());
    assert_eq!(
        listed,
        [
            ("a".to_string(), text("new")),
            ("a".to_string(), text("other")),
            ("b".to_string(), FormFieldValue::None),
            ("a".to_string(), FormFieldValue::None),
        ]
    );
}
