//! Text, combo box, list box and push button fields made with `PdfWriter`
//! carry a normal appearance stream (ISO 32000-1 §12.5.5, §12.7.4), so they
//! show in a consumer that does not rebuild appearances from
//! `/NeedAppearances`.

use pdf_oxide::geometry::Rect;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::{
    ComboBoxWidget, ListBoxWidget, PdfWriter, PushButtonWidget, TextFieldWidget,
};
use pdf_oxide::PdfDocument;

const FIELDS: [(&str, Rect); 4] = [
    (
        "txt",
        Rect {
            x: 20.0,
            y: 150.0,
            width: 120.0,
            height: 24.0,
        },
    ),
    (
        "cmb",
        Rect {
            x: 20.0,
            y: 110.0,
            width: 120.0,
            height: 24.0,
        },
    ),
    (
        "lst",
        Rect {
            x: 20.0,
            y: 40.0,
            width: 120.0,
            height: 60.0,
        },
    ),
    (
        "btn",
        Rect {
            x: 160.0,
            y: 150.0,
            width: 60.0,
            height: 24.0,
        },
    ),
];

fn build() -> Vec<u8> {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(240.0, 200.0);
        page.add_text_field(
            TextFieldWidget::new("txt", FIELDS[0].1)
                .with_value("Hello")
                .with_border_color(1.0, 0.0, 0.0),
        );
        page.add_combo_box(
            ComboBoxWidget::new("cmb", FIELDS[1].1)
                .with_options(vec!["A", "B", "C"])
                .with_value("B")
                .with_border_color(1.0, 0.0, 0.0),
        );
        page.add_list_box(
            ListBoxWidget::new("lst", FIELDS[2].1)
                .with_options(vec!["One", "Two", "Three"])
                .with_border_color(1.0, 0.0, 0.0),
        );
        page.add_push_button(
            PushButtonWidget::new("btn", FIELDS[3].1)
                .with_caption("Go")
                .with_border_color(1.0, 0.0, 0.0),
        );
    }
    writer.finish().expect("document builds")
}

/// The widget dictionaries of the file, by partial name.
fn widgets(doc: &PdfDocument) -> Vec<(String, std::collections::HashMap<String, Object>)> {
    let size = doc
        .trailer()
        .as_dict()
        .and_then(|d| d.get("Size"))
        .and_then(|s| s.as_integer())
        .unwrap_or(0) as u32;
    (1..size)
        .filter_map(|id| doc.load_object(ObjectRef::new(id, 0)).ok())
        .filter_map(|o| o.as_dict().cloned())
        .filter(|d| d.get("Subtype").and_then(|s| s.as_name()) == Some("Widget"))
        .filter_map(|d| {
            let name = match d.get("T") {
                Some(Object::String(b)) => String::from_utf8_lossy(b).into_owned(),
                _ => return None,
            };
            Some((name, d))
        })
        .collect()
}

fn normal_stream(doc: &PdfDocument, widget: &std::collections::HashMap<String, Object>) -> Object {
    let ap = match widget.get("AP") {
        Some(Object::Dictionary(d)) => d.clone(),
        other => panic!("no /AP: {other:?}"),
    };
    match ap.get("N") {
        Some(Object::Reference(r)) => doc.load_object(*r).expect("stream loads"),
        other => panic!("/AP /N is not a reference to a stream: {other:?}"),
    }
}

#[test]
fn test_writer_fields_have_a_normal_appearance_stream() {
    let doc = PdfDocument::from_bytes(build()).expect("parses");
    let found = widgets(&doc);
    for (name, _) in FIELDS {
        let (_, widget) = found
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no widget {name}"));
        let stream = normal_stream(&doc, widget);
        let Object::Stream { dict, .. } = &stream else {
            panic!("{name}: /AP /N is not a stream");
        };
        assert_eq!(dict.get("Subtype").and_then(|s| s.as_name()), Some("Form"), "{name}");
        let content = stream.decode_stream_data().expect("decodes");
        assert!(!content.is_empty(), "{name}: empty appearance");
    }
}

#[test]
fn test_writer_appearances_show_the_value_option_and_caption() {
    let doc = PdfDocument::from_bytes(build()).expect("parses");
    let found = widgets(&doc);
    let content_of = |name: &str| {
        let (_, widget) = found.iter().find(|(n, _)| n == name).expect("widget");
        let data = normal_stream(&doc, widget)
            .decode_stream_data()
            .expect("decodes");
        String::from_utf8_lossy(&data).into_owned()
    };
    assert!(content_of("txt").contains("(Hello) Tj"));
    assert!(content_of("cmb").contains("(B) Tj"));
    let list = content_of("lst");
    for option in ["(One) Tj", "(Two) Tj", "(Three) Tj"] {
        assert!(list.contains(option), "list box lacks {option}");
    }
    assert!(content_of("btn").contains("(Go) Tj"));
}

#[test]
fn test_writer_appearance_declares_the_font_it_sets() {
    let doc = PdfDocument::from_bytes(build()).expect("parses");
    let found = widgets(&doc);
    let (_, widget) = found.iter().find(|(n, _)| n == "txt").expect("widget");
    let Object::Stream { dict, .. } = normal_stream(&doc, widget) else {
        panic!("not a stream");
    };
    let font_declared = match dict.get("Resources") {
        Some(Object::Dictionary(r)) => match r.get("Font") {
            Some(Object::Dictionary(f)) => f.contains_key("Helv"),
            _ => false,
        },
        _ => false,
    };
    assert!(font_declared, "the stream must declare /Helv in its own /Resources");
}

#[cfg(feature = "rendering")]
#[test]
fn test_writer_fields_paint_inside_their_rectangles() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let doc = PdfDocument::from_bytes(build()).expect("parses");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("renders");
    let (w, h) = (img.width as usize, img.height as usize);
    for (name, r) in FIELDS {
        let (x0, x1) = (r.x as usize, ((r.x + r.width) as usize).min(w));
        let (y0, y1) = (h - (r.y + r.height) as usize, h - r.y as usize);
        let painted = (y0..y1)
            .flat_map(|y| (x0..x1).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let p = &img.data[(y * w + x) * 4..(y * w + x) * 4 + 3];
                p != [255, 255, 255]
            })
            .count();
        assert!(painted > 0, "{name}: nothing painted inside its rectangle");
    }
}

fn content_of_first_widget(bytes: Vec<u8>) -> Option<String> {
    let doc = PdfDocument::from_bytes(bytes).expect("parses");
    let found = widgets(&doc);
    let (_, widget) = found.first().expect("a widget");
    widget.get("AP")?;
    let data = normal_stream(&doc, widget)
        .decode_stream_data()
        .expect("decodes");
    Some(String::from_utf8_lossy(&data).into_owned())
}

/// A value the WinAnsi font cannot show is reported, and the field keeps its
/// value without a drawn appearance rather than showing `?`.
#[test]
fn test_a_value_outside_winansi_is_reported_and_not_drawn_as_question_marks() {
    let mut writer = PdfWriter::new();
    writer.add_page(200.0, 100.0).add_text_field(
        TextFieldWidget::new("ru", Rect::new(10.0, 10.0, 120.0, 24.0))
            .with_value("\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}"),
    );
    let (bytes, warnings) = writer.finish_with_warnings().expect("builds");
    assert!(
        warnings.iter().any(|w| matches!(
            w,
            pdf_oxide::writer::WriterWarning::FormFieldAppearanceOmitted { field, .. } if field == "ru"
        )),
        "{warnings:?}"
    );
    assert!(content_of_first_widget(bytes).is_none(), "no appearance is written for it");
}

/// Delimiters and backslashes in a value reach the `Tj` operand escaped, so
/// the content stream stays well formed and shows the same text.
#[test]
fn test_a_value_with_delimiters_and_backslash_is_escaped_in_the_operand() {
    let mut writer = PdfWriter::new();
    writer.add_page(200.0, 100.0).add_text_field(
        TextFieldWidget::new("t", Rect::new(10.0, 10.0, 120.0, 24.0)).with_value("a)(\\ b"),
    );
    let content = content_of_first_widget(writer.finish().expect("builds")).expect("drawn");
    assert!(content.contains("(a\\)\\(\\\\ b) Tj"), "{content}");
}

#[test]
fn test_a_font_size_that_is_not_a_number_fails_the_document() {
    let mut writer = PdfWriter::new();
    writer.add_page(200.0, 100.0).add_text_field(
        TextFieldWidget::new("t", Rect::new(10.0, 10.0, 120.0, 24.0)).with_font("Helv", f32::NAN),
    );
    assert!(writer.finish().is_err());
}

#[test]
fn test_a_rectangle_that_is_not_finite_fails_the_document() {
    let mut writer = PdfWriter::new();
    writer
        .add_page(200.0, 100.0)
        .add_text_field(TextFieldWidget::new("t", Rect::new(f32::INFINITY, 10.0, 120.0, 24.0)));
    assert!(writer.finish().is_err());
}

#[test]
fn test_the_appearance_font_follows_the_fields_font_name() {
    let mut writer = PdfWriter::new();
    writer.add_page(200.0, 100.0).add_text_field(
        TextFieldWidget::new("t", Rect::new(10.0, 10.0, 120.0, 24.0))
            .with_value("x")
            .with_font("Cour", 10.0),
    );
    let doc = PdfDocument::from_bytes(writer.finish().expect("builds")).expect("parses");
    let found = widgets(&doc);
    let (_, widget) = found.first().expect("a widget");
    let Object::Stream { dict, .. } = normal_stream(&doc, widget) else {
        panic!("not a stream");
    };
    let base = match dict.get("Resources") {
        Some(Object::Dictionary(r)) => match r.get("Font") {
            Some(Object::Dictionary(f)) => match f.get("Cour") {
                Some(Object::Dictionary(face)) => face
                    .get("BaseFont")
                    .and_then(|b| b.as_name())
                    .map(str::to_string),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    };
    assert_eq!(base.as_deref(), Some("Courier"));
}

#[test]
fn test_a_font_that_is_not_a_standard_text_font_fails_the_document() {
    let mut writer = PdfWriter::new();
    writer.add_page(200.0, 100.0).add_text_field(
        TextFieldWidget::new("t", Rect::new(10.0, 10.0, 120.0, 24.0)).with_font("Wingdings", 10.0),
    );
    assert!(writer.finish().is_err());
}
