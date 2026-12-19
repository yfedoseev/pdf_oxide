//! A form field's text on the page is what its appearance draws.
//!
//! ISO 32000-1:2008 §12.5.5: a widget's normal appearance is what the page
//! shows. §12.7.3.3: a reader builds an appearance from the field's value
//! when the widget has none, or when the form asks for every appearance to
//! be built (`/NeedAppearances`, Table 218). So a widget with an
//! appearance of its own shows that appearance, empty or out of date, and
//! its value is read as page text only where an appearance would be built
//! from it. The value stays readable through the form fields.
//!
//! Each page draws `Name:` and holds one widget whose value is
//! `Stored Value`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::extractors::forms::FormExtractor;
use pdf_oxide::PdfDocument;

/// The shape of one form widget.
struct Widget<'a> {
    /// `/FT` and any further field entries.
    field: &'a str,
    /// `/V`, if any.
    value: Option<&'a str>,
    /// The widget's `/AP` entry, `None` for none; object 7 is the appearance.
    ap: Option<&'a str>,
    /// The appearance stream's content.
    body: &'a str,
    /// The appearance's `/BBox`.
    bbox: &'a str,
    need_appearances: bool,
}

impl Default for Widget<'_> {
    fn default() -> Self {
        Widget {
            field: "/FT /Tx",
            value: Some("Stored Value"),
            ap: Some("<< /N 7 0 R >>"),
            body: "",
            bbox: "[0 0 180 22]",
            need_appearances: false,
        }
    }
}

/// A one-page form: the page draws `Name:` and holds the one widget.
fn build(w: &Widget) -> Vec<u8> {
    let page_text = "BT /F1 12 Tf 72 720 Td (Name:) Tj ET";
    let need = if w.need_appearances {
        " /NeedAppearances true"
    } else {
        ""
    };
    let value = w.value.map_or(String::new(), |v| format!(" /V ({v})"));
    let ap = w.ap.map_or(String::new(), |a| format!(" /AP {a}"));
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [8 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{page_text}\nendstream", page_text.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!("<< /Fields [8 0 R] /DA (/F1 10 Tf 0 g) /DR << /Font << /F1 5 0 R >> >>{need} >>"),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox {} \
             /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{}\nendstream",
            w.bbox,
            w.body.len(),
            w.body
        ),
        format!(
            "<< /Type /Annot /Subtype /Widget {} /T (name){value} \
             /Rect [130 712 310 734] /F 4 /P 3 0 R /DA (/F1 10 Tf 0 g){ap} >>",
            w.field
        ),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

const COMBO: &str = "/FT /Ch /Ff 131072 /Opt [(Stored Value) (Other)]";

/// A text field (`text`) or a combo box (`combo`) with the appearance
/// stream `appearance` (no /AP when `None`).
fn form(field: &str, appearance: Option<&str>, need_appearances: bool) -> Vec<u8> {
    build(&Widget {
        field: if field == "combo" { COMBO } else { "/FT /Tx" },
        ap: appearance.map(|_| "<< /N 7 0 R >>"),
        body: appearance.unwrap_or(""),
        need_appearances,
        ..Widget::default()
    })
}

/// The page's text, Markdown and HTML.
fn surfaces(pdf: Vec<u8>) -> (PdfDocument, [String; 3]) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let opts = ConversionOptions::default();
    let text = doc.extract_text(0).expect("text");
    let md = doc.to_markdown(0, &opts).expect("markdown");
    let html = doc.to_html(0, &opts).expect("html");
    (doc, [text, md, html])
}

const DRAWN: &str = "BT /F1 10 Tf 2 6 Td (Drawn Value) Tj ET";

#[test]
fn test_an_empty_appearance_shows_no_value() {
    let (doc, outs) = surfaces(form("text", Some(""), false));
    for out in &outs {
        assert!(out.contains("Name:"), "{out}");
        assert!(!out.contains("Stored Value"), "the appearance draws nothing: {out}");
    }
    let fields = FormExtractor::extract_fields(&doc).expect("fields");
    assert!(
        format!("{:?}", fields[0].value).contains("Stored Value"),
        "{:?}",
        fields[0].value
    );
}

#[test]
fn test_an_appearance_drawing_other_text_shows_that_text() {
    let (_, outs) = surfaces(form("text", Some(DRAWN), false));
    for out in &outs {
        assert!(out.contains("Drawn Value"), "{out}");
        assert!(!out.contains("Stored Value"), "{out}");
    }
}

#[test]
fn test_a_combo_box_with_an_empty_appearance_shows_no_value() {
    let (_, outs) = surfaces(form("combo", Some(""), false));
    for out in &outs {
        assert!(!out.contains("Stored Value"), "{out}");
    }
}

#[test]
fn test_a_widget_without_an_appearance_shows_its_value() {
    let (_, outs) = surfaces(form("text", None, false));
    for out in &outs {
        assert!(out.contains("Stored Value"), "{out}");
    }
}

#[test]
fn test_a_form_that_asks_for_appearances_shows_the_value() {
    let (_, outs) = surfaces(form("text", Some(""), true));
    for out in &outs {
        assert!(out.contains("Stored Value"), "{out}");
    }
}

#[test]
fn test_a_combo_box_appearance_drawing_other_text_shows_that_text() {
    let (_, outs) = surfaces(form("combo", Some(DRAWN), false));
    for out in &outs {
        assert!(out.contains("Drawn Value") && !out.contains("Stored Value"), "{out}");
    }
}

#[test]
fn test_a_multi_line_appearance_keeps_its_lines() {
    let (_, [text, ..]) = surfaces(build(&Widget {
        field: "/FT /Tx /Ff 4096",
        value: Some("First line\\rSecond line"),
        body: "BT /F1 10 Tf 2 12 Td (First line) Tj 0 -10 Td (Second line) Tj ET",
        ..Widget::default()
    }));
    assert!(text.lines().any(|l| l.trim() == "First line"), "{text}");
    assert!(text.lines().any(|l| l.trim() == "Second line"), "{text}");
}

#[test]
fn test_a_form_that_builds_appearances_shows_nothing_for_an_empty_value() {
    let (_, outs) = surfaces(build(&Widget {
        value: None,
        body: "BT /F1 10 Tf 2 6 Td (Old Value) Tj ET",
        need_appearances: true,
        ..Widget::default()
    }));
    for out in &outs {
        assert!(!out.contains("Old Value"), "the appearance is built from no value: {out}");
    }
}

#[test]
fn test_text_an_appearance_draws_outside_its_box_is_not_shown() {
    let (_, outs) = surfaces(build(&Widget {
        value: None,
        body: "BT /F1 10 Tf 300 6 Td (Page Artwork) Tj ET",
        ..Widget::default()
    }));
    for out in &outs {
        assert!(!out.contains("Page Artwork"), "a form is clipped to its box: {out}");
    }
}

#[test]
fn test_an_appearance_with_an_empty_box_shows_nothing() {
    let (_, outs) = surfaces(build(&Widget {
        value: None,
        body: DRAWN,
        bbox: "[0 0 0 0]",
        ..Widget::default()
    }));
    for out in &outs {
        assert!(!out.contains("Drawn Value"), "{out}");
    }
}

#[test]
fn test_an_appearance_with_no_normal_entry_shows_the_value() {
    let (_, outs) = surfaces(build(&Widget {
        ap: Some("<< /D 7 0 R >>"),
        body: DRAWN,
        ..Widget::default()
    }));
    for out in &outs {
        assert!(out.contains("Stored Value") && !out.contains("Drawn Value"), "{out}");
    }
}

#[test]
fn test_appearance_states_with_none_selected_show_nothing() {
    let (_, outs) = surfaces(build(&Widget {
        ap: Some("<< /N << /One 7 0 R >> >>"),
        body: DRAWN,
        ..Widget::default()
    }));
    for out in &outs {
        assert!(!out.contains("Stored Value") && !out.contains("Drawn Value"), "{out}");
    }
}
