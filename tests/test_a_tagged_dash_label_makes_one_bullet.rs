//! A tagged list item whose body opens with a literal dash glyph makes one bullet in
//! Markdown and one list item in HTML, not `- - text`.
//!
//! Word writes a dash-bulleted list as `L` > `LI` > `LBody`, the body holding the
//! dash, a space and the text as separate runs. The item is the bullet: the
//! converter supplies the marker for it, so the dash glyph must not also be kept.

mod tagged_pdf_support;

use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

const ITEMS: [&str; 3] = [
    "In each folder only the first file is required",
    "Within the first file the data label holds the truth",
    "Within the first file the signal holds the readings",
];

/// One list of three items. `label` is the text of each item's `Lbl` (none: the
/// item has only a body); `lead` is the first run of each body, drawn apart from
/// the text after it; `text` is the text after it (none: the body is `lead` alone).
fn page(label: Option<&str>, lead: &str, text: bool) -> Vec<u8> {
    let mut content = String::from("BT /F1 11 Tf\n");
    let mut objects = vec![
        (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".to_string()),
        (
            9,
            "<< /Type /StructElem /S /L /P 8 0 R /K [10 0 R 13 0 R 16 0 R] >>".to_string(),
        ),
    ];
    for (k, item) in ITEMS.iter().enumerate() {
        let y = 700 - 16 * k as i32;
        let (li, body) = (10 + 3 * k, 12 + 3 * k);
        let mut kids = String::new();
        let mut mcid = 2 * k;
        if let Some(label) = label {
            content.push_str(&format!(
                "/Lbl <</MCID {mcid}>> BDC 1 0 0 1 72 {y} Tm ({label}) Tj EMC\n"
            ));
            objects.push((
                li + 1,
                format!("<< /Type /StructElem /S /Lbl /P {li} 0 R /Pg 3 0 R /K {mcid} >>"),
            ));
            kids.push_str(&format!("{} 0 R ", li + 1));
            mcid += 1;
        }
        let rest = if text {
            format!("1 0 0 1 93.4 {y} Tm ( ) Tj 1 0 0 1 108 {y} Tm ({item}) Tj")
        } else {
            String::new()
        };
        content.push_str(&format!(
            "/LBody <</MCID {mcid}>> BDC 1 0 0 1 90 {y} Tm ({lead}) Tj {rest} EMC\n"
        ));
        objects.push((
            body,
            format!("<< /Type /StructElem /S /LBody /P {li} 0 R /Pg 3 0 R /K {mcid} >>"),
        ));
        kids.push_str(&format!("{body} 0 R"));
        objects.push((li, format!("<< /Type /StructElem /S /LI /P 9 0 R /K [{kids}] >>")));
    }
    content.push_str("ET\n");
    build(&Doc {
        content: &content,
        root: "/K [8 0 R]",
        objects,
        ..Doc::default()
    })
}

#[test]
fn test_a_tagged_dash_label_makes_one_bullet() {
    let doc = PdfDocument::from_bytes(page(None, "-", true)).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(!md.contains("- - "), "the dash label is doubled: {md}");
    for item in ITEMS {
        let line = md
            .lines()
            .find(|l| l.contains(item))
            .unwrap_or_else(|| panic!("{item} missing: {md}"));
        assert!(
            line.starts_with("- ") && !line.starts_with("- -"),
            "one bullet marker: {line:?}"
        );
    }
    let html = doc.to_html(0, &Default::default()).unwrap();
    assert_eq!(html.matches("<li>").count(), ITEMS.len(), "one list item each: {html}");
    assert!(
        !html.contains("<li>- ") && !html.contains("<li>-</li>"),
        "the dash is no item text: {html}"
    );
}

/// With a label the label is the marker; a dash opening the body is content.
#[test]
fn test_a_dash_opening_a_labelled_items_body_is_kept_as_its_text() {
    for lead in ["\\226", "-"] {
        let doc = PdfDocument::from_bytes(page(Some("1."), lead, true)).unwrap();
        let md = doc.to_markdown(0, &Default::default()).unwrap();
        let html = doc.to_html(0, &Default::default()).unwrap();
        for item in ITEMS {
            let line = md
                .lines()
                .find(|l| l.contains(item))
                .unwrap_or_else(|| panic!("{item} missing: {md}"));
            assert!(line.starts_with("1. "), "the label is the marker: {line:?}");
            let after_label = line.trim_start_matches("1. ");
            assert!(
                after_label.starts_with(['-', '\u{2013}']) && after_label.ends_with(item),
                "the body's leading dash is kept: {line:?}"
            );
        }
        assert!(html.matches("<li").count() == ITEMS.len(), "{html}");
    }
}

/// A body that is only a dash is a placeholder, not an empty bullet.
#[test]
fn test_a_tagged_item_holding_only_a_dash_keeps_it() {
    let doc = PdfDocument::from_bytes(page(None, "-", false)).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let kept = md.lines().filter(|l| l.trim() == "- -").count();
    assert_eq!(kept, ITEMS.len(), "each item is a bullet holding its dash: {md}");
}
