//! A bullet list whose sub-items are indented past their parent keeps the
//! nesting in markdown and HTML: each sub-item is indented under the item
//! above it (a `<ul>` inside that item's `<li>`), and a following top-level
//! item is not.
//!
//! The nesting is carried only by the indent of the bullet (CommonMark §5.2:
//! a sub-list is indented to its parent's content). Two ways of drawing the
//! bullet are covered: the bullet glyph inside the item's own run, and the
//! bullet as a run of its own before the item.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const BULLET: &str = "\\225";
const ITEMS: [(f32, f32, &str); 5] = [
    (72.0, 700.0, "Wireless charger devices for:"),
    (90.0, 676.0, "Wearables"),
    (90.0, 652.0, "Smart watches"),
    (90.0, 628.0, "Smart glasses"),
    (72.0, 604.0, "Another top level item"),
];

fn bullet_in_the_run() -> Vec<u8> {
    let mut c = String::new();
    for (x, y, t) in ITEMS {
        c.push_str(&format!("BT /F1 10 Tf {x} {y} Td ({BULLET}  {t}) Tj ET\n"));
    }
    one_page(&c)
}

fn bullet_as_its_own_run() -> Vec<u8> {
    let mut c = String::new();
    for (x, y, t) in ITEMS {
        c.push_str(&format!(
            "BT /F1 10 Tf {x} {y} Td ({BULLET}) Tj ET\nBT /F1 10 Tf {} {y} Td ({t}) Tj ET\n",
            x + 12.0
        ));
    }
    one_page(&c)
}

#[test]
fn test_a_nested_bullet_list_keeps_its_levels_in_markdown_and_html() {
    let expected = "- Wireless charger devices for:\n  - Wearables\n  - Smart watches\n  - Smart glasses\n- Another top level item\n";
    for (shape, pdf) in [
        ("bullet in the run", bullet_in_the_run()),
        ("bullet as a run", bullet_as_its_own_run()),
    ] {
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let out = doc.to_markdown(0, &Default::default()).unwrap();
        assert_eq!(out, expected, "{shape}");
        let html = doc.to_html(0, &Default::default()).unwrap();
        assert_eq!(
            html,
            "<ul>\n<li>Wireless charger devices for:\n<ul>\n<li>Wearables</li>\n<li>Smart watches</li>\n\
             <li>Smart glasses</li>\n</ul>\n</li>\n<li>Another top level item</li>\n</ul>\n",
            "{shape}"
        );
    }
}
