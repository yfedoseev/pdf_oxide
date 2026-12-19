//! A list in HTML shows each item's number once and keeps a letter marker
//! as text: an ordered list numbered with a script's own figures (`一、`,
//! `（二）`) is an `<ol>` without the figures repeated in its items, and a
//! list lettered in another script (`а)`, `б)`) keeps its letters, which
//! an `<ol>` would redraw as `1.`.

mod common;

use common::scripts::{type0_page, Placed};
use pdf_oxide::PdfDocument;

fn html_of(items: &[&str]) -> String {
    let runs: Vec<Placed> = items
        .iter()
        .enumerate()
        .map(|(k, t)| Placed {
            x: 72.0,
            y: 700.0 - 20.0 * k as f32,
            size: 10.0,
            text: t.to_string(),
        })
        .collect();
    let doc = PdfDocument::from_bytes(type0_page(&runs, false)).unwrap();
    doc.to_html(0, &Default::default()).unwrap()
}

#[test]
fn test_a_list_numbered_in_a_scripts_own_figures_shows_each_number_once() {
    for items in [
        [
            ("一、", "园中河水清晨"),
            ("二、", "绿田风后沿着"),
            ("三、", "光线石路安静"),
        ],
        [
            ("（一）", "庭の小道"),
            ("（二）", "窓の外に"),
            ("（三）", "机の上に"),
        ],
        [
            ("๑. ", "สวนและแม่น้ำ"),
            ("๒. ", "ทางเงียบ"),
            ("๓. ", "แสงยามเช้า"),
        ],
    ] {
        let lines: Vec<String> = items.iter().map(|(m, b)| format!("{m}{b}")).collect();
        let html = html_of(&lines.iter().map(String::as_str).collect::<Vec<_>>());
        for ((marker, body), line) in items.iter().zip(&lines) {
            assert!(html.contains(body), "{body:?} missing: {html}");
            assert!(
                !html.contains("<ol") || !html.contains(line.as_str()),
                "{marker:?} repeated inside an <ol>: {html}"
            );
        }
    }
}

#[test]
fn test_a_list_lettered_in_another_script_keeps_its_letters() {
    let items = ["а) сад и река", "б) тихая тропа", "в) утренний свет"];
    let html = html_of(&items);
    for item in items {
        assert!(html.contains(item), "{item:?} lost its letter: {html}");
    }
}
