//! Items numbered in another script (`一、`, `（二）`, Arabic-Indic digits) each
//! start a block of their own in Markdown and in HTML, as a Latin `1.` item
//! does; an abbreviation that ends in a full stop (`г.`) opens no item.

mod common;

use common::scripts::{type0_page, Placed};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn run(y: f32, text: &str) -> Placed {
    Placed {
        x: 72.0,
        y,
        size: 10.0,
        text: text.to_string(),
    }
}

fn outputs(lines: &[&str]) -> (String, String) {
    let runs: Vec<Placed> = lines
        .iter()
        .enumerate()
        .map(|(k, t)| run(700.0 - 13.0 * k as f32, t))
        .collect();
    let doc = PdfDocument::from_bytes(type0_page(&runs, false)).unwrap();
    (
        doc.to_markdown(0, &ConversionOptions::default()).unwrap(),
        doc.to_html(0, &ConversionOptions::default()).unwrap(),
    )
}

/// Every item opens a markdown block of its own (blank line before it, or a
/// real list marker) and is its own HTML element.
fn assert_items_separate(lines: &[&str], items: &[&str], bodies: &[&str]) {
    let (md, html) = outputs(lines);
    for item in items {
        let at = md
            .find(item)
            .unwrap_or_else(|| panic!("{item:?} lost: {md:?}"));
        let line_start = md[..at].rfind('\n').map_or(0, |i| i + 1);
        let before = &md[..line_start];
        let own_block = line_start == 0
            || before.ends_with("\n\n")
            || md[line_start..at].starts_with(['-', '*', '+'])
            || md[line_start..at].trim_end().ends_with('.') && md[line_start..at].trim().len() <= 4;
        assert!(own_block, "{item:?} runs on from the line before it: {md:?}");
    }
    for pair in bodies.windows(2) {
        let a = html
            .find(pair[0])
            .unwrap_or_else(|| panic!("{:?} lost: {html:?}", pair[0]));
        let b = html
            .find(pair[1])
            .unwrap_or_else(|| panic!("{:?} lost: {html:?}", pair[1]));
        let between = &html[a..b];
        assert!(
            between.contains("</p>") || between.contains("</li>"),
            "{:?} and {:?} share an element: {html:?}",
            pair[0],
            pair[1]
        );
    }
}

#[test]
fn test_items_numbered_in_another_script_stay_separate() {
    assert_items_separate(
        &[
            "园中河水清晨光线",
            "一、园中河水清晨",
            "二、光线石路安静",
            "三、小窗桌上纸张",
        ],
        &["一、园中河水清晨", "二、光线石路安静", "三、小窗桌上纸张"],
        &["园中河水清晨", "光线石路安静", "小窗桌上纸张"],
    );
    assert_items_separate(
        &[
            "园中河水清晨光线",
            "（一）园中河水清晨",
            "（二）光线石路安静",
            "（三）小窗桌上纸张",
        ],
        &[
            "（一）园中河水清晨",
            "（二）光线石路安静",
            "（三）小窗桌上纸张",
        ],
        &["园中河水清晨", "光线石路安静", "小窗桌上纸张"],
    );
    assert_items_separate(
        &[
            "the river in the morning",
            "\u{0661}. first choice here",
            "\u{0662}. second choice here",
            "\u{0663}. third choice here",
        ],
        &[
            "first choice here",
            "second choice here",
            "third choice here",
        ],
        &[
            "first choice here",
            "second choice here",
            "third choice here",
        ],
    );
}

#[test]
fn test_an_abbreviation_with_a_full_stop_opens_no_item() {
    let (md, html) = outputs(&[
        "ул. Садовая дом пять",
        "г. Москва индекс сто",
        "тел. пять пять пять",
    ]);
    assert!(
        !md.lines()
            .any(|l| l.starts_with("- ") || l.starts_with("1.")),
        "an abbreviation became an item: {md:?}"
    );
    assert!(!html.contains("<li"), "an abbreviation became an item: {html:?}");
    assert!(md.contains("г. Москва"), "{md:?}");
}
