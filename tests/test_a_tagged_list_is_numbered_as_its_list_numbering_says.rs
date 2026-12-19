//! A tagged list is ordered or unordered, and numbered, as its
//! `/ListNumbering` attribute says, not as its label text suggests.
//!
//! ISO 32000-1:2008 §14.8.5.5, Table 347: an `L` element's List attribute
//! `/ListNumbering` is `None`, `Disc`, `Circle`, `Square`, `Decimal`,
//! `UpperRoman`, `LowerRoman`, `UpperAlpha` or `LowerAlpha` (default
//! `None`). It was never read: ordered or unordered was guessed from each
//! label's text, so a decimal list whose labels have no text mapping came
//! out as bullets, a list that declares no numbering got invented markers,
//! and a Roman list lost its kind in HTML.
//!
//! The pages: one list `L` > `LI` > (`Lbl`) + `LBody`, the attribute given in
//! an attribute object (`/A << /O /List /ListNumbering /… >>`) or through a
//! class of the root's `/ClassMap`.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

/// A tagged page with one list. `attrs` goes in the `L` element's dictionary
/// (`/A …` or `/C …`), `class_map` in the root's. Each item is (label,
/// body); an empty label means the item has no `Lbl`. Items are 16 pt apart
/// from y = 700, labels at x = 72, bodies at x = 90.
fn page(attrs: &str, class_map: &str, items: &[(&str, &str)]) -> Vec<u8> {
    let mut content = String::new();
    let mut mcid = 0;
    let mut kids: Vec<Vec<u32>> = Vec::new();
    for (k, (label, body)) in items.iter().enumerate() {
        let y = 700 - 16 * k;
        let mut item = Vec::new();
        if !label.is_empty() {
            content.push_str(&format!(
                "/Lbl <</MCID {mcid}>> BDC BT /F1 11 Tf 1 0 0 1 72 {y} Tm ({label}) Tj ET EMC\n"
            ));
            item.push(mcid);
            mcid += 1;
        }
        // A body `a|b|…` draws each part as a run of its own, 18 pt apart
        // from x = 90 — or from 126 when it opens with a bullet (a nested
        // item): `marker|text`, or ` |marker|text` with white space first.
        let parts: Vec<&str> = body.split('|').collect();
        let x0 = if parts[0].starts_with('\\') { 126 } else { 90 };
        let drawn: String = parts
            .iter()
            .enumerate()
            .map(|(i, part)| format!("BT /F1 11 Tf 1 0 0 1 {} {y} Tm ({part}) Tj ET ", x0 + 18 * i))
            .collect();
        content.push_str(&format!("/LBody <</MCID {mcid}>> BDC {drawn} EMC\n"));
        item.push(mcid);
        mcid += 1;
        kids.push(item);
    }
    let n = items.len();
    // objects: 9 root, 10 L, 11.. LI per item, then one element per MCID.
    let li0 = 11;
    let elem0 = li0 + n;
    let total = elem0 + mcid as usize;
    let mut buf = Vec::new();
    let mut off = vec![0usize; total + 1];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 9 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        9,
        &format!("<< /Type /StructTreeRoot /K [10 0 R] {class_map} >>"),
    );
    let lis: String = (0..n).map(|k| format!("{} 0 R ", li0 + k)).collect();
    obj(
        &mut buf,
        &mut off,
        10,
        &format!("<< /Type /StructElem /S /L /P 9 0 R /Pg 3 0 R {attrs} /K [{lis}] >>"),
    );
    for (k, item) in kids.iter().enumerate() {
        let refs: String = item
            .iter()
            .map(|m| format!("{} 0 R ", elem0 + *m as usize))
            .collect();
        obj(
            &mut buf,
            &mut off,
            li0 + k,
            &format!("<< /Type /StructElem /S /LI /P 10 0 R /Pg 3 0 R /K [{refs}] >>"),
        );
        for (j, m) in item.iter().enumerate() {
            let role = if j + 1 == item.len() { "LBody" } else { "Lbl" };
            obj(
                &mut buf,
                &mut off,
                elem0 + *m as usize,
                &format!("<< /Type /StructElem /S /{role} /P {} 0 R /Pg 3 0 R /K {m} >>", li0 + k),
            );
        }
    }
    write_xref(&mut buf, &off[..total]);
    buf
}

fn read(pdf: Vec<u8>) -> (String, String) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = Default::default();
    (doc.to_markdown(0, &opts).unwrap(), doc.to_html(0, &opts).unwrap())
}

fn numbering(name: &str) -> String {
    format!("/A << /O /List /ListNumbering /{name} >>")
}

#[test]
fn test_a_decimal_list_is_ordered() {
    let (md, html) = read(page(&numbering("Decimal"), "", &[("1.", "Alpha"), ("2.", "Beta")]));
    assert_eq!(md, "1. Alpha\n2. Beta\n");
    assert_eq!(html, "<ol>\n<li>Alpha</li>\n<li>Beta</li>\n</ol>\n");
}

#[test]
fn test_a_decimal_list_whose_labels_carry_no_text_is_still_ordered() {
    // The labels are drawn in a font with no text mapping; here, no Lbl.
    let (md, html) = read(page(&numbering("Decimal"), "", &[("", "Alpha"), ("", "Beta")]));
    assert_eq!(md, "1. Alpha\n2. Beta\n");
    assert_eq!(html, "<ol>\n<li>Alpha</li>\n<li>Beta</li>\n</ol>\n");
}

#[test]
fn test_an_upper_roman_list_keeps_its_kind() {
    let (md, html) = read(page(&numbering("UpperRoman"), "", &[("I.", "Alpha"), ("II.", "Beta")]));
    // Markdown has no Roman list: each item is a block with its label.
    assert_eq!(md, "I. Alpha\n\nII. Beta\n");
    assert_eq!(html, "<ol type=\"I\">\n<li>Alpha</li>\n<li>Beta</li>\n</ol>\n");
}

/// A decimal list whose labels give each item's full number (`1.1`, a
/// sub-list's) keeps them: the label says more than the numbering would
/// generate, and each item still starts a line of its own.
#[test]
fn test_full_number_labels_in_a_decimal_list_are_kept() {
    let (md, html) = read(page(&numbering("Decimal"), "", &[("1.1", "Alpha"), ("1.2", "Beta")]));
    assert_eq!(md, "- 1.1 Alpha\n- 1.2 Beta\n");
    assert!(html.contains("<li>1.1 Alpha</li>\n<li>1.2 Beta</li>"), "{html}");
}

/// A decimal list whose labels are single markers in another form —
/// `(a)`, `[1]` — still takes them as its markers: they give one number each.
#[test]
fn test_single_marker_labels_in_other_forms_are_still_markers() {
    for labels in [["(a)", "(b)"], ["[1]", "[2]"]] {
        let (md, html) =
            read(page(&numbering("Decimal"), "", &[(labels[0], "Alpha"), (labels[1], "Beta")]));
        assert!(!md.starts_with("- "), "{md}");
        assert!(html.starts_with("<ol>"), "{html}");
    }
}

#[test]
fn test_a_disc_list_is_unordered_whatever_its_labels_say() {
    // The labels read like numbers; the attribute says the list is
    // unordered, and the label text stays as written.
    let (md, html) = read(page(&numbering("Disc"), "", &[("1\\)", "Alpha"), ("2\\)", "Beta")]));
    assert_eq!(md, "- 1) Alpha\n- 2) Beta\n");
    assert_eq!(html, "<ul>\n<li>1) Alpha</li>\n<li>2) Beta</li>\n</ul>\n");
}

#[test]
fn test_a_list_declaring_no_numbering_gets_no_invented_marker() {
    let (md, html) = read(page(&numbering("None"), "", &[("", "Alpha"), ("", "Beta")]));
    assert_eq!(md, "Alpha\n\nBeta\n");
    assert_eq!(
        html,
        "<ul style=\"list-style-type: none\">\n<li>Alpha</li>\n<li>Beta</li>\n</ul>\n"
    );
}

#[test]
fn test_the_numbering_may_come_from_a_class() {
    let (md, html) = read(page(
        "/C /Steps",
        "/ClassMap << /Steps << /O /List /ListNumbering /LowerAlpha >> >>",
        &[("a.", "Alpha"), ("b.", "Beta")],
    ));
    assert_eq!(md, "a. Alpha\n\nb. Beta\n");
    assert_eq!(html, "<ol type=\"a\">\n<li>Alpha</li>\n<li>Beta</li>\n</ol>\n");
}

/// A list that declares decimal numbering but tags no labels, its items
/// drawing their own markers as the first run of each body — `1.`, or a
/// bullet set further in for a sub-item: the drawn markers are the items'
/// markers, and the declared numbering adds none of its own.
#[test]
fn test_markers_drawn_in_the_items_bodies_are_not_numbered_again() {
    let (md, html) = read(page(
        &numbering("Decimal"),
        "",
        &[
            ("", "1.|Alpha"),
            ("", "\\225|Detail one"),
            ("", "\\225|Detail two"),
            ("", "2.|Beta"),
        ],
    ));
    // A child item stands at its parent's content column: three under `1. `.
    assert_eq!(md, "1. Alpha\n   - Detail one\n   - Detail two\n2. Beta\n");
    // The drawn numbers are the items' own: kept as their text, in a list
    // that draws none of its own.
    assert!(
        html.contains("list-style-type: none") && html.contains("<li>1. Alpha"),
        "{html}"
    );
    assert!(!html.contains("<ol>\n<li>Detail"), "{html}");
    assert!(html.contains("<ul>\n<li>Detail one</li>"), "{html}");
}

/// A decimal list whose items draw their own numbers at the start of their
/// text, in the same run (a reference list from 38 on): the drawn number is
/// the item's own, kept as its text in a list that numbers nothing again.
#[test]
fn test_numbers_drawn_in_the_items_text_are_not_numbered_twice() {
    let (md, html) = read(page(
        &numbering("Decimal"),
        "",
        &[("", "38. Author A, a title"), ("", "39. Author B, a title")],
    ));
    assert!(md.contains("38. Author A") && md.contains("39. Author B"), "{md}");
    assert!(
        html.contains("list-style-type: none") && html.contains("<li>38. Author A"),
        "the drawn number is the item's, not numbered again: {html}"
    );
}

/// An item's drawn number may follow a run of white space in its body (a
/// producer's indent): it is still the item's opening run and its number,
/// and an item before it with no number (continued from the page before)
/// gets none invented.
#[test]
fn test_a_number_drawn_after_white_space_is_still_the_items_number() {
    let (_, html) = read(page(
        &numbering("Decimal"),
        "",
        &[
            ("", "continued text"),
            ("", " |38.|Author A, a title"),
            ("", " |39.|Author B, a title"),
        ],
    ));
    assert!(
        html.contains("list-style-type: none") && html.contains("38. Author A"),
        "{html}"
    );
    assert!(!html.contains("start=") && !html.contains("value="), "{html}");
    assert!(html.contains("<li>continued text</li>"), "{html}");
}
