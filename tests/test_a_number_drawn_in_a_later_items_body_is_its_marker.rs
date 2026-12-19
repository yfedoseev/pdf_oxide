//! A tagged list declaring decimal numbering whose first item tags its number
//! as a label (`Lbl`), the label taken as the marker its `<ol>` draws, and
//! whose next item draws its number at the start of its body instead. The
//! list turned into one that numbers nothing at the second item and kept that
//! item's drawn number as text, so the first item's number was lost. A list
//! that already numbers its items takes the drawn number as the item's marker.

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
        // An item with no label draws its number where a label stands.
        let x0 = if label.is_empty() { 72 } else { 90 };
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

#[test]
fn test_a_number_drawn_in_a_later_items_body_is_its_marker() {
    let (md, html) = read(page(
        "/A << /O /List /ListNumbering /Decimal >>",
        "",
        &[
            ("1.", "The first item"),
            ("", "2.|The second item"),
            ("", "3.|The third item"),
        ],
    ));
    assert!(html.starts_with("<ol>"), "the list numbers its items: {html}");
    assert!(!html.contains("list-style-type: none"), "{html}");
    for item in ["The first item", "The second item", "The third item"] {
        assert!(html.contains(&format!("<li>{item}</li>")), "{item}: {html}");
    }
    assert_eq!(md, "1. The first item\n2. The second item\n3. The third item\n");
}
