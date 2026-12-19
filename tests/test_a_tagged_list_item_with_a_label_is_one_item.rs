//! A tagged list item whose label (`1.`, `a)`, a dash) and body are separate
//! marked runs is one item on every surface: the label is the item's marker,
//! not text of a bullet and not an item of its own.
//!
//! The structure is `L` > `LI` > `Lbl` + `LBody` (ISO 32000-1:2008 §14.8.4.3,
//! Table 336): the label belongs to the item the body belongs to.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

/// A tagged page with one list: each item is (label, body); MCIDs run label,
/// body, label, body. Items are 16 pt apart from y = 700, labels at x = 72,
/// bodies at x = 90.
fn page(items: &[(&str, &str)]) -> Vec<u8> {
    let mut content = String::new();
    for (k, (label, body)) in items.iter().enumerate() {
        let y = 700 - 16 * k;
        content.push_str(&format!(
            "/Lbl <</MCID {}>> BDC BT /F1 11 Tf 1 0 0 1 72 {y} Tm ({label}) Tj ET EMC\n\
             /LBody <</MCID {}>> BDC BT /F1 11 Tf 1 0 0 1 90 {y} Tm ({body}) Tj ET EMC\n",
            2 * k,
            2 * k + 1
        ));
    }
    let n = items.len();
    // objects: 9 root, 10 L, 11.. LI per item, then Lbl and LBody per item
    let li0 = 11;
    let lbl0 = li0 + n;
    let mut buf = Vec::new();
    let mut off = vec![0usize; lbl0 + 2 * n + 1];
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
    obj(&mut buf, &mut off, 9, "<< /Type /StructTreeRoot /K [10 0 R] >>");
    let lis: String = (0..n).map(|k| format!("{} 0 R ", li0 + k)).collect();
    obj(
        &mut buf,
        &mut off,
        10,
        &format!("<< /Type /StructElem /S /L /P 9 0 R /Pg 3 0 R /K [{lis}] >>"),
    );
    for k in 0..n {
        obj(
            &mut buf,
            &mut off,
            li0 + k,
            &format!(
                "<< /Type /StructElem /S /LI /P 10 0 R /Pg 3 0 R /K [{} 0 R {} 0 R] >>",
                lbl0 + 2 * k,
                lbl0 + 2 * k + 1
            ),
        );
        obj(
            &mut buf,
            &mut off,
            lbl0 + 2 * k,
            &format!("<< /Type /StructElem /S /Lbl /P {} 0 R /Pg 3 0 R /K {} >>", li0 + k, 2 * k),
        );
        obj(
            &mut buf,
            &mut off,
            lbl0 + 2 * k + 1,
            &format!(
                "<< /Type /StructElem /S /LBody /P {} 0 R /Pg 3 0 R /K {} >>",
                li0 + k,
                2 * k + 1
            ),
        );
    }
    write_xref(&mut buf, &off[..lbl0 + 2 * n]);
    buf
}

fn read(pdf: Vec<u8>) -> (String, String) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = Default::default();
    (doc.to_markdown(0, &opts).unwrap(), doc.to_html(0, &opts).unwrap())
}

#[test]
fn test_a_numbered_tagged_list_item_is_one_ordered_item() {
    let (md, html) = read(page(&[
        ("1.", "Set the measurement mode"),
        ("2.", "Use the chart format"),
        ("3.", "Set the start frequency"),
    ]));
    assert_eq!(
        md,
        "1. Set the measurement mode\n2. Use the chart format\n3. Set the start frequency\n"
    );
    assert_eq!(
        html,
        "<ol>\n<li>Set the measurement mode</li>\n<li>Use the chart format</li>\n<li>Set the start frequency</li>\n</ol>\n"
    );
}

#[test]
fn test_a_dash_labelled_tagged_list_item_is_one_bullet_item() {
    let (md, html) = read(page(&[
        ("\\226", "Inductance of the antenna"),
        ("\\226", "Series resistance at DC"),
    ]));
    assert_eq!(md, "- Inductance of the antenna\n- Series resistance at DC\n");
    assert_eq!(
        html,
        "<ul>\n<li>Inductance of the antenna</li>\n<li>Series resistance at DC</li>\n</ul>\n"
    );
}

#[test]
fn test_a_lettered_tagged_list_item_keeps_its_label_once() {
    let (md, html) = read(page(&[
        ("a\\)", "Devices that support transmission"),
        ("b\\)", "Compliance must be based on a distance"),
    ]));
    assert!(
        md.contains("a) Devices that support transmission") && !md.contains("- a)"),
        "{md}"
    );
    assert!(
        md.contains("b) Compliance must be based on a distance") && !md.contains("- b)"),
        "{md}"
    );
    assert!(
        !html.contains("<li>a)</li>") && html.contains("Devices that support transmission"),
        "{html}"
    );
}
