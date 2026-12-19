//! A tagged list item whose label is a hyphen-minus or a dash gets one
//! bullet in markdown and HTML, not the bullet and the label's text.
//!
//! ISO 32000-1:2008 §14.8.4.3, Table 336: an `LI`'s `Lbl` is the item's
//! label; a dash label is the bullet a `- ` marker or a `<ul>` stands for.
//! The label text was kept in the item after the bullet: `- - Item text`.
//! Producers also tag an item as one `LI` holding the dash, a space and the
//! text as separate runs of one marked-content sequence, with no `Lbl`: the
//! dash that opens the item is its marker all the same.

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
fn test_a_hyphen_minus_label_is_the_items_one_bullet() {
    let (md, html) = read(page(&[("-", "First item text"), ("-", "Second item text")]));
    assert_eq!(md, "- First item text\n- Second item text\n");
    assert_eq!(html, "<ul>\n<li>First item text</li>\n<li>Second item text</li>\n</ul>\n");
}

#[test]
fn test_a_hyphen_minus_label_before_a_numbered_body_is_one_bullet() {
    // The body itself starts with a section number; the label is the bullet.
    let (md, html) = read(page(&[("-", "7.2-3 Text"), ("-", "7.2-4 Text")]));
    assert_eq!(md, "- 7.2-3 Text\n- 7.2-4 Text\n");
    assert_eq!(html, "<ul>\n<li>7.2-3 Text</li>\n<li>7.2-4 Text</li>\n</ul>\n");
}

/// A tagged list whose `LI`s hold their marked content directly: a dash
/// run, a space run and the item's text, one MCID per item.
fn page_without_labels(items: &[&str]) -> Vec<u8> {
    let mut content = String::from("BT /F1 11 Tf\n");
    for (k, body) in items.iter().enumerate() {
        let y = 700 - 16 * k;
        content.push_str(&format!(
            "/LI <</MCID {k}>> BDC 1 0 0 1 72 {y} Tm (-) Tj 1 0 0 1 76 {y} Tm ( ) Tj \
             1 0 0 1 79 {y} Tm ({body}) Tj EMC\n"
        ));
    }
    content.push_str("ET");
    let n = items.len();
    let mut buf = Vec::new();
    let mut off = vec![0usize; 11 + n + 1];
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
    let lis: String = (0..n).map(|k| format!("{} 0 R ", 11 + k)).collect();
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
            11 + k,
            &format!("<< /Type /StructElem /S /LI /P 10 0 R /Pg 3 0 R /K {k} >>"),
        );
    }
    write_xref(&mut buf, &off[..11 + n]);
    buf
}

#[test]
fn test_a_dash_opening_a_tagged_item_without_a_label_is_its_one_bullet() {
    let (md, html) = read(page_without_labels(&["7.2-3 Text", "Second item text"]));
    assert_eq!(md, "- 7.2-3 Text\n- Second item text\n");
    assert_eq!(html, "<ul>\n<li>7.2-3 Text</li>\n<li>Second item text</li>\n</ul>\n");
}
