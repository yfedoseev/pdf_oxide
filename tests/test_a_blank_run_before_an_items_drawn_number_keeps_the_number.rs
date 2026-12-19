//! A tagged list whose items have no label and whose bodies open with a run
//! of white space, then the item's drawn number, then its text — a word
//! processor's export of a numbered list. The blank run drew nothing, yet it
//! opened the list as a bullet list, and the drawn numbers, read as the marker
//! such a list draws, were dropped from the HTML. The numbers are kept: the
//! list is numbered, in HTML as in Markdown.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

/// A lead paragraph, then a list `L` > `LI` > `LBody` with no `/ListNumbering`.
/// Each body draws a blank run at x = 84, then its number at x = 90, then its
/// text at x = 108, in that order.
fn page(items: &[(&str, &str)]) -> Vec<u8> {
    let mut content = String::from(
        "/P <</MCID 0>> BDC BT /F1 11 Tf 1 0 0 1 72 720 Tm (The plan changes these things:) Tj ET EMC\n",
    );
    for (k, (number, text)) in items.iter().enumerate() {
        let y = 700 - 15 * k;
        content.push_str(&format!(
            "/LBody <</MCID {}>> BDC BT /F2 11 Tf 1 0 0 1 84 {y} Tm ( ) Tj ET \
             BT /F1 11 Tf 1 0 0 1 90 {y} Tm ({number}) Tj ET \
             BT /F1 11 Tf 1 0 0 1 108 {y} Tm ({text}) Tj ET EMC\n",
            k + 1
        ));
    }
    let n = items.len();
    // objects: 9 root, 10 P, 11 L, then per item an LI and its LBody.
    let li0 = 12;
    let total = li0 + 2 * n;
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
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /StructParents 0 >>",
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
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 9, "<< /Type /StructTreeRoot /K [10 0 R 11 0 R] >>");
    obj(&mut buf, &mut off, 10, "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K 0 >>");
    let lis: String = (0..n).map(|k| format!("{} 0 R ", li0 + 2 * k)).collect();
    obj(
        &mut buf,
        &mut off,
        11,
        &format!("<< /Type /StructElem /S /L /P 9 0 R /Pg 3 0 R /K [{lis}] >>"),
    );
    for k in 0..n {
        let li = li0 + 2 * k;
        obj(
            &mut buf,
            &mut off,
            li,
            &format!("<< /Type /StructElem /S /LI /P 11 0 R /Pg 3 0 R /K [{} 0 R] >>", li + 1),
        );
        obj(
            &mut buf,
            &mut off,
            li + 1,
            &format!("<< /Type /StructElem /S /LBody /P {li} 0 R /Pg 3 0 R /K {} >>", k + 1),
        );
    }
    write_xref(&mut buf, &off[..total]);
    buf
}

#[test]
fn test_a_blank_run_before_an_items_drawn_number_keeps_the_number() {
    let pdf = page(&[
        ("1.", "The first item of the plan"),
        ("2.", "The second item of the plan"),
        ("3.", "The third item of the plan"),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = Default::default();
    let md = doc.to_markdown(0, &opts).unwrap();
    let html = doc.to_html(0, &opts).unwrap();
    assert!(!html.contains("<ul"), "a numbered list is no bullet list: {html}");
    for (number, item) in [
        (1, "The first item"),
        (2, "The second item"),
        (3, "The third item"),
    ] {
        // Numbered by the list or drawn as text: the number is there.
        let numbered = html.contains("<ol") || html.contains(&format!("{number}. {item}"));
        assert!(numbered && html.contains(item), "{item}: {html}");
        assert!(md.contains(&format!("{number}. {item}")), "{item}: {md}");
    }
}
