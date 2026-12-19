//! A contents entry's page number tagged `Lbl` is part of its entry, not a
//! list item.
//!
//! ISO 32000-1:2008 §14.8.4.3: `Lbl` labels the element it is in — a list
//! item's bullet inside an `LI`, but also, for example, the page number of
//! a table-of-contents item (`TOCI`). A label outside a list was given the
//! list role, so every contents line was followed by a list holding its
//! page number (`<ul><li>1</li></ul>`, `- 1`).
//!
//! The page: `TOC` > `TOCI` > `P` > `Reference` > `Link` > (`Span` with the
//! entry's title, `Lbl` with its page number), three entries, leader dots
//! between them, as a word processor tags a contents page.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const ENTRIES: [(&str, &str); 3] = [
    ("Chapter One", "3"),
    ("Chapter Two", "9"),
    ("Chapter Three", "14"),
];

fn page() -> Vec<u8> {
    let mut content = String::new();
    for (k, (title, number)) in ENTRIES.iter().enumerate() {
        let y = 700 - 14 * k;
        content.push_str(&format!(
            "/Span <</MCID {}>> BDC BT /F1 12 Tf 1 0 0 1 72 {y} Tm ({title}) Tj ET EMC\n\
             BT /F1 12 Tf 1 0 0 1 150 {y} Tm (......................................................) Tj ET\n\
             /Lbl <</MCID {}>> BDC BT /F1 12 Tf 1 0 0 1 540 {y} Tm ({number}) Tj ET EMC\n",
            2 * k,
            2 * k + 1
        ));
    }
    let n = ENTRIES.len();
    // 9 root, 10 TOC, then per entry: TOCI, P, Reference, Link, Span, Lbl.
    let first = 11;
    let total = first + 6 * n;
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; total + 1];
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
    let tocis: String = (0..n).map(|k| format!("{} 0 R ", first + 6 * k)).collect();
    obj(
        &mut buf,
        &mut off,
        10,
        &format!("<< /Type /StructElem /S /TOC /P 9 0 R /Pg 3 0 R /K [{tocis}] >>"),
    );
    for k in 0..n {
        let b = first + 6 * k;
        let (toci, p, r, link, span, lbl) = (b, b + 1, b + 2, b + 3, b + 4, b + 5);
        obj(
            &mut buf,
            &mut off,
            toci,
            &format!("<< /Type /StructElem /S /TOCI /P 10 0 R /Pg 3 0 R /K {p} 0 R >>"),
        );
        obj(
            &mut buf,
            &mut off,
            p,
            &format!("<< /Type /StructElem /S /P /P {toci} 0 R /Pg 3 0 R /K {r} 0 R >>"),
        );
        obj(
            &mut buf,
            &mut off,
            r,
            &format!("<< /Type /StructElem /S /Reference /P {p} 0 R /Pg 3 0 R /K {link} 0 R >>"),
        );
        obj(
            &mut buf,
            &mut off,
            link,
            &format!(
                "<< /Type /StructElem /S /Link /P {r} 0 R /Pg 3 0 R /K [{span} 0 R {lbl} 0 R] >>"
            ),
        );
        obj(
            &mut buf,
            &mut off,
            span,
            &format!("<< /Type /StructElem /S /Span /P {link} 0 R /Pg 3 0 R /K {} >>", 2 * k),
        );
        obj(
            &mut buf,
            &mut off,
            lbl,
            &format!("<< /Type /StructElem /S /Lbl /P {link} 0 R /Pg 3 0 R /K {} >>", 2 * k + 1),
        );
    }
    write_xref(&mut buf, &off[..total]);
    buf
}

#[test]
fn test_a_contents_entrys_page_number_label_is_no_list_item() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    let md = doc.to_markdown(0, &opts).unwrap();
    let html = doc.to_html(0, &opts).unwrap();
    // The contents list is a list of entries; the page number is part of its
    // entry, never an item of its own.
    let items: Vec<&str> = html
        .lines()
        .filter_map(|l| l.trim().strip_prefix("<li>")?.strip_suffix("</li>"))
        .collect();
    for (title, number) in ENTRIES {
        assert!(!md.contains(&format!("- {number}\n")), "`{number}` is no list item: {md}");
        assert!(md.contains(title) && html.contains(title), "{md}\n{html}");
        assert!(
            !items.iter().any(|item| item.trim() == number),
            "`{number}` is an item of its own: {html}"
        );
        let entry = items.iter().find(|item| item.contains(title));
        assert!(
            entry.is_some_and(|item| item.trim_end().ends_with(number)),
            "the entry for {title} holds its page number {number}: {html}"
        );
    }
}
