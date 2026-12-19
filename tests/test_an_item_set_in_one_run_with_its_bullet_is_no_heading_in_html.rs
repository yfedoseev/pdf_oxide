//! An item set in one run with its bullet is read as a list item in HTML,
//! not as a heading, when the page's body type is smaller than its list.
//!
//! A paragraph introduces four items at 12 pt: two set their bullet as a run
//! of its own, two in one run with their text; the rest of the page, and a
//! second page, is set at 10 pt. The text is synthetic. HTML made the two
//! items whose run opens with the bullet one heading.
//!
//! Expected: no heading begins with a bullet, and every item's text is kept.

mod common;
use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

/// The runs of the list: x, y, text. Two items set their bullet as a run of
/// its own, two in one run with their text, all at the body's 12 pt.
const RUNS: [(i32, i32, &str); 6] = [
    (72, 574, "\\225"),
    (84, 574, "q01x Xxxx Xxxxxx Xxxxxx Xxxxxxxxx"),
    (72, 552, "\\225"),
    (84, 552, "q02x Xxxxxx Xxxxxxxxxxx"),
    (72, 530, "\\225 q03xx Xxxxx xxxxxxx"),
    (72, 508, "\\225 q04xx Xxxxx Xxxxxxxx Xxxxxxx Xxxxxx xxxxxxxx"),
];

fn pdf() -> Vec<u8> {
    let mut c = String::from(
        "BT /F1 12 Tf 72 618 Td (q00xxxx xxx xxxxxxxx xxx xxxxxxxxxx xx xxxxxxx x.x. Xxx xxxxx xxxxx xx xxxxxxxxxxx) Tj ET\n\
         BT /F1 12 Tf 72 603 Td (xxx:) Tj ET\n",
    );
    for (x, y, text) in RUNS {
        c += &format!("BT /F1 12 Tf {x} {y} Td ({text}) Tj ET\n");
    }
    // The rest of the page, a table's rows, is set at 10 pt: the page's
    // body type is smaller than its list.
    for k in 0..30 {
        let y = 470 - 12 * k;
        c += &format!(
            "BT /F1 10 Tf 72 {y} Td (q8{k:02} xxxx xx xxxxxxxx xxxx xx xxx xxxxxxxx xxxx xxxxx xxxxx xxxx) Tj ET\n"
        );
    }
    let mut body = String::new();
    for k in 0..56 {
        let y = 740 - 12 * k;
        body.push_str(&format!(
            "BT /F1 10 Tf 72 {y} Td (q9{k:02} xxxx xx xxxxxxxx xxxx xx xxx xxxxxxxx xxxx xxxxx) Tj ET\n"
        ));
    }
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, c.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 6 0 R >> >> /Contents 7 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    stream(&mut buf, &mut off, 7, body.as_bytes());
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_an_item_set_in_one_run_with_its_bullet_is_no_heading_in_html() {
    let html = PdfDocument::from_bytes(pdf())
        .unwrap()
        .to_html(0, &Default::default())
        .unwrap();
    for level in 1..=6 {
        assert!(
            !html.contains(&format!("<h{level}>\u{2022}")),
            "a heading begins with a bullet: {html}"
        );
    }
    for marker in ["q01", "q02", "q03", "q04"] {
        assert!(html.contains(marker), "{marker} is lost: {html}");
    }
}
