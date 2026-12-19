//! A bullet set between the words of a title, as a separator, leaves the
//! title one heading in HTML.
//!
//! A title is set large in three runs on one line: a word, a bullet glyph,
//! and a second word; one in two runs, the second opening with a bullet;
//! the body below and on a second page is 12 pt. The text is synthetic. A
//! bullet was read as opening a list item wherever it stood, so the title's
//! tail after the bullet left its heading.
//!
//! Expected: each title's words are in one heading.

mod common;
use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let mut c = String::from(
        "BT /F1 24 Tf 72 720 Td (Qaxxxxx) Tj ET\n\
         BT /F1 24 Tf 170 720 Td (\\225) Tj ET\n\
         BT /F1 24 Tf 190 720 Td (Qbxxxxxxxx) Tj ET\n",
    );
    for k in 0..12 {
        let y = 690 - 15 * k;
        c += &format!(
            "BT /F1 12 Tf 72 {y} Td (q1{k:02} xxxx xx xxxxxxxx xxxx xx xxx xxxxxxxx xxxx xxxxx xxxx) Tj ET\n"
        );
    }
    c += "BT /F1 24 Tf 72 480 Td (Qcxxxxx) Tj ET\n\
          BT /F1 24 Tf 170 480 Td (\\225 Qdxxxxxxxx) Tj ET\n";
    for k in 0..12 {
        let y = 450 - 15 * k;
        c += &format!(
            "BT /F1 12 Tf 72 {y} Td (q2{k:02} xxxx xx xxxxxxxx xxxx xx xxx xxxxxxxx xxxx xxxxx xxxx) Tj ET\n"
        );
    }
    let mut body = String::new();
    for k in 0..40 {
        let y = 740 - 15 * k;
        body.push_str(&format!(
            "BT /F1 12 Tf 72 {y} Td (q9{k:02} xxxx xx xxxxxxxx xxxx xx xxx xxxxxxxx xxxx xxxxx) Tj ET\n"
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

/// The heading element holding `word`, if any.
fn heading_with<'a>(html: &'a str, word: &str) -> Option<&'a str> {
    html.lines()
        .find(|l| l.starts_with("<h") && l.contains(word))
}

#[test]
fn test_a_bullet_between_a_titles_words_keeps_the_title_whole() {
    let html = PdfDocument::from_bytes(pdf())
        .unwrap()
        .to_html(0, &Default::default())
        .unwrap();
    for (first, second) in [("Qaxxxxx", "Qbxxxxxxxx"), ("Qcxxxxx", "Qdxxxxxxxx")] {
        let heading =
            heading_with(&html, first).unwrap_or_else(|| panic!("no heading for {first}: {html}"));
        assert!(heading.contains(second), "{second} left its title's heading: {html}");
    }
}
