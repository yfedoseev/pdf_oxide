//! A word divided at a line end by a hyphen is joined when the tail of
//! another divided word, drawn across a column gutter in the same text
//! run, is the only place its second half stands as a "word".
//!
//! Page: two columns, each drawn as its own text object, one `Tj` a line
//! ending in a space and `T*` to the next (ISO 32000-1:2008 §9.4.2). The
//! left column is justified with word spacing (`Tw`, §9.3.3), which widens
//! each line's trailing space too, so that space reaches into the 1.2 em
//! gutter and the right column's line on the same baseline is read as the
//! same run. One right line begins with the tail of a word the line above
//! divided (`ing`). Below, a paragraph divides `stock-` / `ing` at a line
//! end; `stock` is drawn whole inside a line, and the joined word nowhere.
//!
//! Expected: the paragraph's word is joined. The tail across the gutter is
//! not drawn between two words of one line: the space before it stands for
//! the gutter and is wider than any word space, so it does not attest that
//! the tail is a word, and the two halves are not both words of their own.

use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// Each glyph of 10 pt Courier advances 6 pt; the left column is 30 glyphs
/// (180 pt) wide, and the right one starts 1.2 em past it.
const LEFT_X: f32 = 54.0;
const COLUMN_PT: f32 = 180.0;
const RIGHT_X: f32 = LEFT_X + COLUMN_PT + 12.0;

/// The word spacing that sets `line` flush with both edges of the column.
fn justify(line: &str) -> f32 {
    let spaces = line.matches(' ').count() as f32;
    (COLUMN_PT - 6.0 * line.len() as f32) / spaces
}

fn page() -> Vec<u8> {
    let rows = [
        ("The cart holds the linen", "for the rooms on the floor,"),
        ("and the soap for the baths", "and the staff fill it includ-"),
        ("of the guests on the floor", "ing the towels and the cups."),
        ("The cart goes up at seven", "and comes down again at ten."),
    ];
    let paragraph = [
        "The stock room is on the ground floor and the staff keep",
        "the carts full from there. Each morning the staff are stock-",
        "ing the shelves before the guests wake, and the staff",
        "close the room at noon when the carts are full again.",
    ];
    let mut c = String::new();
    c += &format!("BT /F1 10 Tf 12 TL {LEFT_X} 720 Td\n");
    for (left, _) in rows {
        c += &format!("{:.3} Tw ({left} ) Tj T*\n", justify(left));
    }
    c += &format!("ET\nBT /F1 10 Tf 12 TL {RIGHT_X} 720 Td\n");
    for (_, right) in rows {
        c += &format!("({right} ) Tj T*\n");
    }
    c += "ET\n";
    for (k, line) in paragraph.iter().enumerate() {
        let y = 640 - 12 * k;
        c += &format!("BT /F1 10 Tf 54 {y} Td ({line} ) Tj ET\n");
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_vec(),
    ])
}

#[test]
fn test_a_divided_word_joins_when_its_tail_stands_alone_only_across_a_gutter() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("the shelves"), "the paragraph is read: {text}");
    assert!(!text.contains("stock-ing"), "the divided word is joined: {text}");
    assert!(text.contains("stocking the shelves"), "the divided word is joined: {text}");
}
