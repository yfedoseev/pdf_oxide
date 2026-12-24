//! A block of many lines low in the left column, a gap below the column's
//! text and close above a line that runs over the whole page, belongs to its
//! column and is read before the column beside it (ISO 32000-1:2008
//! §14.8.2.3). A heading of what follows is a line or two, close above it: a
//! block of many lines is none, and nor is a single line far above.

mod common;

use pdf_oxide::PdfDocument;

/// Two columns; under the left one a block of `lines` lines, and at
/// `note_y` a line over the whole page. With the page, its lines in the order
/// they are read in.
fn page(lines: usize, note_y: f32) -> (Vec<u8>, Vec<String>) {
    let mut content = String::new();
    let mut read = Vec::new();
    let mut show = |x: f32, y: f32, text: &str| {
        content += &format!("BT /F1 10 Tf {x} {y} Td ({text}) Tj ET\n");
        read.push(text.to_string());
    };
    for line in 0..20 {
        let y = 740.0 - 13.0 * line as f32;
        show(48.0, y, &format!("west {line:02} amber basalt cobalt dune ember fjord"));
    }
    for line in 0..lines {
        let y = 450.0 - 13.0 * line as f32;
        show(48.0, y, &format!("rating {line} of the part in the left column here"));
    }
    for line in 0..20 {
        let y = 740.0 - 13.0 * line as f32;
        show(330.0, y, &format!("east {line:02} garnet harbor indigo jasper"));
    }
    show(
        48.0,
        note_y,
        "See the note on survivability for a further description of every one of these limits.",
    );
    show(48.0, 40.0, "December, revision 3");
    show(340.0, 40.0, "Order number QX420");
    (common::one_page(&content), read)
}

#[test]
fn test_a_tall_block_under_a_column_stays_in_the_column() {
    for (lines, note_y) in [(8, 345.0), (1, 410.0)] {
        let (bytes, expected) = page(lines, note_y);
        let doc = PdfDocument::from_bytes(bytes).unwrap();
        let text = doc.extract_text(0).unwrap();
        let found: Vec<&str> = text.split_whitespace().collect();
        let expected = expected.join(" ");
        assert_eq!(found, expected.split_whitespace().collect::<Vec<_>>(), "{text}");
    }
}
