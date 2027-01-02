//! The `/ActualText` of a structure element stands for all its content (ISO 32000-1:2008
//! §14.9.4). Where elements with a text of their own part that content, it is written once
//! for each piece, as far as a page may repeat it.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;

/// A page of `2 * pieces` marked letters: the odd ones are elements that read "-1", "-2" and
/// so on, in an element around all that reads `text`.
fn page(pieces: usize, text: &str) -> Vec<u8> {
    let mut content = String::from("BT /F1 10 Tf 20 700 Td ");
    for mcid in 0..2 * pieces {
        content += &format!("/Span <</MCID {mcid}>> BDC (a) Tj EMC ");
    }
    content += "ET";
    let mut kids = String::new();
    let mut parents = String::new();
    let mut objects = Vec::new();
    for piece in 0..pieces {
        let (id, own) = (20 + piece as u32, 2 * piece + 1);
        kids += &format!("{} {id} 0 R ", 2 * piece);
        parents += &format!("7 0 R {id} 0 R ");
        objects.push((
            id,
            0,
            format!(
                "<< /Type /StructElem /S /Span /P 7 0 R /Pg 3 0 R /K {own} /ActualText (-{}) >>",
                piece + 1
            )
            .into_bytes(),
        ));
    }
    objects.extend([
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /StructParents 0 /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (6, 0, b"<< /Type /StructTreeRoot /K 7 0 R /ParentTree 8 0 R >>".to_vec()),
        (
            7,
            0,
            format!("<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [{kids}] /ActualText ({text}) >>")
                .into_bytes(),
        ),
        (8, 0, format!("<< /Nums [0 [{parents}]] >>").into_bytes()),
    ]);
    objects.sort_by_key(|(id, ..)| *id);
    build_pdf_from_objects(&objects)
}

#[test]
fn test_a_replacement_text_is_written_for_each_of_its_pieces() {
    let document = PdfDocument::from_bytes(page(3, "whole")).expect("open");
    assert_eq!(document.extract_text(0).expect("text"), "whole-1whole-2whole-3");
    assert_eq!(document.structured_warnings().len(), 0);
}

#[test]
fn test_a_replacement_text_in_very_many_pieces_is_bounded() {
    const LENGTH: usize = 100_000;
    let long = "x".repeat(LENGTH);
    let document = PdfDocument::from_bytes(page(40, &long)).expect("open");
    let read = document.extract_text(0).expect("text");
    // Once, and as often again as 1 MiB has room for.
    let whole = read.matches(long.as_str()).count();
    assert_eq!(whole, 11);
    let rest: String = read.replace(long.as_str(), "");
    // A piece left out leaves the gap its letter had.
    let expected: String = (1..=40)
        .map(|piece| format!("{}-{piece}", if piece > whole { " " } else { "" }))
        .collect();
    assert_eq!(rest, expected);
    let messages: Vec<String> = document
        .structured_warnings()
        .into_iter()
        .map(|warning| warning.message)
        .collect();
    assert_eq!(
        messages,
        ["the /ActualText of structure elements is repeated for more than 1048576 bytes on a page; \
          what is beyond is left out"]
    );
}
