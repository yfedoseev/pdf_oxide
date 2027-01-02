//! The `/Filter` and `/DecodeParms` of a stream may refer to objects that are references
//! themselves. Where these lead back to where they began, the stream is refused and the
//! rest of the file is read.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::object::ObjectRef;
use pdf_oxide::PdfDocument;

const DATA: &[u8] = b"BT /F1 12 Tf 72 700 Td (Text) Tj ET";

fn with_objects(entries: &str, more: &[(u32, &str)]) -> Vec<u8> {
    let page = |contents: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contents} 0 R \
             /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 \
             /BaseFont /Helvetica >> >> >> >>"
        )
    };
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec()),
        (3, 0, page(5).into_bytes()),
        (4, 0, page(6).into_bytes()),
        (5, 0, stream_body(entries, DATA)),
        (6, 0, stream_body("", DATA)),
    ];
    objects.extend(
        more.iter()
            .map(|&(id, body)| (id, 0, body.as_bytes().to_vec())),
    );
    build_pdf_from_objects(&objects)
}

/// Where a reference may stand.
const PLACES: [&str; 5] = [
    "/Filter 7 0 R",
    "/Filter [7 0 R]",
    "/Filter /FlateDecode /DecodeParms 7 0 R",
    "/Filter [/FlateDecode] /DecodeParms [7 0 R]",
    "/Filter /FlateDecode /DecodeParms << /Predictor 7 0 R >>",
];

#[test]
fn test_a_reference_that_leads_back_to_itself_is_refused() {
    let itself: &[(u32, &str)] = &[(7, "7 0 R")];
    let a_pair: &[(u32, &str)] = &[(7, "8 0 R"), (8, "7 0 R")];
    for entries in PLACES {
        for more in [itself, a_pair] {
            let document = PdfDocument::from_bytes(with_objects(entries, more)).expect("opened");
            let stream = document.load_object(ObjectRef::new(5, 0)).expect("loaded");
            let read = document.decode_stream_with_encryption(&stream, ObjectRef::new(5, 0));
            assert!(read.is_err(), "{entries} {more:?}: {read:?}");
            assert_eq!(document.extract_text(1).expect("text"), "Text", "{entries} {more:?}");
        }
    }
}

/// Very many references one after the other are not followed either.
#[test]
fn test_a_long_chain_of_references_is_refused() {
    let bodies: Vec<(u32, String)> = (7..60_000)
        .map(|id| (id, format!("{} 0 R", id + 1)))
        .collect();
    let mut more: Vec<(u32, &str)> = bodies.iter().map(|(id, body)| (*id, &**body)).collect();
    more.push((60_000, "/FlateDecode"));
    let document = PdfDocument::from_bytes(with_objects("/Filter 7 0 R", &more)).expect("opened");
    let stream = document.load_object(ObjectRef::new(5, 0)).expect("loaded");
    let read = document.decode_stream_with_encryption(&stream, ObjectRef::new(5, 0));
    assert!(read.is_err(), "{read:?}");
    assert_eq!(document.extract_text(1).expect("text"), "Text");
}

/// A damaged file is read through its streams of objects when it is opened.
#[test]
fn test_a_rebuilt_file_with_such_a_reference_is_opened() {
    for entries in PLACES {
        let held = stream_body(&format!("/Type /ObjStm /N 1 /First 5 {entries}"), b"20 0 (held)");
        let held = String::from_utf8(held).expect("text");
        let more = [(7, "7 0 R"), (8, held.as_str())];
        let mut file = with_objects("", &more);
        let table = file
            .windows(5)
            .rposition(|w| w == b"xref\n")
            .expect("a table");
        file.truncate(table);
        let document = PdfDocument::from_bytes(file).expect("opened");
        assert_eq!(document.extract_text(1).expect("text"), "Text", "{entries}");
    }
}

/// A reference to a reference that ends at a filter is followed.
#[test]
fn test_a_short_chain_of_references_is_followed() {
    let hex: String = DATA.iter().map(|byte| format!("{byte:02X}")).collect();
    let document = PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, 0, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] >>".to_vec()),
        (5, 0, stream_body("/Filter [7 0 R]", hex.as_bytes())),
        (7, 0, b"8 0 R".to_vec()),
        (8, 0, b"9 0 R".to_vec()),
        (9, 0, b"/ASCIIHexDecode".to_vec()),
    ]))
    .expect("opened");
    let stream = document.load_object(ObjectRef::new(5, 0)).expect("loaded");
    let read = document.decode_stream_with_encryption(&stream, ObjectRef::new(5, 0));
    assert_eq!(read.expect("read"), DATA);
}
