//! Names are written with every irregular byte escaped, as they were read.
//!
//! "Any character in a name that is a regular character (other than NUMBER
//! SIGN) shall be written as itself or by using its 2-digit hexadecimal code.
//! Any character that is not a regular character shall be written using its
//! 2-digit hexadecimal code" (ISO 32000-1:2008 §7.3.5). The delimiters
//! `( ) < > [ ] { } / %` are not regular (Table 2). The writer let `( ) < > %`
//! through raw, so a checkbox export value `Option(A)` was written as
//! `/Option(A)`, a name that ends at the `(`; content-stream operators wrote
//! names with no escaping at all; and a name holding a byte that is not valid
//! UTF-8 was written as that code point's UTF-8, not the byte that was read.

use pdf_oxide::lexer::decode_name_bytes;
use pdf_oxide::object::Object;
use pdf_oxide::writer::{ContentStreamBuilder, ObjectSerializer};

fn serialized(name: &str) -> String {
    let bytes = ObjectSerializer::new()
        .try_serialize(&Object::Name(name.to_string()))
        .unwrap();
    String::from_utf8(bytes).expect("a written name is ASCII")
}

#[test]
fn test_delimiters_and_percent_are_escaped() {
    assert_eq!(serialized("Option(A)"), "/Option#28A#29");
    assert_eq!(serialized("a<b>"), "/a#3Cb#3E");
    assert_eq!(serialized("50%"), "/50#25");
    assert_eq!(serialized("x[y]{z}/w"), "/x#5By#5D#7Bz#7D#2Fw");
    assert_eq!(serialized("A B#C"), "/A#20B#23C");
}

/// Every name written reads back as the name it was.
#[test]
fn test_a_written_name_reads_back_unchanged() {
    for raw in [
        &b"Caf\xE9"[..],
        b"\xCB\xCE\xCC\xE5",
        b"Caf\xC3\xA9",
        b"Option(A)",
        b"Plain",
    ] {
        let name = decode_name_bytes(raw);
        let written = serialized(&name);
        assert_eq!(decode_name_bytes(&written.as_bytes()[1..]), name, "{written}");
    }
    let name = decode_name_bytes(b"Caf\xE9");
    assert_eq!(
        serialized(&name),
        "/Caf#E9",
        "the byte that was read, not its code point's UTF-8"
    );
}

#[test]
fn test_content_stream_operators_escape_names() {
    let mut builder = ContentStreamBuilder::new();
    builder.set_font("F(1)", 12.0);
    let content = String::from_utf8(builder.build().unwrap()).unwrap();
    assert!(content.contains("/F#281#29 12 Tf"), "{content}");
}
