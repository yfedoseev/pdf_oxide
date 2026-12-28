use super::*;
use crate::content::parser::parse_content_stream;
use crate::object::Object;

fn s(v: &[u8]) -> String {
    String::from_utf8(v.to_vec()).unwrap()
}

#[test]
fn printable_string_is_literal_with_three_escapes() {
    let mut out = Vec::new();
    write_pdf_string(&mut out, b"Hello (World) \\ test");
    // ( ) \ escaped; everything else verbatim, literal form.
    assert_eq!(s(&out), "(Hello \\(World\\) \\\\ test)");
}

#[test]
fn binary_string_is_hexadecimal() {
    let mut out = Vec::new();
    // contains a NUL and a high byte ⇒ not literal-safe.
    write_pdf_string(&mut out, &[0x00, 0xFF, b'A']);
    assert_eq!(s(&out), "<00FF41>");
}

#[test]
fn control_bytes_force_hex_no_malformed_literal() {
    // A newline inside a literal could split the string for a lenient
    // parser and leave the secret grep-recoverable; hex form is safe.
    let mut out = Vec::new();
    write_pdf_string(&mut out, b"sec\nret");
    assert_eq!(s(&out), "<7365630A726574>");
}

#[test]
fn empty_string_is_empty_literal() {
    let mut out = Vec::new();
    write_pdf_string(&mut out, b"");
    assert_eq!(s(&out), "()");
}

#[test]
fn tj_uses_binary_safe_string() {
    let mut out = Vec::new();
    serialize_operator(
        &mut out,
        &Operator::Tj {
            text: vec![0xDE, 0xAD],
        },
    );
    assert_eq!(s(&out), "<DEAD> Tj\n");
}

#[test]
fn tj_printable_unchanged_byte_for_byte() {
    // Regression: prior literal output must be preserved for ASCII.
    let mut out = Vec::new();
    serialize_operator(
        &mut out,
        &Operator::Tj {
            text: b"Hello (World) \\ test".to_vec(),
        },
    );
    assert_eq!(s(&out), "(Hello \\(World\\) \\\\ test) Tj\n");
}

#[test]
fn tj_array_offsets_and_strings() {
    let mut out = Vec::new();
    serialize_operator(
        &mut out,
        &Operator::TJ {
            array: vec![
                TextElement::String(b"AB".to_vec()),
                TextElement::Offset(-50.0),
                TextElement::String(vec![0x01]),
            ],
        },
    );
    assert_eq!(s(&out), "[(AB)-50.000000<01>] TJ\n");
}

#[test]
fn object_string_is_binary_safe() {
    let mut out = Vec::new();
    serialize_object(&mut out, &Object::String(vec![0x80]));
    assert_eq!(s(&out), "<80>");
    out.clear();
    serialize_object(&mut out, &Object::String(b"ok".to_vec()));
    assert_eq!(s(&out), "(ok)");
}

#[test]
fn non_string_operators_byte_identical() {
    let mut out = Vec::new();
    serialize_operator(&mut out, &Operator::SaveState);
    serialize_operator(
        &mut out,
        &Operator::Cm {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 10.0,
            f: 20.0,
        },
    );
    serialize_operator(&mut out, &Operator::RestoreState);
    assert_eq!(s(&out), "q\n1.000000 0.000000 0.000000 1.000000 10.000000 20.000000 cm\nQ\n");
}

/// A dictionary with several keys must serialize in sorted key order every
/// run. `Object::Dictionary` is a `HashMap`, so emitting its entries in
/// iteration order put the redacted PDF's bytes at the mercy of the
/// per-process hash seed — this assertion failed on most runs before the
/// keys were sorted. Unlike a tie-break the defect is unconditional: two
/// or more keys is enough.
#[test]
fn dictionary_serializes_in_sorted_key_order() {
    let mut dict = std::collections::HashMap::new();
    dict.insert("Zebra".to_string(), Object::Integer(3));
    dict.insert("Alpha".to_string(), Object::Integer(1));
    dict.insert("Middle".to_string(), Object::Integer(2));
    let mut out = Vec::new();
    serialize_object(&mut out, &Object::Dictionary(dict));
    assert_eq!(s(&out), "<</Alpha 1/Middle 2/Zebra 3>>");
}

/// A single-key dictionary is unaffected by the sort — the ordinary case
/// must serialize exactly as before.
#[test]
fn single_key_dictionary_is_unaffected_by_sorting() {
    let mut dict = std::collections::HashMap::new();
    dict.insert("Only".to_string(), Object::Name("Value".to_string()));
    let mut out = Vec::new();
    serialize_object(&mut out, &Object::Dictionary(dict));
    assert_eq!(s(&out), "<</Only /Value>>");
}

/// The inline-image dictionary is emitted through a separate loop and
/// needs the same guarantee: every inline image carries several keys, so
/// unsorted emission randomized the content stream on essentially every
/// image.
#[test]
fn inline_image_dictionary_serializes_in_sorted_key_order() {
    let mut dict = std::collections::HashMap::new();
    dict.insert("W".to_string(), Object::Integer(2));
    dict.insert("BPC".to_string(), Object::Integer(8));
    dict.insert("H".to_string(), Object::Integer(1));
    let mut out = Vec::new();
    serialize_operator(
        &mut out,
        &Operator::InlineImage {
            dict: Box::new(dict),
            data: b"ab".to_vec(),
        },
    );
    assert_eq!(s(&out), "BI\n/BPC 8\n/H 1\n/W 2\nID ab\nEI\n");
}

/// Without a space between them, `100.000000` and `200.000000` read as other
/// numbers, and what follows them moves.
#[test]
fn test_numbers_next_to_each_other_in_a_text_array_are_kept_apart() {
    let source = b"[(A) 100 200 (B) -30.5 -40]TJ";
    let ops = parse_content_stream(source).unwrap();
    let mut out = Vec::new();
    serialize_operator(&mut out, &ops[0]);
    assert_eq!(s(&out), "[(A)100.000000 200.000000(B)-30.500000 -40.000000] TJ\n");
    assert_eq!(parse_content_stream(&out).unwrap(), ops);
}
