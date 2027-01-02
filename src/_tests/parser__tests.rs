/// ISO 32000-1:2008 §7.3.10: an object number is a positive integer and a
/// generation number a non-negative one. `4294967297 0 R` was cast to
/// `u32` and became a reference to object 1, and `-1 0 R` one to object
/// 4 294 967 295: each resolved to an object the file never named. A
/// reference out of range is not a reference.
#[test]
fn test_a_reference_out_of_range_names_no_object() {
    for input in [&b"4294967297 0 R"[..], b"-1 0 R", b"5 65536 R", b"5 -1 R"] {
        let (_, obj) = parse_object(input).expect("parses");
        assert!(
            obj.as_reference().is_none(),
            "{} is no reference, got {obj:?}",
            String::from_utf8_lossy(input)
        );
    }
    let (_, obj) = parse_object(b"5 0 R").expect("parses");
    assert_eq!(obj.as_reference().map(|r| (r.id, r.gen)), Some((5, 0)));
}

use super::*;

/// Recovery resumes after a nested dictionary as a whole, whatever stray
/// delimiters are inside it. One depth count for `<<` and `[` let a stray
/// `]` cancel the `<<`, so resumption landed on `/inner` — inside the
/// nested dictionary already parsed once as the failed value — and each
/// nesting level parsed its subtree twice: `2^depth`.
#[test]
fn test_dictionary_recovery_skips_a_nested_dictionary_whole() {
    let rest = skip_to_next_dictionary_key(b"<< ] /inner 1 >> /next 2 >>").unwrap();
    assert!(rest.starts_with(b"/next"), "resumed at {:?}", String::from_utf8_lossy(rest));

    let rest = skip_to_next_dictionary_key(b"[ << ] >> ] /next 2 >>").unwrap();
    assert!(rest.starts_with(b"/next"), "resumed at {:?}", String::from_utf8_lossy(rest));

    // A stray `]` at the dictionary's own level is still skipped over.
    let rest = skip_to_next_dictionary_key(b"] junk /next 2 >>").unwrap();
    assert!(rest.starts_with(b"/next"), "resumed at {:?}", String::from_utf8_lossy(rest));
}

/// Unclosed nested dictionaries, each a stray `]` and a key whose value
/// is the next level, are rejected in linear time; 40 levels took `2^40`
/// parses.
#[test]
fn test_unclosed_nested_dictionaries_with_stray_brackets_parse_in_linear_time() {
    let level: &[u8] = b"<< ] junk /xx ";
    let input: Vec<u8> = level
        .iter()
        .copied()
        .cycle()
        .take(level.len() * 40)
        .collect();
    let started = crate::test_clock::thread_cpu();
    let _ = parse_object(&input);
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(5),
        "{:?}",
        crate::test_clock::thread_cpu().saturating_sub(started)
    );
}

// ========================================================================
// Primitive Type Tests
// ========================================================================

/// Deeply nested arrays must be refused, not overflow the stack.
///
/// Object parsing is recursive descent, so nesting depth is bounded and
/// past the bound parsing returns an error. A stack overflow could not be
/// caught as a panic can, so the bound is what keeps this an ordinary
/// error.
#[test]
fn test_deeply_nested_arrays_are_refused_not_overflowed() {
    let deep =
        format!("{}{}", "[".repeat(MAX_OBJECT_DEPTH + 50), "]".repeat(MAX_OBJECT_DEPTH + 50));
    assert!(
        parse_object(deep.as_bytes()).is_err(),
        "nesting past MAX_OBJECT_DEPTH must be refused"
    );
}

/// The counter-case, and the one that decides whether this is a fix or a
/// mute button: nesting a real document uses must still parse.
///
/// The cap is 256 against a real-world maximum of a handful of levels — a
/// resource dictionary a few deep, and the page tree, the deepest structure
/// the format encourages, capped at 50 elsewhere in this crate.
#[test]
fn test_ordinary_nesting_still_parses() {
    for depth in [1usize, 5, 20, 64] {
        let src = format!("{}42{}", "[".repeat(depth), "]".repeat(depth));
        let parsed = parse_object(src.as_bytes());
        assert!(parsed.is_ok(), "depth {depth} is ordinary and must parse");
    }
    // A dictionary nested through arrays, the shape real resources take.
    let src = b"[[<< /Type /Page /Resources << /Font << /F1 1 0 R >> >> >>]]";
    assert!(parse_object(src).is_ok(), "a nested resource dictionary must parse");
}

#[test]
fn test_parse_null() {
    let input = b"null";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Null);
}

#[test]
fn test_parse_boolean_true() {
    let input = b"true";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Boolean(true));
}

#[test]
fn test_parse_boolean_false() {
    let input = b"false";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Boolean(false));
}

#[test]
fn test_parse_integer() {
    let input = b"42";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Integer(42));
}

#[test]
fn test_parse_negative_integer() {
    let input = b"-123";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Integer(-123));
}

#[test]
#[allow(clippy::approx_constant)]
fn test_parse_real() {
    let input = b"3.14";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Real(3.14));
}

#[test]
fn test_parse_name() {
    let input = b"/Type";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Name("Type".to_string()));
}

#[test]
fn test_parse_literal_string() {
    let input = b"(Hello World)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Hello World".to_vec()));
}

#[test]
fn test_parse_empty_literal_string() {
    let input = b"()";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"".to_vec()));
}

// ========================================================================
// Escape Sequence Tests (ISO 32000-1:2008, Section 7.3.4.2)
// ========================================================================

#[test]
fn test_escape_sequence_newline() {
    let input = b"(Line1\\nLine2)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Line1\nLine2".to_vec()));
}

#[test]
fn test_escape_sequence_carriage_return() {
    let input = b"(Line1\\rLine2)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Line1\rLine2".to_vec()));
}

#[test]
fn test_escape_sequence_tab() {
    let input = b"(Col1\\tCol2)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Col1\tCol2".to_vec()));
}

#[test]
fn test_escape_sequence_backspace() {
    let input = b"(Text\\bmore)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Text\x08more".to_vec()));
}

#[test]
fn test_escape_sequence_form_feed() {
    let input = b"(Page1\\fPage2)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Page1\x0CPage2".to_vec()));
}

#[test]
fn test_escape_sequence_parentheses() {
    let input = b"(Open \\( Close \\))";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Open ( Close )".to_vec()));
}

#[test]
fn test_escape_sequence_backslash() {
    let input = b"(Path\\\\to\\\\file)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Path\\to\\file".to_vec()));
}

#[test]
fn test_escape_sequence_octal_three_digits() {
    // \247 = octal 247 = decimal 167 = 0xA7 = § (section sign)
    let input = b"(Section \\247)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Section \xa7".to_vec()));
}

#[test]
fn test_escape_sequence_octal_two_digits() {
    // \53 = octal 53 = decimal 43 = 0x2B = '+'
    let input = b"(Plus \\53)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Plus +".to_vec()));
}

#[test]
fn test_escape_sequence_octal_one_digit() {
    // \7 = octal 7 = decimal 7 = bell character
    let input = b"(Bell \\7)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Bell \x07".to_vec()));
}

#[test]
fn test_escape_sequence_octal_stops_at_non_octal() {
    // \128 = \12 (octal 12 = 10) + '8' (literal)
    let input = b"(Value \\128)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    // \12 = octal 12 = decimal 10 = newline
    assert_eq!(obj, Object::String(b"Value \n8".to_vec()));
}

#[test]
fn test_escape_sequence_real_pdf_case() {
    // This is the actual case from XYUJKKMUXDLLC6JTCXEWHK5ZMNSTPHF6.pdf
    // \247 = § (section sign), \261 = ± (plus-minus)
    let input = b"(\\247 71.01\\26115 Temporary certificate.)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    // \247 = 0xA7 = §, \261 = 0xB1 = ±
    assert_eq!(obj, Object::String(b"\xa7 71.01\xb115 Temporary certificate.".to_vec()));
}

#[test]
fn test_escape_sequence_line_continuation() {
    // \<newline> is ignored (line continuation)
    let input = b"(This is a long \\\nstring)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"This is a long string".to_vec()));
}

#[test]
fn test_escape_sequence_mixed() {
    let input = b"(Tab:\\tNewline:\\nOctal:\\53)";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Tab:\tNewline:\nOctal:+".to_vec()));
}

#[test]
fn test_decode_literal_string_escapes_directly() {
    // Test the decoder function directly
    assert_eq!(decode_literal_string_escapes(b"Hello"), b"Hello");
    assert_eq!(decode_literal_string_escapes(b"\\n"), b"\n");
    assert_eq!(decode_literal_string_escapes(b"\\247"), b"\xa7");
    assert_eq!(decode_literal_string_escapes(b"\\(\\)"), b"()");
    assert_eq!(decode_literal_string_escapes(b"\\\\"), b"\\");
    // An undefined escape drops its backslash (§7.3.4.2).
    assert_eq!(decode_literal_string_escapes(b"\\\"q\\%"), b"\"q%");
}

/// §7.3.4.2: an unescaped end-of-line inside a literal string is one
/// LINE FEED, whether it was CR, LF or CR LF; escapes keep their bytes and
/// a REVERSE SOLIDUS before an end-of-line continues the string.
#[test]
fn test_decode_literal_string_end_of_line_is_one_line_feed() {
    assert_eq!(decode_literal_string_escapes(b"a\r\nb"), b"a\nb");
    assert_eq!(decode_literal_string_escapes(b"a\rb"), b"a\nb");
    assert_eq!(decode_literal_string_escapes(b"a\r\r\nb"), b"a\n\nb");
    assert_eq!(decode_literal_string_escapes(b"a\nb"), b"a\nb");
    assert_eq!(decode_literal_string_escapes(b"a\\rb"), b"a\rb");
    assert_eq!(decode_literal_string_escapes(b"a\\\r\nb"), b"ab");
}

// ========================================================================
// Hex String Tests
// ========================================================================

#[test]
fn test_parse_hex_string() {
    let input = b"<48656C6C6F>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Hello".to_vec()));
}

#[test]
fn test_parse_hex_string_with_whitespace() {
    let input = b"<48 65 6C 6C 6F>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"Hello".to_vec()));
}

#[test]
fn test_parse_empty_hex_string() {
    let input = b"<>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::String(b"".to_vec()));
}

#[test]
fn test_parse_hex_string_odd_length() {
    // Odd number of hex digits - last digit padded with 0
    let input = b"<ABC>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    // ABC -> AB C0 -> 171, 192
    assert_eq!(obj, Object::String(vec![0xAB, 0xC0]));
}

#[test]
fn test_decode_hex() {
    let result = decode_hex(b"48656C6C6F").unwrap();
    assert_eq!(result, b"Hello");
}

#[test]
fn test_decode_hex_with_whitespace() {
    let result = decode_hex(b"48 65 6C 6C 6F").unwrap();
    assert_eq!(result, b"Hello");
}

/// Table 1: NUL is white space inside a hexadecimal string.
#[test]
fn test_decode_hex_skips_nul() {
    assert_eq!(decode_hex(b"41\x0042\x0043").unwrap(), b"ABC");
}

#[test]
fn test_decode_hex_empty() {
    let result = decode_hex(b"").unwrap();
    assert_eq!(result, b"");
}

#[test]
fn test_decode_hex_odd_length() {
    let result = decode_hex(b"ABC").unwrap();
    // ABC -> AB C0
    assert_eq!(result, vec![0xAB, 0xC0]);
}

// ========================================================================
// Indirect Reference Tests
// ========================================================================

#[test]
fn test_parse_indirect_reference() {
    let input = b"10 0 R";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Reference(ObjectRef::new(10, 0)));
}

#[test]
fn test_parse_indirect_reference_with_generation() {
    let input = b"42 5 R";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Reference(ObjectRef::new(42, 5)));
}

#[test]
fn test_parse_integer_not_reference() {
    // Just "10" without "0 R" should parse as integer
    let input = b"10";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Integer(10));
}

// ========================================================================
// Array Tests
// ========================================================================

#[test]
fn test_parse_empty_array() {
    let input = b"[]";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Array(vec![]));
}

#[test]
fn test_parse_array_with_integers() {
    let input = b"[ 1 2 3 ]";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(
        obj,
        Object::Array(vec![Object::Integer(1), Object::Integer(2), Object::Integer(3),])
    );
}

#[test]
fn test_parse_array_mixed_types() {
    let input = b"[ 1 /Name (string) true ]";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(
        obj,
        Object::Array(vec![
            Object::Integer(1),
            Object::Name("Name".to_string()),
            Object::String(b"string".to_vec()),
            Object::Boolean(true),
        ])
    );
}

#[test]
fn test_parse_nested_arrays() {
    let input = b"[ 1 [ 2 3 ] 4 ]";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(
        obj,
        Object::Array(vec![
            Object::Integer(1),
            Object::Array(vec![Object::Integer(2), Object::Integer(3)]),
            Object::Integer(4),
        ])
    );
}

#[test]
fn test_parse_array_with_references() {
    let input = b"[ 10 0 R 20 0 R ]";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(
        obj,
        Object::Array(vec![
            Object::Reference(ObjectRef::new(10, 0)),
            Object::Reference(ObjectRef::new(20, 0)),
        ])
    );
}

// ========================================================================
// Dictionary Tests
// ========================================================================

#[test]
fn test_parse_empty_dictionary() {
    let input = b"<<>>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Dictionary(HashMap::new()));
}

#[test]
fn test_parse_dictionary_single_entry() {
    let input = b"<< /Type /Page >>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);

    let dict = obj.as_dict().unwrap();
    assert_eq!(dict.len(), 1);
    assert_eq!(dict.get("Type").unwrap().as_name(), Some("Page"));
}

/// §7.3.7: an entry whose value is null is the same as an absent entry;
/// written twice, the later value decides.
#[test]
fn test_parse_dictionary_drops_null_entries() {
    let (_, obj) = parse_object(b"<< /A 1 /F null /B null >>").unwrap();
    let dict = obj.as_dict().unwrap();
    assert_eq!(dict.len(), 1);
    assert!(!dict.contains_key("F") && !dict.contains_key("B"));
    let (_, obj) = parse_object(b"<< /A 1 /A null >>").unwrap();
    assert!(obj.as_dict().unwrap().is_empty());
    let (_, obj) = parse_object(b"<< /A null /A 2 >>").unwrap();
    assert_eq!(obj.as_dict().unwrap().get("A"), Some(&Object::Integer(2)));
}

#[test]
fn test_parse_dictionary_multiple_entries() {
    let input = b"<< /Type /Page /Count 3 /Title (My Page) >>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);

    let dict = obj.as_dict().unwrap();
    assert_eq!(dict.len(), 3);
    assert_eq!(dict.get("Type").unwrap().as_name(), Some("Page"));
    assert_eq!(dict.get("Count").unwrap().as_integer(), Some(3));
    assert_eq!(dict.get("Title").unwrap().as_string(), Some(&b"My Page"[..]));
}

#[test]
fn test_parse_dictionary_with_array() {
    let input = b"<< /MediaBox [ 0 0 612 792 ] >>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);

    let dict = obj.as_dict().unwrap();
    assert_eq!(dict.len(), 1);
    let media_box = dict.get("MediaBox").unwrap().as_array().unwrap();
    assert_eq!(media_box.len(), 4);
}

#[test]
fn test_parse_nested_dictionaries() {
    let input = b"<< /Outer << /Inner /Value >> >>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);

    let dict = obj.as_dict().unwrap();
    let inner = dict.get("Outer").unwrap().as_dict().unwrap();
    assert_eq!(inner.get("Inner").unwrap().as_name(), Some("Value"));
}

#[test]
fn test_parse_dictionary_with_reference() {
    let input = b"<< /Pages 2 0 R >>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);

    let dict = obj.as_dict().unwrap();
    assert_eq!(dict.get("Pages").unwrap().as_reference(), Some(ObjectRef::new(2, 0)));
}

// ========================================================================
// Complex Nested Structure Tests
// ========================================================================

#[test]
fn test_parse_complex_nested_structure() {
    let input = b"<< /Type /Catalog /Pages [ 1 0 R 2 0 R ] /Metadata << /Author (John) >> >>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);

    let dict = obj.as_dict().unwrap();
    assert_eq!(dict.get("Type").unwrap().as_name(), Some("Catalog"));

    let pages = dict.get("Pages").unwrap().as_array().unwrap();
    assert_eq!(pages.len(), 2);

    let metadata = dict.get("Metadata").unwrap().as_dict().unwrap();
    assert_eq!(metadata.get("Author").unwrap().as_string(), Some(&b"John"[..]));
}

// ========================================================================
// Error Cases
// ========================================================================

#[test]
fn test_parse_unclosed_array() {
    // Lenient parsing: unclosed arrays return what they have
    let input = b"[ 1 2 3";
    let result = parse_object(input);
    assert!(result.is_ok());
    let (_, obj) = result.unwrap();
    let arr = obj.as_array().unwrap();
    assert_eq!(arr.len(), 3);
    assert_eq!(arr[0].as_integer(), Some(1));
    assert_eq!(arr[1].as_integer(), Some(2));
    assert_eq!(arr[2].as_integer(), Some(3));
}

#[test]
fn test_parse_unclosed_dictionary() {
    // Lenient parsing: unclosed dictionaries return what they have
    let input = b"<< /Type /Page";
    let result = parse_object(input);
    assert!(result.is_ok());
    let (_, obj) = result.unwrap();
    let dict = obj.as_dict().unwrap();
    assert_eq!(dict.get("Type").and_then(|o| o.as_name()), Some("Page"));
}

/// A key with no value is dropped and reported; the dictionary survives,
/// with its other entries.
#[test]
fn test_parse_dictionary_missing_value() {
    let _ = crate::extractors::warnings::drain_global_warnings();
    let (_, obj) = parse_object(b"<< /Count 3 /Type >>").expect("the dictionary survives");
    let dict = obj.as_dict().expect("a dictionary");
    assert_eq!(dict.get("Count").and_then(|o| o.as_integer()), Some(3));
    assert!(!dict.contains_key("Type"), "{dict:?}");
    let notes = crate::extractors::warnings::drain_global_warnings();
    assert!(notes.iter().any(|w| w.message.contains("/Type")), "{notes:?}");
}

/// A value where a key belongs is skipped to the next key and reported; the
/// entries after it are kept.
#[test]
fn test_parse_dictionary_non_name_key() {
    let _ = crate::extractors::warnings::drain_global_warnings();
    let (_, obj) = parse_object(b"<< 123 /Value 7 >>").expect("the dictionary survives");
    let dict = obj.as_dict().expect("a dictionary");
    assert_eq!(dict.get("Value").and_then(|o| o.as_integer()), Some(7));
    assert_eq!(dict.len(), 1, "{dict:?}");
    let notes = crate::extractors::warnings::drain_global_warnings();
    assert!(!notes.is_empty(), "the stray value was skipped in silence");
}

// ========================================================================
// Whitespace Handling Tests
// ========================================================================

#[test]
fn test_parse_with_leading_whitespace() {
    let input = b"  \n\t  42";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    assert_eq!(obj, Object::Integer(42));
}

#[test]
fn test_parse_array_with_extra_whitespace() {
    let input = b"[  1   2    3  ]";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    let arr = obj.as_array().unwrap();
    assert_eq!(arr.len(), 3);
}

#[test]
fn test_parse_dictionary_with_extra_whitespace() {
    let input = b"<<  /Type   /Page  >>";
    let (remaining, obj) = parse_object(input).unwrap();
    assert_eq!(remaining, &b""[..]);
    let dict = obj.as_dict().unwrap();
    assert_eq!(dict.get("Type").unwrap().as_name(), Some("Page"));
}

/// A `/Length` that is wrong costs a look at where it leads, not all it spans: any
/// number of streams may each state one that reaches far into the file.
#[test]
fn test_streams_with_wrong_lengths_are_read_in_linear_time() {
    const STREAMS: usize = 100_000;
    let mut array = b"[".to_vec();
    for _ in 0..STREAMS {
        array.extend(b"<< /Length 2000000 >> stream\nx\nendstream ");
    }
    array.push(b']');
    let start = crate::test_clock::thread_cpu();
    let (rest, object) = parse_object(&array).expect("read");
    let taken = crate::test_clock::thread_cpu().saturating_sub(start);
    assert_eq!(rest, b"");
    let streams = object.as_array().expect("an array");
    assert_eq!(streams.len(), STREAMS);
    let is_read =
        |stream: &Object| matches!(stream, Object::Stream { data, .. } if data[..] == b"x"[..]);
    assert!(streams.iter().all(is_read));
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}

/// Blanks after the data of a stream do not make its length wrong; text does.
#[test]
fn test_the_length_of_a_stream_leads_to_its_end() {
    let data = |stream: &str| match parse_object(stream.as_bytes()).expect("read").1 {
        Object::Stream { data, .. } => data.to_vec(),
        other => panic!("{other:?}"),
    };
    assert_eq!(data("<< /Length 3 >> stream\nabcendstream"), b"abc");
    assert_eq!(data("<< /Length 3 >> stream\nabc \r\n \nendstream"), b"abc");
    // A NUL is white space too (Table 1).
    let holds_the_word = "<< /Length 12 >> stream\na endstream \0endstream";
    assert_eq!(data(holds_the_word), b"a endstream ");
    assert_eq!(data("<< /Length 2 >> stream\nabc\nendstream"), b"abc");
    assert_eq!(data("<< /Length 0 >> stream\n% a\n1 0 R\nendstream"), b"% a\n1 0 R");
}

/// What an object keeps is counted over all its levels: past the limit its values are read
/// and let go, which is said once, and the object ends where it does.
#[test]
fn test_an_object_keeps_a_limited_number_of_values() {
    const LIMIT: usize = MAX_VALUES_OF_AN_OBJECT;
    let kept_of = |input: &[u8]| {
        crate::extractors::warnings::drain_global_warnings();
        let (rest, object) = parse_object(input).expect("is read");
        assert_eq!(rest, b" 7");
        let warnings = crate::extractors::warnings::drain_global_warnings();
        let messages: Vec<String> = warnings.into_iter().map(|w| w.message).collect();
        (object, messages)
    };
    let names = |n: usize| "/".repeat(n);
    let (object, messages) = kept_of(format!("[{}] 7", names(LIMIT)).as_bytes());
    assert_eq!((object.as_array().map(|a| a.len()), messages), (Some(LIMIT), Vec::new()));
    let said = "an object holds more than 2000000 values; the later ones are left out";
    // The inner array and its first values are the limit's; the last ones are let go.
    let (object, messages) = kept_of(format!("[[{}]/A/B] 7", names(LIMIT)).as_bytes());
    let outer = object.as_array().expect("an array");
    let inner = outer
        .iter()
        .filter_map(|value| value.as_array())
        .map(|a| a.len());
    assert_eq!((outer.len(), inner.collect::<Vec<_>>()), (0, Vec::<usize>::new()));
    assert_eq!(messages, [said]);
    // The count starts anew with the next object.
    let (object, messages) = kept_of(b"[1 2] 7");
    assert_eq!((object.as_array().map(|a| a.len()), messages), (Some(2), Vec::new()));
}
