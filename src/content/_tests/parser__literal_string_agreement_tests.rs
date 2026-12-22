use super::parse_literal_string_fast;

/// The content-stream reader decodes a literal string exactly as the
/// object layer does (ISO 32000-1 §7.3.4.2): escapes, octal, line
/// continuations, raw CR / CR LF, and balanced parentheses.
#[test]
fn test_content_stream_literal_strings_decode_as_the_object_layer_does() {
    let pieces: [&[u8]; 22] = [
        b"a", b"Z", b" ", b"\\n", b"\\r", b"\\t", b"\\b", b"\\f", b"\\(", b"\\)", b"\\\\",
        b"\\053", b"\\5", b"\\0737", b"\\q", b"\\\r\n", b"\\\n", b"\r", b"\r\n", b"\n", b"(x)",
        b"\xff",
    ];
    let mut seed = 0x9E37_79B9u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for _ in 0..4000 {
        let mut inner = Vec::new();
        for _ in 0..(next() % 9) {
            inner.extend_from_slice(pieces[(next() as usize) % pieces.len()]);
        }
        let mut literal = vec![b'('];
        literal.extend_from_slice(&inner);
        literal.extend_from_slice(b") Tj");
        // Unterminated, the string is what was read, to the end.
        let mut open = vec![b'('];
        open.extend_from_slice(&inner);
        if !inner.ends_with(b"\\") || inner.ends_with(b"\\\\") {
            let (unterminated, at) = parse_literal_string_fast(&open, 0).expect("parses");
            if at == open.len() {
                assert_eq!(unterminated, crate::parser::decode_literal_string_escapes(&inner));
            }
        }
        let (decoded, end) = parse_literal_string_fast(&literal, 0).expect("parses");
        assert_eq!(end, inner.len() + 2, "end of {:?}", String::from_utf8_lossy(&literal));
        assert_eq!(
            decoded,
            crate::parser::decode_literal_string_escapes(&inner),
            "{:?}",
            String::from_utf8_lossy(&literal)
        );
    }
}
