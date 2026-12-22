use super::{ends_with_stream_keyword, read_eol_line};
use std::io::BufReader;

/// The `stream` keyword ends a line on its own or after the dictionary;
/// `endstream` and a name that ends in the letters do not count.
#[test]
fn test_ends_with_stream_keyword() {
    assert!(ends_with_stream_keyword(b"stream\n"));
    assert!(ends_with_stream_keyword(b"stream\r\n"));
    assert!(ends_with_stream_keyword(b"<< /Length 5 >>stream\n"));
    assert!(ends_with_stream_keyword(b"<< /Length 5 >> stream\n"));
    assert!(!ends_with_stream_keyword(b"endstream\n"));
    assert!(!ends_with_stream_keyword(b"/Type /Xstream\n"));
    assert!(!ends_with_stream_keyword(b"BT (stream) Tj ET\n"));
}

/// Read every line of `data`, returning them with their terminators.
fn lines(data: &[u8]) -> Vec<Vec<u8>> {
    let mut reader = BufReader::new(data);
    let mut out = Vec::new();
    loop {
        let mut line = Vec::new();
        if read_eol_line(&mut reader, &mut line).expect("read") == 0 {
            return out;
        }
        out.push(line);
    }
}

/// The stopping point is the whole point: a CR ends the line, and
/// the reader must not run on to the next LF.
#[test]
fn test_a_carriage_return_ends_the_line() {
    assert_eq!(
        lines(b"1 0 obj\rnext\rtail\n"),
        vec![
            b"1 0 obj\r".to_vec(),
            b"next\r".to_vec(),
            b"tail\n".to_vec()
        ],
    );
}

#[test]
fn test_a_line_feed_still_ends_the_line() {
    assert_eq!(lines(b"a\nb\n"), vec![b"a\n".to_vec(), b"b\n".to_vec()]);
}

/// §7.2.2: "a CARRIAGE RETURN followed immediately by a LINE FEED shall be
/// treated as one EOL marker" — so CRLF is one line, not a line and an
/// empty one.
#[test]
fn test_crlf_is_one_marker() {
    assert_eq!(lines(b"a\r\nb\r\n"), vec![b"a\r\n".to_vec(), b"b\r\n".to_vec()]);
}

/// A LF that does *not* follow a CR starts its own line, so an empty line
/// is still an empty line.
#[test]
fn test_an_empty_line_survives() {
    assert_eq!(lines(b"a\n\nb\n"), vec![b"a\n".to_vec(), b"\n".to_vec(), b"b\n".to_vec()]);
}

/// The last line need not be terminated.
#[test]
fn test_an_unterminated_tail_is_returned() {
    assert_eq!(lines(b"a\rtail"), vec![b"a\r".to_vec(), b"tail".to_vec()]);
}

/// The byte count includes the terminator, as `read_until` reports it, so
/// callers that test `== 0` for EOF keep working.
#[test]
fn test_the_count_includes_the_terminator() {
    let mut reader = BufReader::new(&b"ab\r\ncd"[..]);
    let mut line = Vec::new();
    assert_eq!(read_eol_line(&mut reader, &mut line).expect("read"), 4);
    assert_eq!(line, b"ab\r\n".to_vec());
    line.clear();
    assert_eq!(read_eol_line(&mut reader, &mut line).expect("read"), 2);
    line.clear();
    assert_eq!(read_eol_line(&mut reader, &mut line).expect("read"), 0);
}

/// A CR at the very end of the buffered chunk must not swallow a byte that
/// is not an LF — the CRLF lookahead reads across the refill boundary.
#[test]
fn test_a_cr_at_a_buffer_boundary_does_not_eat_the_next_line() {
    let mut data = vec![b'x'; 8192];
    data.push(b'\r');
    data.extend_from_slice(b"second\r");
    let got = lines(&data);
    assert_eq!(got.len(), 2, "expected two lines, got {}", got.len());
    assert_eq!(got[1], b"second\r".to_vec());
}
