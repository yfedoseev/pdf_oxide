use super::*;
use bytes::Bytes;
use std::collections::HashMap;

/// Parsing one object of a stream gives what parsing the whole stream
/// gives for it: for every number, on streams whose pairs repeat an
/// offset, repeat a number, point past the data or name bytes that do
/// not parse.
#[test]
fn test_one_member_parses_as_it_does_within_the_whole_stream() {
    let cases: [(&str, &str, i64); 4] = [
        ("10 0 11 3 12 9", "42 /Test [1 2 3]", 3),
        // Object 20 twice: the later pair wins in the whole parse.
        ("20 0 21 3 20 6", "1  2  3", 3),
        // A repeated offset, and an offset past the data.
        ("30 0 31 0 32 99", "<< /A 1 >>", 3),
        // Bytes that do not parse for one member.
        ("40 0 41 4", "777 ) ( ]", 2),
    ];
    for (pairs, objects, n) in cases {
        let mut combined = pairs.as_bytes().to_vec();
        combined.push(b' ');
        let first = i64::try_from(combined.len()).unwrap();
        combined.extend_from_slice(objects.as_bytes());
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("ObjStm".to_string()));
        dict.insert("N".to_string(), Object::Integer(n));
        dict.insert("First".to_string(), Object::Integer(first));
        let stream = Object::Stream {
            dict,
            data: Bytes::from(combined),
        };
        let decoded = decode_object_stream(&stream, None, 0, 0).unwrap();
        let whole = decoded.parse_all();
        for num in 9..45u32 {
            assert_eq!(
                decoded.parse_member(num, None),
                whole.get(&num).cloned(),
                "object {num} of {pairs:?} / {objects:?}"
            );
        }
    }
}

#[test]
fn test_skip_whitespace() {
    assert_eq!(skip_whitespace(b"   hello"), b"hello");
    assert_eq!(skip_whitespace(b"\t\n\r hello"), b"hello");
    assert_eq!(skip_whitespace(b"hello"), b"hello");
    assert_eq!(skip_whitespace(b""), b"");
}

#[test]
fn test_read_integer_string() {
    assert_eq!(read_integer_string(b"123 rest"), Some((&b" rest"[..], "123".to_string())));
    assert_eq!(read_integer_string(b"-456 rest"), Some((&b" rest"[..], "-456".to_string())));
    assert_eq!(read_integer_string(b"+789"), Some((&b""[..], "+789".to_string())));
    assert_eq!(read_integer_string(b"notanumber"), None);
    assert_eq!(read_integer_string(b""), None);
}

#[test]
fn test_parse_object_number_pairs() {
    let data = b"10 0 11 15 12 28";
    let pairs = parse_object_number_pairs(data, 3).unwrap();

    assert_eq!(pairs.len(), 3);
    assert_eq!(pairs[0], (10, 0));
    assert_eq!(pairs[1], (11, 15));
    assert_eq!(pairs[2], (12, 28));
}

#[test]
fn test_parse_object_number_pairs_with_whitespace() {
    let data = b"  10   0   11  15  12   28  ";
    let pairs = parse_object_number_pairs(data, 3).unwrap();

    assert_eq!(pairs.len(), 3);
    assert_eq!(pairs[0], (10, 0));
    assert_eq!(pairs[1], (11, 15));
    assert_eq!(pairs[2], (12, 28));
}

#[test]
fn test_parse_object_stream_basic() {
    // Create a simple object stream with two objects
    // Object 10: integer 42
    // Object 11: name /Test

    let pairs_data = b"10 0 11 3"; // obj 10 at offset 0, obj 11 at offset 3
    let objects_data = b"42 /Test"; // "42 " is 3 bytes, then "/Test"

    let mut combined = Vec::new();
    combined.extend_from_slice(pairs_data);
    combined.push(b' '); // separator
    combined.extend_from_slice(objects_data);

    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("ObjStm".to_string()));
    dict.insert("N".to_string(), Object::Integer(2));
    dict.insert("First".to_string(), Object::Integer(9)); // Length of pairs section
    dict.insert("Length".to_string(), Object::Integer(i64::try_from(combined.len()).unwrap()));

    let stream = Object::Stream {
        dict,
        data: Bytes::from(combined),
    };

    let objects = parse_object_stream(&stream).unwrap();
    assert_eq!(objects.len(), 2);
    assert_eq!(objects.get(&10).unwrap().as_integer(), Some(42));
    assert_eq!(objects.get(&11).unwrap().as_name(), Some("Test"));
}

fn object_stream(n: i64, first: i64, data: Vec<u8>) -> Object {
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("ObjStm".to_string()));
    dict.insert("N".to_string(), Object::Integer(n));
    dict.insert("First".to_string(), Object::Integer(first));
    Object::Stream {
        dict,
        data: Bytes::from(data),
    }
}

/// /N is bounded by the /First bytes its pairs must fit in, not by a fixed
/// number: an object stream of more than a million objects is read, and
/// a /N its /First bytes cannot hold is refused before anything is
/// allocated for it.
#[test]
fn test_object_stream_n_is_bounded_by_its_first_bytes() {
    let n = 1_000_001usize;
    let mut header = String::new();
    for k in 0..n {
        header.push_str(&format!("{} 0 ", k + 1));
    }
    let first = header.len();
    let mut data = header.into_bytes();
    data.extend_from_slice(b"null");
    let objects = parse_object_stream(&object_stream(
        i64::try_from(n).unwrap(),
        i64::try_from(first).unwrap(),
        data,
    ))
    .unwrap();
    assert!(objects.contains_key(&1), "a stream past a million objects is read");

    let refused = parse_object_stream(&object_stream(8_000_000, 20, b"1 0 2 0 null".to_vec()));
    assert!(refused.is_err(), "8,000,000 pairs cannot fit in 20 bytes");
    // A crafted /First at the top of the integer range neither overflows
    // nor is taken at its word: the decoded data is too short for it.
    let huge = parse_object_stream(&object_stream(1, i64::MAX, b"1 0 null".to_vec()));
    assert!(huge.is_err());
}

#[test]
fn test_parse_object_stream_not_stream() {
    let obj = Object::Integer(42);
    let result = parse_object_stream(&obj);
    assert!(result.is_err());
}

#[test]
fn test_parse_object_stream_missing_type() {
    let mut dict = HashMap::new();
    dict.insert("N".to_string(), Object::Integer(1));
    dict.insert("First".to_string(), Object::Integer(5));

    let stream = Object::Stream {
        dict,
        data: Bytes::from(b"1 0 42".to_vec()),
    };

    // Should still work - Type is optional if we trust the caller
    let result = parse_object_stream(&stream);
    assert!(result.is_ok());
}

#[test]
fn test_parse_object_stream_missing_n() {
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("ObjStm".to_string()));
    dict.insert("First".to_string(), Object::Integer(5));

    let stream = Object::Stream {
        dict,
        data: Bytes::from(b"1 0 42".to_vec()),
    };

    let result = parse_object_stream(&stream);
    assert!(result.is_err());
}

#[test]
fn test_parse_object_stream_missing_first() {
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("ObjStm".to_string()));
    dict.insert("N".to_string(), Object::Integer(1));

    let stream = Object::Stream {
        dict,
        data: Bytes::from(b"1 0 42".to_vec()),
    };

    let result = parse_object_stream(&stream);
    assert!(result.is_err());
}

#[test]
fn test_parse_object_stream_invalid_n() {
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("ObjStm".to_string()));
    dict.insert("N".to_string(), Object::Integer(-1));
    dict.insert("First".to_string(), Object::Integer(5));

    let stream = Object::Stream {
        dict,
        data: Bytes::from(b"1 0 42".to_vec()),
    };

    let result = parse_object_stream(&stream);
    assert!(result.is_err());
}

#[test]
fn test_parse_object_stream_data_too_short() {
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("ObjStm".to_string()));
    dict.insert("N".to_string(), Object::Integer(1));
    dict.insert("First".to_string(), Object::Integer(100)); // Too large

    let stream = Object::Stream {
        dict,
        data: Bytes::from(b"1 0 42".to_vec()),
    };

    let result = parse_object_stream(&stream);
    assert!(result.is_err());
}

/// A file whose page content names the object stream 5; the stream's `/N` and `/First` are
/// as given, and object 6 is `number`.
fn file_with_object_stream(n: &str, first: &str, number: &str, table: bool) -> Vec<u8> {
    let packed = "4 0 << /Type /Page /Parent 2 0 R /MediaBox [0 0 7 9] >>";
    let bodies = [
        (1, "<< /Type /Catalog /Pages 2 0 R >>".to_string()),
        (2, "<< /Type /Pages /Kids [4 0 R] /Count 1 >>".to_string()),
        (
            5,
            format!(
                "<< /Type /ObjStm /N {n} /First {first} /Length {} >>\nstream\n{packed}\nendstream",
                packed.len()
            ),
        ),
        (6, number.to_string()),
    ];
    let mut out = b"%PDF-1.5\n".to_vec();
    let mut rows = [[0u8; 4]; 8];
    let row_of = |offset: usize| {
        let [high, low] = u16::try_from(offset).expect("a small file").to_be_bytes();
        [1, high, low, 0]
    };
    for (id, body) in bodies {
        rows[id] = row_of(out.len());
        out.extend(format!("{id} 0 obj\n{body}\nendobj\n").bytes());
    }
    if !table {
        out.extend(b"trailer\n<< /Root 1 0 R >>\nstartxref\n0\n%%EOF");
        return out;
    }
    let start = out.len();
    rows[4] = [2, 0, 5, 0];
    rows[7] = row_of(start);
    let head = "7 0 obj\n<< /Type /XRef /Size 8 /Root 1 0 R /W [1 2 1] /Length 32 >>\nstream\n";
    out.extend(head.bytes());
    out.extend(rows.concat());
    out.extend(format!("\nendstream\nendobj\nstartxref\n{start}\n%%EOF").bytes());
    out
}

/// Any value may be an object of its own (§7.3.10), the numbers of an object stream too.
#[test]
fn test_an_object_stream_may_state_its_numbers_by_reference() {
    let boxes = |n: &str, first: &str, number: &str, table: bool| {
        let file = file_with_object_stream(n, first, number, table);
        let doc = crate::document::PdfDocument::from_bytes(file).expect("opened");
        doc.get_page_media_box(0).ok()
    };
    let page = Some((0.0, 0.0, 7.0, 9.0));
    for table in [true, false] {
        assert_eq!(boxes("1", "4", "null", table), page, "{table}");
        assert_eq!(boxes("6 0 R", "4", "1", table), page, "{table}");
        assert_eq!(boxes("1", "6 0 R", "4", table), page, "{table}");
        // A number that the stream itself holds, or that refers to itself, is none.
        assert_eq!(boxes("4 0 R", "4", "1", table), None, "{table}");
        assert_eq!(boxes("6 0 R", "4", "6 0 R", table), None, "{table}");
    }
}

/// An object stream that cannot be decoded is decoded once, however often its objects are
/// asked for.
#[test]
fn test_an_object_stream_that_cannot_be_decoded_is_tried_once() {
    let mut file = file_with_object_stream("1", "4", "null", true);
    let entry = b"/Type /ObjStm";
    let at = file.windows(entry.len()).position(|bytes| bytes == entry);
    let at = at.expect("the stream");
    // As long as what it replaces, so that each object stays where it is.
    file[at..at + entry.len()].copy_from_slice(b"/Filter /Nope");
    let doc = crate::document::PdfDocument::from_bytes(file).expect("opened");
    let member = crate::object::ObjectRef::new(4, 0);
    let why = || {
        let loaded = doc.load_compressed_object(member, 5, 0);
        loaded.map(|_| ()).map_err(|e| e.to_string())
    };
    why().expect_err("cannot be decoded");
    assert_eq!(why(), Err("Invalid PDF: object stream 5 cannot be read".to_string()));
}
