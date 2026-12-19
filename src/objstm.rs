//! Object stream parsing (PDF 1.5+).
//!
//! Object streams (/Type /ObjStm) allow multiple objects to be compressed together
//! in a single stream for better compression ratios. This module handles parsing
//! these streams and extracting individual objects.
//!
//! # Format
//!
//! An object stream has this structure:
//! ```text
//! N 0 obj
//! << /Type /ObjStm
//!    /N 5              % Number of objects in stream
//!    /First 30         % Byte offset to first object's data
//!    /Filter /FlateDecode
//! >>
//! stream
//! 10 0 11 15 12 28 13 42 14 55    % Pairs: (obj_num, offset)
//! <dict>                           % Object 10 at offset 0
//! <array>                          % Object 11 at offset 15
//! ...
//! endstream
//! endobj
//! ```
//!
//! The first part contains N pairs of integers (object number, byte offset relative
//! to /First). The second part contains the actual object data.

// Values read from the file enter here: a cast that truncates, wraps or drops
// a sign turns an out-of-range value into a plausible wrong one.
#![deny(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
use crate::error::{Error, Result};
use crate::object::Object;
use crate::parser::parse_object;
use std::collections::HashMap;

/// Parse an object stream and extract all objects.
///
/// This is a convenience method that calls `parse_object_stream_with_decryption`
/// with no encryption parameters.
///
/// # Arguments
///
/// * `stream_obj` - The object stream object (must be a Stream with /Type /ObjStm)
///
/// # Returns
///
/// A HashMap mapping object numbers to their parsed objects.
///
/// # Example
///
/// ```ignore
/// use pdf_oxide::objstm::parse_object_stream;
/// use pdf_oxide::object::Object;
///
/// // Assuming we have loaded an object stream
/// let objects = parse_object_stream(&stream_obj)?;
/// let obj_10 = objects.get(&10).unwrap();
/// # Ok::<(), pdf_oxide::error::Error>(())
/// ```
pub fn parse_object_stream(stream_obj: &Object) -> Result<HashMap<u32, Object>> {
    parse_object_stream_with_decryption(stream_obj, None, 0, 0)
}

/// Parse an object stream with optional decryption.
///
/// PDF Spec: Object streams (PDF 1.5+) can be encrypted like any other stream.
/// The encryption must be applied before decompression.
///
/// # Arguments
///
/// * `stream_obj` - The object stream object (must be a Stream with /Type /ObjStm)
/// * `decryption_fn` - Optional decryption function (from EncryptionHandler)
/// * `obj_num` - Object number (for encryption key derivation)
/// * `gen_num` - Generation number (for encryption key derivation)
///
/// # Returns
///
/// A HashMap mapping object numbers to their parsed objects.
///
/// # Errors
///
/// Returns an error if:
/// - The object is not a stream
/// - The stream is not a valid object stream (/Type /ObjStm)
/// - Required dictionary entries (/N, /First) are missing
/// - Stream decoding/decryption fails
/// - Object parsing fails
pub fn parse_object_stream_with_decryption(
    stream_obj: &Object,
    decryption_fn: Option<&dyn Fn(&[u8]) -> Result<Vec<u8>>>,
    obj_num: u32,
    gen_num: u32,
) -> Result<HashMap<u32, Object>> {
    Ok(decode_object_stream(stream_obj, decryption_fn, obj_num, gen_num)?.parse_all())
}

/// An object stream decoded and its pairs read, ready to parse every object
/// it holds ([`Self::parse_all`]) or one of them ([`Self::parse_member`]).
#[derive(Debug)]
pub(crate) struct DecodedObjectStream {
    /// The decoded stream data.
    data: Vec<u8>,
    /// Where the objects begin (`/First`).
    first: usize,
    /// The pairs that are read, in the stream's order: object number and the
    /// span of its bytes from `first`. A pair whose offset is past the data
    /// or was named by an earlier pair is left out.
    spans: Vec<(u32, usize, usize)>,
    /// For each object number, its positions in `spans`, in order.
    by_number: HashMap<u32, Vec<usize>>,
}

/// Decode an object stream and read its pairs section (ISO 32000-1 §7.5.7).
pub(crate) fn decode_object_stream(
    stream_obj: &Object,
    decryption_fn: Option<&dyn Fn(&[u8]) -> Result<Vec<u8>>>,
    obj_num: u32,
    gen_num: u32,
) -> Result<DecodedObjectStream> {
    // Extract stream dictionary and data
    let dict = match stream_obj {
        Object::Stream { dict, .. } => dict,
        _ => return Err(Error::InvalidPdf("object stream is not a Stream object".to_string())),
    };

    // Verify this is an object stream
    if let Some(type_obj) = dict.get("Type") {
        if let Some(type_name) = type_obj.as_name() {
            if type_name != "ObjStm" {
                return Err(Error::InvalidPdf(format!(
                    "expected /Type /ObjStm, got /Type /{}",
                    type_name
                )));
            }
        }
    }

    // Get required parameters
    let n = dict
        .get("N")
        .and_then(|o| o.as_integer())
        .ok_or_else(|| Error::InvalidPdf("object stream missing /N entry".to_string()))?;

    let first = dict
        .get("First")
        .and_then(|o| o.as_integer())
        .ok_or_else(|| Error::InvalidPdf("object stream missing /First entry".to_string()))?;

    // Validate parameters. /N is bounded by the input, not by a number real
    // files can exceed (Annex C has a reader accommodate 8,388,607 objects):
    // each of its pairs of integers takes at least four bytes ("1 2 ")
    // within the /First bytes before the objects, the last one three.
    if n < 0 || (first >= 0 && n > first.saturating_add(1) / 4) {
        return Err(Error::InvalidPdf(format!(
            "invalid object stream /N value: {n} pairs cannot fit in /First {first} bytes"
        )));
    }

    // /First is checked against the decoded data below; only its sign here.
    if first < 0 {
        return Err(Error::InvalidPdf(format!("invalid object stream /First value: {}", first)));
    }

    // Both were range-checked just above.
    let n = usize::try_from(n)
        .map_err(|_| Error::InvalidPdf(format!("invalid object stream /N value: {n}")))?;
    let first = usize::try_from(first)
        .map_err(|_| Error::InvalidPdf(format!("invalid object stream /First value: {first}")))?;

    // Decode the stream data (with decryption if provided)
    let decoded_data =
        stream_obj.decode_stream_data_with_decryption(decryption_fn, obj_num, gen_num)?;

    // Validate decoded data size
    if decoded_data.len() < first {
        return Err(Error::InvalidPdf(format!(
            "object stream data too short: {} bytes, expected at least {}",
            decoded_data.len(),
            first
        )));
    }

    // Parse the pairs section (before /First)
    let pairs_data = &decoded_data[..first];
    let pairs = parse_object_number_pairs(pairs_data, n)?;

    let objects_len = decoded_data.len() - first;
    // §7.5.7: "the offsets shall be in increasing order", so an object's bytes
    // end where the next object's begin. Each is parsed from its own span,
    // not to the end of the stream, and an offset a pair has already named is
    // refused: parsing it again for every pair that repeats it multiplied the
    // work by the number of pairs.
    let mut starts: Vec<usize> = pairs.iter().map(|&(_, off)| off).collect();
    starts.sort_unstable();
    starts.dedup();
    let mut seen = std::collections::HashSet::new();
    let mut spans = Vec::with_capacity(pairs.len());
    let mut by_number: HashMap<u32, Vec<usize>> = HashMap::new();
    for (obj_num, offset_in_data) in pairs {
        // The offset is relative to the start of the objects section.
        if offset_in_data >= objects_len {
            log::warn!(
                "Object {obj_num} offset {offset_in_data} is beyond stream data length {objects_len}"
            );
            continue;
        }
        if !seen.insert(offset_in_data) {
            log::warn!(
                "Object {obj_num} names offset {offset_in_data} in its object stream, which an \
                 earlier object already occupies; it is not read"
            );
            continue;
        }
        let end = starts
            .get(starts.partition_point(|&s| s <= offset_in_data))
            .copied()
            .unwrap_or(objects_len)
            .min(objects_len);
        by_number.entry(obj_num).or_default().push(spans.len());
        spans.push((obj_num, offset_in_data, end));
    }
    Ok(DecodedObjectStream {
        data: decoded_data,
        first,
        spans,
        by_number,
    })
}

impl DecodedObjectStream {
    /// The bytes the decoded stream holds.
    pub(crate) fn len(&self) -> usize {
        self.data.len()
    }

    /// The heap the decoded stream and its member index hold.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.data.capacity()
            + self.spans.capacity() * std::mem::size_of::<(u32, usize, usize)>()
            + self.by_number.len() * (std::mem::size_of::<(u32, Vec<usize>)>() + 16)
    }

    /// Every object the stream holds, by number: a number read twice keeps
    /// the later of its objects that parses.
    pub(crate) fn parse_all(&self) -> HashMap<u32, Object> {
        let mut result = HashMap::new();
        for &(obj_num, start, end) in &self.spans {
            if let Some(obj) = self.parse_span(obj_num, start, end) {
                result.insert(obj_num, obj);
            }
        }
        result
    }

    /// The object numbered `target`, as [`Self::parse_all`] gives it: the
    /// last of its pairs that parses. Only that object's bytes are parsed.
    pub(crate) fn parse_member(&self, target: u32) -> Option<Object> {
        let positions = self.by_number.get(&target)?;
        positions.iter().rev().find_map(|&i| {
            let (obj_num, start, end) = self.spans[i];
            self.parse_span(obj_num, start, end)
        })
    }

    fn parse_span(&self, obj_num: u32, start: usize, end: usize) -> Option<Object> {
        let obj_data = &self.data[self.first + start..self.first + end];
        match parse_object(obj_data) {
            Ok((_remaining, obj)) => Some(obj),
            Err(e) => {
                log::warn!("Failed to parse object {obj_num} from stream at offset {start}: {e:?}");
                None
            },
        }
    }
}

/// Parse the pairs section of an object stream.
///
/// The pairs section contains N pairs of integers: (object_number, offset).
/// The offset is relative to the start of the objects data section.
///
/// # Arguments
///
/// * `data` - The pairs section data (before /First offset)
/// * `count` - Expected number of pairs (from /N)
///
/// # Returns
///
/// A vector of (object_number, offset) tuples.
fn parse_object_number_pairs(data: &[u8], count: usize) -> Result<Vec<(u32, usize)>> {
    let mut pairs = Vec::with_capacity(count);
    let mut remaining = data;

    for i in 0..count {
        // Skip whitespace
        remaining = skip_whitespace(remaining);

        // Parse object number
        let (rest, obj_num_str) =
            read_integer_string(remaining).ok_or_else(|| Error::ParseError {
                offset: 0,
                reason: format!("failed to parse object number for pair {}", i),
            })?;

        let obj_num: u32 = obj_num_str.parse().map_err(|_| Error::ParseError {
            offset: 0,
            reason: format!("invalid object number: {}", obj_num_str),
        })?;

        remaining = skip_whitespace(rest);

        // Parse offset
        let (rest, offset_str) =
            read_integer_string(remaining).ok_or_else(|| Error::ParseError {
                offset: 0,
                reason: format!("failed to parse offset for pair {}", i),
            })?;

        let offset: usize = offset_str.parse().map_err(|_| Error::ParseError {
            offset: 0,
            reason: format!("invalid offset: {}", offset_str),
        })?;

        pairs.push((obj_num, offset));
        remaining = rest;
    }

    Ok(pairs)
}

/// Skip PDF whitespace characters.
///
/// PDF whitespace: null (0), tab (9), LF (10), FF (12), CR (13), space (32)
fn skip_whitespace(data: &[u8]) -> &[u8] {
    let mut i = 0;
    while i < data.len() {
        match data[i] {
            0 | 9 | 10 | 12 | 13 | 32 => i += 1,
            _ => break,
        }
    }
    &data[i..]
}

/// Read an integer string from the input.
///
/// Reads consecutive digit characters (with optional leading sign).
/// Returns the remaining input and the integer string.
fn read_integer_string(data: &[u8]) -> Option<(&[u8], String)> {
    if data.is_empty() {
        return None;
    }

    let mut i = 0;

    // Optional sign
    if data[i] == b'+' || data[i] == b'-' {
        i += 1;
    }

    // Must have at least one digit
    let start = i;
    while i < data.len() && data[i].is_ascii_digit() {
        i += 1;
    }

    if i == start {
        return None; // No digits found
    }

    let int_str = String::from_utf8_lossy(&data[..i]).to_string();
    Some((&data[i..], int_str))
}

#[cfg(test)]
mod tests {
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
                    decoded.parse_member(num),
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
}
