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
use crate::object::{Object, ObjectRef};
use crate::parser::parse_object;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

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
    /// For each of the `spans`, the place of its pair in the stream: the index that the
    /// cross-reference entry of the object gives (§7.5.8.3, Table 18).
    indices: Vec<usize>,
}

/// `stream` with its `/N` and `/First` in place where they are written as references,
/// which any value may be (§7.3.10). `number` reads one; what it cannot read is left.
pub(crate) fn with_numbers_in_place(
    stream: &Object,
    mut number: impl FnMut(ObjectRef) -> Option<i64>,
) -> Cow<'_, Object> {
    let mut stream = Cow::Borrowed(stream);
    for key in ["N", "First"] {
        let stated = stream.as_dict().and_then(|dict| dict.get(key));
        let Some(value) = stated.and_then(Object::as_reference).and_then(&mut number) else {
            continue;
        };
        if let Object::Stream { dict, .. } = stream.to_mut() {
            dict.insert(key.to_string(), Object::Integer(value));
        }
    }
    stream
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
    let mut indices = Vec::with_capacity(pairs.len());
    for (index, (obj_num, offset_in_data)) in pairs.into_iter().enumerate() {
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
        indices.push(index);
        spans.push((obj_num, offset_in_data, end));
    }
    Ok(DecodedObjectStream {
        data: decoded_data,
        first,
        spans,
        by_number,
        indices,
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
            + self.indices.capacity() * std::mem::size_of::<usize>()
            + self.by_number.len() * (std::mem::size_of::<(u32, Vec<usize>)>() + 16)
    }

    /// Whether some object of the stream can be read.
    pub(crate) fn holds_an_object(&self) -> bool {
        self.spans
            .iter()
            .any(|&(obj_num, start, end)| self.parse_span(obj_num, start, end).is_some())
    }

    /// Every object the stream holds, by number, each as [`Self::parse_member`] gives it
    /// with the index that `index_of` has for its number; and the numbers of those that an
    /// entry of a dictionary was left out of, as it could not be read.
    pub(crate) fn parse_all_by(
        &self,
        index_of: impl Fn(u32) -> Option<u16>,
    ) -> (HashMap<u32, Object>, HashSet<u32>) {
        let mut partly_read = HashSet::new();
        let numbers = self.by_number.keys().copied();
        let objects = numbers.filter_map(|number| {
            let (object, is_partly_read) = crate::parser::noting_dropped_entries(|| {
                self.parse_member(number, index_of(number))
            });
            if is_partly_read {
                partly_read.insert(number);
            }
            Some((number, object?))
        });
        (objects.collect(), partly_read)
    }

    /// Every object the stream holds, by number: a number read twice keeps
    /// the later of its objects that parses.
    pub(crate) fn parse_all(&self) -> HashMap<u32, Object> {
        self.parse_all_by(|_| None).0
    }

    /// The object numbered `target`. Where several pairs have that number, it is the one
    /// at `index`, which the cross-reference entry names, or else the last that parses.
    /// Only the bytes of such an object are parsed.
    pub(crate) fn parse_member(&self, target: u32, index: Option<u16>) -> Option<Object> {
        let positions = self.by_number.get(&target)?;
        let named = index.map(usize::from);
        let named = positions
            .iter()
            .filter(|&&at| Some(self.indices[at]) == named);
        named.chain(positions.iter().rev()).find_map(|&at| {
            let (obj_num, start, end) = self.spans[at];
            self.parse_span(obj_num, start, end)
        })
    }

    fn parse_span(&self, obj_num: u32, start: usize, end: usize) -> Option<Object> {
        let obj_data = &self.data[self.first + start..self.first + end];
        match parse_object(obj_data) {
            Ok((_remaining, obj)) => Some(obj),
            Err(e) => {
                let why = crate::parser::describe_nom_error(&e);
                log::warn!("Failed to parse object {obj_num} from stream at offset {start}: {why}");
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
#[path = "_tests/objstm__tests.rs"]
mod tests;
