//! PDF object serialization.
//!
//! Serializes PDF objects to their byte representation according to
//! PDF specification ISO 32000-1:2008.

use crate::encryption::EncryptionWriteHandler;
use crate::object::{Object, ObjectRef};
use std::collections::HashMap;
use std::io::Write;

/// Serializer for PDF objects.
///
/// Converts PDF Object types to their byte representation following
/// the PDF specification syntax rules.
#[derive(Debug, Clone, Default)]
pub struct ObjectSerializer {
    /// Whether to use compact formatting (minimal whitespace)
    compact: bool,
    /// Current indentation level for pretty printing
    #[allow(dead_code)]
    indent_level: usize,
}

impl ObjectSerializer {
    /// Create a new object serializer with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a compact serializer (minimal whitespace).
    pub fn compact() -> Self {
        Self {
            compact: true,
            indent_level: 0,
        }
    }

    /// Serialize an object to bytes.
    ///
    /// Fails, rather than writing a wrong number, when the object holds a real
    /// that is not valid PDF syntax (NaN, infinity, beyond the real range);
    /// a parsed file can contain such a value.
    pub fn try_serialize(&self, obj: &Object) -> std::io::Result<Vec<u8>> {
        let mut buf = Vec::new();
        self.write_object(&mut buf, obj)?;
        Ok(buf)
    }

    /// Serialize an object to a string (for debugging).
    pub fn serialize_to_string(&self, obj: &Object) -> std::io::Result<String> {
        Ok(String::from_utf8_lossy(&self.try_serialize(obj)?).to_string())
    }

    /// Serialize an indirect object definition.
    ///
    /// Format: `{id} {gen} obj\n{object}\nendobj\n`
    ///
    /// Fails like [`try_serialize`](Self::try_serialize) on an unwritable real.
    pub fn try_serialize_indirect(
        &self,
        id: u32,
        gen: u16,
        obj: &Object,
    ) -> std::io::Result<Vec<u8>> {
        let mut buf = Vec::new();
        writeln!(buf, "{} {} obj", id, gen)?;
        self.write_object(&mut buf, obj)?;
        write!(buf, "\nendobj\n")?;
        Ok(buf)
    }

    /// Serialize an indirect object with encryption.
    ///
    /// Format: `{id} {gen} obj\n{encrypted_object}\nendobj\n`
    ///
    /// Strings and stream data within the object are encrypted using
    /// the provided encryption handler.
    pub fn serialize_indirect_encrypted(
        &self,
        id: u32,
        gen: u16,
        obj: &Object,
        handler: &EncryptionWriteHandler,
    ) -> crate::Result<Vec<u8>> {
        let mut buf = Vec::new();
        writeln!(buf, "{} {} obj", id, gen)?;
        // An object that cannot be encrypted is an error, never plaintext.
        self.write_object_encrypted(&mut buf, obj, id, gen, handler)?;
        write!(buf, "\nendobj\n")?;
        Ok(buf)
    }

    /// Write an encrypted object to a buffer.
    fn write_object_encrypted<W: Write>(
        &self,
        w: &mut W,
        obj: &Object,
        obj_num: u32,
        gen_num: u16,
        handler: &EncryptionWriteHandler,
    ) -> std::io::Result<()> {
        match obj {
            Object::Null => write!(w, "null"),
            Object::Boolean(b) => write!(w, "{}", if *b { "true" } else { "false" }),
            Object::Integer(i) => write!(w, "{}", i),
            Object::Real(r) => self.write_real(w, *r),
            Object::String(s) => {
                // Encrypt the string
                let encrypted = handler
                    .encrypt_string(s, obj_num, gen_num)
                    .map_err(std::io::Error::other)?;
                self.write_string(w, &encrypted)
            },
            Object::Name(n) => self.write_name(w, n),
            Object::Array(arr) => self.write_array_encrypted(w, arr, obj_num, gen_num, handler),
            Object::Dictionary(dict) => {
                self.write_dictionary_encrypted(w, dict, obj_num, gen_num, handler)
            },
            Object::Stream { dict, data } => {
                self.write_stream_encrypted(w, dict, data, obj_num, gen_num, handler)
            },
            Object::Reference(r) => write!(w, "{} {} R", r.id, r.gen),
        }
    }

    /// Write an encrypted array.
    fn write_array_encrypted<W: Write>(
        &self,
        w: &mut W,
        arr: &[Object],
        obj_num: u32,
        gen_num: u16,
        handler: &EncryptionWriteHandler,
    ) -> std::io::Result<()> {
        write!(w, "[")?;
        for (i, obj) in arr.iter().enumerate() {
            if i > 0 {
                write!(w, " ")?;
            }
            self.write_object_encrypted(w, obj, obj_num, gen_num, handler)?;
        }
        write!(w, "]")
    }

    /// Write an encrypted dictionary.
    fn write_dictionary_encrypted<W: Write>(
        &self,
        w: &mut W,
        dict: &HashMap<String, Object>,
        obj_num: u32,
        gen_num: u16,
        handler: &EncryptionWriteHandler,
    ) -> std::io::Result<()> {
        write!(w, "<<")?;

        // Sort keys for deterministic output
        let mut keys: Vec<_> = dict.keys().collect();
        keys.sort();

        for key in keys {
            if let Some(value) = dict.get(key) {
                if !self.compact {
                    write!(w, "\n  ")?;
                }
                self.write_name(w, key)?;
                write!(w, " ")?;
                self.write_object_encrypted(w, value, obj_num, gen_num, handler)?;
            }
        }

        if !self.compact && !dict.is_empty() {
            writeln!(w)?;
        }
        write!(w, ">>")
    }

    /// Write an encrypted stream.
    fn write_stream_encrypted<W: Write>(
        &self,
        w: &mut W,
        dict: &HashMap<String, Object>,
        data: &[u8],
        obj_num: u32,
        gen_num: u16,
        handler: &EncryptionWriteHandler,
    ) -> std::io::Result<()> {
        // Encrypt the stream data
        let encrypted_data = handler
            .encrypt_stream(data, obj_num, gen_num)
            .map_err(std::io::Error::other)?;

        // Update dictionary with encrypted length
        let mut dict_with_length = dict.clone();
        dict_with_length.insert("Length".to_string(), Object::Integer(encrypted_data.len() as i64));

        // Write dictionary (with encrypted strings inside)
        self.write_dictionary_encrypted(w, &dict_with_length, obj_num, gen_num, handler)?;
        write!(w, "\nstream\n")?;
        w.write_all(&encrypted_data)?;
        write!(w, "\nendstream")
    }

    /// Write an object to a buffer.
    fn write_object<W: Write>(&self, w: &mut W, obj: &Object) -> std::io::Result<()> {
        match obj {
            Object::Null => write!(w, "null"),
            Object::Boolean(b) => write!(w, "{}", if *b { "true" } else { "false" }),
            Object::Integer(i) => write!(w, "{}", i),
            Object::Real(r) => self.write_real(w, *r),
            Object::String(s) => self.write_string(w, s),
            Object::Name(n) => self.write_name(w, n),
            Object::Array(arr) => self.write_array(w, arr),
            Object::Dictionary(dict) => self.write_dictionary(w, dict),
            Object::Stream { dict, data } => self.write_stream(w, dict, data),
            Object::Reference(r) => write!(w, "{} {} R", r.id, r.gen),
        }
    }

    /// Write a real number as a plain decimal.
    ///
    /// ISO 32000-1 §7.3.3 forbids exponential notation and sets no bound on
    /// how large a real may be written, so any finite value is spelled out in
    /// full digits (Annex C's limits describe what readers may support, not
    /// what a writer may emit, and a number a file already contains must
    /// survive a rewrite). Only NaN and infinity have no spelling, and are
    /// an error rather than a different number. Magnitudes below 1.175e-38
    /// (Table C.1) are zero.
    fn write_real<W: Write>(&self, w: &mut W, value: f64) -> std::io::Result<()> {
        const MIN_REAL: f64 = 1.175e-38;
        // Digits kept for ordinary values; smaller magnitudes get as many
        // decimals as it takes to keep six significant digits.
        const PLAIN_LIMIT: f64 = 1e-4;

        if !value.is_finite() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{value} is not representable as a PDF real number"),
            ));
        }
        let magnitude = value.abs();
        if magnitude < MIN_REAL {
            return write!(w, "0");
        }
        if value.fract() == 0.0 {
            // Table C.1: integers are limited to 32 bits; beyond that the
            // value is a real, which needs its decimal point. `Display` for
            // f64 never uses an exponent and prints the shortest digits that
            // round-trip, padded with zeros.
            return if magnitude <= f64::from(i32::MAX) {
                write!(w, "{}", value as i64)
            } else {
                write!(w, "{value}.0")
            };
        }
        // Up to 5 decimal places, trailing zeros removed, for coordinates.
        let formatted = if magnitude >= PLAIN_LIMIT {
            format!("{value:.5}")
        } else {
            let decimals = (5 - magnitude.log10().floor() as i32).max(5) as usize;
            format!("{value:.decimals$}")
        };
        let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
        write!(w, "{trimmed}")
    }

    /// Write a PDF string.
    ///
    /// Uses literal string syntax `(...)` with proper escaping,
    /// or hex string syntax `<...>` for binary data.
    fn write_string<W: Write>(&self, w: &mut W, data: &[u8]) -> std::io::Result<()> {
        // Check if data is printable ASCII
        let is_printable = data
            .iter()
            .all(|&b| b == b'\n' || b == b'\r' || b == b'\t' || (0x20..=0x7E).contains(&b));

        if is_printable {
            // Use literal string
            write!(w, "(")?;
            for &byte in data {
                match byte {
                    b'(' => write!(w, "\\(")?,
                    b')' => write!(w, "\\)")?,
                    b'\\' => write!(w, "\\\\")?,
                    b'\n' => write!(w, "\\n")?,
                    b'\r' => write!(w, "\\r")?,
                    b'\t' => write!(w, "\\t")?,
                    _ => w.write_all(&[byte])?,
                }
            }
            write!(w, ")")
        } else {
            // Use hex string
            write!(w, "<")?;
            for byte in data {
                write!(w, "{:02X}", byte)?;
            }
            write!(w, ">")
        }
    }

    /// Write a PDF name, escaped as [`crate::lexer::name_token`] escapes it.
    fn write_name<W: Write>(&self, w: &mut W, name: &str) -> std::io::Result<()> {
        w.write_all(crate::lexer::name_token(name).as_bytes())
    }

    /// Write a PDF array.
    fn write_array<W: Write>(&self, w: &mut W, arr: &[Object]) -> std::io::Result<()> {
        write!(w, "[")?;
        for (i, obj) in arr.iter().enumerate() {
            if i > 0 {
                write!(w, " ")?;
            }
            self.write_object(w, obj)?;
        }
        write!(w, "]")
    }

    /// Write a PDF dictionary.
    fn write_dictionary<W: Write>(
        &self,
        w: &mut W,
        dict: &HashMap<String, Object>,
    ) -> std::io::Result<()> {
        write!(w, "<<")?;

        // Sort keys for deterministic output
        let mut keys: Vec<_> = dict.keys().collect();
        keys.sort();

        for key in keys {
            if let Some(value) = dict.get(key) {
                if !self.compact {
                    write!(w, "\n  ")?;
                }
                self.write_name(w, key)?;
                write!(w, " ")?;
                self.write_object(w, value)?;
            }
        }

        if !self.compact && !dict.is_empty() {
            writeln!(w)?;
        }
        write!(w, ">>")
    }

    /// Write a PDF stream.
    fn write_stream<W: Write>(
        &self,
        w: &mut W,
        dict: &HashMap<String, Object>,
        data: &[u8],
    ) -> std::io::Result<()> {
        // /Length is the number of bytes written between `stream` and
        // `endstream` (ISO 32000-1 §7.3.8.2), whatever the source dictionary
        // said: a stream recovered from a damaged file keeps its data, not a
        // length that no longer describes it.
        let mut dict_with_length = dict.clone();
        dict_with_length.insert("Length".to_string(), Object::Integer(data.len() as i64));

        self.write_dictionary(w, &dict_with_length)?;
        write!(w, "\nstream\n")?;
        w.write_all(data)?;
        write!(w, "\nendstream")
    }
}

/// Helper functions for building PDF objects.
impl ObjectSerializer {
    /// Create a Name object.
    pub fn name(s: &str) -> Object {
        Object::Name(s.to_string())
    }

    /// Create a String object from a Rust string.
    ///
    /// Encodes using PDFDocEncoding (U+0000–U+00FF) or UTF-16BE with BOM
    /// (characters above U+00FF) per ISO 32000-1:2008 §7.9.2.2 (text string type).
    pub fn string(s: &str) -> Object {
        Object::text_string(s)
    }

    /// Create an Integer object.
    pub fn integer(i: i64) -> Object {
        Object::Integer(i)
    }

    /// Create a Real object.
    pub fn real(r: f64) -> Object {
        Object::Real(r)
    }

    /// Create a Boolean object.
    pub fn boolean(b: bool) -> Object {
        Object::Boolean(b)
    }

    /// Create an Array object.
    pub fn array(items: Vec<Object>) -> Object {
        Object::Array(items)
    }

    /// Create a Dictionary object.
    pub fn dict(entries: Vec<(&str, Object)>) -> Object {
        let map: HashMap<String, Object> = entries
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        Object::Dictionary(map)
    }

    /// Create a Reference object.
    pub fn reference(id: u32, gen: u16) -> Object {
        Object::Reference(ObjectRef::new(id, gen))
    }

    /// Create a rectangle array [x, y, width, height] -> [llx, lly, urx, ury].
    pub fn rect(x: f64, y: f64, width: f64, height: f64) -> Object {
        Object::Array(vec![
            Object::Real(x),
            Object::Real(y),
            Object::Real(x + width),
            Object::Real(y + height),
        ])
    }
}

/// Hoist inline appearance streams out of an annotation dictionary into
/// indirect objects, as the PDF spec requires.
///
/// An annotation's `/AP` appearance can carry stream objects under `/N`,
/// `/D` and `/R` (each either a single stream or a sub-dictionary of named
/// appearance states). Some builders construct these as a direct
/// [`Object::Stream`] nested inside the dictionary — which serializes to an
/// illegal inline `<< … >> stream … endstream` *inside* the annotation dict.
/// A stream **must** be an indirect object (ISO 32000-1 §7.3.8), so this
/// replaces every nested stream with an [`Object::Reference`] to a freshly
/// allocated id (drawn from `next_id`, which is advanced) and returns the
/// `(id, stream)` pairs for the caller to write as separate indirect objects.
///
/// Returns an empty vector when there is nothing to hoist, so it is safe to
/// call on every annotation dictionary unconditionally.
pub(crate) fn hoist_appearance_streams(
    annot_dict: &mut HashMap<String, Object>,
    next_id: &mut u32,
) -> Vec<(u32, Object)> {
    let mut extracted = Vec::new();
    let mut hoist = |slot: &mut Object, out: &mut Vec<(u32, Object)>| {
        if matches!(slot, Object::Stream { .. }) {
            let id = *next_id;
            *next_id += 1;
            let stream = std::mem::replace(slot, Object::Reference(ObjectRef::new(id, 0)));
            out.push((id, stream));
        }
    };

    if let Some(Object::Dictionary(ap)) = annot_dict.get_mut("AP") {
        for key in ["N", "D", "R"] {
            match ap.get_mut(key) {
                Some(slot @ Object::Stream { .. }) => hoist(slot, &mut extracted),
                // A sub-dictionary of named appearance states (e.g. a
                // checkbox's `/On` and `/Off`); hoist each state's stream.
                // States go in name order: each takes the next object id,
                // and in the dictionary's hash order two writes of one
                // document numbered them differently (§7.3.7).
                Some(Object::Dictionary(states)) => {
                    let mut named: Vec<(&String, &mut Object)> = states.iter_mut().collect();
                    named.sort_unstable_by(|a, b| a.0.cmp(b.0));
                    for (_, state) in named {
                        hoist(state, &mut extracted);
                    }
                },
                _ => {},
            }
        }
    }

    extracted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_serialize_null() {
        let s = ObjectSerializer::new();
        assert_eq!(s.serialize_to_string(&Object::Null).unwrap(), "null");
    }

    fn stream(tag: &str) -> Object {
        let mut d = HashMap::new();
        d.insert("Subtype".to_string(), Object::Name("Form".to_string()));
        Object::Stream {
            dict: d,
            data: bytes::Bytes::from(tag.to_string()),
        }
    }

    #[test]
    fn test_hoist_appearance_stream_replaces_inline_n_with_reference() {
        // An annotation whose `/AP /N` is an inline stream must come back with
        // `/N` rewritten to an indirect reference and the stream returned for
        // separate writing -- a stream is illegal as a direct dict value.
        let mut ap = HashMap::new();
        ap.insert("N".to_string(), stream("appearance"));
        let mut annot = HashMap::new();
        annot.insert("Subtype".to_string(), Object::Name("Watermark".to_string()));
        annot.insert("AP".to_string(), Object::Dictionary(ap));

        let mut next_id = 42;
        let hoisted = hoist_appearance_streams(&mut annot, &mut next_id);

        assert_eq!(next_id, 43, "one id consumed");
        assert_eq!(hoisted.len(), 1);
        assert_eq!(hoisted[0].0, 42);
        assert!(matches!(hoisted[0].1, Object::Stream { .. }));

        let Object::Dictionary(ap) = &annot["AP"] else {
            panic!("AP not a dict")
        };
        assert_eq!(ap["N"], Object::Reference(ObjectRef::new(42, 0)));

        // And it must serialize as an indirect ref, never as an inline stream.
        let rendered = ObjectSerializer::new()
            .serialize_to_string(&annot["AP"])
            .unwrap();
        assert!(rendered.contains("42 0 R"), "got: {rendered}");
        assert!(!rendered.contains("stream"), "inline stream leaked: {rendered}");
    }

    #[test]
    fn test_hoist_appearance_handles_named_state_substreams() {
        // `/N` may be a dict of named states (e.g. checkbox /On, /Off); each
        // state's stream must be hoisted independently.
        let mut states = HashMap::new();
        states.insert("On".to_string(), stream("on"));
        states.insert("Off".to_string(), stream("off"));
        let mut ap = HashMap::new();
        ap.insert("N".to_string(), Object::Dictionary(states));
        let mut annot = HashMap::new();
        annot.insert("AP".to_string(), Object::Dictionary(ap));

        let mut next_id = 100;
        let hoisted = hoist_appearance_streams(&mut annot, &mut next_id);

        assert_eq!(hoisted.len(), 2);
        assert_eq!(next_id, 102);
        let Object::Dictionary(ap) = &annot["AP"] else {
            panic!("AP not a dict")
        };
        let Object::Dictionary(states) = &ap["N"] else {
            panic!("N not a dict")
        };
        assert!(matches!(states["On"], Object::Reference(_)));
        assert!(matches!(states["Off"], Object::Reference(_)));
    }

    /// Each named appearance state gets the same object id on every run.
    /// The states were hoisted in their dictionary's hash order, so which of
    /// a checkbox's `/On` and `/Off` streams took the first id changed
    /// between two writes of one document.
    #[test]
    fn test_hoisted_state_ids_are_the_same_every_run() {
        let ids = || {
            let mut states = HashMap::new();
            for name in ["On", "Off", "Mixed", "Yes", "No", "Neutral"] {
                states.insert(name.to_string(), stream(name));
            }
            let mut ap = HashMap::new();
            ap.insert("N".to_string(), Object::Dictionary(states));
            let mut annot = HashMap::new();
            annot.insert("AP".to_string(), Object::Dictionary(ap));
            let mut next_id = 100;
            hoist_appearance_streams(&mut annot, &mut next_id);
            let Object::Dictionary(ap) = &annot["AP"] else {
                panic!("AP not a dict")
            };
            let Object::Dictionary(states) = &ap["N"] else {
                panic!("N not a dict")
            };
            let mut by_name: Vec<(String, u32)> = states
                .iter()
                .map(|(k, v)| (k.clone(), v.as_reference().expect("hoisted").id))
                .collect();
            by_name.sort();
            by_name
        };
        let first = ids();
        for run in 1..24 {
            assert_eq!(ids(), first, "run {run} numbered the states differently");
        }
    }

    #[test]
    fn test_hoist_appearance_noop_without_streams() {
        // No `/AP`, or an `/AP` without streams, must consume no ids.
        let mut annot = HashMap::new();
        annot.insert("Subtype".to_string(), Object::Name("Link".to_string()));
        let mut next_id = 7;
        assert!(hoist_appearance_streams(&mut annot, &mut next_id).is_empty());
        assert_eq!(next_id, 7);
    }

    #[test]
    fn test_serialize_boolean() {
        let s = ObjectSerializer::new();
        assert_eq!(s.serialize_to_string(&Object::Boolean(true)).unwrap(), "true");
        assert_eq!(s.serialize_to_string(&Object::Boolean(false)).unwrap(), "false");
    }

    #[test]
    fn test_serialize_integer() {
        let s = ObjectSerializer::new();
        assert_eq!(s.serialize_to_string(&Object::Integer(42)).unwrap(), "42");
        assert_eq!(s.serialize_to_string(&Object::Integer(-123)).unwrap(), "-123");
    }

    #[test]
    fn test_serialize_real() {
        let s = ObjectSerializer::new();
        assert_eq!(s.serialize_to_string(&Object::Real(3.14258)).unwrap(), "3.14258");
        assert_eq!(s.serialize_to_string(&Object::Real(1.0)).unwrap(), "1");
        assert_eq!(s.serialize_to_string(&Object::Real(0.5)).unwrap(), "0.5");
    }

    #[test]
    fn test_real_beyond_the_float_range_is_written_in_full() {
        let s = ObjectSerializer::compact();
        assert_eq!(
            s.serialize_to_string(&Object::Real(1e39)).unwrap(),
            format!("1{}.0", "0".repeat(39))
        );
        assert!(!s
            .serialize_to_string(&Object::Real(-1e300))
            .unwrap()
            .contains('e'));
    }

    #[test]
    fn test_real_beyond_the_integer_range_is_written_as_a_real() {
        let s = ObjectSerializer::compact();
        assert_eq!(s.serialize_to_string(&Object::Real(2147483647.0)).unwrap(), "2147483647");
        assert_eq!(s.serialize_to_string(&Object::Real(1e12)).unwrap(), "1000000000000.0");
        assert_eq!(
            s.serialize_to_string(&Object::Real(-1e20)).unwrap(),
            "-100000000000000000000.0"
        );
    }

    #[test]
    fn test_small_reals_keep_their_significant_digits() {
        let s = ObjectSerializer::compact();
        assert_eq!(s.serialize_to_string(&Object::Real(1e-6)).unwrap(), "0.000001");
        assert_eq!(s.serialize_to_string(&Object::Real(-3e-7)).unwrap(), "-0.0000003");
        assert_eq!(s.serialize_to_string(&Object::Real(0.00012)).unwrap(), "0.00012");
        // Below the smallest magnitude Table C.1 allows, the value is zero.
        assert_eq!(s.serialize_to_string(&Object::Real(1e-39)).unwrap(), "0");
    }

    #[test]
    fn test_unwritable_reals_are_errors() {
        let s = ObjectSerializer::compact();
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(s.try_serialize(&Object::Real(v)).is_err(), "{v}");
            assert!(s
                .try_serialize_indirect(1, 0, &Object::Array(vec![Object::Real(v)]))
                .is_err());
        }
    }

    #[test]
    fn test_serialize_string() {
        let s = ObjectSerializer::new();
        assert_eq!(
            s.serialize_to_string(&Object::String(b"Hello".to_vec()))
                .unwrap(),
            "(Hello)"
        );
        assert_eq!(
            s.serialize_to_string(&Object::String(b"Test (parens)".to_vec()))
                .unwrap(),
            "(Test \\(parens\\))"
        );
    }

    #[test]
    fn test_serialize_hex_string() {
        let s = ObjectSerializer::new();
        // Binary data should use hex string
        assert_eq!(
            s.serialize_to_string(&Object::String(vec![0x00, 0xFF, 0x80]))
                .unwrap(),
            "<00FF80>"
        );
    }

    #[test]
    fn test_serialize_name() {
        let s = ObjectSerializer::new();
        assert_eq!(
            s.serialize_to_string(&Object::Name("Type".to_string()))
                .unwrap(),
            "/Type"
        );
        assert_eq!(
            s.serialize_to_string(&Object::Name("Font".to_string()))
                .unwrap(),
            "/Font"
        );
    }

    #[test]
    fn test_serialize_name_with_special_chars() {
        let s = ObjectSerializer::new();
        assert_eq!(
            s.serialize_to_string(&Object::Name("Name With Space".to_string()))
                .unwrap(),
            "/Name#20With#20Space"
        );
    }

    /// §7.3.5: every delimiter, and `#`, travels as `#xx` in a written name;
    /// a literal `(` or `)` ends the name and the rest of the dictionary is
    /// read as other objects.
    #[test]
    fn test_serialize_name_escapes_every_delimiter() {
        let s = ObjectSerializer::new();
        assert_eq!(
            s.serialize_to_string(&Object::Name("On (sign) <x> [y] {z} a/b 5% #1".to_string()))
                .unwrap(),
            "/On#20#28sign#29#20#3Cx#3E#20#5By#5D#20#7Bz#7D#20a#2Fb#205#25#20#231"
        );
    }

    #[test]
    fn test_serialize_array() {
        let s = ObjectSerializer::compact();
        let arr = Object::Array(vec![Object::Integer(1), Object::Integer(2), Object::Integer(3)]);
        assert_eq!(s.serialize_to_string(&arr).unwrap(), "[1 2 3]");
    }

    #[test]
    fn test_serialize_dictionary() {
        let s = ObjectSerializer::compact();
        let dict = ObjectSerializer::dict(vec![
            ("Type", ObjectSerializer::name("Page")),
            ("Count", ObjectSerializer::integer(1)),
        ]);
        let result = s.serialize_to_string(&dict).unwrap();
        assert!(result.starts_with("<<"));
        assert!(result.ends_with(">>"));
        assert!(result.contains("/Type /Page"));
        assert!(result.contains("/Count 1"));
    }

    #[test]
    fn test_serialize_reference() {
        let s = ObjectSerializer::new();
        let r = Object::Reference(ObjectRef::new(10, 0));
        assert_eq!(s.serialize_to_string(&r).unwrap(), "10 0 R");
    }

    #[test]
    fn test_serialize_indirect() {
        let s = ObjectSerializer::new();
        let bytes = s
            .try_serialize_indirect(1, 0, &Object::Integer(42))
            .unwrap();
        let str = String::from_utf8_lossy(&bytes);
        assert!(str.contains("1 0 obj"));
        assert!(str.contains("42"));
        assert!(str.contains("endobj"));
    }

    #[test]
    fn test_serialize_stream() {
        let s = ObjectSerializer::compact();
        let mut dict = HashMap::new();
        dict.insert("Filter".to_string(), Object::Name("FlateDecode".to_string()));

        let stream = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"stream data"),
        };

        let result = s.serialize_to_string(&stream).unwrap();
        assert!(result.contains("/Length 11"));
        assert!(result.contains("stream\n"));
        assert!(result.contains("stream data"));
        assert!(result.contains("\nendstream"));
    }

    #[test]
    fn test_a_stream_states_the_length_of_the_data_it_writes() {
        // A dictionary read from a damaged file can carry a /Length that
        // does not describe the data kept for it; the written stream states
        // the bytes it writes.
        let s = ObjectSerializer::compact();
        for stale in [
            Object::Integer(3),
            Object::Reference(crate::object::ObjectRef::new(9, 0)),
        ] {
            let mut dict = HashMap::new();
            dict.insert("Length".to_string(), stale);
            let stream = Object::Stream {
                dict,
                data: bytes::Bytes::from_static(b"stream data"),
            };
            let result = s.serialize_to_string(&stream).unwrap();
            assert!(result.contains("/Length 11"), "{result}");
            assert!(!result.contains("/Length 3") && !result.contains("9 0 R"), "{result}");
        }
    }

    #[test]
    fn test_rect_helper() {
        let rect = ObjectSerializer::rect(0.0, 0.0, 612.0, 792.0);
        let s = ObjectSerializer::compact();
        assert_eq!(s.serialize_to_string(&rect).unwrap(), "[0 0 612 792]");
    }
}
