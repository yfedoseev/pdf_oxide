//! PDF object types.

// Values read from the file enter here: a cast that truncates, wraps or drops
// a sign turns an out-of-range value into a plausible wrong one.
#![deny(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
use crate::error::{Error, Result};

/// PDF object representation.
#[derive(Debug, Clone, PartialEq)]
pub enum Object {
    /// Null object
    Null,
    /// Boolean value
    Boolean(bool),
    /// Integer value
    Integer(i64),
    /// Real (floating-point) value
    Real(f64),
    /// String (byte array)
    String(Vec<u8>),
    /// Name (starting with /)
    Name(String),
    /// Array of objects
    Array(Vec<Object>),
    /// Dictionary (key-value pairs)
    Dictionary(std::collections::HashMap<String, Object>),
    /// Stream (dictionary + data)
    Stream {
        /// Stream dictionary
        dict: std::collections::HashMap<String, Object>,
        /// Stream data
        data: bytes::Bytes,
    },
    /// Indirect object reference
    Reference(ObjectRef),
}

/// Reference to an indirect object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
pub struct ObjectRef {
    /// Object number
    pub id: u32,
    /// Generation number
    pub gen: u16,
}

impl ObjectRef {
    /// Create a new object reference.
    pub fn new(id: u32, gen: u16) -> Self {
        Self { id, gen }
    }
}

impl std::fmt::Display for ObjectRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {} R", self.id, self.gen)
    }
}

/// Encode a Rust `&str` as a PDF text string byte sequence.
///
/// Uses PDFDocEncoding (Annex D.2) when every character has a code there,
/// and UTF-16BE with a leading BOM (`0xFE 0xFF`) otherwise. PDFDocEncoding is
/// not Latin-1: 0xA0 is `€`, 0xAD is undefined, and 0x18–0x1F and 0x80–0x9F
/// hold accents and punctuation, so a code point's own byte is not its code.
///
/// This is the encoding ISO 32000-1:2008 §7.9.2.2 requires for all PDF text
/// strings (metadata fields, annotation text, bookmark titles, form field
/// values, page-label prefixes, etc.).
/// Table 34: "These strings shall be encoded using either PDFDocEncoding or
/// UTF-16BE with a leading byte-order marker."
pub fn encode_pdf_text_string(s: &str) -> Vec<u8> {
    let pdfdoc: Option<Vec<u8>> = s.chars().map(pdfdoc_code).collect();
    if let Some(bytes) = pdfdoc {
        bytes
    } else {
        let mut buf = vec![0xFE_u8, 0xFF];
        for unit in s.encode_utf16() {
            buf.push((unit >> 8) as u8);
            buf.push((unit & 0xFF) as u8);
        }
        buf
    }
}

/// The PDFDocEncoding code for `c` (Annex D.2), if it has one.
fn pdfdoc_code(c: char) -> Option<u8> {
    static CODES: std::sync::OnceLock<std::collections::HashMap<char, u8>> =
        std::sync::OnceLock::new();
    CODES
        .get_or_init(|| {
            (0..=255u8)
                .filter_map(|b| crate::fonts::font_dict::pdfdoc_encoding_lookup(b).map(|c| (c, b)))
                .collect()
        })
        .get(&c)
        .copied()
}

impl Object {
    /// Create a PDF text string object from a Rust string.
    ///
    /// Accepts `&str`, `String`, or any type that implements `AsRef<str>`.
    /// Encodes using PDFDocEncoding for characters within U+0000–U+00FF,
    /// or UTF-16BE with BOM for strings that contain characters above U+00FF.
    pub fn text_string(s: impl AsRef<str>) -> Self {
        Object::String(encode_pdf_text_string(s.as_ref()))
    }

    /// The size of the object in bytes, as cloning it costs: a fixed amount for
    /// every value, plus the bytes of its strings, names, stream data and
    /// dictionary keys, nested arrays and dictionaries included.
    pub(crate) fn deep_size(&self) -> usize {
        let node = std::mem::size_of::<Object>();
        let mut size = 0usize;
        let mut stack = vec![self];
        while let Some(next) = stack.pop() {
            crate::work::add(crate::work::Work::ValuesMeasured, 1);
            size = size.saturating_add(node);
            match next {
                Object::String(bytes) => size = size.saturating_add(bytes.len()),
                Object::Name(name) => size = size.saturating_add(name.len()),
                Object::Array(items) => stack.extend(items.iter()),
                Object::Dictionary(entries) => {
                    size = size.saturating_add(entries.keys().map(String::len).sum::<usize>());
                    stack.extend(entries.values());
                },
                Object::Stream { dict, data } => {
                    size = size.saturating_add(data.len());
                    size = size.saturating_add(dict.keys().map(String::len).sum::<usize>());
                    stack.extend(dict.values());
                },
                _ => {},
            }
        }
        size
    }

    /// Get the type name of this object (without data).
    ///
    /// Returns a human-readable type name like "String", "Array", "Dictionary", etc.
    /// without including the actual data content.
    pub fn type_name(&self) -> &'static str {
        match self {
            Object::Null => "Null",
            Object::Boolean(_) => "Boolean",
            Object::Integer(_) => "Integer",
            Object::Real(_) => "Real",
            Object::String(_) => "String",
            Object::Name(_) => "Name",
            Object::Array(_) => "Array",
            Object::Dictionary(_) => "Dictionary",
            Object::Stream { .. } => "Stream",
            Object::Reference(_) => "Reference",
        }
    }

    /// Try to cast to integer.
    pub fn as_integer(&self) -> Option<i64> {
        match self {
            Object::Integer(i) => Some(*i),
            _ => None,
        }
    }

    /// Try to cast to name.
    pub fn as_name(&self) -> Option<&str> {
        match self {
            Object::Name(s) => Some(s),
            _ => None,
        }
    }

    /// Try to cast to dictionary. Works for both Dictionary and Stream objects.
    pub fn as_dict(&self) -> Option<&std::collections::HashMap<String, Object>> {
        match self {
            Object::Dictionary(d) => Some(d),
            Object::Stream { dict, .. } => Some(dict),
            _ => None,
        }
    }

    /// Try to cast to array.
    pub fn as_array(&self) -> Option<&Vec<Object>> {
        match self {
            Object::Array(arr) => Some(arr),
            _ => None,
        }
    }

    /// Try to cast to reference.
    pub fn as_reference(&self) -> Option<ObjectRef> {
        match self {
            Object::Reference(r) => Some(*r),
            _ => None,
        }
    }

    /// Try to cast to boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Object::Boolean(b) => Some(*b),
            _ => None,
        }
    }

    /// Try to cast to real number.
    pub fn as_real(&self) -> Option<f64> {
        match self {
            Object::Real(r) => Some(*r),
            _ => None,
        }
    }

    /// Try to cast to string (bytes).
    pub fn as_string(&self) -> Option<&[u8]> {
        match self {
            Object::String(s) => Some(s),
            _ => None,
        }
    }

    /// Check if object is null.
    pub fn is_null(&self) -> bool {
        matches!(self, Object::Null)
    }

    /// Decode stream data using filters specified in the stream dictionary.
    ///
    /// This is a convenience method that calls `decode_stream_data_with_decryption`
    /// with no encryption parameters.
    ///
    /// # Returns
    ///
    /// The decoded stream data, or an error if this is not a stream object
    /// or if decoding fails. A stream whose last filter is an image codec
    /// (`DCTDecode`, `JBIG2Decode`, `JPXDecode`, `CCITTFaxDecode`) comes back
    /// as that codec's still-encoded bytes, which the image path decodes
    /// (ISO 32000-1:2008 §7.4.1, Table 6): they are not samples. The functions
    /// of [`crate::decoders`] that take the bytes and the filter names refuse
    /// such a chain instead.
    ///
    /// # Examples
    ///
    /// ```rust,no_run
    /// use pdf_oxide::object::Object;
    ///
    /// # fn example(stream_obj: Object) -> Result<(), Box<dyn std::error::Error>> {
    /// let decoded_data = stream_obj.decode_stream_data()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn decode_stream_data(&self) -> Result<Vec<u8>> {
        self.decode_stream_data_with_decryption(None, 0, 0)
    }

    /// Decode stream data with optional decryption.
    ///
    /// PDF Spec: Section 7.6.2 - General Encryption Algorithm states that streams
    /// must be decrypted BEFORE applying filters (decompression).
    ///
    /// # Arguments
    ///
    /// * `decryption_fn` - Optional decryption function (from EncryptionHandler)
    /// * `obj_num` - Object number (for encryption key derivation)
    /// * `gen_num` - Generation number (for encryption key derivation)
    ///
    /// # Returns
    ///
    /// The decoded stream data, or an error if decoding/decryption fails.
    pub fn decode_stream_data_with_decryption(
        &self,
        decryption_fn: Option<&dyn Fn(&[u8]) -> Result<Vec<u8>>>,
        obj_num: u32,
        gen_num: u32,
    ) -> Result<Vec<u8>> {
        match self {
            // Table 5: with /F the stream's data is in an external file, and
            // "the bytes between stream and endstream shall be ignored".
            // Loading another file is not done (it would read local paths or
            // URLs a document names); decoding the in-file bytes instead would
            // present them as the stream.
            Object::Stream { dict, .. } if dict.contains_key("F") => {
                Err(Error::Unsupported(format!(
                    "stream {obj_num} {gen_num} keeps its data in an external file (/F), \
                     which is not loaded"
                )))
            },
            Object::Stream { dict, data } => {
                // Step 1: Decrypt stream data BEFORE applying filters
                // PDF Spec: Section 7.6.2 - Encryption must be applied before compression
                //
                // IMPORTANT: For encrypted streams, we must NOT trim whitespace before decryption
                // because encrypted data is binary and trimming might corrupt it (especially for AES
                // where the first 16 bytes are the IV). We only trim for unencrypted streams.
                let decrypted_data = if let Some(decrypt) = decryption_fn {
                    log::debug!(
                        "Decrypting stream for object {} {} (length: {} bytes)",
                        obj_num,
                        gen_num,
                        data.len()
                    );
                    // For encrypted streams, pass raw data without trimming
                    match decrypt(data) {
                        Ok(data) => {
                            log::debug!("Decryption successful: {} bytes", data.len());
                            std::borrow::Cow::Owned(data)
                        },
                        Err(e) => {
                            log::error!(
                                "Decryption failed for object {} {}: {}",
                                obj_num,
                                gen_num,
                                e
                            );
                            return Err(e);
                        },
                    }
                } else {
                    // `parse_stream_data` in the parser already consumes
                    // exactly one EOL after the `stream` keyword per
                    // ISO 32000-1:2008 §7.3.8.1, so `data` begins with the
                    // first byte of actual stream content. Re-trimming
                    // CR/LF here would corrupt binary streams that
                    // legitimately start with 0x0A or 0x0D — e.g. an
                    // Indexed palette whose first CMYK byte is 0x0D.
                    // Borrowed: the filters read the stream's own bytes, and
                    // only a stream with no filter is copied, as its result.
                    std::borrow::Cow::Borrowed(&data[..])
                };

                // Step 2: Apply filters (decompression), each with the
                // parameters paired with it (§7.3.8.2, Table 5).
                let chain = filter_chain(dict)?;
                if chain.is_empty() {
                    Ok(decrypted_data.into_owned())
                } else {
                    let decoded = crate::decoders::decode_stream_chain_with_early_change(
                        &decrypted_data,
                        &chain,
                        &lzw_early_changes(dict),
                    )?;
                    finish_image_filter(dict, &chain, decoded)
                }
            },
            Object::Dictionary(dict) => {
                // Per ISO 32000, every stream is a dictionary. Some PDFs (e.g.,
                // SafeDocs Dialect-StreamIsDict.pdf) store objects as plain
                // dictionaries where a stream is expected. Treat as empty stream.
                // Reported where a caller reads warnings, not only logged: the
                // stream's content is missing from whatever reads it.
                // Object 0 is never a real object: a caller that does not
                // know the number passes it.
                let which = if obj_num == 0 {
                    "an object".to_string()
                } else {
                    format!("object {obj_num} {gen_num}")
                };
                let message = format!(
                    "{which} is a dictionary where a stream is expected; read as an empty stream"
                );
                log::warn!("{message}");
                crate::extractors::warnings::push_global_warning(
                    crate::extractors::warnings::Warning {
                        category: crate::extractors::warnings::WarningCategory::SpecViolation,
                        page: None,
                        message,
                        spec_section: Some("7.3.8"),
                    },
                );
                let chain = filter_chain(dict)?;
                if chain.is_empty() {
                    Ok(Vec::new())
                } else {
                    crate::decoders::decode_stream_chain_with_early_change(&[], &chain, &[])
                }
            },
            _ => Err(Error::InvalidObjectType {
                expected: "Stream".to_string(),
                found: self.type_name().to_string(),
            }),
        }
    }
}

/// Whether a stream dictionary describes an image: an image XObject or
/// soft mask, a thumbnail, or an inline image's expanded dictionary.
fn is_image_stream(dict: &std::collections::HashMap<String, Object>) -> bool {
    dict.get("Subtype").and_then(Object::as_name) == Some("Image")
        || dict.contains_key("ImageMask")
        || (dict.contains_key("Width") && dict.contains_key("Height"))
        || (dict.contains_key("W") && dict.contains_key("H"))
}

/// §7.4.1, Table 6: the image filters restore samples on any stream. The
/// chain passes them through so the image path can decode an image with its
/// own dictionary; a stream that is not an image whose last filter is one of
/// them is decoded here, to the samples the filter defines.
fn finish_image_filter(
    dict: &std::collections::HashMap<String, Object>,
    chain: &[(String, Option<crate::decoders::DecodeParams>)],
    decoded: Vec<u8>,
) -> Result<Vec<u8>> {
    let Some((last, _)) = chain.last() else {
        return Ok(decoded);
    };
    let name = match last.as_str() {
        "DCT" => "DCTDecode",
        "CCF" => "CCITTFaxDecode",
        other => other,
    };
    if !matches!(name, "DCTDecode" | "CCITTFaxDecode" | "JPXDecode" | "JBIG2Decode")
        || is_image_stream(dict)
    {
        return Ok(decoded);
    }
    // The last filter's own /DecodeParms entry.
    let params = match dict.get("DecodeParms") {
        Some(Object::Array(a)) => a.get(chain.len() - 1),
        other => other.filter(|_| chain.len() == 1),
    };
    match name {
        "DCTDecode" => crate::extractors::images::dct_stream_samples(&decoded),
        "CCITTFaxDecode" => {
            let ccitt = extract_ccitt_params(params).ok_or_else(|| {
                Error::Decode("CCITTFaxDecode: /DecodeParms is not a dictionary".to_string())
            })?;
            let (rows, rows_valid) =
                crate::extractors::ccitt_bilevel::decompress_ccitt_reporting(&decoded, &ccitt)?;
            if rows_valid == 0 && !decoded.is_empty() {
                return Err(Error::Decode("CCITTFaxDecode: no row decoded".to_string()));
            }
            // The decoder writes 1 for black (0 under /BlackIs1 true); Table
            // 11's samples are the reverse: 0 is black unless /BlackIs1.
            Ok(rows.into_iter().map(|b| !b).collect())
        },
        "JPXDecode" => jpx_stream_samples(&decoded),
        _ => Err(Error::UnsupportedFilter(
            "JBIG2Decode on a stream that is not an image: its page size and globals are \
             an image's"
                .to_string(),
        )),
    }
}

#[cfg(feature = "jpeg2000")]
fn jpx_stream_samples(codestream: &[u8]) -> Result<Vec<u8>> {
    Ok(crate::decoders::jpx::decode_jpx_at(codestream, None)?.samples)
}

#[cfg(not(feature = "jpeg2000"))]
fn jpx_stream_samples(_codestream: &[u8]) -> Result<Vec<u8>> {
    Err(Error::UnsupportedFilter(
        "JPXDecode (JPEG 2000) — rebuild with the `jpeg2000` feature to decode".to_string(),
    ))
}

/// `stream` with its `/Filter` and `/DecodeParms` in place, and what their arrays and
/// parameter dictionaries hold: each may be a reference (§7.3.10), which `read` reads.
/// What it cannot read, or what is no value of theirs, is left, and refused when the
/// stream is decoded.
pub(crate) fn with_filters_in_place<'a>(
    stream: &'a Object,
    read: &mut ReadObject<'_>,
) -> std::borrow::Cow<'a, Object> {
    let Object::Stream { dict, data } = stream else {
        return std::borrow::Cow::Borrowed(stream);
    };
    let mut in_place = None;
    for key in ["Filter", "DecodeParms"] {
        let value = dict.get(key);
        if let Some(value) = value.and_then(|value| filter_value_in_place(value, read)) {
            in_place
                .get_or_insert_with(|| dict.clone())
                .insert(key.to_string(), value);
        }
    }
    match in_place {
        Some(dict) => std::borrow::Cow::Owned(Object::Stream {
            dict,
            data: data.clone(),
        }),
        None => std::borrow::Cow::Borrowed(stream),
    }
}

/// Reads the object a reference names.
type ReadObject<'r> = dyn FnMut(ObjectRef) -> Option<std::sync::Arc<Object>> + 'r;

/// What the parameter dictionary of a filter holds (Tables 8, 11, 12, 13 and 14).
pub(crate) const FILTER_PARAMETERS: [&str; 16] = [
    "Predictor",
    "Colors",
    "BitsPerComponent",
    "Columns",
    "EarlyChange",
    "K",
    "EndOfLine",
    "EncodedByteAlign",
    "Rows",
    "EndOfBlock",
    "BlackIs1",
    "DamagedRowsBeforeError",
    "ColorTransform",
    // A stream, which stays a reference.
    "JBIG2Globals",
    "Type",
    "Name",
];

/// What `at` leads to, where references are followed from one to the next no more than a
/// few times: they may lead back to where they began.
fn read_through(at: ObjectRef, read: &mut ReadObject<'_>) -> Option<std::sync::Arc<Object>> {
    const MOST_REFERENCES: usize = 8;
    let mut at = at;
    for _ in 0..MOST_REFERENCES {
        let value = read(at)?;
        match *value {
            Object::Reference(next) => at = next,
            _ => return Some(value),
        }
    }
    None
}

/// The value of `/Filter` or `/DecodeParms` with what it refers to in place, or `None`
/// when there is nothing to put in.
fn filter_value_in_place(value: &Object, read: &mut ReadObject<'_>) -> Option<Object> {
    let referred = match value {
        Object::Reference(at) => Some(read_through(*at, read)?),
        _ => None,
    };
    let Object::Array(items) = referred.as_deref().unwrap_or(value) else {
        return filter_item_in_place(value, referred, read);
    };
    // No more than are decoded: a longer array is refused.
    let read_items = (0..items.len().min(crate::decoders::MAX_FILTER_CHAIN))
        .filter_map(|i| Some((i, filter_item_in_place(&items[i], None, read)?)));
    let read_items: Vec<(usize, Object)> = read_items.collect();
    if read_items.is_empty() && referred.is_none() {
        return None;
    }
    let mut items = items.clone();
    for (i, item) in read_items {
        items[i] = item;
    }
    Some(Object::Array(items))
}

/// The same for the filter, or the parameters of one, that `item` is or refers to; what it
/// refers to is `referred` where that was read.
fn filter_item_in_place(
    item: &Object,
    referred: Option<std::sync::Arc<Object>>,
    read: &mut ReadObject<'_>,
) -> Option<Object> {
    let referred = match (referred, item) {
        (None, Object::Reference(at)) => Some(read_through(*at, read)?),
        (referred, _) => referred,
    };
    let Object::Dictionary(parameters) = referred.as_deref().unwrap_or(item) else {
        return plain_value(referred.as_deref()?);
    };
    let in_place = FILTER_PARAMETERS
        .iter()
        .filter(|key| **key != "JBIG2Globals");
    let in_place = in_place.filter_map(|key| {
        let at = parameters.get(*key)?.as_reference()?;
        Some((key.to_string(), plain_value(&*read_through(at, read)?)?))
    });
    let in_place: Vec<(String, Object)> = in_place.collect();
    if in_place.is_empty() && referred.is_none() {
        return None;
    }
    // Each filter has its own copy, so nothing that is no parameter goes along.
    let stated = FILTER_PARAMETERS.iter().filter_map(|key| {
        let value = parameters.get(*key)?;
        let value = plain_value(value).or_else(|| value.as_reference().map(Object::Reference))?;
        Some((key.to_string(), value))
    });
    let mut parameters: std::collections::HashMap<String, Object> = stated.collect();
    parameters.extend(in_place);
    Some(Object::Dictionary(parameters))
}

/// A copy of `value` if it is a name, a number, a boolean or null, as a filter and each of
/// its parameters is.
fn plain_value(value: &Object) -> Option<Object> {
    match value {
        Object::Null
        | Object::Boolean(_)
        | Object::Integer(_)
        | Object::Real(_)
        | Object::Name(_) => Some(value.clone()),
        _ => None,
    }
}

/// Refuses the parameters of a filter that undoes a prediction when they are, or one of
/// them is, a reference still: read as if there were none, the data would be wrong.
fn ensure_parameters_in_place(
    dict: &std::collections::HashMap<String, Object>,
    filters: &[&str],
    index: usize,
) -> Result<()> {
    if !matches!(filters[index], "FlateDecode" | "Fl" | "LZWDecode" | "LZW") {
        return Ok(());
    }
    let is_reference = |value: &Object| value.as_reference().is_some();
    let stated = dict.get("DecodeParms");
    let own = match stated {
        Some(Object::Array(entries)) => entries.get(index),
        whole => whole,
    };
    let parameters = decode_parms_at(dict, filters, index);
    let is_left = own.is_some_and(is_reference)
        || parameters.is_some_and(|parameters| {
            [
                "Predictor",
                "Colors",
                "BitsPerComponent",
                "Columns",
                "EarlyChange",
            ]
            .iter()
            .any(|key| parameters.get(*key).is_some_and(is_reference))
        });
    if is_left {
        return Err(Error::InvalidPdf(
            "the /DecodeParms of a stream lead to an object that cannot be read".to_string(),
        ));
    }
    Ok(())
}

/// The filters of a stream dictionary, in order, each with the decode
/// parameters that belong to it.
///
/// ISO 32000-1:2008 Table 5: `/Filter` is a name or an array of names;
/// `/DecodeParms` is the parameter dictionary of a single filter, or an
/// array of them, one per filter, `null` where a filter takes none. The
/// values are taken as they stand — the document resolves indirect ones
/// before decoding. A `/Filter` entry that is neither a name nor an array of
/// names is an error, not an empty pipeline.
pub(crate) fn filter_chain(
    dict: &std::collections::HashMap<String, Object>,
) -> Result<Vec<(String, Option<crate::decoders::DecodeParams>)>> {
    let names: Vec<String> = match dict.get("Filter") {
        None | Some(Object::Null) => return Ok(Vec::new()),
        Some(Object::Name(name)) => vec![name.clone()],
        Some(Object::Array(arr)) => arr
            .iter()
            .map(|f| {
                f.as_name().map(str::to_string).ok_or_else(|| {
                    Error::InvalidPdf(format!("/Filter array entry {f:?} is not a name"))
                })
            })
            .collect::<Result<_>>()?,
        Some(other) => {
            return Err(Error::InvalidPdf(format!("/Filter {other:?} is not a name or an array")))
        },
    };
    let names_ref: Vec<&str> = names.iter().map(String::as_str).collect();
    names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            ensure_parameters_in_place(dict, &names_ref, i)?;
            let params = decode_parms_at(dict, &names_ref, i).and_then(predictor_params);
            Ok((name.clone(), params))
        })
        .collect()
}

/// The `/EarlyChange` of each filter of a stream dictionary, in order
/// (ISO 32000-1:2008 Table 8: 0 or 1, default 1; only LZW reads it). A
/// value other than 0 is taken as the default.
fn lzw_early_changes(dict: &std::collections::HashMap<String, Object>) -> Vec<bool> {
    let names: Vec<&str> = match dict.get("Filter") {
        Some(Object::Name(name)) => vec![name.as_str()],
        Some(Object::Array(arr)) => arr.iter().filter_map(Object::as_name).collect(),
        _ => return Vec::new(),
    };
    (0..names.len())
        .map(|i| {
            decode_parms_at(dict, &names, i)
                .and_then(|p| p.get("EarlyChange"))
                .and_then(Object::as_integer)
                != Some(0)
        })
        .collect()
}

/// The `/DecodeParms` dictionary of the filter at `index` of `filters`.
///
/// An array pairs by position. A single dictionary belongs to the single
/// filter; when there are several filters (which Table 5 does not allow),
/// it is taken to belong to the filter that takes parameters of that kind —
/// the Flate or LZW filter for predictor parameters, else the last filter.
pub(crate) fn decode_parms_at<'a>(
    dict: &'a std::collections::HashMap<String, Object>,
    filters: &[&str],
    index: usize,
) -> Option<&'a std::collections::HashMap<String, Object>> {
    match dict.get("DecodeParms")? {
        Object::Array(entries) => entries.get(index)?.as_dict(),
        Object::Dictionary(params) => {
            let owner = if filters.len() <= 1 {
                0
            } else {
                filters
                    .iter()
                    .position(|f| matches!(*f, "FlateDecode" | "Fl" | "LZWDecode" | "LZW"))
                    .unwrap_or(filters.len() - 1)
            };
            (owner == index).then_some(params)
        },
        _ => None,
    }
}

/// The `/DecodeParms` dictionary of the first filter named one of `names`
/// in `dict`'s `/Filter` (e.g. `["CCITTFaxDecode", "CCF"]`), paired by
/// position as `decode_parms_at` pairs it.
pub fn decode_parms_for_filter<'a>(
    dict: &'a std::collections::HashMap<String, Object>,
    names: &[&str],
) -> Option<&'a std::collections::HashMap<String, Object>> {
    let filters: Vec<&str> = match dict.get("Filter")? {
        Object::Name(name) => vec![name.as_str()],
        Object::Array(arr) => arr.iter().filter_map(Object::as_name).collect(),
        _ => return None,
    };
    let index = filters.iter().position(|f| names.contains(f))?;
    decode_parms_at(dict, &filters, index)
}

/// The predictor parameters (Table 8) of one filter's parameter dictionary.
fn predictor_params(
    dict: &std::collections::HashMap<String, Object>,
) -> Option<crate::decoders::DecodeParams> {
    // ISO 32000-1:2008 Table 8, "Optional parameters for LZWDecode and
    // FlateDecode filters" (`docs/spec/pdf.md:2465`), which is where these four
    // keys and their defaults are defined. (This cited `Table 3.7`, that
    // table's number in PDF Reference 1.7 — ISO 32000-1 numbers its tables
    // 1..370 with no dot, and its Table 10 is the *Predictor values*
    // enumeration, not this parameter dictionary.)
    let predictor = dict
        .get("Predictor")
        .and_then(|obj| obj.as_integer())
        .unwrap_or(1); // Default: no prediction

    // Table 8: positive integers. One out of range is kept as the largest
    // value, which the predictor refuses, rather than wrapped onto a small
    // one it would decode wrongly.
    let param = |key: &str, default: i64| {
        usize::try_from(
            dict.get(key)
                .and_then(|obj| obj.as_integer())
                .unwrap_or(default),
        )
        .unwrap_or(usize::MAX)
    };
    let columns = param("Columns", 1);
    let colors = param("Colors", 1);
    let bits_per_component = param("BitsPerComponent", 8);

    Some(crate::decoders::DecodeParams {
        predictor,
        columns,
        colors,
        bits_per_component,
    })
}

/// Reject a CCITT `/DecodeParms` dimension that contradicts the image's own.
///
/// ISO 32000-1:2008 Table 11 (`docs/spec/pdf.md:2692`) defines `/Columns` as
///
/// > **The width of the image in pixels.**
///
/// and `/Rows` (`docs/spec/pdf.md:2693`) as
///
/// > **The height of the image in scan lines.**
///
/// Definite article, singular referent: `/Columns` and `/Width` name the same
/// quantity, as do `/Rows` and `/Height`. A `/Rows` orders of magnitude from
/// `/Height` is not a different-but-legal value — it is a malformed file, and
/// honouring it is how an earlier report turned an **800-byte** PDF into a 1,493 MB
/// allocation.
///
/// `/Rows` is the one asymmetry: Table 11 says that if it "is 0 or absent, the
/// image's height is not predetermined", so both are legal and are left to
/// the caller to default from `/Height`.
///
/// **This existed already, and only on one surface.** It was
/// `PageRenderer::validate_ccitt_mask_dimension`, reached for CCITT
/// `/ImageMask`s through the renderer and by nothing on the extraction path —
/// An earlier report's shape: one question, two answers, depending on which surface asks.
/// It lives here now, beside [`extract_ccitt_params`], so both callers get the
/// same answer. `what` names the caller's surface for the message only.
pub fn validate_ccitt_dimension(
    params: Option<&std::collections::HashMap<String, Object>>,
    key: &str,
    expected: u32,
    what: &str,
) -> Result<()> {
    let Some(value) = params.and_then(|decode_params| decode_params.get(key)) else {
        return Ok(());
    };
    let integer = value.as_integer().ok_or_else(|| {
        Error::Image(format!("CCITT {what} /DecodeParms /{key} must be an integer"))
    })?;
    let actual = u32::try_from(integer)
        .map_err(|_| Error::Image(format!("CCITT {what} /DecodeParms /{key} must be positive")))?;
    // Table 11: `/Rows` 0 is the same as an absent `/Rows` — the height is
    // not predetermined — and the caller sizes from `/Height` as it does
    // for an absent one.
    if actual == 0 && key == "Rows" {
        return Ok(());
    }
    if actual == 0 {
        return Err(Error::Image(format!("CCITT {what} /DecodeParms /{key} must be positive")));
    }
    if actual != expected {
        return Err(Error::Image(format!(
            "CCITT {what} /DecodeParms /{key} {actual} does not match image dimension {expected}"
        )));
    }
    Ok(())
}

/// The `/DecodeParms` dictionary a CCITT filter's parameters live in.
///
/// §7.3.10 lets any object be an indirect reference and `/DecodeParms` routinely
/// is, so callers pass the **resolved** object. A filter array carries one
/// dictionary per filter; the first dictionary is the one
/// [`extract_ccitt_params_with_width`] reads, so it is the one validated.
pub fn ccitt_decode_parms_dict(
    params_obj: Option<&Object>,
) -> Option<&std::collections::HashMap<String, Object>> {
    match params_obj? {
        Object::Dictionary(dict) => Some(dict),
        Object::Array(entries) => entries.iter().filter_map(Object::as_dict).next(),
        _ => None,
    }
}

/// Extract CCITT-specific decode parameters from a DecodeParms object.
///
/// PDF Spec: ISO 32000-1:2008, Section 7.4.6 - CCITTFaxDecode Filter Parameters
///
/// The DecodeParms entry can be:
/// - A dictionary (for single filter)
/// - An array of dictionaries (for multiple filters)
/// - Null or absent (no parameters, use defaults)
///
/// CCITT parameters:
/// - /K: Group indicator (-1=Group 4, 0=Group 3 1-D, >0=Group 3 2-D)
/// - /Columns: Image width in pixels
/// - /Rows: Image height in pixels (optional)
/// - /BlackIs1: Pixel interpretation (false=white is 0, true=white is 1)
/// - /EndOfLine: Include EOL code (default false)
/// - /EncodedByteAlign: Byte-aligned encoding (default false)
/// - /EndOfBlock: Include RTC code (default true)
/// - /DamagedRowsBeforeError: Damaged rows tolerated (default 0)
pub fn extract_ccitt_params(params_obj: Option<&Object>) -> Option<crate::decoders::CcittParams> {
    extract_ccitt_params_with_width(params_obj, None)
}

/// Extract CCITT decompression parameters from a PDF object with optional width override.
///
/// This function extracts CCITT Group 3 or Group 4 decompression parameters from a PDF
/// /DecodeParms dictionary. If image_width is provided, it will be used as the /Columns
/// parameter, overriding any value in the dictionary.
///
/// # Arguments
/// * `params_obj` - Optional PDF object containing CCITT parameters (Dictionary or Array)
/// * `image_width` - Optional width override to use as /Columns parameter
///
/// # Returns
/// Some(CcittParams) if valid parameters are found, None otherwise
pub fn extract_ccitt_params_with_width(
    params_obj: Option<&Object>,
    image_width: Option<u32>,
) -> Option<crate::decoders::CcittParams> {
    // Table 11: every parameter is optional, so no /DecodeParms (or a null
    // entry for this filter) means all the defaults.
    let empty = std::collections::HashMap::new();
    let dict = match params_obj {
        Some(Object::Dictionary(d)) => d,
        Some(Object::Array(arr)) => arr.iter().find_map(|obj| obj.as_dict()).unwrap_or(&empty),
        _ => &empty,
    };

    // Extract CCITT parameters with PDF defaults.
    // ISO 32000-1:2008 Table 11: /K absent defaults to 0 (pure 1-D Group 3),
    // not Group 4 (-2) or mixed Group 3/4 (K > 0).
    let k = dict.get("K").and_then(|obj| obj.as_integer()).unwrap_or(0); // Default: Group 3, 1-D

    // Table 11: positive integers. One out of range is kept as the largest
    // value, which the decoder refuses, rather than wrapped onto a small one.
    let columns = dict
        .get("Columns")
        .and_then(|obj| obj.as_integer())
        .map(|v| u32::try_from(v).unwrap_or(u32::MAX))
        .or(image_width)
        .unwrap_or(1728); // Table 11's default

    // Table 11: 0, like an absent /Rows, is a height not predetermined.
    let rows = dict
        .get("Rows")
        .and_then(|obj| obj.as_integer())
        .filter(|&v| v != 0)
        .map(|v| u32::try_from(v).unwrap_or(u32::MAX));

    let black_is_1 = dict
        .get("BlackIs1")
        .and_then(|obj| obj.as_bool())
        .unwrap_or(false); // PDF default: white=0, black=1

    let end_of_line = dict
        .get("EndOfLine")
        .and_then(|obj| obj.as_bool())
        .unwrap_or(false); // PDF default: no EOL

    let encoded_byte_align = dict
        .get("EncodedByteAlign")
        .and_then(|obj| obj.as_bool())
        .unwrap_or(false); // PDF default: no alignment

    let end_of_block = dict
        .get("EndOfBlock")
        .and_then(|obj| obj.as_bool())
        .unwrap_or(true); // PDF default: RTC code present

    let damaged_rows_before_error = dict
        .get("DamagedRowsBeforeError")
        .and_then(|obj| obj.as_integer())
        .map_or(0, |v| u32::try_from(v).unwrap_or(0)); // PDF default: 0

    Some(crate::decoders::CcittParams {
        k,
        columns,
        rows,
        black_is_1,
        end_of_line,
        encoded_byte_align,
        end_of_block,
        damaged_rows_before_error,
    })
}

#[cfg(test)]
#[path = "_tests/object__tests.rs"]
mod tests;
