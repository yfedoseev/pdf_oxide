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
    Ok(names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let params = decode_parms_at(dict, &names_ref, i).and_then(predictor_params);
            (name.clone(), params)
        })
        .collect())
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
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A dictionary where a stream is expected reads as an empty stream and
    /// is reported with its object number.
    #[test]
    fn test_a_dictionary_read_as_a_stream_is_reported_with_its_object() {
        let _ = crate::extractors::warnings::drain_global_warnings();
        let dict = Object::Dictionary(HashMap::new());
        assert_eq!(dict.decode_stream_data_with_decryption(None, 7, 0).unwrap(), b"");
        let warnings = crate::extractors::warnings::drain_global_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.message.starts_with("object 7 0 is a dictionary")),
            "{warnings:?}"
        );
    }

    /// An image's dictionary keeps the image filters for the image path.
    #[test]
    fn test_image_streams_are_recognised() {
        let d = |pairs: &[(&str, Object)]| -> HashMap<String, Object> {
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect()
        };
        assert!(is_image_stream(&d(&[("Subtype", Object::Name("Image".into()))])));
        assert!(is_image_stream(&d(&[
            ("Width", Object::Integer(1)),
            ("Height", Object::Integer(1))
        ])));
        assert!(is_image_stream(&d(&[("W", Object::Integer(1)), ("H", Object::Integer(1))])));
        assert!(is_image_stream(&d(&[("ImageMask", Object::Boolean(true))])));
        assert!(!is_image_stream(&d(&[("Type", Object::Name("EmbeddedFile".into()))])));
    }

    /// A JBIG2 stream that is not an image is refused, not passed through.
    #[test]
    fn test_jbig2_on_a_stream_that_is_not_an_image_is_refused() {
        let dict: HashMap<String, Object> =
            [("Filter".to_string(), Object::Name("JBIG2Decode".into()))]
                .into_iter()
                .collect();
        let s = Object::Stream {
            dict,
            data: vec![0u8; 4].into(),
        };
        assert!(matches!(s.decode_stream_data(), Err(Error::UnsupportedFilter(_))));
    }

    /// Table 11: `/DamagedRowsBeforeError` is read, defaulting to 0.
    #[test]
    fn test_ccitt_damaged_rows_before_error_is_read() {
        let mut dict = HashMap::new();
        dict.insert("EndOfLine".to_string(), Object::Boolean(true));
        dict.insert("DamagedRowsBeforeError".to_string(), Object::Integer(3));
        let params = extract_ccitt_params(Some(&Object::Dictionary(dict))).unwrap();
        assert_eq!(params.damaged_rows_before_error, 3);
        let params = extract_ccitt_params(Some(&Object::Dictionary(HashMap::new()))).unwrap();
        assert_eq!(params.damaged_rows_before_error, 0);
    }

    /// Table 5: a stream whose dictionary has /F keeps its data in an
    /// external file, and "the bytes between stream and endstream shall be
    /// ignored". Those bytes were decoded as if they were the stream.
    #[test]
    fn test_an_external_file_stream_is_not_decoded_from_its_in_file_bytes() {
        let mut dict = std::collections::HashMap::new();
        dict.insert("F".to_string(), Object::String(b"data.bin".to_vec()));
        dict.insert("Length".to_string(), Object::Integer(11));
        let stream = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"placeholder"),
        };
        match stream.decode_stream_data_with_decryption(None, 1, 0) {
            Err(crate::error::Error::Unsupported(msg)) => {
                assert!(msg.contains("external"), "{msg}")
            },
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn test_object_integer() {
        let obj = Object::Integer(42);
        assert_eq!(obj.as_integer(), Some(42));
        assert!(obj.as_name().is_none());
        assert!(!obj.is_null());
    }

    #[test]
    fn test_object_name() {
        let obj = Object::Name("Type".to_string());
        assert_eq!(obj.as_name(), Some("Type"));
        assert!(obj.as_integer().is_none());
    }

    #[test]
    fn test_object_bool() {
        let obj = Object::Boolean(true);
        assert_eq!(obj.as_bool(), Some(true));
    }

    #[test]
    #[allow(clippy::approx_constant)]
    fn test_object_real() {
        let obj = Object::Real(3.14);
        assert_eq!(obj.as_real(), Some(3.14));
    }

    #[test]
    fn test_object_string() {
        let obj = Object::String(b"Hello".to_vec());
        assert_eq!(obj.as_string(), Some(&b"Hello"[..]));
    }

    #[test]
    fn test_object_null() {
        let obj = Object::Null;
        assert!(obj.is_null());
        assert!(obj.as_integer().is_none());
    }

    #[test]
    fn test_object_array() {
        let obj = Object::Array(vec![Object::Integer(1), Object::Integer(2)]);
        let arr = obj.as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0].as_integer(), Some(1));
    }

    #[test]
    fn test_object_dictionary() {
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("Page".to_string()));
        let obj = Object::Dictionary(dict);

        let d = obj.as_dict().unwrap();
        assert_eq!(d.get("Type").unwrap().as_name(), Some("Page"));
    }

    #[test]
    fn test_object_stream_dict_access() {
        let mut dict = HashMap::new();
        dict.insert("Length".to_string(), Object::Integer(100));
        let obj = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"stream data"),
        };

        // Stream objects should also be accessible as dictionaries
        let d = obj.as_dict().unwrap();
        assert_eq!(d.get("Length").unwrap().as_integer(), Some(100));
    }

    #[test]
    fn test_object_reference() {
        let obj_ref = ObjectRef::new(10, 0);
        let obj = Object::Reference(obj_ref);

        assert_eq!(obj.as_reference(), Some(obj_ref));
        assert_eq!(obj_ref.id, 10);
        assert_eq!(obj_ref.gen, 0);
    }

    #[test]
    fn test_object_ref_display() {
        let obj_ref = ObjectRef::new(10, 0);
        assert_eq!(format!("{}", obj_ref), "10 0 R");
    }

    #[test]
    fn test_object_clone() {
        let obj = Object::Integer(42);
        let cloned = obj.clone();
        assert_eq!(obj, cloned);
    }

    #[test]
    fn test_object_ref_hash() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(ObjectRef::new(1, 0));
        set.insert(ObjectRef::new(2, 0));
        set.insert(ObjectRef::new(1, 0)); // Duplicate

        assert_eq!(set.len(), 2); // Should only have 2 unique refs
    }

    #[test]
    fn test_decode_stream_no_filter() {
        let mut dict = HashMap::new();
        dict.insert("Length".to_string(), Object::Integer(5));
        let obj = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"Hello"),
        };

        let decoded = obj.decode_stream_data().unwrap();
        assert_eq!(decoded, b"Hello");
    }

    #[test]
    fn test_decode_stream_single_filter() {
        let mut dict = HashMap::new();
        dict.insert("Filter".to_string(), Object::Name("ASCIIHexDecode".to_string()));
        let obj = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"48656C6C6F"), // "Hello" in hex
        };

        let decoded = obj.decode_stream_data().unwrap();
        assert_eq!(decoded, b"Hello");
    }

    #[test]
    fn test_decode_stream_filter_array() {
        let mut dict = HashMap::new();
        // Note: filters are applied in order - first ASCII85, then what it produces
        dict.insert(
            "Filter".to_string(),
            Object::Array(vec![Object::Name("ASCIIHexDecode".to_string())]),
        );
        let obj = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"48656C6C6F"),
        };

        let decoded = obj.decode_stream_data().unwrap();
        assert_eq!(decoded, b"Hello");
    }

    #[test]
    fn test_decode_stream_not_a_stream() {
        let obj = Object::Integer(42);
        let result = obj.decode_stream_data();
        assert!(result.is_err());
        match result {
            Err(Error::InvalidObjectType { expected, found }) => {
                assert_eq!(expected, "Stream");
                assert_eq!(found, "Integer");
            },
            _ => panic!("Expected InvalidObjectType error"),
        }
    }

    #[test]
    fn test_decode_dictionary_as_stream() {
        let mut dict = HashMap::new();
        dict.insert("Length".to_string(), Object::Integer(0));
        let obj = Object::Dictionary(dict);

        let decoded = obj.decode_stream_data().unwrap();
        assert!(decoded.is_empty());
    }

    #[test]
    fn test_decode_dictionary_as_stream_with_filter() {
        let mut dict = HashMap::new();
        dict.insert("Filter".to_string(), Object::Name("ASCIIHexDecode".to_string()));
        let obj = Object::Dictionary(dict);

        // ASCIIHexDecode on empty data should produce empty output
        let decoded = obj.decode_stream_data().unwrap();
        assert!(decoded.is_empty());
    }

    /// A stream dictionary with `/Filter` and, optionally, `/DecodeParms`.
    fn stream_dict(filter: Object, parms: Option<Object>) -> HashMap<String, Object> {
        let mut d = HashMap::new();
        d.insert("Filter".to_string(), filter);
        if let Some(p) = parms {
            d.insert("DecodeParms".to_string(), p);
        }
        d
    }

    fn name(n: &str) -> Object {
        Object::Name(n.to_string())
    }

    fn predictor(p: i64, columns: i64) -> Object {
        let mut d = HashMap::new();
        d.insert("Predictor".to_string(), Object::Integer(p));
        d.insert("Columns".to_string(), Object::Integer(columns));
        Object::Dictionary(d)
    }

    #[test]
    fn test_filter_chain_single_name() {
        let chain = filter_chain(&stream_dict(name("FlateDecode"), None)).unwrap();
        assert_eq!(chain.len(), 1);
        assert_eq!(chain[0].0, "FlateDecode");
        assert!(chain[0].1.is_none());
    }

    #[test]
    fn test_filter_chain_array_keeps_order() {
        let chain = filter_chain(&stream_dict(
            Object::Array(vec![name("ASCII85Decode"), name("FlateDecode")]),
            None,
        ))
        .unwrap();
        let names: Vec<&str> = chain.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, vec!["ASCII85Decode", "FlateDecode"]);
    }

    /// Table 5: `/Filter` is a name or an array of names; anything else is an
    /// error, not an empty pipeline that would hand back the encoded bytes.
    #[test]
    fn test_filter_chain_refuses_a_filter_that_is_not_a_name() {
        assert!(filter_chain(&stream_dict(Object::Integer(42), None)).is_err());
        assert!(filter_chain(&stream_dict(
            Object::Array(vec![name("FlateDecode"), Object::Integer(42)]),
            None,
        ))
        .is_err());
    }

    #[test]
    fn test_filter_chain_empty_or_null_filter_is_no_pipeline() {
        assert!(filter_chain(&stream_dict(Object::Array(vec![]), None))
            .unwrap()
            .is_empty());
        assert!(filter_chain(&stream_dict(Object::Null, None))
            .unwrap()
            .is_empty());
    }

    /// Table 5: an array of parameters pairs with the filters by position.
    #[test]
    fn test_decode_parms_array_pairs_by_position() {
        let chain = filter_chain(&stream_dict(
            Object::Array(vec![name("ASCIIHexDecode"), name("FlateDecode")]),
            Some(Object::Array(vec![Object::Dictionary(HashMap::new()), predictor(12, 5)])),
        ))
        .unwrap();
        assert_eq!(chain[0].1.as_ref().map(|p| p.predictor), Some(1));
        let flate = chain[1].1.as_ref().expect("the Flate filter's parameters");
        assert_eq!((flate.predictor, flate.columns), (12, 5));
    }

    #[test]
    fn test_decode_parms_null_entry_is_no_parameters() {
        let chain = filter_chain(&stream_dict(
            Object::Array(vec![name("ASCII85Decode"), name("FlateDecode")]),
            Some(Object::Array(vec![Object::Null, predictor(15, 640)])),
        ))
        .unwrap();
        assert!(chain[0].1.is_none());
        assert_eq!(chain[1].1.as_ref().map(|p| p.columns), Some(640));
    }

    /// A single dictionary with several filters (outside Table 5) goes to the
    /// filter that takes predictor parameters.
    #[test]
    fn test_single_decode_parms_dictionary_with_several_filters() {
        let chain = filter_chain(&stream_dict(
            Object::Array(vec![name("ASCII85Decode"), name("FlateDecode")]),
            Some(predictor(12, 5)),
        ))
        .unwrap();
        assert!(chain[0].1.is_none());
        assert_eq!(chain[1].1.as_ref().map(|p| p.predictor), Some(12));
    }

    #[test]
    fn test_decode_parms_for_filter_finds_its_position() {
        let mut ccitt = HashMap::new();
        ccitt.insert("K".to_string(), Object::Integer(-1));
        let dict = stream_dict(
            Object::Array(vec![name("ASCII85Decode"), name("CCITTFaxDecode")]),
            Some(Object::Array(vec![
                Object::Dictionary(HashMap::new()),
                Object::Dictionary(ccitt),
            ])),
        );
        let p = decode_parms_for_filter(&dict, &["CCITTFaxDecode", "CCF"]).unwrap();
        assert_eq!(p.get("K"), Some(&Object::Integer(-1)));
        assert!(decode_parms_for_filter(&dict, &["JBIG2Decode"]).is_none());
    }

    // ---- Tests for type_name ----

    #[test]
    fn test_type_name_all_variants() {
        assert_eq!(Object::Null.type_name(), "Null");
        assert_eq!(Object::Boolean(true).type_name(), "Boolean");
        assert_eq!(Object::Integer(0).type_name(), "Integer");
        assert_eq!(Object::Real(0.0).type_name(), "Real");
        assert_eq!(Object::String(vec![]).type_name(), "String");
        assert_eq!(Object::Name("X".to_string()).type_name(), "Name");
        assert_eq!(Object::Array(vec![]).type_name(), "Array");
        assert_eq!(Object::Dictionary(HashMap::new()).type_name(), "Dictionary");
        assert_eq!(
            Object::Stream {
                dict: HashMap::new(),
                data: bytes::Bytes::new()
            }
            .type_name(),
            "Stream"
        );
        assert_eq!(Object::Reference(ObjectRef::new(1, 0)).type_name(), "Reference");
    }

    // ---- Tests for as_* methods returning None on wrong type ----

    #[test]
    fn test_as_integer_returns_none_for_non_integer() {
        assert!(Object::Null.as_integer().is_none());
        assert!(Object::Boolean(true).as_integer().is_none());
        assert!(Object::Real(1.0).as_integer().is_none());
        assert!(Object::String(vec![]).as_integer().is_none());
        assert!(Object::Name("X".to_string()).as_integer().is_none());
        assert!(Object::Array(vec![]).as_integer().is_none());
        assert!(Object::Dictionary(HashMap::new()).as_integer().is_none());
        assert!(Object::Reference(ObjectRef::new(1, 0))
            .as_integer()
            .is_none());
    }

    #[test]
    fn test_as_name_returns_none_for_non_name() {
        assert!(Object::Null.as_name().is_none());
        assert!(Object::Integer(1).as_name().is_none());
        assert!(Object::Boolean(true).as_name().is_none());
        assert!(Object::Real(1.0).as_name().is_none());
        assert!(Object::String(vec![]).as_name().is_none());
        assert!(Object::Array(vec![]).as_name().is_none());
    }

    #[test]
    fn test_as_dict_returns_none_for_non_dict() {
        assert!(Object::Null.as_dict().is_none());
        assert!(Object::Integer(1).as_dict().is_none());
        assert!(Object::Boolean(true).as_dict().is_none());
        assert!(Object::Real(1.0).as_dict().is_none());
        assert!(Object::String(vec![]).as_dict().is_none());
        assert!(Object::Name("X".to_string()).as_dict().is_none());
        assert!(Object::Array(vec![]).as_dict().is_none());
        assert!(Object::Reference(ObjectRef::new(1, 0)).as_dict().is_none());
    }

    #[test]
    fn test_as_array_returns_none_for_non_array() {
        assert!(Object::Null.as_array().is_none());
        assert!(Object::Integer(1).as_array().is_none());
        assert!(Object::Dictionary(HashMap::new()).as_array().is_none());
        assert!(Object::Name("X".to_string()).as_array().is_none());
    }

    #[test]
    fn test_as_reference_returns_none_for_non_reference() {
        assert!(Object::Null.as_reference().is_none());
        assert!(Object::Integer(1).as_reference().is_none());
        assert!(Object::Name("X".to_string()).as_reference().is_none());
        assert!(Object::Dictionary(HashMap::new()).as_reference().is_none());
    }

    #[test]
    fn test_as_bool_returns_none_for_non_bool() {
        assert!(Object::Null.as_bool().is_none());
        assert!(Object::Integer(1).as_bool().is_none());
        assert!(Object::Real(1.0).as_bool().is_none());
        assert!(Object::String(vec![]).as_bool().is_none());
    }

    #[test]
    fn test_as_real_returns_none_for_non_real() {
        assert!(Object::Null.as_real().is_none());
        assert!(Object::Integer(1).as_real().is_none());
        assert!(Object::Boolean(true).as_real().is_none());
        assert!(Object::String(vec![]).as_real().is_none());
    }

    #[test]
    fn test_as_string_returns_none_for_non_string() {
        assert!(Object::Null.as_string().is_none());
        assert!(Object::Integer(1).as_string().is_none());
        assert!(Object::Boolean(true).as_string().is_none());
        assert!(Object::Real(1.0).as_string().is_none());
        assert!(Object::Name("X".to_string()).as_string().is_none());
    }

    #[test]
    fn test_is_null_returns_false_for_non_null() {
        assert!(!Object::Integer(0).is_null());
        assert!(!Object::Boolean(false).is_null());
        assert!(!Object::Real(0.0).is_null());
        assert!(!Object::String(vec![]).is_null());
        assert!(!Object::Name("".to_string()).is_null());
        assert!(!Object::Array(vec![]).is_null());
        assert!(!Object::Dictionary(HashMap::new()).is_null());
    }

    // ---- Tests for ObjectRef ----

    #[test]
    fn test_object_ref_display_with_non_zero_gen() {
        let obj_ref = ObjectRef::new(42, 3);
        assert_eq!(format!("{}", obj_ref), "42 3 R");
    }

    #[test]
    fn test_object_ref_equality() {
        let a = ObjectRef::new(5, 0);
        let b = ObjectRef::new(5, 0);
        let c = ObjectRef::new(5, 1);
        let d = ObjectRef::new(6, 0);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }

    #[test]
    fn test_object_ref_copy() {
        let a = ObjectRef::new(10, 0);
        let b = a; // Copy
        assert_eq!(a, b);
        // a is still usable after copy
        assert_eq!(a.id, 10);
    }

    // ---- Tests for predictor_params ----

    #[test]
    fn test_predictor_params_defaults() {
        let result = predictor_params(&HashMap::new()).unwrap();
        assert_eq!(result.predictor, 1);
        assert_eq!(result.columns, 1);
        assert_eq!(result.colors, 1);
        assert_eq!(result.bits_per_component, 8);
    }

    #[test]
    fn test_predictor_params_custom_values() {
        let mut d = HashMap::new();
        d.insert("Predictor".to_string(), Object::Integer(12));
        d.insert("Columns".to_string(), Object::Integer(800));
        d.insert("Colors".to_string(), Object::Integer(3));
        d.insert("BitsPerComponent".to_string(), Object::Integer(16));
        let result = predictor_params(&d).unwrap();
        assert_eq!(result.predictor, 12);
        assert_eq!(result.columns, 800);
        assert_eq!(result.colors, 3);
        assert_eq!(result.bits_per_component, 16);
    }

    #[test]
    fn test_decode_parms_array_shorter_than_the_filters_leaves_the_rest_bare() {
        let chain = filter_chain(&stream_dict(
            Object::Array(vec![name("ASCII85Decode"), name("FlateDecode")]),
            Some(Object::Array(vec![])),
        ))
        .unwrap();
        assert!(chain.iter().all(|(_, p)| p.is_none()));
    }

    #[test]
    fn test_decode_parms_entries_that_are_not_dictionaries_are_no_parameters() {
        let chain = filter_chain(&stream_dict(
            Object::Array(vec![name("ASCII85Decode"), name("FlateDecode")]),
            Some(Object::Array(vec![Object::Integer(1), Object::Null])),
        ))
        .unwrap();
        assert!(chain.iter().all(|(_, p)| p.is_none()));
    }

    // ---- Tests for extract_ccitt_params ----

    #[test]
    fn test_extract_ccitt_params_none() {
        // Table 11: no /DecodeParms is every default.
        let result = extract_ccitt_params(None).unwrap();
        assert_eq!((result.k, result.columns), (0, 1728));
    }

    #[test]
    fn test_extract_ccitt_params_defaults() {
        let dict = Object::Dictionary(HashMap::new());
        let result = extract_ccitt_params(Some(&dict)).unwrap();
        assert_eq!(result.k, 0); // ISO 32000-1 Table 11 default: Group 3, 1-D
        assert_eq!(result.columns, 1728);
        assert!(result.rows.is_none());
        assert!(!result.black_is_1);
        assert!(!result.end_of_line);
        assert!(!result.encoded_byte_align);
        assert!(result.end_of_block);
    }

    #[test]
    fn test_extract_ccitt_params_custom_values() {
        let mut d = HashMap::new();
        d.insert("K".to_string(), Object::Integer(0));
        d.insert("Columns".to_string(), Object::Integer(1728));
        d.insert("Rows".to_string(), Object::Integer(2376));
        d.insert("BlackIs1".to_string(), Object::Boolean(true));
        d.insert("EndOfLine".to_string(), Object::Boolean(true));
        d.insert("EncodedByteAlign".to_string(), Object::Boolean(true));
        d.insert("EndOfBlock".to_string(), Object::Boolean(false));
        let dict = Object::Dictionary(d);
        let result = extract_ccitt_params(Some(&dict)).unwrap();
        assert_eq!(result.k, 0);
        assert_eq!(result.columns, 1728);
        assert_eq!(result.rows, Some(2376));
        assert!(result.black_is_1);
        assert!(result.end_of_line);
        assert!(result.encoded_byte_align);
        assert!(!result.end_of_block);
    }

    /// Table 11: `/Rows 0` means the height is not predetermined, as an
    /// absent `/Rows` does; it is not an error.
    #[test]
    fn test_ccitt_rows_zero_is_not_predetermined() {
        let d = HashMap::from([
            ("K".to_string(), Object::Integer(-1)),
            ("Columns".to_string(), Object::Integer(8)),
            ("Rows".to_string(), Object::Integer(0)),
        ]);
        assert!(validate_ccitt_dimension(Some(&d), "Rows", 1, "image").is_ok());
        let result = extract_ccitt_params(Some(&Object::Dictionary(d))).unwrap();
        assert_eq!(result.rows, None);
    }

    #[test]
    fn test_extract_ccitt_params_invalid_type() {
        // A /DecodeParms that is not a dictionary gives no parameters, so
        // each takes its Table 11 default.
        let obj = Object::Integer(42);
        let result = extract_ccitt_params(Some(&obj)).unwrap();
        assert_eq!((result.k, result.columns), (0, 1728));
    }

    #[test]
    fn test_extract_ccitt_params_from_array() {
        let mut d = HashMap::new();
        d.insert("K".to_string(), Object::Integer(-1));
        d.insert("Columns".to_string(), Object::Integer(612));
        let dict = Object::Dictionary(d);
        let arr = Object::Array(vec![dict]);
        let result = extract_ccitt_params(Some(&arr)).unwrap();
        assert_eq!(result.k, -1);
        assert_eq!(result.columns, 612);
    }

    // ---- Tests for extract_ccitt_params_with_width ----

    #[test]
    fn test_extract_ccitt_params_with_width_override() {
        // Width override should be used when Columns is absent
        let dict = Object::Dictionary(HashMap::new());
        let result = extract_ccitt_params_with_width(Some(&dict), Some(2550)).unwrap();
        assert_eq!(result.columns, 2550);
    }

    #[test]
    fn test_extract_ccitt_params_with_width_columns_takes_precedence() {
        // Columns in dictionary should take precedence over image_width
        let mut d = HashMap::new();
        d.insert("Columns".to_string(), Object::Integer(1000));
        let dict = Object::Dictionary(d);
        let result = extract_ccitt_params_with_width(Some(&dict), Some(2550)).unwrap();
        assert_eq!(result.columns, 1000);
    }

    /// Table 11: no /DecodeParms means every default, with the image's
    /// width as /Columns.
    #[test]
    fn test_extract_ccitt_params_with_width_none_params() {
        let result = extract_ccitt_params_with_width(None, Some(200)).unwrap();
        assert_eq!(result.k, 0);
        assert_eq!(result.columns, 200);
        assert_eq!(result.rows, None);
        assert!(!result.black_is_1 && !result.end_of_line && !result.encoded_byte_align);
        assert!(result.end_of_block);
    }

    /// Table 11: /Columns defaults to 1728 when nothing else gives it.
    #[test]
    fn test_extract_ccitt_params_with_width_no_override_no_columns() {
        let dict = Object::Dictionary(HashMap::new());
        let result = extract_ccitt_params_with_width(Some(&dict), None).unwrap();
        assert_eq!(result.columns, 1728);
        assert_eq!(
            extract_ccitt_params_with_width(Some(&Object::Null), None)
                .unwrap()
                .columns,
            1728
        );
    }

    // ---- Tests for decode_stream_data_with_decryption ----

    #[test]
    fn test_decode_stream_with_decryption_no_decrypt() {
        let mut dict = HashMap::new();
        dict.insert("Length".to_string(), Object::Integer(5));
        let obj = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"Hello"),
        };
        let decoded = obj.decode_stream_data_with_decryption(None, 0, 0).unwrap();
        assert_eq!(decoded, b"Hello");
    }

    #[test]
    fn test_decode_stream_with_decryption_fn() {
        let mut dict = HashMap::new();
        dict.insert("Length".to_string(), Object::Integer(5));
        let obj = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"Hello"),
        };
        // Simple identity "decryption" function
        let decrypt_fn = |data: &[u8]| -> Result<Vec<u8>> { Ok(data.to_vec()) };
        let decoded = obj
            .decode_stream_data_with_decryption(Some(&decrypt_fn), 1, 0)
            .unwrap();
        assert_eq!(decoded, b"Hello");
    }

    #[test]
    fn test_decode_stream_with_decryption_fn_that_transforms() {
        let mut dict = HashMap::new();
        dict.insert("Length".to_string(), Object::Integer(5));
        let obj = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"\x01\x02\x03"),
        };
        // "Decryption" that XOR-s with 0xFF
        let decrypt_fn =
            |data: &[u8]| -> Result<Vec<u8>> { Ok(data.iter().map(|b| b ^ 0xFF).collect()) };
        let decoded = obj
            .decode_stream_data_with_decryption(Some(&decrypt_fn), 1, 0)
            .unwrap();
        assert_eq!(decoded, vec![0xFE, 0xFD, 0xFC]);
    }

    #[test]
    fn test_decode_stream_with_decryption_fn_error() {
        let mut dict = HashMap::new();
        dict.insert("Length".to_string(), Object::Integer(5));
        let obj = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"Hello"),
        };
        let decrypt_fn =
            |_data: &[u8]| -> Result<Vec<u8>> { Err(Error::InvalidPdf("decrypt fail".into())) };
        let result = obj.decode_stream_data_with_decryption(Some(&decrypt_fn), 1, 0);
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_stream_not_a_stream_with_decryption() {
        let obj = Object::Name("NotAStream".to_string());
        let result = obj.decode_stream_data_with_decryption(None, 0, 0);
        assert!(result.is_err());
        if let Err(Error::InvalidObjectType { expected, found }) = result {
            assert_eq!(expected, "Stream");
            assert_eq!(found, "Name");
        } else {
            panic!("Expected InvalidObjectType error");
        }
    }

    /// Stream data must be returned verbatim. The parser already
    /// consumes the single EOL that follows the `stream` keyword per
    /// ISO 32000-1:2008 §7.3.8.1, so `decode_stream_data` must not
    /// further strip leading CR/LF bytes — that would corrupt binary
    /// streams whose first byte is legitimately 0x0A or 0x0D.
    #[test]
    fn test_decode_stream_preserves_leading_cr_lf() {
        let mut dict = HashMap::new();
        dict.insert("Length".to_string(), Object::Integer(7));
        let obj = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"\r\nHello"),
        };
        let decoded = obj.decode_stream_data().unwrap();
        assert_eq!(decoded, b"\r\nHello");
    }

    #[test]
    fn test_decode_dictionary_as_stream_empty() {
        let dict = HashMap::new();
        let obj = Object::Dictionary(dict);
        let decoded = obj.decode_stream_data().unwrap();
        assert!(decoded.is_empty());
    }

    #[test]
    fn test_decode_stream_with_decode_params() {
        // Test stream with ASCIIHexDecode and DecodeParms (params should be ignored for ASCIIHex)
        let mut dict = HashMap::new();
        dict.insert("Filter".to_string(), Object::Name("ASCIIHexDecode".to_string()));
        let mut decode_params = HashMap::new();
        decode_params.insert("Predictor".to_string(), Object::Integer(1));
        dict.insert("DecodeParms".to_string(), Object::Dictionary(decode_params));
        let obj = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(b"48656C6C6F"),
        };
        let decoded = obj.decode_stream_data().unwrap();
        assert_eq!(decoded, b"Hello");
    }

    // ---- Tests for Object equality ----

    #[test]
    fn test_object_equality() {
        assert_eq!(Object::Null, Object::Null);
        assert_eq!(Object::Boolean(true), Object::Boolean(true));
        assert_ne!(Object::Boolean(true), Object::Boolean(false));
        assert_eq!(Object::Integer(42), Object::Integer(42));
        assert_ne!(Object::Integer(42), Object::Integer(43));
        assert_eq!(Object::String(b"abc".to_vec()), Object::String(b"abc".to_vec()));
        assert_ne!(Object::String(b"abc".to_vec()), Object::String(b"def".to_vec()));
        assert_ne!(Object::Null, Object::Integer(0));
    }

    // ---- Tests for Object::Boolean values ----

    #[test]
    fn test_as_bool_false() {
        assert_eq!(Object::Boolean(false).as_bool(), Some(false));
    }

    // ---- Tests for as_dict on Stream ----

    #[test]
    fn test_as_dict_on_stream_returns_stream_dict() {
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("XObject".to_string()));
        dict.insert("Subtype".to_string(), Object::Name("Image".to_string()));
        let obj = Object::Stream {
            dict: dict.clone(),
            data: bytes::Bytes::from_static(b"image data"),
        };
        let result_dict = obj.as_dict().unwrap();
        assert_eq!(result_dict.len(), 2);
        assert_eq!(result_dict.get("Type").unwrap().as_name(), Some("XObject"));
        assert_eq!(result_dict.get("Subtype").unwrap().as_name(), Some("Image"));
    }

    // ---- Tests for encode_pdf_text_string / Object::text_string ----

    #[test]
    fn test_encode_pdf_text_string_ascii_unchanged() {
        let bytes = encode_pdf_text_string("Hello, world!");
        assert_eq!(bytes, b"Hello, world!");
    }

    #[test]
    fn test_encode_pdf_text_string_latin1_direct_byte() {
        // é = U+00E9 → byte 0xE9 in PDFDocEncoding (same as Latin-1)
        let bytes = encode_pdf_text_string("é");
        assert_eq!(bytes, vec![0xE9_u8]);
    }

    #[test]
    fn test_encode_pdf_text_string_portuguese_accents() {
        // "Lógico" from an earlier report
        let bytes = encode_pdf_text_string("Lógico");
        // L=0x4C  ó=0xF3  g=0x67  i=0x69  c=0x63  o=0x6F
        assert_eq!(bytes, vec![0x4C, 0xF3, 0x67, 0x69, 0x63, 0x6F]);
    }

    #[test]
    fn test_encode_pdf_text_string_all_latin1_supplement() {
        // Every character U+00A1–U+00FF but U+00AD has the same code in
        // PDFDocEncoding (Annex D.2) and is written as that one byte.
        for cp in (0xA1_u8..=0xFF).filter(|&cp| cp != 0xAD) {
            let ch = char::from(cp);
            let s: String = ch.into();
            let bytes = encode_pdf_text_string(&s);
            assert_eq!(bytes, vec![cp], "failed for U+{:04X}", cp);
        }
    }

    #[test]
    fn test_encode_pdf_text_string_cjk_uses_utf16be_with_bom() {
        // 中 = U+4E2D
        let bytes = encode_pdf_text_string("中");
        // BOM 0xFE 0xFF, then U+4E2D as big-endian: 0x4E 0x2D
        assert_eq!(bytes, vec![0xFE, 0xFF, 0x4E, 0x2D]);
    }

    #[test]
    fn test_encode_pdf_text_string_mixed_triggers_utf16be() {
        // If any char is above U+00FF the whole string goes UTF-16BE
        let bytes = encode_pdf_text_string("aé中");
        assert_eq!(&bytes[..2], &[0xFE, 0xFF], "must start with BOM");
        // a=0x0061, é=0x00E9, 中=0x4E2D
        let expected = vec![0xFE, 0xFF, 0x00, 0x61, 0x00, 0xE9, 0x4E, 0x2D];
        assert_eq!(bytes, expected);
    }

    #[test]
    fn test_encode_pdf_text_string_supplementary_plane_surrogate_pair() {
        // 𝄞 (MUSICAL SYMBOL G CLEF) = U+1D11E, encoded in UTF-16 as surrogate pair
        let bytes = encode_pdf_text_string("𝄞");
        assert_eq!(&bytes[..2], &[0xFE, 0xFF], "must start with BOM");
        // UTF-16BE surrogate pair for U+1D11E: 0xD834 0xDD1E
        assert_eq!(bytes, vec![0xFE, 0xFF, 0xD8, 0x34, 0xDD, 0x1E]);
    }

    #[test]
    fn test_object_text_string_accepts_str() {
        match Object::text_string("hello") {
            Object::String(b) => assert_eq!(b, b"hello"),
            _ => panic!("expected String"),
        }
    }

    #[test]
    fn test_object_text_string_accepts_owned_string() {
        let s = String::from("Ångström");
        match Object::text_string(s) {
            Object::String(b) => {
                // Å=0xC5  n=0x6E  g=0x67  s=0x73  t=0x74  r=0x72  ö=0xF6  m=0x6D
                assert_eq!(b, vec![0xC5, 0x6E, 0x67, 0x73, 0x74, 0x72, 0xF6, 0x6D]);
            },
            _ => panic!("expected String"),
        }
    }

    #[test]
    fn test_object_text_string_empty() {
        match Object::text_string("") {
            Object::String(b) => assert!(b.is_empty()),
            _ => panic!("expected String"),
        }
    }
}
