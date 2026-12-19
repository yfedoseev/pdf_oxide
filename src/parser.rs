//! PDF object parser.
//!
//! This module provides parsing of PDF objects by combining tokens from the lexer
//! into complete objects (arrays, dictionaries, indirect references, etc.).
//!
//! # Architecture
//!
//! The parser uses a recursive descent approach:
//! 1. Read token from lexer
//! 2. Based on token type, decide how to parse
//! 3. For composite types (arrays, dicts), recursively parse contents
//!
//! # Error Handling
//!
//! All parsing functions return `IResult` from nom. Parse errors contain
//! descriptive messages about what went wrong and where.

// Values read from the file enter here: a cast that truncates, wraps or drops
// a sign turns an out-of-range value into a plausible wrong one.
#![deny(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
use crate::error::{Error, Result};
use crate::lexer::{token, token_lenient, Token};
use crate::object::{Object, ObjectRef};
use nom::IResult;
use std::collections::HashMap;

/// Decode escape sequences in PDF literal strings.
///
/// PDF literal strings (enclosed in parentheses) support escape sequences
/// per ISO 32000-1:2008, Section 7.3.4.2:
///
/// - `\n` → Line Feed (0x0A)
/// - `\r` → Carriage Return (0x0D)
/// - `\t` → Horizontal Tab (0x09)
/// - `\b` → Backspace (0x08)
/// - `\f` → Form Feed (0x0C)
/// - `\(` → Left Parenthesis
/// - `\)` → Right Parenthesis
/// - `\\` → Backslash
/// - `\ddd` → Character with octal code (1-3 digits)
/// - `\<newline>` → Line continuation (ignored)
///
/// # Examples
///
/// ```
/// # use pdf_oxide::parser::decode_literal_string_escapes;
/// let input = b"Section \\247 71.01";
/// let decoded = decode_literal_string_escapes(input);
/// assert_eq!(decoded, b"Section \xa7 71.01"); // \247 = § (section sign)
/// ```
pub fn decode_literal_string_escapes(raw: &[u8]) -> Vec<u8> {
    let mut result = Vec::with_capacity(raw.len());
    let mut i = 0;

    while i < raw.len() {
        if raw[i] == b'\\' && i + 1 < raw.len() {
            match raw[i + 1] {
                // Single character escapes
                b'n' => {
                    result.push(b'\n');
                    i += 2;
                },
                b'r' => {
                    result.push(b'\r');
                    i += 2;
                },
                b't' => {
                    result.push(b'\t');
                    i += 2;
                },
                b'b' => {
                    result.push(8); // Backspace
                    i += 2;
                },
                b'f' => {
                    result.push(12); // Form feed
                    i += 2;
                },
                b'(' => {
                    result.push(b'(');
                    i += 2;
                },
                b')' => {
                    result.push(b')');
                    i += 2;
                },
                b'\\' => {
                    result.push(b'\\');
                    i += 2;
                },
                // Line continuation: \<newline> is ignored
                b'\n' => {
                    i += 2; // Skip backslash and newline
                },
                b'\r' => {
                    // Handle \r or \r\n
                    i += 2;
                    if i < raw.len() && raw[i] == b'\n' {
                        i += 1;
                    }
                },
                // Octal escape: \ddd (1-3 octal digits)
                c if c.is_ascii_digit() && c < b'8' => {
                    let start = i + 1;
                    let mut octal_value = 0u32;
                    let mut octal_len = 0;

                    // Read up to 3 octal digits
                    for j in 0..3 {
                        if start + j < raw.len() {
                            let digit = raw[start + j];
                            if (b'0'..b'8').contains(&digit) {
                                octal_value = octal_value * 8 + (digit - b'0') as u32;
                                octal_len += 1;
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }

                    if octal_len > 0 {
                        // Octal value must fit in a byte
                        result.push((octal_value & 0xFF) as u8);
                        i += 1 + octal_len; // Skip backslash + digits
                    } else {
                        // Not a valid octal, keep backslash as-is
                        result.push(b'\\');
                        i += 1;
                    }
                },
                // §7.3.4.2: "If the character following the REVERSE SOLIDUS
                // is not one of those shown in Table 3, the REVERSE SOLIDUS
                // shall be ignored": the character itself is kept.
                _ => {
                    i += 1;
                },
            }
        } else if raw[i] == b'\r' {
            // §7.3.4.2: an unescaped end-of-line — CR, LF or CR LF — is a
            // single LINE FEED (0Ah).
            result.push(b'\n');
            i += 1;
            if i < raw.len() && raw[i] == b'\n' {
                i += 1;
            }
        } else {
            // Regular character
            result.push(raw[i]);
            i += 1;
        }
    }

    result
}

/// Parse a PDF object from input bytes.
///
/// This is the main entry point for parsing PDF objects. It handles all
/// PDF object types:
/// - Primitives: null, boolean, integer, real, string, name
/// - Composites: array, dictionary
/// - References: indirect object references (10 0 R)
///
/// # Example
///
/// ```
/// use pdf_oxide::parser::parse_object;
///
/// let input = b"[ 1 2 /Name ]";
/// let (remaining, obj) = parse_object(input).unwrap();
/// ```
///
/// # Errors
///
/// Returns `Err` if:
/// - Input is not a valid PDF object
/// - Nested structures are malformed (unclosed arrays/dicts)
/// - Hex strings contain invalid hex digits
pub fn parse_object(input: &[u8]) -> IResult<&[u8], Object> {
    parse_object_at_depth(input, 0)
}

/// How deep `[` and `<<` may nest before the parse is refused.
///
/// Object parsing is recursive descent: `parse_object` → `parse_array` →
/// `parse_object`, and likewise through `parse_dictionary`, so nesting depth
/// is bounded.
///
/// A stack overflow is not a catchable failure: a panic can be caught at an
/// unwind boundary and turned into `Err`, but an overflow aborts the process,
/// so the bound is what keeps deep nesting an ordinary error.
///
/// ISO 32000-1:2008 Annex C (`docs/spec/pdf.md`:41147) makes exceeding an
/// architectural limit an error condition, so refusing the document is the
/// specified response. Annex C.2 (`:41178`) frames its own table as the
/// **minimum** a reader should accommodate, which is why this is set far above
/// anything a real document uses: the deepest nesting in an ordinary PDF is a
/// resource dictionary a handful of levels down, and the page tree — the
/// deepest structure the format encourages — is capped at 50 elsewhere in this
/// crate.
pub(crate) const MAX_OBJECT_DEPTH: usize = 256;

fn parse_object_at_depth(input: &[u8], depth: usize) -> IResult<&[u8], Object> {
    if depth > MAX_OBJECT_DEPTH {
        return Err(nom::Err::Failure(nom::error::Error::new(
            input,
            nom::error::ErrorKind::TooLarge,
        )));
    }
    let (input, tok) = token(input)?;

    match tok {
        Token::Null => Ok((input, Object::Null)),
        Token::True => Ok((input, Object::Boolean(true))),
        Token::False => Ok((input, Object::Boolean(false))),

        Token::Integer(i) => {
            // Could be a plain integer OR the start of an indirect reference (obj_num gen R)
            // Try to parse as reference first

            // Look ahead for generation number
            if let Ok((input2, Token::Integer(gen))) = token(input) {
                // Look ahead for 'R' token
                if let Ok((input3, Token::R)) = token(input2) {
                    // §7.3.10: the object number is a positive integer and the
                    // generation a non-negative one; cast with `as`, one out of
                    // range wrapped onto an object the file never named
                    // (`4294967297 0 R` became object 1). A reference out of
                    // range names nothing, which §7.3.10 reads as null.
                    return match (u32::try_from(i), u16::try_from(gen)) {
                        (Ok(num), Ok(gen)) => {
                            Ok((input3, Object::Reference(ObjectRef::new(num, gen))))
                        },
                        _ => {
                            log::warn!(
                                "indirect reference {i} {gen} R is out of range; read as null"
                            );
                            Ok((input3, Object::Null))
                        },
                    };
                }
            }

            // Not a reference, just a plain integer
            Ok((input, Object::Integer(i)))
        },

        Token::Real(r) => Ok((input, Object::Real(r))),

        Token::LiteralString(bytes) => {
            // Decode escape sequences per ISO 32000-1:2008, Section 7.3.4.2
            let decoded = decode_literal_string_escapes(bytes);
            Ok((input, Object::String(decoded)))
        },

        Token::HexString(hex_bytes) => {
            // Decode hex string to bytes
            match decode_hex(hex_bytes) {
                Ok(decoded) => Ok((input, Object::String(decoded))),
                Err(_) => Err(nom::Err::Failure(nom::error::Error::new(
                    input,
                    nom::error::ErrorKind::Fail,
                ))),
            }
        },

        Token::Name(name) => Ok((input, Object::Name(name))),

        Token::ArrayStart => parse_array(input, depth),

        Token::DictStart => {
            // Parse dictionary, then check if it's followed by a stream
            let (remaining, dict_obj) = parse_dictionary(input, depth)?;

            // Check if next token is 'stream' keyword
            if let Ok((stream_input, Token::StreamStart)) = token(remaining) {
                // This is a stream object
                // Extract the dictionary
                let dict = match dict_obj {
                    Object::Dictionary(d) => d,
                    _ => {
                        // parse_dictionary guarantees Dictionary return type
                        // This should never happen, but handle gracefully if it does
                        return Err(nom::Err::Error(nom::error::Error::new(
                            input,
                            nom::error::ErrorKind::Tag,
                        )));
                    },
                };

                // Parse the stream data
                let (final_input, stream_data) = parse_stream_data(stream_input, &dict)?;

                return Ok((
                    final_input,
                    Object::Stream {
                        dict,
                        data: bytes::Bytes::from(stream_data),
                    },
                ));
            }

            // Not a stream, just return the dictionary
            Ok((remaining, dict_obj))
        },

        _ => {
            // Unexpected token
            Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Tag)))
        },
    }
}

/// Parse stream data after the `stream` keyword.
///
/// Stream data starts after a newline following `stream` and ends with `endstream`.
/// The Length entry in the dictionary tells us how many bytes to read.
///
/// PDF Spec: ISO 32000-1:2008, Section 7.3.8.1 - Stream Objects
/// The keyword stream must be followed by either a CRLF or LF sequence, but not CR alone.
fn parse_stream_data<'a>(
    input: &'a [u8],
    dict: &HashMap<String, Object>,
) -> IResult<&'a [u8], Vec<u8>> {
    // SPEC COMPLIANCE: PDF Spec ISO 32000-1:2008, Section 7.3.8.1 states that
    // the 'stream' keyword must be followed by either CRLF or LF, but NOT CR alone.
    //
    // We accept CR alone in lenient mode for compatibility with malformed PDFs,
    // but log a warning. In strict mode, this should be an error (requires ParserOptions).

    let input = if input.starts_with(b"\r\n") {
        // CRLF - correct per PDF spec
        &input[2..]
    } else if input.starts_with(b"\n") {
        // LF - correct per PDF spec
        &input[1..]
    } else if input.starts_with(b"\r") {
        // CR alone - SPEC VIOLATION
        // PDF Spec ISO 32000-1:2008, Section 7.3.8.1 requires CRLF or LF, not CR alone
        let msg = "SPEC VIOLATION: Stream keyword followed by CR alone (should be CRLF or LF). \
            Accepting in lenient mode for compatibility. \
            PDF Spec: ISO 32000-1:2008, Section 7.3.8.1";
        log::warn!("{}", msg);
        // push into the process-wide structured sink
        // so callers can retrieve via `flatten_warnings()` instead of
        // parsing stderr from `log::warn`.
        crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::SpecViolation,
            page: None,
            message: msg.to_string(),
            spec_section: Some("7.3.8.1"),
        });
        &input[1..]
    } else {
        // No newline after 'stream' - SPEC VIOLATION
        let msg = "SPEC VIOLATION: No newline after stream keyword (should be CRLF or LF). \
            PDF Spec: ISO 32000-1:2008, Section 7.3.8.1";
        log::warn!("{}", msg);
        crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::SpecViolation,
            page: None,
            message: msg.to_string(),
            spec_section: Some("7.3.8.1"),
        });
        input
    };

    // Get the length from the dictionary
    if let Some(length_obj) = dict.get("Length") {
        if let Some(length) = length_obj.as_integer() {
            // A negative /Length is no length: it takes the scan below.
            let length = usize::try_from(length).unwrap_or(usize::MAX);
            if length <= input.len() {
                // Read exactly 'length' bytes
                let stream_data = input[..length].to_vec();
                let remaining = &input[length..];

                // Skip whitespace and expect 'endstream' — the keyword, not
                // merely *a* token.
                //
                // `token` is the general lexer: it returns whatever comes next.
                // Accepting any token here meant a wrong `/Length` was
                // confirmed by whatever happened to sit at the offset it named,
                // and the stream was truncated to that length in silence. The
                // `endstream` scan directly below — which recovers the body
                // correctly — was never reached.
                //
                // `p01_len0.pdf` is the shape: `/Length 0` with a real body.
                // `stream_data` is empty, `remaining` is the whole body
                // starting `%comment line`, the lexer skips the comment and
                // returns `Integer(0)` from the `0 0 0 RG` beneath it, and
                // `LENGTHTEST` is lost in full — `extract_text` returns one
                // byte.
                //
                // ISO 32000-1:2008 Table 5 (`docs/spec/pdf.md`:1606) defines
                // `/Length` as "The number of bytes from the beginning of the
                // line following the keyword stream to the last byte just
                // before the keyword endstream", so the keyword is what makes
                // the declared length true. Anything else there means the
                // length is wrong, which is exactly what the fallback is for.
                let ws_result: nom::IResult<&[u8], &[u8]> =
                    nom::bytes::complete::take_while(|c: u8| c.is_ascii_whitespace())(remaining);
                if let Ok((remaining, _)) = ws_result {
                    if let Ok((remaining, Token::StreamEnd)) = token(remaining) {
                        return Ok((remaining, stream_data));
                    }
                }
            }

            // /Length was wrong — fall back to scanning for 'endstream'
            let msg =
                format!("Stream /Length {} is incorrect, falling back to endstream scan", length);
            log::warn!("{}", msg);
            crate::extractors::warnings::push_global_warning(
                crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::SpecViolation,
                    page: None,
                    message: msg,
                    spec_section: Some("7.3.8.2"),
                },
            );
            if let Some(pos) = find_endstream(input) {
                // Strip trailing CR/LF per PDF spec Section 7.3.8.1
                let mut end = pos;
                if end > 0 && input[end - 1] == b'\n' {
                    end -= 1;
                }
                if end > 0 && input[end - 1] == b'\r' {
                    end -= 1;
                }
                let stream_data = input[..end].to_vec();
                let remaining = &input[pos..];
                let (remaining, _) = token(remaining)?;
                return Ok((remaining, stream_data));
            }
        }
    }

    // SPEC DEVIATION (LOW PRIORITY): PDF Spec ISO 32000-1:2008, Section 7.3.8.1
    // requires stream dictionaries to have a /Length entry. This fallback scans for
    // 'endstream' keyword when /Length is missing or invalid.
    //
    // Rationale: Many malformed PDFs in the wild lack correct /Length values.
    // This heuristic makes parsing more robust at the cost of spec compliance.
    //
    // Proper implementation: Only use this fallback in lenient mode (ParserOptions).
    // In strict mode, should fail with error when /Length is missing/invalid.
    //
    // If no Length or invalid Length, scan for 'endstream' keyword
    // This is less reliable but acts as fallback
    if let Some(pos) = find_endstream(input) {
        // Strip trailing CR/LF per PDF spec Section 7.3.8.1
        let mut end = pos;
        if end > 0 && input[end - 1] == b'\n' {
            end -= 1;
        }
        if end > 0 && input[end - 1] == b'\r' {
            end -= 1;
        }
        let stream_data = input[..end].to_vec();
        let remaining = &input[pos..];

        // Skip 'endstream' keyword
        let (remaining, _) = token(remaining)?;

        return Ok((remaining, stream_data));
    }

    Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Eof)))
}

/// Find the position of 'endstream' keyword in input.
fn find_endstream(input: &[u8]) -> Option<usize> {
    let keyword = b"endstream";
    input
        .windows(keyword.len())
        .position(|window| window == keyword)
}

/// Parse a PDF array: `[ obj1 obj2 ... objN ]`
///
/// Arrays can contain any PDF objects, including nested arrays and dictionaries.
/// Empty arrays are valid: `[]`
///
/// # Example
///
/// ```
/// use pdf_oxide::parser::parse_object;
///
/// let input = b"[ 1 2 /Name (string) [ 3 4 ] ]";
/// let (_, obj) = parse_object(input).unwrap();
/// assert!(obj.as_array().is_some());
/// ```
///
/// # Errors
///
/// Returns `Err` if:
/// - Array is not properly closed with `]`
/// - Array contains malformed objects
fn parse_array(input: &[u8], depth: usize) -> IResult<&[u8], Object> {
    let mut objects = Vec::new();
    let mut remaining = input;

    loop {
        // Try to get next token
        let token_result = token(remaining);

        match token_result {
            Ok((inp, tok)) => {
                // Check for array end
                if tok == Token::ArrayEnd {
                    return Ok((inp, Object::Array(objects)));
                }

                // Otherwise, we need to parse this as an object
                // Put the token back by re-parsing from remaining
                match parse_object_at_depth(remaining, depth + 1) {
                    Ok((inp, obj)) => {
                        objects.push(obj);
                        remaining = inp;
                    },
                    Err(e) => {
                        // If we can't parse an object, check if it's EOF
                        if remaining.is_empty() {
                            // Unclosed array, but return what we have
                            return Ok((remaining, Object::Array(objects)));
                        }
                        return Err(e);
                    },
                }
            },
            Err(nom::Err::Incomplete(_)) | Err(nom::Err::Error(_)) if remaining.is_empty() => {
                // Hit EOF before closing array - return what we have
                return Ok((remaining, Object::Array(objects)));
            },
            Err(e) => return Err(e),
        }
    }
}

/// The dictionary `<< … >>` at the start of `input` (after white space),
/// when it is closed within `input`: the start of a stream object read
/// without its data. `None` when `input` does not start with one or ends
/// before its `>>`, where a read of the whole object is needed.
pub(crate) fn parse_closed_dictionary(input: &[u8]) -> Option<HashMap<String, Object>> {
    let (inp, tok) = token(input).ok()?;
    if tok != Token::DictStart {
        return None;
    }
    let (rest, dict) = parse_dictionary(inp, 0).ok()?;
    let consumed = &input[..input.len() - rest.len()];
    if rest.is_empty() || !consumed.ends_with(b">>") {
        return None;
    }
    match dict {
        Object::Dictionary(d) => Some(d),
        _ => None,
    }
}

/// Parse a PDF dictionary: `<< /Key1 value1 /Key2 value2 ... >>`
///
/// Dictionary keys must be names (starting with /). Values can be any PDF object.
/// Empty dictionaries are valid: `<< >>`
///
/// # Example
///
/// ```
/// use pdf_oxide::parser::parse_object;
///
/// let input = b"<< /Type /Page /Count 3 >>";
/// let (_, obj) = parse_object(input).unwrap();
/// assert!(obj.as_dict().is_some());
/// ```
///
/// # Errors
///
/// Returns `Err` if:
/// - Dictionary is not properly closed with `>>`
/// - A key is not a name
/// - Values are malformed
fn parse_dictionary(input: &[u8], depth: usize) -> IResult<&[u8], Object> {
    let mut dict = HashMap::new();
    let mut remaining = input;

    loop {
        // Try to get next token
        let token_result = token(remaining);

        match token_result {
            Ok((inp, tok)) => {
                // Check for dictionary end
                if tok == Token::DictEnd {
                    return Ok((inp, Object::Dictionary(dict)));
                }

                // Otherwise, expect a name as key
                match tok {
                    Token::Name(key) => {
                        // Parse the value; fall back to lenient token for bare words
                        // (e.g. `OBJR` without a `/` prefix in malformed PDFs)
                        let value_result = parse_object_at_depth(inp, depth + 1).or_else(|_| {
                            token_lenient(inp).and_then(|(inp2, tok)| {
                                if let Token::Name(name) = tok {
                                    Ok((inp2, Object::Name(name)))
                                } else {
                                    Err(nom::Err::Error(nom::error::Error::new(
                                        inp,
                                        nom::error::ErrorKind::Alt,
                                    )))
                                }
                            })
                        });
                        match value_result {
                            // §7.3.7: an entry whose value is null is the
                            // same as an absent entry (and, written twice,
                            // the later one decides).
                            Ok((inp, Object::Null)) => {
                                dict.remove(&key);
                                remaining = inp;
                            },
                            Ok((inp, value)) => {
                                dict.insert(key, value);
                                remaining = inp;
                            },
                            Err(e) => {
                                // If we can't parse the value, check if it's EOF
                                if inp.is_empty() {
                                    // Incomplete dictionary, return what we have
                                    return Ok((inp, Object::Dictionary(dict)));
                                }
                                // Drop the one entry, keep the dictionary.
                                match skip_to_next_dictionary_key(inp) {
                                    Some(rest) => {
                                        report_dropped_dictionary_entry(&key);
                                        remaining = rest;
                                    },
                                    None => return Err(e),
                                }
                            },
                        }
                    },
                    _ => {
                        // Invalid dictionary - key must be a name
                        // But if we hit EOF, return what we have
                        if remaining.is_empty() {
                            return Ok((remaining, Object::Dictionary(dict)));
                        }
                        // A stray value where a key belongs: skip it to the
                        // next key rather than lose every entry.
                        match skip_to_next_dictionary_key(remaining) {
                            Some(rest) if rest.len() < remaining.len() => {
                                report_dropped_dictionary_entry("(a value with no key)");
                                remaining = rest;
                            },
                            _ => {
                                return Err(nom::Err::Error(nom::error::Error::new(
                                    remaining,
                                    nom::error::ErrorKind::Tag,
                                )));
                            },
                        }
                    },
                }
            },
            Err(nom::Err::Incomplete(_)) | Err(nom::Err::Error(_)) if remaining.is_empty() => {
                // Hit EOF before closing dictionary - return what we have
                return Ok((remaining, Object::Dictionary(dict)));
            },
            Err(e) => return Err(e),
        }
    }
}

/// Where parsing a dictionary can resume after an entry it cannot read: the
/// next `/Key` or the closing `>>` at the dictionary's own nesting level.
///
/// A producer wrote `/ProcSet[s ]  [ /PDF /Text ]` — a bracketed junk token,
/// then the real array where the next key belongs. Refusing the whole
/// dictionary lost the page it described, and every word on it; a
/// conforming reader can drop the broken entry and keep the rest, as MuPDF and
/// pdfium do. Arrays, dictionaries and strings are skipped whole, so a `/` or
/// `>>` inside them is not mistaken for the dictionary's own. Dictionaries and
/// arrays are counted apart: a stray `]` closes no `<<`, or resumption would
/// land inside a nested dictionary already parsed once as the failed value,
/// and every nesting level would parse its subtree twice.
///
/// `None` when the input ends first: there is nothing to resume.
fn skip_to_next_dictionary_key(input: &[u8]) -> Option<&[u8]> {
    let mut i = 0;
    let mut dicts = 0usize;
    let mut arrays = 0usize;
    while i < input.len() {
        match input[i] {
            b'(' => {
                // Literal string: balanced parentheses, backslash escapes.
                let mut level = 0usize;
                while i < input.len() {
                    match input[i] {
                        b'\\' => i += 1,
                        b'(' => level += 1,
                        b')' => {
                            level -= 1;
                            if level == 0 {
                                break;
                            }
                        },
                        _ => {},
                    }
                    i += 1;
                }
            },
            b'<' if input.get(i + 1) == Some(&b'<') => {
                dicts += 1;
                i += 1;
            },
            b'<' => {
                // Hex string.
                while i < input.len() && input[i] != b'>' {
                    i += 1;
                }
            },
            b'>' if input.get(i + 1) == Some(&b'>') => {
                if dicts == 0 {
                    return Some(&input[i..]);
                }
                dicts -= 1;
                i += 1;
            },
            b'[' => arrays += 1,
            b']' => arrays = arrays.saturating_sub(1),
            b'/' if dicts == 0 && arrays == 0 => return Some(&input[i..]),
            b'%' => {
                while i < input.len() && input[i] != b'\n' && input[i] != b'\r' {
                    i += 1;
                }
            },
            _ => {},
        }
        i += 1;
    }
    None
}

/// A parse failure described by its kind and a short excerpt of where it
/// happened. nom's own `Debug` and `Display` print the whole unparsed rest of
/// the input as a list of decimal bytes, which made an error message about
/// four times the size of the file after the failure point.
pub(crate) fn describe_nom_error(e: &nom::Err<nom::error::Error<&[u8]>>) -> String {
    match e {
        nom::Err::Incomplete(_) => "the input ended early".to_string(),
        nom::Err::Error(err) | nom::Err::Failure(err) => {
            let excerpt: String = String::from_utf8_lossy(&err.input[..err.input.len().min(16)])
                .chars()
                .map(|c| if c.is_control() { '.' } else { c })
                .collect();
            format!("{:?} at {excerpt:?}", err.code)
        },
    }
}

/// Report a dictionary entry dropped because its value could not be read.
fn report_dropped_dictionary_entry(key: &str) {
    let message = format!(
        "dictionary entry /{key} could not be parsed and was dropped; the rest of \
         the dictionary was kept"
    );
    log::warn!("{message}");
    crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::SpecViolation,
        page: None,
        message,
        spec_section: Some("7.3.7"),
    });
}

/// Decode a hex string to bytes.
///
/// PDF hex strings contain pairs of hexadecimal digits representing bytes.
/// Whitespace is ignored. If there's an odd number of hex digits, the last
/// digit is padded with 0.
///
/// # Example
///
/// ```
/// use pdf_oxide::parser::decode_hex;
///
/// let decoded = decode_hex(b"48656C6C6F").unwrap();
/// assert_eq!(decoded, b"Hello");
/// ```
///
/// # Errors
///
/// Returns `Err` if:
/// - Input contains non-hex, non-whitespace characters
/// - Hex digit parsing fails
pub fn decode_hex(hex_bytes: &[u8]) -> Result<Vec<u8>> {
    // §7.3.4.3: white space (Table 1, NUL included) is ignored.
    let hex_str: Vec<u8> = hex_bytes
        .iter()
        .filter(|&&c| !crate::lexer::is_pdf_whitespace(c))
        .copied()
        .collect();

    // Handle empty hex string
    if hex_str.is_empty() {
        return Ok(Vec::new());
    }

    // Per PDF spec ISO 32000-1:2008 §7.3.4.3: non-hex characters are treated as 0
    fn hex_val(b: u8) -> u8 {
        match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => 0, // Non-hex chars treated as 0 per spec
        }
    }

    let mut result = Vec::with_capacity(hex_str.len() / 2 + 1);

    // Process pairs of hex digits
    for chunk in hex_str.chunks(2) {
        match chunk.len() {
            2 => {
                let byte = (hex_val(chunk[0]) << 4) | hex_val(chunk[1]);
                result.push(byte);
            },
            1 => {
                // Odd number of hex digits - pad last digit with 0
                let byte = hex_val(chunk[0]) << 4;
                result.push(byte);
            },
            _ => {
                // chunks(2) guarantees max 2 elements, this should never execute
                return Err(Error::ParseError {
                    offset: 0,
                    reason: "Invalid hex string chunk size".to_string(),
                });
            },
        }
    }

    Ok(result)
}

#[cfg(test)]
mod tests {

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
            crate::test_clock::thread_cpu().saturating_sub(started)
                < std::time::Duration::from_secs(5),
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
}
