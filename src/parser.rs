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
                //
                // Only a short way is looked ahead, and the data is copied once
                // its length is known to be right: a file may hold any number
                // of streams whose lengths all reach far into it.
                let blanks = remaining
                    .iter()
                    .take(MAX_BLANKS_BEFORE_ENDSTREAM)
                    .take_while(|&&byte| crate::lexer::is_pdf_whitespace(byte))
                    .count();
                if let Some(remaining) = remaining[blanks..].strip_prefix(b"endstream") {
                    return Ok((remaining, input[..length].to_vec()));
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

/// How much white space may stand between the data of a stream, as long as its
/// `/Length` says, and `endstream`: there should be an end of line (§7.3.8.1).
const MAX_BLANKS_BEFORE_ENDSTREAM: usize = 256;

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
    if depth == 0 {
        VALUES_KEPT.set(0);
    }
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
                        if keeps_another_value() {
                            objects.push(obj);
                        }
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
pub(crate) fn parse_dictionary(input: &[u8], depth: usize) -> IResult<&[u8], Object> {
    if depth == 0 {
        VALUES_KEPT.set(0);
    }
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
                                if keeps_another_value() {
                                    dict.insert(key, value);
                                }
                                remaining = inp;
                            },
                            Err(e) => {
                                // If we can't parse the value, check if it's EOF
                                if inp.is_empty() {
                                    // Incomplete dictionary, return what we have
                                    note_dropped_entry();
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
                            note_dropped_entry();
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

/// The most values the arrays and dictionaries of one object keep, all levels together.
/// A value takes about ninety bytes and may be one byte of a stream that unpacks to
/// hundreds of times its size (`[////…]` is an array of empty names), so what an object
/// holds is not bounded by what the file holds. The largest arrays of real files, the
/// pages or the structure of a long document, have some hundred thousand.
pub(crate) const MAX_VALUES_OF_AN_OBJECT: usize = 2_000_000;

thread_local! {
    /// The values kept so far of the object this thread reads.
    static VALUES_KEPT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many values the array or dictionary this thread read last has kept.
pub(crate) fn values_kept() -> usize {
    VALUES_KEPT.get()
}

/// Whether the object being read keeps one value more. One past
/// [`MAX_VALUES_OF_AN_OBJECT`] is read and let go, so the object still ends where it does.
fn keeps_another_value() -> bool {
    let kept = VALUES_KEPT.get();
    if kept < MAX_VALUES_OF_AN_OBJECT {
        VALUES_KEPT.set(kept + 1);
        return true;
    }
    note_dropped_entry();
    if kept == MAX_VALUES_OF_AN_OBJECT {
        VALUES_KEPT.set(kept + 1);
        crate::extractors::warnings::report_content_skipped(format!(
            "an object holds more than {MAX_VALUES_OF_AN_OBJECT} values; the later ones are \
             left out"
        ));
    }
    false
}

thread_local! {
    /// How many entries of dictionaries this thread has dropped.
    static DROPPED_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What `parse` gives, and whether it left out an entry of a dictionary that it could not read.
pub(crate) fn noting_dropped_entries<T>(parse: impl FnOnce() -> T) -> (T, bool) {
    let before = DROPPED_ENTRIES.get();
    let parsed = parse();
    (parsed, DROPPED_ENTRIES.get() != before)
}

/// Note for [`noting_dropped_entries`] that an entry of a dictionary is lost, or may be as the
/// dictionary has no end.
fn note_dropped_entry() {
    DROPPED_ENTRIES.set(DROPPED_ENTRIES.get().wrapping_add(1));
}

/// Report a dictionary entry dropped because its value could not be read.
fn report_dropped_dictionary_entry(key: &str) {
    note_dropped_entry();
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
#[path = "_tests/parser__tests.rs"]
mod tests;
