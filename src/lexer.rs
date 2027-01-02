//! PDF lexer (tokenizer).
//!
//! This module provides low-level tokenization of PDF byte streams.
//! It recognizes all PDF token types including numbers, strings, names,
//! keywords, and delimiters.
//!
//! # PDF Syntax Overview
//!
//! PDF uses a PostScript-like syntax with the following token types:
//! - Numbers: integers (42, -123) and reals (3.14, -2.5)
//! - Strings: literal ((Hello)) and hexadecimal (<48656C6C6F>)
//! - Names: identifiers starting with / (/Type, /Pages)
//! - Keywords: true, false, null
//! - Delimiters: `[`, `]`, `<<`, `>>`, `obj`, `endobj`, `stream`, `endstream`
//! - References: indirect object references (10 0 R)
//!
//! Whitespace (space, \t, \r, \n, \0, \f) and comments (% to EOL) are skipped.

// Values read from the file enter here: a cast that truncates, wraps or drops
// a sign turns an out-of-range value into a plausible wrong one.
#![deny(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
use nom::{
    branch::alt,
    bytes::complete::{tag, take_till, take_while},
    character::complete::char,
    combinator::{map, value},
    multi::many0,
    sequence::preceded,
    IResult, Parser,
};

/// Work counters for the tests: how many sub-parsers a token went through
/// and how many `String`s were built to read a number.
#[cfg(test)]
#[path = "_tests/lexer__probe.rs"]
pub(crate) mod probe;

/// Token types recognized by the PDF lexer.
///
/// Tokens are the atomic units of PDF syntax. The parser combines tokens
/// into higher-level objects (dictionaries, arrays, etc.).
#[derive(Debug, PartialEq, Clone)]
pub enum Token<'a> {
    /// Integer number (e.g., 42, -123)
    Integer(i64),

    /// Real (floating-point) number (e.g., 3.14, -2.5, .5)
    Real(f64),

    /// Literal string bytes (e.g., content of "(Hello)")
    /// Note: Escape sequences are NOT decoded at lexer level
    LiteralString(&'a [u8]),

    /// Hexadecimal string bytes (e.g., content of "<48656C6C6F>")
    /// Whitespace is preserved; decoding happens at parser level
    HexString(&'a [u8]),

    /// Name (e.g., "Type" from "/Type")
    /// Note: # escape sequences ARE decoded at lexer level per PDF spec
    Name(String),

    /// Boolean true keyword
    True,

    /// Boolean false keyword
    False,

    /// Null keyword
    Null,

    /// Array start delimiter [
    ArrayStart,

    /// Array end delimiter ]
    ArrayEnd,

    /// Dictionary start delimiter <<
    DictStart,

    /// Dictionary end delimiter >>
    DictEnd,

    /// Indirect object start keyword "obj"
    ObjStart,

    /// Indirect object end keyword "endobj"
    ObjEnd,

    /// Stream start keyword "stream"
    StreamStart,

    /// Stream end keyword "endstream"
    StreamEnd,

    /// Reference keyword "R" (used in "10 0 R")
    R,
}

/// Whether `b` is a PDF white-space character (ISO 32000-1:2008 §7.2.2,
/// Table 1): NUL, TAB, LF, FF, CR or SPACE. Unlike `u8::is_ascii_whitespace`
/// it includes NUL.
pub(crate) fn is_pdf_whitespace(b: u8) -> bool {
    matches!(b, 0x00 | b'\t' | b'\n' | 0x0C | b'\r' | b' ')
}

/// Parse whitespace characters (PDF Ref 1.7, Table 3.1).
///
/// PDF whitespace: space (0x20), tab (0x09), CR (0x0D), LF (0x0A),
/// null (0x00), form feed (0x0C).
///
/// Returns an error if no whitespace is found (requires at least one whitespace char).
fn whitespace(input: &[u8]) -> IResult<&[u8], ()> {
    let (remaining, ws) = take_while(is_pdf_whitespace).parse(input)?;

    // Require at least one whitespace character
    if ws.is_empty() {
        return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Space)));
    }

    Ok((remaining, ()))
}

/// Parse a comment (% to end of line).
///
/// Comments start with % and continue until CR or LF (PDF Ref 1.7, Section 3.1.2).
fn comment(input: &[u8]) -> IResult<&[u8], ()> {
    value((), preceded(char('%'), take_till(|c| c == b'\r' || c == b'\n'))).parse(input)
}

/// Skip all whitespace and comments.
///
/// This is used before parsing each token to handle arbitrary
/// amounts of whitespace and comments between tokens.
#[inline]
pub(crate) fn skip_ws(input: &[u8]) -> IResult<&[u8], &[u8]> {
    let mut remaining = input;

    loop {
        // Try to consume whitespace
        if let Ok((rest, _)) = whitespace(remaining) {
            remaining = rest;
            continue;
        }

        // Try to consume comment
        if let Ok((rest, _)) = comment(remaining) {
            remaining = rest;
            continue;
        }

        // No more whitespace or comments. (Comparing `remaining` with where
        // the pass began compared the whole unconsumed input byte by byte,
        // once per token.)
        break;
    }

    Ok((remaining, input))
}

/// Parse an integer or real number.
///
/// PDF numbers can be:
/// - Integers: 42, -123, +17
/// - Reals: 3.14, -2.5, .5, 0., -.002
///
/// Note: PDF allows leading +/- signs and numbers starting with decimal point.
fn parse_number(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    #[cfg(test)]
    probe::attempt();
    // The number is read from its bytes: an optional sign, digits, and an
    // optional point with digits after it (the shape the spec gives, with the
    // tolerant forms `.5`, `5.` and a bare sign).
    // Of several signs the last counts: `--5` is one number, and read as two
    // it would shift the operands of its operator.
    let sign_len = input
        .iter()
        .take_while(|b| matches!(b, b'+' | b'-'))
        .count();
    let negative = sign_len > 0 && input[sign_len - 1] == b'-';
    let digits_from = |at: usize| {
        input[at..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count()
    };
    let int_len = digits_from(sign_len);
    let int_part = &input[sign_len..sign_len + int_len];
    let point = sign_len + int_len;
    let has_point = input.get(point) == Some(&b'.');
    let frac_len = if has_point { digits_from(point + 1) } else { 0 };
    let frac_part = if has_point {
        &input[point + 1..point + 1 + frac_len]
    } else {
        &input[..0]
    };
    let rest = &input[point + usize::from(has_point) + frac_len..];

    // Must have either an integer part or a point.
    if int_len == 0 && !has_point {
        if sign_len > 0 {
            // Bare sign (e.g., `-` or `+`) without digits — treat as integer 0.
            // This occurs in malformed TJ arrays like `(v)-(e)` where `-` is a bare offset.
            return Ok((rest, Token::Integer(0)));
        }
        return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Digit)));
    }

    if has_point {
        const POW10: [f64; 16] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
        ];
        // Up to 15 digits are exact in an f64 and so is a power of ten up to
        // 1e22, so one division rounds once, to the nearest f64: the value
        // the decimal text parses to.
        let mut num: f64 = if int_len + frac_len <= 15 {
            let mantissa = int_part
                .iter()
                .chain(frac_part)
                .fold(0u64, |acc, b| acc * 10 + u64::from(b - b'0'));
            mantissa as f64 / POW10[frac_len]
        } else {
            #[cfg(test)]
            probe::string_built();
            let mut num_str = String::with_capacity(int_len + frac_len + 3);
            if negative {
                num_str.push('-');
            }
            // The parts are ASCII digits.
            if int_len == 0 {
                num_str.push('0'); // .5 becomes 0.5
            } else {
                num_str.push_str(&String::from_utf8_lossy(int_part));
            }
            num_str.push('.');
            if frac_len == 0 {
                num_str.push('0'); // 5. becomes 5.0
            } else {
                num_str.push_str(&String::from_utf8_lossy(frac_part));
            }
            let parsed: f64 = num_str.parse().map_err(|_| {
                nom::Err::Error(nom::error::Error::new(rest, nom::error::ErrorKind::Digit))
            })?;
            // PDF 32000-1:2008 Annex C.2, Table C.1: real values are bounded to
            // approximately ±3.403×10^38. `f64::from_str` saturates an
            // oversized all-digit literal to `f64::INFINITY` rather than
            // erroring, and that Infinity can poison downstream arithmetic
            // into NaN (e.g. combined with a degenerate CTM component,
            // `0.0 * Infinity`). Clamp to the spec's implementation limit
            // instead of propagating an out-of-spec magnitude.
            return Ok((
                rest,
                Token::Real(if parsed.is_infinite() {
                    f64::from(f32::MAX).copysign(parsed)
                } else {
                    parsed
                }),
            ));
        };
        if negative {
            num = -num;
        }
        Ok((rest, Token::Real(num)))
    } else {
        // Annex C: an integer past the reader's range is still an integer,
        // and the entry it belongs to stays; it saturates at the 64-bit
        // bounds (file offsets past 2^31 are real, so not at 32 bits).
        let magnitude = int_part.iter().try_fold(0i64, |acc, b| {
            acc.checked_mul(10)
                .and_then(|v| v.checked_add(i64::from(b - b'0')))
        });
        let num = match magnitude {
            Some(n) if negative => -n,
            Some(n) => n,
            None if negative => i64::MIN,
            None => i64::MAX,
        };
        Ok((rest, Token::Integer(num)))
    }
}

/// Parse a literal string enclosed in parentheses.
///
/// Literal strings are enclosed in ( and ) (PDF Ref 1.7, Section 3.2.3).
/// They can contain balanced nested parentheses and escape sequences.
///
/// This implementation handles:
/// - Balanced nested parentheses: (Hello (World))
/// - Escape sequences: \n, \r, \t, \b, \f, \\, \(, \), \ddd (octal)
/// - Line continuation: backslash at end of line
///
/// Note: We return the raw bytes including escape sequences.
/// Decoding happens at the parser level.
fn parse_literal_string(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    // Start with opening parenthesis
    let (remaining, _) = char('(')(input)?;

    // Find the balancing `)`. Each step takes the next byte, so the scan
    // always advances and ends at the data's end at the latest.
    //
    // An escape matters to the scan only when the escaped byte is a
    // delimiter: `\(`, `\)` and `\\` are text. The digits of an octal
    // escape `\ddd` are never delimiters, so skipping the one byte after a
    // backslash, whatever it is, finds the same end (§7.3.4.2); the string's
    // content is decoded later.
    let mut depth = 1usize;
    let mut close = None;
    let mut bytes = remaining.iter().enumerate();
    while let Some((i, &b)) = bytes.next() {
        match b {
            b'\\' => {
                bytes.next();
            },
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(i);
                    break;
                }
            },
            _ => {},
        }
    }

    let Some(close) = close else {
        // Unbalanced parentheses: the data ended inside the string. §7.3.4.2
        // requires balance, so the data is corrupt from the opening `(` on
        // and nothing says where the string was meant to end; pdf.js and
        // MuPDF take the end of the data as its end, and so does this
        // lexer. Reporting an error here instead sent the content-stream
        // parser into its one-byte-skip recovery, and every later `(` in
        // the corrupt tail rescanned to the end in turn — quadratic in the
        // tail, 55 s for one page of a 425 KB file.
        return Ok((&remaining[remaining.len()..], Token::LiteralString(remaining)));
    };

    // The content excludes the closing parenthesis.
    Ok((&remaining[close + 1..], Token::LiteralString(&remaining[..close])))
}

/// Parse a hexadecimal string enclosed in angle brackets.
///
/// Hex strings are enclosed in < and > (PDF Ref 1.7, Section 3.2.3).
/// They contain pairs of hex digits representing bytes.
/// Whitespace is ignored. Odd number of digits is padded with 0.
///
/// Examples: <48656C6C6F> = "Hello", <901FA3> = bytes [0x90, 0x1F, 0xA3]
fn parse_hex_string(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    // Must not be a dictionary start (<<)
    if input.len() >= 2 && input[0] == b'<' && input[1] == b'<' {
        return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Tag)));
    }

    // An unterminated hex string likewise runs to the end of the data
    // (§7.3.4.3 wants the closing `>`; when there is none, its absence is
    // the end).
    let (rest, _) = char('<')(input)?;
    let end = rest.iter().position(|&c| c == b'>').unwrap_or(rest.len());
    let after = if end < rest.len() {
        &rest[end + 1..]
    } else {
        &rest[end..]
    };
    Ok((after, Token::HexString(&rest[..end])))
}

/// Decode #XX escape sequences in PDF names.
///
/// PDF Spec: ISO 32000-1:2008, Section 7.3.5 - Name Objects
///
/// Name objects can contain any characters encoded as #XX where XX is a
/// two-digit hexadecimal code. For example, /A#20B becomes "A B".
///
/// # Arguments
///
/// * `name` - The raw name string with potential #XX sequences
///
/// # Returns
///
/// The decoded name string
///
/// # Examples
///
/// ```
/// # use pdf_oxide::lexer::decode_name_escapes;
/// assert_eq!(decode_name_escapes("A#20B#23C"), "A B#C");
/// assert_eq!(decode_name_escapes("Type"), "Type");
/// assert_eq!(decode_name_escapes("A#"), "A#"); // Invalid sequence preserved
/// ```
pub fn decode_name_escapes(name: &str) -> String {
    decode_name_bytes(name.as_bytes())
}

/// The first of the 128 private-use code points that stand for a name byte
/// which is not part of valid UTF-8: byte `b` is `NAME_BYTE_BASE + b`.
const NAME_BYTE_BASE: u32 = 0xF_0000;

/// Decode a name's bytes, as they follow the `/`, into its [`Object::Name`]
/// string. The one decoder for every name the crate reads.
///
/// A name is "a sequence of any characters (8-bit values) except null", and a
/// byte may be written raw or as `#XX` (ISO 32000-1:2008 §7.3.5), so `#XX` is
/// decoded to the byte first and both spellings give one name. The bytes are
/// then read as UTF-8, which §7.3.5 recommends when a name is used as text; a
/// byte that is not part of valid UTF-8 becomes a private-use code point
/// (U+F0080–U+F00FF) that [`name_to_bytes`] turns back into the same byte, so
/// no name is lost or merged with another and every name writes back as it
/// was read.
///
/// [`Object::Name`]: crate::object::Object::Name
pub fn decode_name_bytes(raw: &[u8]) -> String {
    // Most names hold no `#` and are UTF-8 already: one copy, nothing to
    // decode.
    if !raw.contains(&b'#') {
        if let Ok(text) = std::str::from_utf8(raw) {
            return text.to_owned();
        }
    }
    let mut bytes = Vec::with_capacity(raw.len());
    let hex = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    };
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'#' && i + 2 < raw.len() {
            if let (Some(h), Some(l)) = (hex(raw[i + 1]), hex(raw[i + 2])) {
                bytes.push(h * 16 + l);
                i += 3;
                continue;
            }
        }
        bytes.push(raw[i]);
        i += 1;
    }
    let mut out = String::with_capacity(bytes.len());
    for chunk in bytes.utf8_chunks() {
        out.push_str(chunk.valid());
        for &b in chunk.invalid() {
            out.push(char::from_u32(NAME_BYTE_BASE + b as u32).expect("plane 15 private use"));
        }
    }
    out
}

/// Whether `byte` stands for itself in a name (§7.3.5): it is a regular
/// character and not the `#` that begins an escape.
pub(crate) fn is_plain_in_a_name(byte: u8) -> bool {
    byte.is_ascii_graphic()
        && !matches!(
            byte,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%' | b'#'
        )
}

/// The name `name` as a token, `/` and its bytes (see [`name_to_bytes`]),
/// the one writer of names: every byte that is not a regular character — a
/// byte outside 0x21–0x7E, a delimiter `( ) < > [ ] { } / %`, or `#` itself —
/// is written as `#XX`, which "any character that is not a regular character
/// shall be written using" (ISO 32000-1:2008 §7.3.5). [`decode_name_bytes`]
/// reads the token back as `name`.
pub fn name_token(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 1);
    out.push('/');
    for b in name_to_bytes(name) {
        if is_plain_in_a_name(b) {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("#{b:02X}"));
        }
    }
    out
}

/// The bytes of the name `name` as [`decode_name_bytes`] read it: the exact
/// inverse, so a name written back is the name that was read.
pub fn name_to_bytes(name: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(name.len());
    for c in name.chars() {
        match u32::from(c)
            .checked_sub(NAME_BYTE_BASE)
            .and_then(|d| u8::try_from(d).ok())
        {
            Some(b) if b >= 0x80 => out.push(b),
            _ => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            },
        }
    }
    out
}

/// Parse a name starting with /.
///
/// Names are identifiers starting with / (PDF Ref 1.7, Section 3.2.4).
/// They can contain any characters except whitespace and delimiters.
/// Special characters can be encoded as #XX where XX is hex.
///
/// Examples: /Type, /FontName, /A;Name_With-Various***Characters, /A#20B (A B)
///
/// Note: # escape sequences ARE decoded at lexer level per PDF spec.
fn parse_name(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    #[cfg(test)]
    probe::attempt();
    preceded(
        char('/'),
        map(
            take_while(|c: u8| {
                !matches!(
                    c,
                    b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0C | // Whitespace
                    b'/' | b'%' | // Start of name/comment
                    b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' // Delimiters
                )
            }),
            // Empty names (e.g., "/ ") are technically invalid per spec but
            // we allow them in lenient mode for compatibility with malformed PDFs.
            |bytes| Token::Name(decode_name_bytes(bytes)),
        ),
    )
    .parse(input)
}

/// Parse PDF keywords and delimiters.
///
/// Keywords are reserved words in PDF syntax:
/// - Boolean: true, false
/// - Null: null
/// - Object markers: obj, endobj, stream, endstream
/// - Delimiters: [, ], <<, >>
/// - Reference marker: R
///
/// Note: Order matters! Check multi-character keywords before single characters.
/// Also check << before < and >> before >.
fn parse_keyword(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    #[cfg(test)]
    probe::attempt();
    // A keyword begins with one of these bytes. Any other first byte refuses
    // every alternative, and the error is that of the last, `R`, as `alt`
    // returns it; the names, numbers and strings that make most tokens are
    // refused here without trying each keyword.
    if let Some(first) = input.first() {
        if !matches!(
            first,
            b'f' | b't' | b'n' | b'o' | b'e' | b's' | b'<' | b'>' | b'[' | b']' | b'R'
        ) {
            return parse_r_token(input);
        }
    }
    parse_keyword_alternatives(input)
}

fn parse_keyword_alternatives(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    alt((
        // Multi-character keywords (check first)
        keyword(b"false", Token::False),
        keyword(b"true", Token::True),
        keyword(b"null", Token::Null),
        keyword(b"obj", Token::ObjStart),
        keyword(b"endobj", Token::ObjEnd),
        keyword(b"endstream", Token::StreamEnd), // Check before "stream"
        keyword(b"stream", Token::StreamStart),
        // Multi-character delimiters
        value(Token::DictStart, tag(&b"<<"[..])),
        value(Token::DictEnd, tag(&b">>"[..])),
        // Single-character delimiters
        value(Token::ArrayStart, tag(&b"["[..])),
        value(Token::ArrayEnd, tag(&b"]"[..])),
        // Reference marker: must not be followed by alphabetic chars (to avoid matching RG, Re, etc.)
        parse_r_token,
    ))
    .parse(input)
}

/// Match the keyword `word` as a whole token.
///
/// §7.2.2: a keyword is a run of regular characters, so it ends at white
/// space or a delimiter: `truex` is one token, not `true` followed by `x`.
/// As for `R`, only a letter right after the word refuses it: a digit or a
/// second keyword glued on (`endstreamendobj`) is a malformed join that
/// readers split, and is still read as the keyword.
fn keyword<'a>(
    word: &'static [u8],
    token: Token<'a>,
) -> impl FnMut(&'a [u8]) -> IResult<&'a [u8], Token<'a>> {
    move |input: &'a [u8]| {
        let rest = input.strip_prefix(word).ok_or_else(|| {
            nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Tag))
        })?;
        let glued_keyword = word == b"endstream" && rest.starts_with(b"endobj");
        if rest.first().is_some_and(|b| b.is_ascii_alphabetic()) && !glued_keyword {
            return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Tag)));
        }
        Ok((rest, token.clone()))
    }
}

/// Parse the `R` reference marker token.
///
/// Matches a single `R` only when NOT followed by an alphabetic character,
/// preventing false matches on operator names like `RG`, `Re`, `RI`.
fn parse_r_token(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    if input.first() != Some(&b'R') {
        return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Tag)));
    }
    // Ensure R is not followed by an alphabetic character
    if input.len() > 1 && input[1].is_ascii_alphabetic() {
        return Err(nom::Err::Error(nom::error::Error::new(input, nom::error::ErrorKind::Tag)));
    }
    Ok((&input[1..], Token::R))
}

/// Parse a bare identifier as a lenient fallback.
///
/// Some malformed PDFs use identifiers without a leading `/`, for example
/// `OBJR` instead of the spec-correct `/OBJR`. The PDF spec does not define
/// such bare words, but real-world parsers (poppler, pdfjs) treat them as
/// Name tokens to avoid failing on otherwise-recoverable documents. We do
/// the same as a last resort, consuming alphanumeric chars and `_-+*@.!^~`.
fn parse_bare_identifier(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    let (rest, word) = take_while(|c: u8| {
        c.is_ascii_alphanumeric()
            || matches!(c, b'_' | b'-' | b'+' | b'*' | b'@' | b'.' | b'!' | b'^' | b'~')
    })(input)?;
    if word.is_empty() {
        return Err(nom::Err::Error(nom::error::Error::new(
            input,
            nom::error::ErrorKind::TakeWhile1,
        )));
    }
    let name = std::str::from_utf8(word).unwrap_or("");
    Ok((rest, Token::Name(name.to_string())))
}

/// Parse a single PDF token (strict mode).
///
/// This is the main entry point for the lexer. It skips whitespace/comments
/// and then tries to parse any valid PDF token type.
///
/// # Parsing Order
///
/// The order of alternatives matters:
/// 1. Keywords (true/false/null/obj/etc.) - must check before names
/// 2. Names (/Type) - must check before numbers (/ could start a name)
/// 3. Numbers (integers and reals)
/// 4. Strings (literal and hex)
///
/// # Errors
///
/// Returns `Err` if the input doesn't start with a valid token after
/// skipping whitespace.
pub fn token(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    // Skip whitespace first
    let (input, _) = skip_ws(input)?;

    // A byte that can only begin a number, or a name, goes to that reader:
    // no keyword, name or string reader accepts such a token or reports an
    // error that the one reader would not.
    match input.first() {
        Some(b'0'..=b'9' | b'+' | b'-' | b'.') => return parse_number(input),
        Some(b'/') => return parse_name(input),
        _ => {},
    }

    // Then parse token
    alt((
        parse_keyword,        // Check keywords first (true, false, null, etc.)
        parse_name,           // Then names (/Type)
        parse_number,         // Then numbers (42, 3.14)
        parse_literal_string, // Then literal strings
        parse_hex_string,     // Then hex strings
    ))
    .parse(input)
}

/// Parse a single PDF token with lenient bare-identifier fallback.
///
/// Like `token()`, but also accepts bare alphanumeric words (e.g. `OBJR`
/// without the required `/` prefix). Only use this for object-body parsing
/// where malformed PDFs may omit the `/` — **never** in content-stream
/// operator scanning, where bare words are operators, not names.
pub(crate) fn token_lenient(input: &[u8]) -> IResult<&[u8], Token<'_>> {
    // Skip whitespace first
    let (input, _) = skip_ws(input)?;

    // As in `token`: these bytes can only begin a number or a name.
    match input.first() {
        Some(b'0'..=b'9' | b'+' | b'-' | b'.') => return parse_number(input),
        Some(b'/') => return parse_name(input),
        _ => {},
    }

    alt((
        parse_keyword,
        parse_name,
        parse_number,
        parse_literal_string,
        parse_hex_string,
        parse_bare_identifier, // Lenient fallback: bare words like OBJR → Name
    ))
    .parse(input)
}

/// Parse multiple tokens from input.
///
/// This is a convenience function that repeatedly calls `token()` until
/// the input is exhausted or an error occurs.
///
/// Returns a vector of all successfully parsed tokens.
pub fn tokens(input: &[u8]) -> IResult<&[u8], Vec<Token<'_>>> {
    many0(token).parse(input)
}

#[cfg(test)]
#[path = "_tests/lexer__tests.rs"]
mod tests;

/// The number and token readers as they were before numbers were read from
/// their bytes and tokens were dispatched on their first byte: the oracle the
/// current readers must agree with, byte for byte.
#[cfg(test)]
#[path = "_tests/lexer__reference.rs"]
mod reference;

#[cfg(test)]
#[path = "_tests/lexer__number_dispatch_tests.rs"]
mod number_dispatch_tests;
