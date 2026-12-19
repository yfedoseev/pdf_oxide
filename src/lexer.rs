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
pub(crate) mod probe {
    use std::cell::Cell;
    thread_local! {
        static ATTEMPTS: Cell<usize> = const { Cell::new(0) };
        static STRINGS: Cell<usize> = const { Cell::new(0) };
    }
    pub(crate) fn attempt() {
        ATTEMPTS.with(|c| c.set(c.get() + 1));
    }
    pub(crate) fn string_built() {
        STRINGS.with(|c| c.set(c.get() + 1));
    }
    /// (sub-parser attempts, number strings built) since the last call.
    pub(crate) fn take() -> (usize, usize) {
        (ATTEMPTS.with(|c| c.replace(0)), STRINGS.with(|c| c.replace(0)))
    }
}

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
    let sign_len = usize::from(matches!(input.first(), Some(b'+' | b'-')));
    let negative = input.first() == Some(&b'-');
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
        if sign_len == 1 {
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
        let regular = (0x21..=0x7E).contains(&b)
            && !matches!(
                b,
                b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%' | b'#'
            );
        if regular {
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
mod tests {

    /// Refusing a token by its first byte answers as trying every keyword does.
    #[test]
    fn test_a_keyword_refused_by_its_first_byte_is_refused_as_the_alternatives_refuse_it() {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        let tail: Vec<u8> = b"aeRtrusdlfn<>[] /\n\t0Rx(".to_vec();
        for &a in &alphabet {
            let one = [a];
            assert_eq!(parse_keyword(&one), parse_keyword_alternatives(&one), "{one:?}");
            for &b in &tail {
                let two = [a, b];
                assert_eq!(parse_keyword(&two), parse_keyword_alternatives(&two), "{two:?}");
                for &c in &tail {
                    let three = [a, b, c];
                    assert_eq!(
                        parse_keyword(&three),
                        parse_keyword_alternatives(&three),
                        "{three:?}"
                    );
                }
            }
        }
        assert_eq!(parse_keyword(b""), parse_keyword_alternatives(b""));
        for word in [
            "true ",
            "false]",
            "null/",
            "obj ",
            "endobj",
            "endstream",
            "stream\r\n",
            "R ",
            "RG ",
            "<<a",
            ">>",
            "Rx",
        ] {
            assert_eq!(
                parse_keyword(word.as_bytes()),
                parse_keyword_alternatives(word.as_bytes()),
                "{word:?}"
            );
        }
    }

    #[test]
    fn test_a_keyword_glued_to_letters_is_one_token() {
        assert_eq!(token_lenient(b"truex").unwrap().1, Token::Name("truex".to_string()));
        assert_eq!(token_lenient(b"objfoo").unwrap().1, Token::Name("objfoo".to_string()));
        assert_eq!(token(b"true]").unwrap().1, Token::True);
        assert_eq!(token(b"null").unwrap().1, Token::Null);
        // A second keyword glued on is the malformed join readers split.
        assert_eq!(token(b"endstreamendobj").unwrap(), (&b"endobj"[..], Token::StreamEnd));
    }

    #[test]
    fn test_an_integer_past_the_64_bit_range_saturates() {
        assert_eq!(token(b"99999999999999999999 ").unwrap().1, Token::Integer(i64::MAX));
        assert_eq!(token(b"-99999999999999999999 ").unwrap().1, Token::Integer(i64::MIN));
        assert_eq!(token(b"2147483648 ").unwrap().1, Token::Integer(2_147_483_648));
    }
    use super::*;

    /// Table 1's six white-space characters, NUL included; nothing else.
    #[test]
    fn test_is_pdf_whitespace() {
        for b in [0x00u8, 0x09, 0x0A, 0x0C, 0x0D, 0x20] {
            assert!(is_pdf_whitespace(b), "{b:#04x}");
        }
        for b in [0x0Bu8, b'a', b'>', 0xA0] {
            assert!(!is_pdf_whitespace(b), "{b:#04x}");
        }
    }

    /// Raw and `#XX` spellings are one name; UTF-8 reads as UTF-8.
    #[test]
    fn test_decode_name_bytes_spellings_agree() {
        assert_eq!(decode_name_bytes(b"Caf\xE9"), decode_name_bytes(b"Caf#E9"));
        assert_eq!(decode_name_bytes(b"Caf#C3#A9"), "Café");
        assert_eq!(decode_name_bytes(b"Caf\xC3\xA9"), "Café");
        assert_eq!(decode_name_bytes(b"A#2"), "A#2");
        assert_eq!(decode_name_bytes(b"A#zz"), "A#zz");
    }

    /// Every name writes back as the bytes it was read from.
    #[test]
    fn test_name_to_bytes_inverts_decode_name_bytes() {
        for raw in [
            &b"Caf\xE9"[..],
            b"\xCB\xCE\xCC\xE5",
            b"Caf\xC3\xA9",
            b"Plain",
            b"\xFF\x80",
        ] {
            assert_eq!(name_to_bytes(&decode_name_bytes(raw)), raw);
        }
    }

    // 3.14 is a common PDF test value, not trying to use PI constant
    #[allow(clippy::approx_constant)]
    fn _allow_approx_const() {}

    // ========================================================================
    // Basic Token Tests
    // ========================================================================

    #[test]
    fn test_parse_positive_integer() {
        let result = token(b"42");
        assert_eq!(result, Ok((&b""[..], Token::Integer(42))));
    }

    #[test]
    fn test_parse_negative_integer() {
        let result = token(b"-123");
        assert_eq!(result, Ok((&b""[..], Token::Integer(-123))));
    }

    #[test]
    fn test_parse_zero() {
        let result = token(b"0");
        assert_eq!(result, Ok((&b""[..], Token::Integer(0))));
    }

    #[test]
    #[allow(clippy::approx_constant)]
    fn test_parse_positive_real() {
        let result = token(b"3.14");
        assert_eq!(result, Ok((&b""[..], Token::Real(3.14))));
    }

    #[test]
    fn test_parse_negative_real() {
        let result = token(b"-2.5");
        assert_eq!(result, Ok((&b""[..], Token::Real(-2.5))));
    }

    #[test]
    fn test_parse_real_starting_with_dot() {
        let result = token(b".5");
        assert_eq!(result, Ok((&b""[..], Token::Real(0.5))));
    }

    #[test]
    fn test_parse_real_ending_with_dot() {
        let result = token(b"5.");
        assert_eq!(result, Ok((&b""[..], Token::Real(5.0))));
    }

    #[test]
    fn test_parse_negative_real_starting_with_dot() {
        let result = token(b"-.002");
        assert_eq!(result, Ok((&b""[..], Token::Real(-0.002))));
    }

    /// A real literal with enough digits to overflow `f64` (well past the
    /// PDF 32000-1 Annex C.2 implementation limit of ±3.403×10^38) must
    /// clamp to a finite value instead of becoming `Infinity` — an infinite
    /// coordinate can poison downstream arithmetic into NaN.
    #[test]
    fn test_parse_oversized_real_clamps_to_finite() {
        let huge = "9".repeat(400) + ".0";
        let (rest, tok) = token(huge.as_bytes()).unwrap();
        assert!(rest.is_empty());
        match tok {
            Token::Real(n) => assert!(n.is_finite(), "expected a finite clamp, got {n}"),
            other => panic!("expected Token::Real, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_oversized_negative_real_clamps_to_finite_negative() {
        let huge = "-".to_string() + &"9".repeat(400) + ".0";
        let (rest, tok) = token(huge.as_bytes()).unwrap();
        assert!(rest.is_empty());
        match tok {
            Token::Real(n) => {
                assert!(n.is_finite() && n < 0.0, "expected a finite negative clamp, got {n}")
            },
            other => panic!("expected Token::Real, got {other:?}"),
        }
    }

    // ========================================================================
    // String Tests
    // ========================================================================

    #[test]
    fn test_parse_literal_string() {
        let result = token(b"(Hello)");
        assert_eq!(result, Ok((&b""[..], Token::LiteralString(b"Hello"))));
    }

    #[test]
    fn test_parse_literal_string_with_spaces() {
        let result = token(b"(Hello World)");
        assert_eq!(result, Ok((&b""[..], Token::LiteralString(b"Hello World"))));
    }

    #[test]
    fn test_parse_literal_string_with_nested_parens() {
        let result = token(b"(Hello (nested) World)");
        assert_eq!(result, Ok((&b""[..], Token::LiteralString(b"Hello (nested) World"))));
    }

    /// `<<` opens a dictionary, never a hex string: the hex-string parser
    /// must decline it, or the most common token in a file is misread.
    #[test]
    fn test_a_dictionary_open_is_not_a_hex_string() {
        assert!(parse_hex_string(b"<< /Type /Page >>").is_err());
        assert!(parse_hex_string(b"<<").is_err());
    }

    /// The hex-string forms around the guard: digits, empty, a single
    /// (odd-count) digit, whitespace inside, and a `<` at the end of data.
    #[test]
    fn test_hex_string_forms() {
        let hex = |input: &'static [u8]| match parse_hex_string(input) {
            Ok((_, Token::HexString(h))) => h.to_vec(),
            other => panic!("{input:?}: {other:?}"),
        };
        assert_eq!(hex(b"<4A6A>"), b"4A6A");
        assert_eq!(hex(b"<>"), b"");
        assert_eq!(hex(b"<0>"), b"0");
        assert_eq!(hex(b"< 4A 6A >"), b" 4A 6A ");
        assert_eq!(hex(b"<"), b"", "unterminated at end of data");
    }

    #[test]
    fn test_parse_literal_string_with_escape() {
        let result = token(b"(Line1\\nLine2)");
        assert_eq!(result, Ok((&b""[..], Token::LiteralString(b"Line1\\nLine2"))));
    }

    #[test]
    fn test_parse_literal_string_with_escaped_paren() {
        let result = token(b"(Open \\( Close \\))");
        assert_eq!(result, Ok((&b""[..], Token::LiteralString(b"Open \\( Close \\)"))));
    }

    // A literal string's extent is found by its parentheses (§7.3.4.2); an
    // escape only matters to the scan when the escaped byte is a delimiter.
    // These pin the boundaries: a backslash as the last byte of the data, an
    // octal escape of one, two or three digits closing the string or running
    // into the end of the data, and an escaped backslash before the `)`.

    #[test]
    fn test_literal_string_backslash_at_end_of_data() {
        assert_eq!(token(b"(abc\\"), Ok((&b""[..], Token::LiteralString(b"abc\\"))));
        assert_eq!(token(b"(\\"), Ok((&b""[..], Token::LiteralString(b"\\"))));
    }

    #[test]
    fn test_literal_string_octal_escapes_before_the_close() {
        assert_eq!(token(b"(a\\1)x"), Ok((&b"x"[..], Token::LiteralString(b"a\\1"))));
        assert_eq!(token(b"(a\\12)x"), Ok((&b"x"[..], Token::LiteralString(b"a\\12"))));
        assert_eq!(token(b"(a\\123)x"), Ok((&b"x"[..], Token::LiteralString(b"a\\123"))));
        // A fourth digit is text after the escape.
        assert_eq!(token(b"(\\1234)x"), Ok((&b"x"[..], Token::LiteralString(b"\\1234"))));
    }

    #[test]
    fn test_literal_string_octal_escape_at_end_of_data() {
        assert_eq!(token(b"(a\\1"), Ok((&b""[..], Token::LiteralString(b"a\\1"))));
        assert_eq!(token(b"(a\\12"), Ok((&b""[..], Token::LiteralString(b"a\\12"))));
        assert_eq!(token(b"(a\\123"), Ok((&b""[..], Token::LiteralString(b"a\\123"))));
    }

    #[test]
    fn test_literal_string_escaped_backslash_then_close() {
        // `\\` is one escaped backslash, so the `)` after it closes.
        assert_eq!(token(b"(a\\\\)b)"), Ok((&b"b)"[..], Token::LiteralString(b"a\\\\"))));
        // `\)` is an escaped paren; the string runs to the next one.
        assert_eq!(token(b"(a\\)b)c"), Ok((&b"c"[..], Token::LiteralString(b"a\\)b"))));
    }

    #[test]
    fn test_literal_string_nesting_depth_is_counted() {
        assert_eq!(token(b"((a)(b))c"), Ok((&b"c"[..], Token::LiteralString(b"(a)(b)"))));
        assert_eq!(token(b"(((x)))y"), Ok((&b"y"[..], Token::LiteralString(b"((x))"))));
    }

    #[test]
    fn test_hex_string_refuses_a_dictionary_start() {
        // The caller tries `<<` first; the guard is what keeps this one
        // function from reading a dictionary as a hex string on its own.
        assert!(parse_hex_string(b"<</A 1>>").is_err());
        assert_eq!(parse_hex_string(b"<41>x"), Ok((&b"x"[..], Token::HexString(b"41"))));
        assert_eq!(parse_hex_string(b"<41"), Ok((&b""[..], Token::HexString(b"41"))));
    }

    #[test]
    fn test_parse_empty_literal_string() {
        let result = token(b"()");
        assert_eq!(result, Ok((&b""[..], Token::LiteralString(b""))));
    }

    #[test]
    fn test_parse_hex_string() {
        let result = token(b"<48656C6C6F>");
        assert_eq!(result, Ok((&b""[..], Token::HexString(b"48656C6C6F"))));
    }

    #[test]
    fn test_parse_hex_string_with_whitespace() {
        let result = token(b"<48 65 6C 6C 6F>");
        assert_eq!(result, Ok((&b""[..], Token::HexString(b"48 65 6C 6C 6F"))));
    }

    #[test]
    fn test_parse_empty_hex_string() {
        let result = token(b"<>");
        assert_eq!(result, Ok((&b""[..], Token::HexString(b""))));
    }

    // ========================================================================
    // Name Tests
    // ========================================================================

    #[test]
    fn test_parse_name() {
        let result = token(b"/Type");
        assert_eq!(result, Ok((&b""[..], Token::Name("Type".to_string()))));
    }

    #[test]
    fn test_parse_name_with_special_chars() {
        let result = token(b"/A;Name_With-Various***Characters");
        assert_eq!(
            result,
            Ok((&b""[..], Token::Name("A;Name_With-Various***Characters".to_string())))
        );
    }

    #[test]
    fn test_parse_empty_name() {
        // Empty name is technically invalid per spec but we accept in lenient mode
        let result = token(b"/ ");
        assert_eq!(result, Ok((&b" "[..], Token::Name("".to_string()))));
    }

    #[test]
    fn test_parse_name_with_hex_escape() {
        // /A#20B should decode to "A B"
        let result = token(b"/A#20B");
        assert_eq!(result, Ok((&b""[..], Token::Name("A B".to_string()))));
    }

    #[test]
    fn test_parse_name_with_multiple_hex_escapes() {
        // /A#20B#23C should decode to "A B#C"
        let result = token(b"/A#20B#23C");
        assert_eq!(result, Ok((&b""[..], Token::Name("A B#C".to_string()))));
    }

    #[test]
    fn test_parse_name_with_invalid_hex_escape() {
        // /A#ZZ has invalid hex - should keep # literal
        let result = token(b"/A#ZZ");
        assert_eq!(result, Ok((&b""[..], Token::Name("A#ZZ".to_string()))));
    }

    #[test]
    fn test_decode_name_escapes_directly() {
        // Test the decoder function directly
        assert_eq!(decode_name_escapes("Type"), "Type");
        assert_eq!(decode_name_escapes("A#20B"), "A B");
        assert_eq!(decode_name_escapes("A#20B#23C"), "A B#C");
        assert_eq!(decode_name_escapes("A#"), "A#"); // Invalid - # at end
        assert_eq!(decode_name_escapes("A#2"), "A#2"); // Invalid - only 1 digit
        assert_eq!(decode_name_escapes("A#ZZ"), "A#ZZ"); // Invalid hex
    }

    // ========================================================================
    // Keyword Tests
    // ========================================================================

    #[test]
    fn test_parse_true() {
        let result = token(b"true");
        assert_eq!(result, Ok((&b""[..], Token::True)));
    }

    #[test]
    fn test_parse_false() {
        let result = token(b"false");
        assert_eq!(result, Ok((&b""[..], Token::False)));
    }

    #[test]
    fn test_parse_null() {
        let result = token(b"null");
        assert_eq!(result, Ok((&b""[..], Token::Null)));
    }

    #[test]
    fn test_parse_array_start() {
        let result = token(b"[");
        assert_eq!(result, Ok((&b""[..], Token::ArrayStart)));
    }

    #[test]
    fn test_parse_array_end() {
        let result = token(b"]");
        assert_eq!(result, Ok((&b""[..], Token::ArrayEnd)));
    }

    #[test]
    fn test_parse_dict_start() {
        let result = token(b"<<");
        assert_eq!(result, Ok((&b""[..], Token::DictStart)));
    }

    #[test]
    fn test_parse_dict_end() {
        let result = token(b">>");
        assert_eq!(result, Ok((&b""[..], Token::DictEnd)));
    }

    #[test]
    fn test_parse_obj_start() {
        let result = token(b"obj");
        assert_eq!(result, Ok((&b""[..], Token::ObjStart)));
    }

    #[test]
    fn test_parse_obj_end() {
        let result = token(b"endobj");
        assert_eq!(result, Ok((&b""[..], Token::ObjEnd)));
    }

    #[test]
    fn test_parse_stream_start() {
        let result = token(b"stream");
        assert_eq!(result, Ok((&b""[..], Token::StreamStart)));
    }

    #[test]
    fn test_parse_stream_end() {
        let result = token(b"endstream");
        assert_eq!(result, Ok((&b""[..], Token::StreamEnd)));
    }

    #[test]
    fn test_parse_reference_marker() {
        let result = token(b"R");
        assert_eq!(result, Ok((&b""[..], Token::R)));
    }

    // ========================================================================
    // Whitespace and Comment Tests
    // ========================================================================

    #[test]
    fn test_skip_leading_whitespace() {
        let result = token(b"  \n\t42");
        assert_eq!(result, Ok((&b""[..], Token::Integer(42))));
    }

    #[test]
    fn test_skip_comment() {
        let result = token(b"% This is a comment\n42");
        assert_eq!(result, Ok((&b""[..], Token::Integer(42))));
    }

    #[test]
    fn test_skip_multiple_comments() {
        let result = token(b"% Comment 1\n% Comment 2\n42");
        assert_eq!(result, Ok((&b""[..], Token::Integer(42))));
    }

    #[test]
    fn test_skip_mixed_whitespace_and_comments() {
        let result = token(b"  % Comment\n  \t% Another\n  42");
        assert_eq!(result, Ok((&b""[..], Token::Integer(42))));
    }

    // ========================================================================
    // Edge Cases
    // ========================================================================

    #[test]
    fn test_multiple_tokens() {
        let input = b"42 /Type (Hello) true";
        let (input, tok1) = token(input).unwrap();
        assert_eq!(tok1, Token::Integer(42));

        let (input, tok2) = token(input).unwrap();
        assert_eq!(tok2, Token::Name("Type".to_string()));

        let (input, tok3) = token(input).unwrap();
        assert_eq!(tok3, Token::LiteralString(b"Hello"));

        let (input, tok4) = token(input).unwrap();
        assert_eq!(tok4, Token::True);
        assert_eq!(input, &b""[..]);
    }

    #[test]
    fn test_tokens_function() {
        let input = b"42 /Type (Hello) true";
        let (remaining, toks) = tokens(input).unwrap();
        assert_eq!(remaining, &b""[..]);
        assert_eq!(toks.len(), 4);
        assert_eq!(toks[0], Token::Integer(42));
        assert_eq!(toks[1], Token::Name("Type".to_string()));
        assert_eq!(toks[2], Token::LiteralString(b"Hello"));
        assert_eq!(toks[3], Token::True);
    }

    #[test]
    fn test_dict_vs_hex_string() {
        // << should parse as dict start, not hex string
        let result = token(b"<<");
        assert_eq!(result, Ok((&b""[..], Token::DictStart)));

        // < should parse as hex string
        let result = token(b"<ABC>");
        assert_eq!(result, Ok((&b""[..], Token::HexString(b"ABC"))));
    }

    #[test]
    fn test_complex_pdf_snippet() {
        // Realistic PDF snippet
        let input = b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj";
        let (input, tok1) = token(input).unwrap();
        assert_eq!(tok1, Token::Integer(1));

        let (input, tok2) = token(input).unwrap();
        assert_eq!(tok2, Token::Integer(0));

        let (input, tok3) = token(input).unwrap();
        assert_eq!(tok3, Token::ObjStart);

        let (input, tok4) = token(input).unwrap();
        assert_eq!(tok4, Token::DictStart);

        let (input, tok5) = token(input).unwrap();
        assert_eq!(tok5, Token::Name("Type".to_string()));

        let (input, tok6) = token(input).unwrap();
        assert_eq!(tok6, Token::Name("Catalog".to_string()));

        let (input, tok7) = token(input).unwrap();
        assert_eq!(tok7, Token::Name("Pages".to_string()));

        let (input, tok8) = token(input).unwrap();
        assert_eq!(tok8, Token::Integer(2));

        let (input, tok9) = token(input).unwrap();
        assert_eq!(tok9, Token::Integer(0));

        let (input, tok10) = token(input).unwrap();
        assert_eq!(tok10, Token::R);

        let (input, tok11) = token(input).unwrap();
        assert_eq!(tok11, Token::DictEnd);

        let (input, tok12) = token(input).unwrap();
        assert_eq!(tok12, Token::ObjEnd);

        assert_eq!(input, &b""[..]);
    }

    #[test]
    fn test_real_vs_integer_distinction() {
        // These should parse as integers
        assert!(matches!(token(b"0").unwrap().1, Token::Integer(0)));
        assert!(matches!(token(b"42").unwrap().1, Token::Integer(42)));
        assert!(matches!(token(b"-123").unwrap().1, Token::Integer(-123)));

        // These should parse as reals
        assert!(matches!(token(b"0.0").unwrap().1, Token::Real(_)));
        assert!(matches!(token(b"3.14").unwrap().1, Token::Real(_)));
        assert!(matches!(token(b".5").unwrap().1, Token::Real(_)));
        assert!(matches!(token(b"5.").unwrap().1, Token::Real(_)));
    }
}

/// The number and token readers as they were before numbers were read from
/// their bytes and tokens were dispatched on their first byte: the oracle the
/// current readers must agree with, byte for byte.
#[cfg(test)]
mod reference {
    use super::*;
    use nom::{
        character::complete::{digit1, one_of},
        combinator::opt,
    };

    pub(super) fn parse_number(input: &[u8]) -> IResult<&[u8], Token<'_>> {
        let (input, sign) = opt(one_of("+-")).parse(input)?;
        let (input, int_part) = opt(digit1).parse(input)?;
        let (input, frac_part) = opt(preceded(char('.'), opt(digit1))).parse(input)?;
        if int_part.is_none() && frac_part.is_none() {
            if sign.is_some() {
                return Ok((input, Token::Integer(0)));
            }
            return Err(nom::Err::Error(nom::error::Error::new(
                input,
                nom::error::ErrorKind::Digit,
            )));
        }
        if frac_part.is_some() {
            let mut num_str = String::new();
            if sign == Some('-') {
                num_str.push('-');
            }
            if let Some(int) = int_part {
                num_str.push_str(std::str::from_utf8(int).unwrap());
            } else {
                num_str.push('0');
            }
            num_str.push('.');
            if let Some(Some(frac)) = frac_part {
                num_str.push_str(std::str::from_utf8(frac).unwrap());
            } else {
                num_str.push('0');
            }
            let mut num: f64 = num_str.parse().unwrap();
            if num.is_infinite() {
                num = f64::from(f32::MAX).copysign(num);
            }
            Ok((input, Token::Real(num)))
        } else {
            let int_str = std::str::from_utf8(int_part.unwrap()).unwrap();
            let negative = sign == Some('-');
            let num: i64 = match int_str.parse::<i64>() {
                Ok(n) if negative => -n,
                Ok(n) => n,
                Err(_) if negative => i64::MIN,
                Err(_) => i64::MAX,
            };
            Ok((input, Token::Integer(num)))
        }
    }

    pub(super) fn token(input: &[u8]) -> IResult<&[u8], Token<'_>> {
        let (input, _) = skip_ws(input)?;
        alt((parse_keyword, parse_name, parse_number, parse_literal_string, parse_hex_string))
            .parse(input)
    }

    pub(super) fn token_lenient(input: &[u8]) -> IResult<&[u8], Token<'_>> {
        let (input, _) = skip_ws(input)?;
        alt((
            parse_keyword,
            parse_name,
            parse_number,
            parse_literal_string,
            parse_hex_string,
            parse_bare_identifier,
        ))
        .parse(input)
    }
}

#[cfg(test)]
mod number_dispatch_tests {
    use super::*;

    /// Debug text tells `-0.0` from `0.0` and shows the exact remainder.
    fn same<T: std::fmt::Debug>(a: &T, b: &T, input: &[u8]) {
        assert_eq!(format!("{a:?}"), format!("{b:?}"), "{:?}", String::from_utf8_lossy(input));
    }

    fn corpus() -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        let alphabet: &[u8] = b"0159+-. e/R(<>[%\n\x00\xe9";
        for &a in alphabet {
            out.push(vec![a]);
            for &b in alphabet {
                out.push(vec![a, b]);
                for &c in alphabet {
                    out.push(vec![a, b, c]);
                }
            }
        }
        let long_nines = "9".repeat(400);
        for s in [
            "",
            ".",
            "-",
            "+",
            "-.",
            "+.",
            "--1",
            "-+1",
            "1.2.3",
            "1e5",
            "1E-5",
            "inf",
            "NaN",
            "-0",
            "-0.0",
            "-.0",
            "0.",
            "00.00",
            "007",
            "1x",
            "12 34",
            "5.R",
            "3 0 R",
            ".5.5",
            "0.1",
            "0.1000000000000000055511151231257827",
            "123456789012345",
            "1234567890123456",
            "123456789012345.5",
            "12345678901234.56",
            "0.000000000000001",
            "0.0000000000000001",
            "123456789012345678901234567890",
            "-123456789012345678901234567890",
            "9223372036854775807",
            "9223372036854775808",
            "-9223372036854775808",
            "-9223372036854775809",
            "99999999999999999999.5",
            "340282350000000000000000000000000000000.0",
            "1.5 2.5",
            "-3.25]",
            "4.5/Name",
            "2.0(str)",
            "+7",
            "+7.25",
            "- 5",
        ] {
            out.push(s.as_bytes().to_vec());
        }
        out.push(format!("{long_nines}.0").into_bytes());
        out.push(format!("-{long_nines}.0").into_bytes());
        out.push(format!("0.{long_nines}").into_bytes());
        out.push(long_nines.clone().into_bytes());
        // Pseudo-random numbers of every shape, with trailing text.
        let mut r: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        for _ in 0..20_000 {
            let v = next();
            let mut s = String::new();
            match v % 4 {
                0 => s.push('-'),
                1 => s.push('+'),
                _ => {},
            }
            let int_digits = (v >> 8) % 22;
            let frac_digits = (v >> 16) % 25;
            for _ in 0..int_digits {
                s.push(char::from(b'0' + u8::try_from(next() % 10).unwrap()));
            }
            if (v >> 24) % 5 != 0 {
                s.push('.');
                for _ in 0..frac_digits {
                    s.push(char::from(b'0' + u8::try_from(next() % 10).unwrap()));
                }
            }
            match (v >> 32) % 6 {
                0 => s.push_str(" 7"),
                1 => s.push(']'),
                2 => s.push('x'),
                3 => s.push_str("e3"),
                _ => {},
            }
            out.push(s.into_bytes());
        }
        out
    }

    #[test]
    fn test_number_reading_agrees_with_the_string_reader_on_every_shape() {
        for input in corpus() {
            same(&parse_number(&input), &reference::parse_number(&input), &input);
        }
    }

    #[test]
    fn test_token_dispatch_agrees_with_trying_every_reader_in_turn() {
        for input in corpus() {
            same(&token(&input), &reference::token(&input), &input);
            same(&token_lenient(&input), &reference::token_lenient(&input), &input);
            let mut spaced = b"  % c\n\t".to_vec();
            spaced.extend_from_slice(&input);
            same(&token(&spaced), &reference::token(&spaced), &spaced);
            same(&token_lenient(&spaced), &reference::token_lenient(&spaced), &spaced);
        }
    }

    fn stream_of(tokens: usize, name: bool) -> Vec<u8> {
        let mut s = Vec::new();
        for i in 0..tokens {
            if name {
                s.extend_from_slice(format!("/F{i} ").as_bytes());
            } else if i % 2 == 0 {
                s.extend_from_slice(format!("{}.{} ", i, i % 97).as_bytes());
            } else {
                s.extend_from_slice(format!("-{i} ").as_bytes());
            }
        }
        s
    }

    fn work(input: &[u8]) -> (usize, usize, usize) {
        probe::take();
        let (_, toks) = tokens(input).unwrap();
        let (attempts, strings) = probe::take();
        (toks.len(), attempts, strings)
    }

    /// Work counted, not time: a number is read by one reader, with no
    /// `String` built, and the work grows in step with the token count.
    #[test]
    fn test_a_number_is_read_by_one_reader_and_builds_no_string() {
        let (n, attempts, strings) = work(&stream_of(1_000, false));
        let (n4, attempts4, strings4) = work(&stream_of(4_000, false));
        assert_eq!((n, n4), (1_000, 4_000));
        // `tokens` ends with one failed attempt on the empty rest.
        assert!(attempts <= n + 3, "{attempts} reader attempts for {n} numbers");
        assert!(attempts4 <= n4 + 3, "{attempts4} reader attempts for {n4} numbers");
        assert_eq!((strings, strings4), (0, 0), "a number built a String");
    }

    #[test]
    fn test_a_name_is_read_by_one_reader() {
        let (n, attempts, _) = work(&stream_of(1_000, true));
        assert!(attempts <= n + 3, "{attempts} reader attempts for {n} names");
    }
}
