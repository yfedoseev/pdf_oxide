//! Where an indirect object ends: at its keyword `endobj` (ISO 32000-1:2008 §7.3.10), which
//! the same bytes in a name, a string or a comment are not (§7.2, §7.3.4, §7.3.5).

use crate::document::{ends_with_stream_keyword, starts_with_object_header};
use crate::lexer::is_pdf_whitespace;
use crate::parser::parse_object;

const KEYWORD: &[u8] = b"endobj";

/// What the next byte of an object belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Within {
    Tokens,
    Name {
        is_empty: bool,
    },
    Comment,
    Text {
        depth: usize,
        is_escaped: bool,
    },
    Hex,
    /// What comes after the keyword `stream`: any bytes.
    Data,
}

/// Looks for the end of an object in its lines, given one after the other. Positions are
/// counted from the first byte given.
pub(crate) struct ObjectEnd {
    within: Within,
    /// How many bytes were given.
    seen: usize,
    /// The first bytes `endobj` that are no keyword.
    passed_over: Option<usize>,
    /// Those a name ends in, while nothing but white space has come after it.
    glued: Option<usize>,
    /// Whether the last byte but white space is outside of strings and comments.
    ends_in_tokens: bool,
}

impl ObjectEnd {
    pub(crate) fn new() -> Self {
        Self {
            within: Within::Tokens,
            seen: 0,
            passed_over: None,
            glued: None,
            ends_in_tokens: true,
        }
    }

    /// Where the object ends, when `line`, or the header of the next object in it, tells.
    pub(crate) fn find_in(&mut self, line: &[u8]) -> Option<usize> {
        // `/DeviceRGBendobj`, and then another object: the name was written without the
        // white space after it. So do the keywords that come after the last object.
        let follows_an_object = || {
            let keywords: [&[u8]; 3] = [b"xref", b"trailer", b"startxref"];
            starts_with_object_header(line) || keywords.iter().any(|k| line.starts_with(k))
        };
        if self.glued.is_some() && follows_an_object() {
            return self.glued;
        }
        let mut at = 0;
        while let Some(&byte) = line.get(at) {
            let position = self.seen + at;
            if byte == KEYWORD[0] && line[at..].starts_with(KEYWORD) {
                // No hexadecimal string has these letters: it was not closed.
                if matches!(self.within, Within::Tokens | Within::Hex | Within::Data) {
                    return Some(position);
                }
                self.passed_over.get_or_insert(position);
                self.glued = match self.within {
                    Within::Name { is_empty: false } => Some(position),
                    _ => None,
                };
            }
            let is_past = |glued: usize| position >= glued + KEYWORD.len();
            if !is_pdf_whitespace(byte) {
                if self.glued.is_some_and(is_past) {
                    self.glued = None;
                }
                self.ends_in_tokens = matches!(self.within, Within::Tokens | Within::Name { .. });
            }
            at += self.step(byte, line.get(at + 1));
        }
        self.seen += line.len();
        if self.ends_in_tokens && ends_with_stream_keyword(line) {
            self.within = Within::Data;
        }
        None
    }

    /// Where the bytes of the keyword were first passed over in what is none.
    pub(crate) fn passed_over(&self) -> Option<usize> {
        self.passed_over
    }

    /// The end of the object whose value starts at `value_at` of `data`, when `found` is
    /// where the keyword was: there, unless a string that is not closed took in a keyword
    /// and ended with a parenthesis of a later object. What is between is then no value.
    pub(crate) fn of_ended(&self, data: &[u8], value_at: usize, found: usize) -> usize {
        let Some(passed_over) = self.passed_over else {
            return found;
        };
        let is_cut_short = || {
            let value = data.get(value_at..found)?;
            let (rest, _) = parse_object(value).ok()?;
            let after = rest.trim_ascii();
            if after.is_empty() || after.starts_with(b"stream") || after == b"endstream" {
                return Some(false);
            }
            // Something more stands at its end. It is of a later object when the value went on
            // into that one.
            let read = &value[..value.len() - rest.len()];
            Some(memchr::memmem::find_iter(read, KEYWORD).any(|at| {
                let next = read[at + KEYWORD.len()..].trim_ascii_start();
                starts_with_object_header(next)
            }))
        };
        if is_cut_short().unwrap_or(true) {
            passed_over
        } else {
            found
        }
    }

    /// Takes `byte` in; how many bytes to go on by.
    fn step(&mut self, byte: u8, next: Option<&u8>) -> usize {
        let is_delimiter =
            matches!(byte, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%');
        self.within = match self.within {
            Within::Name { .. } if !is_delimiter && !is_pdf_whitespace(byte) => {
                Within::Name { is_empty: false }
            },
            Within::Tokens | Within::Name { .. } => match byte {
                b'/' => Within::Name { is_empty: true },
                b'%' => Within::Comment,
                b'(' => Within::Text {
                    depth: 1,
                    is_escaped: false,
                },
                b'<' if next == Some(&b'<') => {
                    self.within = Within::Tokens;
                    return 2;
                },
                b'<' => Within::Hex,
                _ => Within::Tokens,
            },
            Within::Comment if matches!(byte, b'\r' | b'\n') => Within::Tokens,
            Within::Hex if byte == b'>' => Within::Tokens,
            Within::Text { depth, is_escaped } => {
                let depth = match byte {
                    _ if is_escaped => depth,
                    b'(' => depth + 1,
                    b')' => depth - 1,
                    _ => depth,
                };
                match depth {
                    0 => Within::Tokens,
                    _ => Within::Text {
                        depth,
                        is_escaped: byte == b'\\' && !is_escaped,
                    },
                }
            },
            within => within,
        };
        1
    }

    /// Whether the next line begins within a string, which may hold anything.
    pub(crate) fn is_in_string(&self) -> bool {
        matches!(self.within, Within::Text { .. } | Within::Hex)
    }

    /// Whether a keyword that ends the lines given is one, and no part of a string or a
    /// comment.
    pub(crate) fn ends_in_tokens(&self) -> bool {
        self.ends_in_tokens
    }

    /// The end of `data`, all the lines given, whose value starts at `value_at`, when none
    /// was found and nothing follows: all of it, unless a string that is not closed or a
    /// name took the keyword in.
    pub(crate) fn of_unended(&self, data: &[u8], value_at: usize) -> usize {
        if let Some(glued) = self.glued {
            return glued;
        }
        match self.passed_over {
            Some(passed_over) if self.is_in_string() => passed_over,
            _ => self.of_ended(data, value_at, data.len()),
        }
    }
}

#[cfg(test)]
#[path = "_tests/object_end__tests.rs"]
mod tests;
