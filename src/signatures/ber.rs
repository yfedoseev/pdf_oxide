//! BER → DER normalisation of a signature's `/Contents` value.
//!
//! The strict DER decoders in the `der`/`cms` crates reject two things
//! every real signed PDF does:
//!
//! * **Trailing zero bytes.** ISO 32000-1:2008 Table 252 (`/Contents`):
//!   "Space for the Contents value must be allocated before the message
//!   digest is computed." The slot is reserved before the signature exists,
//!   so the CMS structure is followed by the zero fill of the slot. Only the
//!   one top-level value is the signature; whatever follows it is the slot.
//! * **BER encodings.** RFC 5652 `SignedData` is BER: constructed values may
//!   use the indefinite length form (`0x80`, closed by an end-of-contents
//!   `00 00`), OCTET STRINGs may be constructed from primitive segments, and
//!   definite lengths need not be minimal.
//!
//! [`normalize_contents`] reads the first value and re-emits it in DER:
//! definite minimal lengths, constructed OCTET STRINGs joined into one
//! primitive. The signature itself is unaffected — RFC 5652 §5.4 computes it
//! over the DER encoding of the signed attributes, which the decoder
//! re-derives after parsing — so re-encoding the container is lossless for
//! verification. When the input already is DER the bytes are returned
//! borrowed and unchanged.

use super::der_util::der_length;
use crate::error::{Error, Result};
use std::borrow::Cow;

/// Nesting deeper than any CMS structure needs; bounds the recursion on
/// hostile input.
const MAX_BER_NESTING: usize = 64;

/// One decoded BER header.
struct Header {
    /// The identifier octets (one, or several for tag numbers ≥ 31).
    tag: std::ops::Range<usize>,
    constructed: bool,
    /// Universal-class tag number, when the class is universal and the tag
    /// fits one octet; used to recognise constructed OCTET STRINGs.
    universal_number: Option<u8>,
    /// Content length; `None` is the indefinite form.
    length: Option<usize>,
    /// Offset of the first content octet.
    content_start: usize,
}

fn malformed(what: &str, at: usize) -> Error {
    Error::InvalidPdf(format!("signature /Contents is not valid BER: {what} at byte {at}"))
}

fn read_header(buf: &[u8], pos: usize) -> Result<Header> {
    let first = *buf
        .get(pos)
        .ok_or_else(|| malformed("truncated identifier", pos))?;
    let constructed = first & 0x20 != 0;
    let mut end = pos + 1;
    let universal_number = if first & 0x1F == 0x1F {
        // High tag number form: continue while the high bit is set.
        loop {
            let b = *buf
                .get(end)
                .ok_or_else(|| malformed("truncated identifier", end))?;
            end += 1;
            if b & 0x80 == 0 {
                break;
            }
        }
        None
    } else if first & 0xC0 == 0 {
        Some(first & 0x1F)
    } else {
        None
    };
    let tag = pos..end;

    let l = *buf
        .get(end)
        .ok_or_else(|| malformed("truncated length", end))?;
    end += 1;
    let length = match l {
        0x80 => None,
        0xFF => return Err(malformed("reserved length octet", end - 1)),
        l if l < 0x80 => Some(l as usize),
        l => {
            let n = (l & 0x7F) as usize;
            if n > std::mem::size_of::<usize>() {
                return Err(malformed("length too large", end - 1));
            }
            let bytes = buf
                .get(end..end + n)
                .ok_or_else(|| malformed("truncated length", end))?;
            end += n;
            Some(bytes.iter().fold(0usize, |acc, &b| (acc << 8) | b as usize))
        },
    };
    Ok(Header {
        tag,
        constructed,
        universal_number,
        length,
        content_start: end,
    })
}

/// Is `buf[pos..]` an end-of-contents marker (`00 00`)?
fn at_end_of_contents(buf: &[u8], pos: usize) -> bool {
    buf.get(pos..pos + 2) == Some(&[0, 0])
}

/// Re-encode the value at `pos` into `out` in DER; returns the offset just
/// past the value in `buf`.
fn to_der(buf: &[u8], pos: usize, out: &mut Vec<u8>, depth: usize) -> Result<usize> {
    if depth > MAX_BER_NESTING {
        return Err(malformed("nesting too deep", pos));
    }
    let h = read_header(buf, pos)?;

    if !h.constructed {
        let len = h
            .length
            .ok_or_else(|| malformed("indefinite length on a primitive value", pos))?;
        let end = h
            .content_start
            .checked_add(len)
            .ok_or_else(|| malformed("length runs past the addressable range", pos))?;
        let content = buf
            .get(h.content_start..end)
            .ok_or_else(|| malformed("value runs past the end of the data", pos))?;
        out.extend_from_slice(&buf[h.tag.clone()]);
        out.extend(der_length(len));
        out.extend_from_slice(content);
        return Ok(end);
    }

    // Constructed: gather the DER of the children, then wrap them.
    let mut children = Vec::new();
    let join_octets = h.universal_number == Some(0x04);
    let mut cursor = h.content_start;
    let end = match h.length {
        Some(len) => {
            let end = h
                .content_start
                .checked_add(len)
                .ok_or_else(|| malformed("length runs past the addressable range", pos))?;
            if end > buf.len() {
                return Err(malformed("value runs past the end of the data", pos));
            }
            while cursor < end {
                cursor = child(buf, cursor, &mut children, depth, join_octets)?;
            }
            if cursor != end {
                return Err(malformed("child overruns its parent", cursor));
            }
            end
        },
        None => loop {
            if at_end_of_contents(buf, cursor) {
                break cursor + 2;
            }
            if cursor >= buf.len() {
                return Err(malformed("indefinite value never closed", pos));
            }
            cursor = child(buf, cursor, &mut children, depth, join_octets)?;
        },
    };

    if join_octets {
        // A constructed OCTET STRING is the concatenation of its segments,
        // which DER writes as one primitive string.
        out.push(0x04);
    } else {
        out.extend_from_slice(&buf[h.tag.clone()]);
    }
    out.extend(der_length(children.len()));
    out.extend_from_slice(&children);
    Ok(end)
}

/// One child of a constructed value. Inside a constructed OCTET STRING the
/// children are themselves OCTET STRINGs whose content octets are appended
/// bare; elsewhere the child is re-encoded whole.
fn child(
    buf: &[u8],
    pos: usize,
    children: &mut Vec<u8>,
    depth: usize,
    join_octets: bool,
) -> Result<usize> {
    if !join_octets {
        return to_der(buf, pos, children, depth + 1);
    }
    let mut segment = Vec::new();
    let end = to_der(buf, pos, &mut segment, depth + 1)?;
    if segment.first() != Some(&0x04) {
        return Err(malformed("constructed OCTET STRING holds a non-string segment", pos));
    }
    let h = read_header(&segment, 0)?;
    children.extend_from_slice(&segment[h.content_start..]);
    Ok(end)
}

/// The first value in `contents`, in DER, with whatever follows it (the
/// zero fill of the reserved slot) dropped. Returns the input borrowed when
/// it already is exactly one DER value.
pub(crate) fn normalize_contents(contents: &[u8]) -> Result<Cow<'_, [u8]>> {
    let mut out = Vec::with_capacity(contents.len());
    let end = to_der(contents, 0, &mut out, 0)?;
    if out.as_slice() == &contents[..end] {
        Ok(Cow::Borrowed(&contents[..end]))
    } else {
        Ok(Cow::Owned(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A long-form length at the top of the range is refused, not added to
    /// the header's end: the sum overflowed, which panics wherever overflow
    /// is checked.
    #[test]
    fn test_a_length_at_the_top_of_the_range_is_refused() {
        let huge = [0xFF; 8];
        // Primitive OCTET STRING, then constructed SEQUENCE.
        for tag in [0x04u8, 0x30] {
            let mut data = vec![tag, 0x88];
            data.extend_from_slice(&huge);
            assert!(normalize_contents(&data).is_err(), "tag {tag:#04x} accepted");
        }
    }

    #[test]
    fn der_input_is_returned_borrowed_and_whole() {
        let der = [0x30, 0x03, 0x02, 0x01, 0x05];
        let n = normalize_contents(&der).unwrap();
        assert!(matches!(n, Cow::Borrowed(_)));
        assert_eq!(&*n, &der);
    }

    #[test]
    fn bytes_after_the_first_value_are_dropped() {
        let mut padded = vec![0x30, 0x03, 0x02, 0x01, 0x05];
        padded.extend_from_slice(&[0; 32]);
        assert_eq!(&*normalize_contents(&padded).unwrap(), &[0x30, 0x03, 0x02, 0x01, 0x05]);
    }

    #[test]
    fn indefinite_length_becomes_definite() {
        let ber = [0x30, 0x80, 0x02, 0x01, 0x05, 0x04, 0x01, 0xAA, 0x00, 0x00];
        assert_eq!(
            &*normalize_contents(&ber).unwrap(),
            &[0x30, 0x06, 0x02, 0x01, 0x05, 0x04, 0x01, 0xAA]
        );
    }

    #[test]
    fn nested_indefinite_values_are_closed_at_their_own_markers() {
        let ber = [
            0x30, 0x80, 0xA0, 0x80, 0x02, 0x01, 0x01, 0x00, 0x00, 0x02, 0x01, 0x02, 0x00, 0x00,
        ];
        assert_eq!(
            &*normalize_contents(&ber).unwrap(),
            &[0x30, 0x08, 0xA0, 0x03, 0x02, 0x01, 0x01, 0x02, 0x01, 0x02]
        );
    }

    #[test]
    fn constructed_octet_string_is_joined() {
        let ber = [
            0x24, 0x80, 0x04, 0x02, 0x01, 0x02, 0x04, 0x01, 0x03, 0x00, 0x00,
        ];
        assert_eq!(&*normalize_contents(&ber).unwrap(), &[0x04, 0x03, 0x01, 0x02, 0x03]);
    }

    #[test]
    fn non_minimal_length_is_shortened() {
        let ber = [0x04, 0x82, 0x00, 0x02, 0xAA, 0xBB];
        assert_eq!(&*normalize_contents(&ber).unwrap(), &[0x04, 0x02, 0xAA, 0xBB]);
    }

    #[test]
    fn truncated_and_unclosed_values_are_errors() {
        assert!(normalize_contents(&[0x30, 0x05, 0x02, 0x01]).is_err());
        assert!(normalize_contents(&[0x30, 0x80, 0x02, 0x01, 0x05]).is_err());
        assert!(normalize_contents(&[0x04, 0x80, 0x00, 0x00]).is_err());
        assert!(normalize_contents(&[]).is_err());
    }
}
