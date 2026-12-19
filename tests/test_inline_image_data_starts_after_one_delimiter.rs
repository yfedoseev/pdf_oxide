//! An inline image's first sample byte is not eaten as a delimiter.
//!
//! An inline image whose first sample byte is `0x20`, tab, CR or LF lost that
//! byte: the decoder got one fewer and the whole bitmap shifted. 993 pages
//! change across govdocs1, and **151 of them carry Type 3 glyph procedures
//! containing inline images** — so this corrupts rendered *text* on pages with
//! no user-visible image at all.
//!
//! ## The clause is exact; the rule is not
//!
//! §8.9.7 (`pdf.md:15011`):
//!
//! > Unless the image uses **ASCIIHexDecode** or **ASCII85Decode** as one of
//! > its filters, the **ID** operator **shall be followed by a single
//! > white-space character, and the next character shall be interpreted as the
//! > first byte of image data.**
//!
//! `parse_inline_image` used nom's `multispace0`, which consumes a *run*. But
//! applying the single-byte rule blindly is worse than the defect: an earlier report
//! measures **1,002 govdocs1 images it fixes and 578 it breaks as
//! byte-identical after `ID`** (`20 20`). No rule reading only the delimiter
//! bytes can separate those.
//!
//! ## So the start is decided by evidence, where evidence exists
//!
//! What separates them is the **declared sample count**. §8.9.5.1 pads each row
//! to a byte boundary, so the size is `ceil(W × BPC × components / 8) × H`, and
//! for an unfiltered image that count pins the start offset exactly: the data
//! must end at the `EI`, so it must begin `count` bytes before it.
//!
//! Three cases, and only the first changes behaviour:
//!
//! | dictionary | start |
//! |---|---|
//! | sample count computable, unfiltered | pinned by the count |
//! | `/F /AHx` or `/A85` | the run — the clause's own exception, and correct: ASCII data's white space is insignificant |
//! | count not computable | the run, exactly as before |
//!
//! It can only ever move the start *earlier* within the white-space run, never
//! past a non-white-space byte.
//!
//! ## Two white-space sets, and they must stay different
//!
//! The crate's own `is_whitespace` includes NUL and form feed per Table 1;
//! nom's `multispace0` includes neither. So `parse_inline_image` disagreed with
//! a function three definitions below it about what a delimiter is, and a NUL
//! delimiter was read as the first sample byte.
//!
//! **The obvious fix — just use Table 1 everywhere — is wrong, and the crate's
//! own tests caught it.** Widening the *run* to NUL and form feed makes it
//! greedier, so an image whose binary data legitimately begins with NULs loses
//! them: this very defect, amplified. `two_spellings_resolve_like_a_repeated_key`
//! and `test_later_spelling_wins_whichever_it_is` in `content/parser.rs` both
//! use `ID \x00\x00\x00\x00 EI` and went red on the first attempt.
//!
//! So the two sets do different jobs. Table 1 is the *window* a pinned start
//! may fall inside — which is what lets a NUL delimiter be recognised when the
//! count says so. The narrow space/tab/CR/LF run stays the *fallback* for when
//! nothing pins the start, preserving the legacy answer exactly.
//!
//! ## Named colour spaces are sized through the resources
//!
//! A colour space given as a **named resource** (`/CS1`) leaves the parser
//! alone unable to count components, and per an earlier report those are *exactly* the
//! affected pages. The renderer and the extractors know the page's
//! `/Resources`, so they hand the parser the component count of every named
//! colour space for the duration of the parse
//! (`parse_content_stream_with_inline_image_colour_spaces`). A name nothing
//! resolves keeps the old run-consuming behaviour: guessing a component count
//! would decide the ambiguous cases wrongly and silently, which is the failure
//! the issue says nearly shipped.
//!
//! **Every assertion here reads the data's first byte, not just its length.**
//! The issue is explicit that a length-only test passes while the bitmap is
//! still shifted, and that a wrong fix nearly shipped on exactly that.

use pdf_oxide::content::operators::Operator;
use pdf_oxide::content::parser::parse_content_stream;

/// The bytes of one `BI … ID … EI` sequence: `entries` verbatim in the
/// dictionary, `delimiter` between `ID` and `data`, then ` EI`.
fn inline_image(entries: &str, delimiter: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = format!("BI {entries} ID").into_bytes();
    out.extend_from_slice(delimiter);
    out.extend_from_slice(data);
    out.extend_from_slice(b" EI\n");
    out
}

/// The sample bytes the parser extracted from the single inline image in
/// `stream`.
fn extracted(stream: Vec<u8>) -> Vec<u8> {
    let ops = parse_content_stream(&stream).expect("parse");
    for op in ops {
        if let Operator::InlineImage { data, .. } = op {
            return data;
        }
    }
    panic!("no inline image parsed");
}

#[test]
fn test_a_leading_space_sample_is_not_eaten_as_a_delimiter() {
    // 2x1, 8 bpc, DeviceGray: two sample bytes. The first is 0x20, so a run
    // consumer eats it and returns one byte.
    let got = extracted(inline_image("/W 2 /H 1 /CS /G /BPC 8", b" ", &[0x20, 0xFF]));
    assert_eq!(
        got,
        vec![0x20, 0xFF],
        "the first sample byte is 0x20 and was consumed as part of the \
         delimiter run, shifting the bitmap (§8.9.7, pdf.md:15011)"
    );
}

#[test]
fn test_a_leading_tab_sample_is_not_eaten_either() {
    // The other Table 1 bytes the symptom names. Tab first, then CR.
    let got = extracted(inline_image("/W 2 /H 1 /CS /G /BPC 8", b" ", &[0x09, 0x41]));
    assert_eq!(got, vec![0x09, 0x41], "a tab sample was eaten");
    let got = extracted(inline_image("/W 2 /H 1 /CS /G /BPC 8", b" ", &[0x0D, 0x41]));
    assert_eq!(got, vec![0x0D, 0x41], "a CR sample was eaten");
}

#[test]
fn test_a_nul_delimiter_is_recognised() {
    // NUL is white space per Table 1, and the crate's own `is_whitespace` says
    // so while nom's `multispace0` does not — so a NUL delimiter was returned
    // as the first sample byte.
    //
    // It is recognised here through the **count**, not by widening the run: the
    // declared size is 1 byte, so the start can only be offset 1. A run widened
    // to NUL would eat four leading NULs of real data instead — see the module
    // note.
    let got = extracted(inline_image("/W 1 /H 1 /CS /G /BPC 8", b"\x00", &[0xAB]));
    assert_eq!(
        got,
        vec![0xAB],
        "a NUL delimiter was read as image data; `multispace0` does not consume \
         NUL while `is_whitespace` three definitions below does"
    );
}

#[test]
fn test_a_form_feed_delimiter_is_recognised() {
    // The other byte nom omits and Table 1 includes.
    let got = extracted(inline_image("/W 1 /H 1 /CS /G /BPC 8", b"\x0C", &[0xAB]));
    assert_eq!(got, vec![0xAB], "a form-feed delimiter was read as image data");
}

#[test]
fn test_the_declared_sample_count_bounds_the_data() {
    // 2x2 DeviceRGB at 8 bpc: 3 bytes per sample, 6 per row, 12 total. The
    // first byte is white space, so a run consumer returns 11.
    let data: Vec<u8> = vec![
        0x20, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B,
    ];
    let got = extracted(inline_image("/W 2 /H 2 /CS /RGB /BPC 8", b" ", &data));
    assert_eq!(got.len(), 12, "ceil(2 x 8 x 3 / 8) x 2 = 12 bytes");
    assert_eq!(got, data, "and they are the declared bytes, from the right offset");
}

#[test]
fn test_an_image_mask_is_one_bit_per_sample() {
    // /IM true implies 1 bpc and one component, so an 8x2 mask is 2 bytes —
    // and row padding is what makes that 1 byte per row rather than 2 bits.
    let got = extracted(inline_image("/W 8 /H 2 /IM true", b" ", &[0x20, 0x0F]));
    assert_eq!(got, vec![0x20, 0x0F], "ceil(8 x 1 x 1 / 8) x 2 = 2 bytes");
}

#[test]
fn test_row_padding_is_to_a_byte_boundary() {
    // 3x2 at 1 bpc DeviceGray: 3 bits per row, padded to 1 byte, so 2 bytes —
    // not ceil(6/8) = 1. §8.9.5.1 pads each row, not the image.
    let got = extracted(inline_image("/W 3 /H 2 /CS /G /BPC 1", b" ", &[0x20, 0xE0]));
    assert_eq!(got, vec![0x20, 0xE0], "each row pads to a byte boundary");
}

#[test]
fn test_an_asciihex_image_keeps_its_whitespace_run() {
    // **The clause's own exception, and a control** — behaviour here is
    // unchanged, so this is green under the revert. ASCIIHexDecode data is
    // ASCII, its white space is insignificant, and consuming the run is right.
    let got = extracted(inline_image("/W 2 /H 1 /CS /G /BPC 8 /F /AHx", b"   ", b"20FF>"));
    assert_eq!(
        got,
        b"20FF>".to_vec(),
        "an ASCIIHex image's leading white space is not a sample (§8.9.7)"
    );
}

#[test]
fn test_a_named_colour_space_is_sized_through_the_resources() {
    // `/CS /CS1` is a named resource: the parser alone cannot know its
    // component count, so the count-pinned start was unavailable and the run
    // was consumed — and per an earlier report those are exactly the pages most affected.
    // The renderer and the extractors know the page's `/Resources`, and hand
    // the parser the components of every named colour space for the duration
    // of the parse. With `/CS1` a one-component space, the image needs two
    // bytes and its first sample is not eaten.
    let stream = inline_image("/W 2 /H 1 /CS /CS1 /BPC 8", b" ", &[0x20, 0xFF]);
    let components = std::collections::HashMap::from([("CS1".to_string(), 1u64)]);
    let ops = pdf_oxide::content::parser::parse_content_stream_with_inline_image_colour_spaces(
        &stream,
        &components,
    )
    .expect("parse");
    let got = ops
        .into_iter()
        .find_map(|op| match op {
            Operator::InlineImage { data, .. } => Some(data),
            _ => None,
        })
        .expect("an inline image");
    assert_eq!(got, vec![0x20, 0xFF], "a named colour space sized through the resources");
}

#[test]
fn test_a_named_colour_space_the_resources_do_not_carry_is_left_alone() {
    // No resources at all — the plain parser — and a name nothing resolves:
    // the run is consumed exactly as before. Guessing a component count would
    // decide the ambiguous cases wrongly and silently, which is the failure
    // Says nearly shipped.
    let got = extracted(inline_image("/W 2 /H 1 /CS /CS1 /BPC 8", b" ", &[0x20, 0xFF]));
    assert_eq!(got, vec![0xFF], "unchanged behaviour when the name cannot be resolved");
}

#[test]
fn test_a_filtered_image_is_left_alone() {
    // The other half of the gap: a filter makes the encoded length
    // unpredictable, so the count cannot pin the start. Unchanged behaviour.
    let got =
        extracted(inline_image("/W 100 /H 100 /CS /G /BPC 8 /F /Fl", b" ", &[0x78, 0x9C, 0x01]));
    assert_eq!(got, vec![0x78, 0x9C, 0x01]);
}

#[test]
fn test_a_single_delimiter_with_no_leading_whitespace_sample_is_unchanged() {
    // The ordinary case, which must not move: one delimiter, first sample not
    // white space. Both the old run rule and the new count rule give the same
    // answer, and that is the point.
    let got = extracted(inline_image("/W 2 /H 1 /CS /G /BPC 8", b" ", &[0xAA, 0xBB]));
    assert_eq!(got, vec![0xAA, 0xBB]);
}
