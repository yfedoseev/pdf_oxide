//! A `%` comment in a content stream is skipped, not executed (§7.2.3).
//!
//! ISO 32000-1:2008 §7.2.3 *Comments* (`docs/spec/pdf.md:1413`):
//!
//! > Any occurrence of the PERCENT SIGN (25h) outside a string or stream
//! > introduces a *comment*. The comment consists of all characters after the
//! > PERCENT SIGN and up to but not including the end of the line … A
//! > conforming reader shall ignore comments, and treat them as single
//! > white-space characters.
//!
//! The three content-stream parsers skipped **whitespace only**. On a `%` the
//! operator parse failed, the loop's error recovery dropped one byte, and the
//! remainder of the comment was parsed as operators — so a commented-out
//! operator ran.
//!
//! ## How it was found, and what it cost
//!
//! `pdfium_tests/fx/shading/2_shading_type5_h.pdf` ends its content stream:
//!
//! ```text
//! /SH5 sh
//!
//! %/Pattern cs
//! %/PTSh4 sc
//! %0 0 700 600 re
//! %f
//! ```
//!
//! We painted a 700×600 **black rectangle over a correctly rendered mesh**.
//! All four reference engines paint a gradient; we produced a solid black
//! page. Three more fixtures in the same directory failed the same way.
//!
//! The mesh code was never at fault, and proving that took sampling the pixmap
//! in two places: inside the shading rasteriser the four corners were green,
//! blue, cyan and magenta — exactly the file's four vertices — and immediately
//! after the operator loop every pixel was `(0, 0, 0, 255)`.
//!
//! Measured against the panel afterwards, at 72 dpi, mean red:
//!
//! | fixture | before | after | MuPDF / pdfium / poppler / Ghostscript |
//! |---|---|---|---|
//! | `2_shading_type5_h` | 0.000 | **85.07** | 83.5 / 85.0 / 84.9 / 84.5 |
//! | `2_shading_type4_h` | 0.000 | **221.43** | 16.7 / 221.2 / 221.3 / 221.2 |
//! | `2_shading_type_6_00` | 0.000 | **67.53** | 89.7 / 67.6 / 99.1 / 88.9 |
//! | `2_shading_type_6_001` | 0.000 | **178.27** | 188.0 / 177.1 / 190.7 / 186.9 |
//!
//! ## The asymmetry this came from
//!
//! `src/content/parser.rs` already contained a scanner that implements §7.2.3
//! correctly — the text-position prescan, `if b == b'%' { skip to end of line }`.
//! The same file's three *operator* parsers did not. One scanner in a file
//! knowing a lexical rule is not the same as the file knowing it, and the
//! object parser in `src/parser.rs` handles comments correctly too, which is
//! why this never showed up in object syntax.
//!
//! The fixtures below are built in code rather than read from disk, so they
//! cannot go missing.

use pdf_oxide::PdfDocument;

/// A one-page PDF whose content stream is exactly `content`.
fn page_with_content(content: &[u8]) -> Vec<u8> {
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn text_of(content: &[u8]) -> String {
    let doc = PdfDocument::from_bytes(page_with_content(content)).expect("fixture parses");
    doc.extract_text(0).expect("extract")
}

/// **The control.** The uncommented stream must extract both words, or every
/// assertion below could pass on a fixture that shows nothing.
#[test]
fn test_uncommented_stream_draws_both_words() {
    let out = text_of(
        b"BT /F1 24 Tf 20 100 Td (KEPT) Tj ET\n\
          BT /F1 24 Tf 20 60 Td (ALSOKEPT) Tj ET",
    );
    assert!(out.contains("KEPT"), "control lost the first word:\n{out:?}");
    assert!(out.contains("ALSOKEPT"), "control lost the second word:\n{out:?}");
}

/// The reported shape: a commented-out operator sequence must not run.
#[test]
fn test_commented_out_operator_does_not_run() {
    let out = text_of(
        b"BT /F1 24 Tf 20 100 Td (KEPT) Tj ET\n\
          %BT /F1 24 Tf 20 60 Td (GONE) Tj ET\n",
    );
    assert!(out.contains("KEPT"), "the live operator must still run:\n{out:?}");
    assert!(
        !out.contains("GONE"),
        "a commented-out operator ran; §7.2.3 makes everything after `%` to \
         end-of-line a comment:\n{out:?}"
    );
}

/// The comment need not start the line — `sh` then `%…` on the next line is
/// the shape that painted black over a finished page.
#[test]
fn test_comment_after_a_live_operator_does_not_run() {
    let out = text_of(b"BT /F1 24 Tf 20 100 Td (KEPT) Tj ET %BT /F1 24 Tf 20 60 Td (GONE) Tj ET\n");
    assert!(out.contains("KEPT"), "{out:?}");
    assert!(!out.contains("GONE"), "a trailing comment ran:\n{out:?}");
}

/// A comment at the very start of the stream, before any operator.
#[test]
fn test_comment_before_the_first_operator_does_not_run() {
    let out = text_of(
        b"%BT /F1 24 Tf 20 60 Td (GONE) Tj ET\n\
          BT /F1 24 Tf 20 100 Td (KEPT) Tj ET",
    );
    assert!(out.contains("KEPT"), "{out:?}");
    assert!(!out.contains("GONE"), "a leading comment ran:\n{out:?}");
}

/// §7.2.2 makes CR, LF and CRLF all end-of-line markers, so a comment ends at
/// any of them. A scanner that looked only for LF would swallow the operator
/// after a CR-terminated comment.
#[test]
fn test_comment_ends_at_any_end_of_line_marker() {
    for (name, eol) in [
        ("LF", &b"\n"[..]),
        ("CR", &b"\r"[..]),
        ("CRLF", &b"\r\n"[..]),
    ] {
        let mut content = b"%(GONE) Tj".to_vec();
        content.extend_from_slice(eol);
        content.extend_from_slice(b"BT /F1 24 Tf 20 100 Td (KEPT) Tj ET");
        let out = text_of(&content);
        assert!(
            out.contains("KEPT"),
            "{name}: the comment swallowed the operator after it:\n{out:?}"
        );
        assert!(!out.contains("GONE"), "{name}: the comment ran:\n{out:?}");
    }
}

/// A comment running to the end of the stream, with no end-of-line at all.
#[test]
fn test_comment_may_end_at_the_end_of_the_stream() {
    let out = text_of(b"BT /F1 24 Tf 20 100 Td (KEPT) Tj ET\n%(GONE) Tj");
    assert!(out.contains("KEPT"), "{out:?}");
    assert!(!out.contains("GONE"), "{out:?}");
}

/// **The other control, and the one that bounds the change.** §7.2.3 says
/// *outside a string* — a `%` between parentheses is an ordinary character and
/// must survive. A fix that skipped to end-of-line on every `%` would delete
/// the rest of this line and pass every assertion above.
#[test]
fn test_percent_inside_a_string_is_not_a_comment() {
    let out = text_of(b"BT /F1 24 Tf 20 100 Td (100% KEPT) Tj ET");
    assert!(
        out.contains("100% KEPT"),
        "a percent sign inside a string is text, not a comment:\n{out:?}"
    );
}

/// And a `%` inside a *hex* string likewise.
#[test]
fn test_percent_inside_a_hex_string_is_not_a_comment() {
    // <4B4550542532> is "KEPT%2" — the 25 byte sits inside the hex string.
    let out = text_of(b"BT /F1 24 Tf 20 100 Td <4B45505425> Tj ET");
    assert!(out.contains("KEPT%"), "a 25h byte inside a hex string is text:\n{out:?}");
}

// ===========================================================================
// The operator parser itself
// ===========================================================================
//
// Everything above goes through `extract_text`, which uses the **byte-class**
// parser. That was checked rather than assumed: with the three nom call sites
// reverted, all eight tests above still pass. They gate one of the three
// parsers and say nothing about the other two.
//
// `parse_content_stream` is the nom one, and it is the parser the **renderer**
// uses — so it is the one the black shading pages came from. It also serves
// the compliance validators and the editor's redaction analysis, where running
// an operator the author commented out is worse than a wrong pixel.
//
// These call it directly, so the assertion is about the operator list rather
// than about any surface's interpretation of it.

use pdf_oxide::content::{parse_content_stream, Operator};

/// Count operators whose name matches, however the enum spells them.
fn op_names(ops: &[Operator]) -> Vec<String> {
    ops.iter().map(|o| format!("{o:?}")).collect()
}

/// **The control.** Without the comment, both operators are parsed — so the
/// absence asserted below is the comment's doing and not a parse failure.
#[test]
fn test_operator_parser_sees_both_operators_uncommented() {
    let ops = parse_content_stream(b"0 0 100 50 re\nf\n").expect("parses");
    let names = op_names(&ops);
    assert!(
        names.iter().any(|n| n.contains("Re") || n.contains("Rect")),
        "control: the rectangle operator must parse: {names:?}"
    );
    assert_eq!(ops.len(), 2, "control: expected exactly `re` and `f`: {names:?}");
}

/// The defect, at the parser: a commented-out `re`/`f` must yield no operators.
///
/// This is the shape that painted a 700×600 black rectangle over a rendered
/// mesh — `%0 0 700 600 re` followed by `%f`.
#[test]
fn test_operator_parser_does_not_execute_a_comment() {
    let ops = parse_content_stream(b"%0 0 700 600 re\n%f\n").expect("parses");
    assert!(
        ops.is_empty(),
        "a commented-out operator sequence produced operators: {:?}",
        op_names(&ops)
    );
}

/// And the string bound, at the parser: a `%` between parentheses is content.
///
/// Asserted on the operand **bytes**. The first version of this test matched
/// the `Debug` rendering for the substring `"100% sure"` and failed — because
/// `Tj` prints its operand as a byte vector, and `[49, 48, 48, 37, ...]` is
/// exactly those characters. The parser was right and the assertion was
/// reading the wrong representation.
#[test]
fn test_operator_parser_keeps_a_percent_inside_a_string() {
    let ops = parse_content_stream(b"(100% sure) Tj\n").expect("parses");
    assert_eq!(ops.len(), 1, "expected one Tj: {:?}", op_names(&ops));
    let rendered = format!("{:?}", ops[0]);
    let bytes: Vec<u8> = rendered
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<u16>().ok())
        .filter(|n| *n <= 255)
        .map(|n| n as u8)
        .collect();
    let text = String::from_utf8_lossy(&bytes);
    assert!(
        text.contains("100% sure"),
        "the percent sign inside the string was lost: {rendered}"
    );
}
