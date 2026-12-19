//! A declared `/Length` is accepted only when `endstream` is where it says.
//!
//! A content stream declaring `/Length 0` but carrying a real body lost all of
//! its text. The repository already holds the fixture, at
//! `docs/releases/v0.3.80/harness/fixtures/p01_len0.pdf`:
//!
//! ```text
//! 4 0 obj
//! << /Length 0 >>
//! stream
//! %comment line
//! 0 0 0 RG / 1 w / 0 -100 m / 0 100 l / s
//! BT /F1 24 Tf 20 100 Td (LENGTHTEST) Tj ET
//! endstream
//! ```
//!
//! `extract_text(0)` returned **one byte** — a bare newline. `LENGTHTEST` was
//! gone in full.
//!
//! ## The cause is not what the issue blames
//!
//! Attributes the loss to the stream mixing path-painting operators with
//! text, and that correlation is real but incidental. The defect was one line
//! in `src/parser.rs`:
//!
//! ```ignore
//! if let Ok((remaining, _)) = token(remaining) {
//!     return Ok((remaining, stream_data));   // stream_data is empty
//! }
//! ```
//!
//! `token` is the **general lexer** — it returns whatever comes next, not the
//! `endstream` keyword. So a declared `/Length` was confirmed by any token that
//! happened to sit at the offset it named, and the stream was truncated to that
//! length in silence. The `endstream` scan immediately below, which recovers
//! the body correctly *and* raises a `SpecViolation` warning, was never
//! reached.
//!
//! Traced on this fixture: `stream_data` is empty, `remaining` is the whole
//! body starting `%comment line`, the lexer skips the comment and returns
//! `Integer(0)` from the `0 0 0 RG` beneath it, and that Ok is taken as proof
//! the length was right. The path operators are not the cause; they are what
//! supplies a lexable token at offset 0.
//!
//! ## The clause
//!
//! ISO 32000-1:2008 Table 5 (`docs/spec/pdf.md:1606`) defines the entry:
//!
//! > **Length** | integer | *(Required)* The number of bytes from the beginning
//! > of the line following the keyword **stream** to the last byte just before
//! > the keyword **endstream**.
//!
//! The keyword is what makes a declared length true. Anything else at that
//! offset means the length is wrong — which is precisely the case the fallback
//! beneath it exists to handle.

use pdf_oxide::PdfDocument;

/// A one-page PDF whose content stream declares `declared_length` regardless of
/// what it actually carries.
fn page_with_declared_length(body: &str, declared_length: usize) -> Vec<u8> {
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        [
            format!("<< /Length {declared_length} >>\nstream\n").into_bytes(),
            body.as_bytes().to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];

    let mut pdf = b"%PDF-1.4\n".to_vec();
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

/// The reported body: a comment, path operators, then the text.
const REPORTED_BODY: &str = "%comment line\n0 0 0 RG\n1 w\n0 -100 m\n0 100 l\ns\n\
                             BT /F1 24 Tf 20 100 Td (LENGTHTEST) Tj ET";

fn text_of(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    doc.extract_text(0).expect("extract")
}

/// **The control, first.** The same body with a truthful `/Length` must
/// extract — otherwise every assertion below could pass on a fixture that
/// simply never worked.
#[test]
fn test_a_truthful_length_extracts_the_text() {
    let out = text_of(page_with_declared_length(REPORTED_BODY, REPORTED_BODY.len()));
    assert!(
        out.contains("LENGTHTEST"),
        "the fixture must extract when its /Length is correct, or this file \
         records nothing:\n{out:?}"
    );
}

/// The reported shape: `/Length 0` with a real body.
#[test]
fn test_a_zero_length_falls_back_to_the_endstream_scan() {
    let out = text_of(page_with_declared_length(REPORTED_BODY, 0));
    assert!(
        out.contains("LENGTHTEST"),
        "a /Length of 0 on a stream with a real body must fall back to the \
         endstream scan, not truncate the stream to nothing. Table 5 \
         defines /Length as the count of bytes ending just before `endstream`, \
         so a length that does not land on that keyword is wrong:\n{out:?}"
    );
}

/// The general form, and the reason the fix is not special-cased to zero.
///
/// Any wrong length lands the parser at an arbitrary offset; whether that
/// offset happens to lex is not evidence about the length. Each of these lands
/// mid-body.
#[test]
fn test_a_wrong_nonzero_length_also_falls_back() {
    let full = REPORTED_BODY.len();
    for declared in [1, 7, full / 3, full / 2, full - 3] {
        let out = text_of(page_with_declared_length(REPORTED_BODY, declared));
        assert!(
            out.contains("LENGTHTEST"),
            "/Length {declared} against a body of {full} bytes truncated the \
             stream instead of falling back:\n{out:?}"
        );
    }
}

/// A body that begins with something the lexer *cannot* tokenise reached the
/// fallback even before the fix, which is why the defect looked like it was
/// about path operators.
///
/// This is the discriminator the issue named, measured: the presence of a
/// leading comment and operators is what supplied a lexable token at offset 0.
/// It must keep working, and it is not what changed.
#[test]
fn test_a_body_that_starts_with_text_is_unaffected() {
    const TEXT_FIRST: &str = "BT /F1 24 Tf 20 100 Td (LENGTHTEST) Tj ET";
    for declared in [0, TEXT_FIRST.len()] {
        let out = text_of(page_with_declared_length(TEXT_FIRST, declared));
        assert!(
            out.contains("LENGTHTEST"),
            "a text-first body must extract at /Length {declared}:\n{out:?}"
        );
    }
}
