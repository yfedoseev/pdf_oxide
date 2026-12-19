//! A CR-terminated file is parsed line by line, not tail by tail.
//!
//! Object headers were read with `BufRead::read_until(b'\n', …)`. That takes a
//! **single** delimiter, so on a file whose lines end with CARRIAGE RETURN and
//! no LINE FEED it does not stop at the end of the line — it runs to the next
//! LF, which on such a file is often the end of the document. Every object
//! header read then copies and searches the whole tail of the file, once per
//! object. An earlier report measured **18–63×** parse slowdowns from exactly that.
//!
//! ## The clause, which the issue miscites
//!
//! Cites §7.2.3. That clause is *Comments*. The sentence that governs is
//! ISO 32000-1:2008 §7.2.2 (`docs/spec/pdf.md:1360`):
//!
//! > The CARRIAGE RETURN (0Dh) and LINE FEED (0Ah) characters, also called
//! > *newline characters*, shall be treated as *end-of-line* (EOL) markers. The
//! > combination of a CARRIAGE RETURN followed immediately by a LINE FEED shall
//! > be treated as one EOL marker.
//!
//! Three EOL forms, one of which the reader did not recognise.
//!
//! ## What this measures — and what it does not, measured
//!
//! **These three tests pass on the unfixed build too.** That was checked, not
//! assumed: reverting the three call sites to `read_until(b'\n', …)` leaves all
//! of them green.
//!
//! The reason is structural. A CR-terminated file parses *correctly* either
//! way — the header read grabs far too much, but `has_standalone_obj_keyword`
//! still finds `N 0 obj` inside the over-long buffer, so extraction succeeds.
//! Is a **performance** defect, and correctness-parity tests cannot see
//! it.
//!
//! So this file is a parity record, not a regression gate. What pins the
//! behaviour that actually changed is `eol_line_tests` in `src/document.rs`,
//! which tests `read_eol_line` directly: where it stops, that CRLF is one
//! marker, that an empty line survives, and that a CR landing at a buffer
//! boundary does not eat the next line.
//!
//! **The reported 18-63x slowdown is not reproduced here and is not claimed to
//! be.** Showing it needs a large real CR-terminated document; the reporter has
//! one and this checkout does not. A timing assertion on a synthetic fixture
//! would be the wrong instrument anyway — flaky under load, and a 63x
//! difference on a small file is still milliseconds, so it would pass on a
//! regressed build.

use pdf_oxide::PdfDocument;

/// The same one-page document, with every line terminated by `eol`.
///
/// Offsets are computed after assembly, so the xref is correct for whichever
/// terminator is used — a fixture whose xref was wrong would exercise the
/// recovery path instead of the header reader and measure nothing.
fn document_with_eol(eol: &[u8]) -> Vec<u8> {
    let content = b"BT /F1 24 Tf 20 100 Td (CRLINETEST) Tj ET";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>", content.len()).into_bytes(),
            eol.to_vec(),
            b"stream".to_vec(),
            eol.to_vec(),
            content.to_vec(),
            eol.to_vec(),
            b"endstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];

    let mut pdf = b"%PDF-1.4".to_vec();
    pdf.extend_from_slice(eol);
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj", i + 1).as_bytes());
        pdf.extend_from_slice(eol);
        pdf.extend_from_slice(obj);
        pdf.extend_from_slice(eol);
        pdf.extend_from_slice(b"endobj");
        pdf.extend_from_slice(eol);
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(b"xref");
    pdf.extend_from_slice(eol);
    pdf.extend_from_slice(format!("0 {n}").as_bytes());
    pdf.extend_from_slice(eol);
    // Each xref entry is exactly 20 bytes including its 2-byte terminator, per
    // §7.5.4, so the entry terminator is fixed at "\r\n" whatever `eol` is.
    pdf.extend_from_slice(b"0000000000 65535 f \r\n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \r\n").as_bytes());
    }
    pdf.extend_from_slice(b"trailer");
    pdf.extend_from_slice(eol);
    pdf.extend_from_slice(format!("<< /Size {n} /Root 1 0 R >>").as_bytes());
    pdf.extend_from_slice(eol);
    pdf.extend_from_slice(b"startxref");
    pdf.extend_from_slice(eol);
    pdf.extend_from_slice(format!("{xref}").as_bytes());
    pdf.extend_from_slice(eol);
    pdf.extend_from_slice(b"%%EOF");
    pdf.extend_from_slice(eol);
    pdf
}

/// **The control.** The LF form is the one that always worked; if it does not
/// extract, the fixture is wrong and every other assertion here is meaningless.
#[test]
fn test_the_lf_form_extracts() {
    let doc = PdfDocument::from_bytes(document_with_eol(b"\n")).expect("LF fixture parses");
    let text = doc.extract_text(0).expect("extract");
    assert!(
        text.contains("CRLINETEST"),
        "the LF fixture must extract, or this file measures nothing:\n{text:?}"
    );
}

/// §7.2.2 names three EOL markers. A document is the same document in all
/// three, so extraction must be too.
#[test]
fn test_every_eol_form_yields_the_same_text() {
    let lf = PdfDocument::from_bytes(document_with_eol(b"\n"))
        .expect("LF parses")
        .extract_text(0)
        .expect("LF extract");

    for (name, eol) in [("CR", &b"\r"[..]), ("CRLF", &b"\r\n"[..])] {
        let doc = PdfDocument::from_bytes(document_with_eol(eol))
            .unwrap_or_else(|e| panic!("{name} fixture failed to parse: {e}"));
        let text = doc
            .extract_text(0)
            .unwrap_or_else(|e| panic!("{name} extract failed: {e}"));
        assert_eq!(
            text, lf,
            "§7.2.2 makes CR, LF and CRLF equivalent end-of-line markers, so \
             the {name} form of one document must extract to the same text as \
             the LF form"
        );
    }
}

/// Appending irrelevant CR-terminated bytes after `%%EOF` does not change what
/// comes out.
///
/// A read-to-LF header scan drags the whole tail through on every object, so
/// this is the shape in which the cost grows. **It passes on the unfixed build
/// as well** — the over-long buffer still contains the header, so the answer is
/// the same and only the work differs. Kept because an over-read that ever did
/// change the answer would be a correctness defect, and this is where it would
/// show.
#[test]
fn test_a_long_cr_terminated_tail_does_not_change_the_result() {
    let small = PdfDocument::from_bytes(document_with_eol(b"\r"))
        .expect("small CR fixture parses")
        .extract_text(0)
        .expect("extract");

    // The same document with 4,000 CR-terminated comment lines appended after
    // %%EOF — bytes a conforming reader never needs, and which a read-to-LF
    // header scan would drag through on every object.
    let mut padded = document_with_eol(b"\r");
    for i in 0..4_000 {
        padded.extend_from_slice(format!("% filler line {i}\r").as_bytes());
    }
    let large = PdfDocument::from_bytes(padded)
        .expect("padded CR fixture parses")
        .extract_text(0)
        .expect("extract");

    assert_eq!(
        small, large,
        "appending CR-terminated filler after %%EOF changed the extracted \
         text; the header reader is consuming bytes past the end of the line \
        "
    );
}
