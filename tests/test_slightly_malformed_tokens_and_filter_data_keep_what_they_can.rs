//! A keyword glued to letters, an integer past the 64-bit range, and filter
//! data cut short or with one bad byte keep everything that can be read.
//!
//! ISO 32000-1:2008 §7.2.2: a keyword is a run of regular characters, so
//! `truex` is one token, not `true` followed by `x`. Annex C: an integer past
//! the reader's range is still an integer; the entry it belongs to stays.
//! §7.4.2 and §7.4.5 define ASCIIHexDecode and RunLengthDecode without
//! saying how to recover; like LZWDecode here, the bytes decoded before the
//! fault are the stream, and the loss is reported.
//!
//! The pages: one whose dictionary holds `/Custom truex /Rotate 90`, one with
//! `/Big 99999999999999999999 /Rotate 90`, and pages whose content is
//! `BT /F1 12 Tf 72 700 Td (Hello) Tj ET` filtered through RunLengthDecode
//! ending in a literal run that promises more bytes than follow, and through
//! ASCIIHexDecode with a bad digit after the text.
//! Expected: both pages are rotated 90; the text of both content pages is
//! `Hello`, and the document reports the cut stream.

use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F1 12 Tf 72 700 Td (Hello) Tj ET";

/// A one-page document whose page dictionary carries `page_extra`, whose
/// content stream dictionary carries `filter`, and whose content is `data`.
fn document(page_extra: &str, filter: &str, data: &[u8]) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_extra} /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
        )
        .into_bytes(),
    ];
    let mut stream = format!("<< {filter} /Length {} >>\nstream\n", data.len()).into_bytes();
    stream.extend_from_slice(data);
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);
    objects.push(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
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

#[test]
fn test_a_keyword_glued_to_letters_is_one_token() {
    let doc =
        PdfDocument::from_bytes(document("/Custom truex /Rotate 90", "", CONTENT)).expect("open");
    assert_eq!(doc.get_page_rotation(0).expect("rotation"), 90, "/Rotate after `truex` is read");
}

#[test]
fn test_an_integer_past_the_64_bit_range_keeps_its_entry() {
    let doc =
        PdfDocument::from_bytes(document("/Big 99999999999999999999 /Rotate 90", "", CONTENT))
            .expect("open");
    assert_eq!(doc.get_page_rotation(0).expect("rotation"), 90, "/Rotate after the big integer");
}

fn text_of(pdf: Vec<u8>) -> (String, Vec<String>) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let text = doc.extract_text(0).expect("text");
    let warnings = doc
        .structured_warnings()
        .into_iter()
        .map(|w| w.message)
        .chain(
            pdf_oxide::extractors::warnings::drain_global_warnings()
                .into_iter()
                .map(|w| w.message),
        )
        .collect();
    (text, warnings)
}

#[test]
fn test_a_run_length_stream_cut_short_keeps_its_decoded_bytes() {
    // The content as one literal run, then a literal run of 5 bytes with 2.
    let mut data = vec![(CONTENT.len() - 1) as u8];
    data.extend_from_slice(CONTENT);
    data.extend_from_slice(&[4, b' ', b'%']);
    let (text, warnings) = text_of(document("", "/Filter /RunLengthDecode", &data));
    assert!(text.contains("Hello"), "the decoded runs are the content: {text:?}");
    assert!(
        warnings.iter().any(|w| w.contains("RunLengthDecode")),
        "the cut stream is reported: {warnings:?}"
    );
}

#[test]
fn test_an_ascii_hex_stream_with_a_bad_digit_keeps_the_bytes_before_it() {
    let mut hex: String = CONTENT.iter().map(|b| format!("{b:02X}")).collect();
    hex.push_str(" 0A 4Z 42>");
    let (text, warnings) = text_of(document("", "/Filter /ASCIIHexDecode", hex.as_bytes()));
    assert!(
        text.contains("Hello"),
        "the digits before the bad one are the content: {text:?}"
    );
    assert!(
        warnings.iter().any(|w| w.contains("ASCIIHexDecode")),
        "the bad digit is reported: {warnings:?}"
    );
}
