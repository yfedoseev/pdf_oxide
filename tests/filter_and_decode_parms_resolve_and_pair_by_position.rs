//! `/Filter` and `/DecodeParms` may be indirect, and an array of parameters
//! pairs with the filter array by position.
//!
//! ISO 32000-1:2008 §7.3.10: any object in a dictionary may be an indirect
//! reference. Table 5: `/DecodeParms` holds one parameter dictionary per
//! filter, in the filters' order, with `null` for a filter that takes none.
//! The decoder ignored an indirect `/Filter` or `/DecodeParms`, and took the
//! first non-null parameter dictionary of an array for the last filter.

use flate2::write::ZlibEncoder;
use flate2::Compression;
use pdf_oxide::PdfDocument;
use std::io::Write;

const CONTENT: &[u8] = b"BT /F1 24 Tf 72 700 Td (Filtered content) Tj ET";
const COLUMNS: usize = 8;

/// CONTENT, padded to whole rows, PNG Up-predicted (Predictor 12) and
/// deflated.
fn predicted_flate() -> Vec<u8> {
    predicted_flate_of(CONTENT)
}

/// `bytes`, padded to whole rows, PNG Up-predicted (Predictor 12) and
/// deflated.
fn predicted_flate_of(bytes: &[u8]) -> Vec<u8> {
    let mut raw = bytes.to_vec();
    while !raw.len().is_multiple_of(COLUMNS) {
        raw.push(b' ');
    }
    let mut rows = Vec::new();
    let mut prev = vec![0u8; COLUMNS];
    for line in raw.chunks(COLUMNS) {
        rows.push(2);
        rows.extend(line.iter().zip(&prev).map(|(b, p)| b.wrapping_sub(*p)));
        prev = line.to_vec();
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&rows).unwrap();
    enc.finish().unwrap()
}

fn hex(bytes: &[u8]) -> Vec<u8> {
    let mut s: Vec<u8> = bytes
        .iter()
        .flat_map(|b| format!("{b:02X}").into_bytes())
        .collect();
    s.push(b'>');
    s
}

/// A page whose content stream has the entries `dict` and the stored bytes
/// `data`; `extra` objects are appended as objects 5, 6, ….
fn page(dict: &str, data: &[u8], extra: &[&str]) -> Vec<u8> {
    let mut stream = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    stream.extend_from_slice(data);
    stream.extend_from_slice(b"\nendstream");
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_vec(),
        stream,
    ];
    objects.extend(extra.iter().map(|e| e.as_bytes().to_vec()));
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn assert_reads(pdf: Vec<u8>) {
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("Filtered content"), "{text:?}");
}

#[test]
fn test_indirect_decode_parms_dictionary_is_applied() {
    assert_reads(page(
        "/Filter /FlateDecode /DecodeParms 5 0 R",
        &predicted_flate(),
        &[&format!("<< /Predictor 12 /Columns {COLUMNS} >>")],
    ));
}

#[test]
fn test_indirect_filter_name_is_applied() {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(CONTENT).unwrap();
    assert_reads(page("/Filter 5 0 R", &enc.finish().unwrap(), &["/FlateDecode"]));
}

#[test]
fn test_indirect_filter_array_is_applied() {
    assert_reads(page(
        "/Filter 5 0 R /DecodeParms [null << /Predictor 12 /Columns 8 >>]",
        &hex(&predicted_flate()),
        &["[/ASCIIHexDecode /FlateDecode]"],
    ));
}

#[test]
fn test_decode_parms_array_pairs_with_the_filters_by_position() {
    // The predictor belongs to FlateDecode, the second filter; the first
    // filter's entry is an empty dictionary.
    assert_reads(page(
        "/Filter [/ASCIIHexDecode /FlateDecode] \
         /DecodeParms [<< >> << /Predictor 12 /Columns 8 >>]",
        &hex(&predicted_flate()),
        &[],
    ));
}

#[test]
fn test_decode_parms_array_with_an_indirect_entry() {
    assert_reads(page(
        "/Filter [/ASCIIHexDecode /FlateDecode] /DecodeParms [null 5 0 R]",
        &hex(&predicted_flate()),
        &[&format!("<< /Predictor 12 /Columns {COLUMNS} >>")],
    ));
}

/// A predictor belongs to the filter whose parameters carry it, and is undone
/// at that filter's stage (§7.4.4.4, Table 8): with `/Filter [/FlateDecode
/// /ASCIIHexDecode]` and the predictor on the first, the inflated bytes are
/// un-predicted before the hex is read. Undone after the whole chain, it
/// would run over the decoded text and corrupt it.
#[test]
fn test_a_predictor_on_a_filter_before_the_last_is_undone_at_its_stage() {
    let stored = predicted_flate_of(&hex(CONTENT));
    assert_reads(page(
        "/Filter [/FlateDecode /ASCIIHexDecode] /DecodeParms [<< /Predictor 12 /Columns 8 >> null]",
        &stored,
        &[],
    ));
}
