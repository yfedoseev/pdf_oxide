//! A cross-reference stream whose `/DecodeParms` array pairs a null with its
//! first filter reads the predictor from the second.
//!
//! ISO 32000-1:2008 §7.4.1, Table 5: a `/DecodeParms` array holds one entry
//! per filter, in the filters' order, `null` for a filter that takes none.
//! With `/Filter [/ASCIIHexDecode /FlateDecode]` and `/DecodeParms [null <<
//! /Predictor 12 … >>]` the predictor is the Flate filter's. Read from the
//! array's first entry, the cross-reference stream had no predictor, its rows
//! were misread, and the file was opened only by rebuilding its table.
//!
//! The file: a catalog, a page tree, a page and its content, and object 5,
//! the cross-reference stream (`/W [1 4 2]`), its rows Up-predicted,
//! deflated and hex-coded. No cross-reference table.

use flate2::write::ZlibEncoder;
use flate2::Compression;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;
use std::io::Write;

const CONTENT: &[u8] = b"BT /F1 24 Tf 72 700 Td (Cross referenced) Tj ET";

/// The file, its `/DecodeParms` array as given, the rows deflated then
/// hex-coded (`/Filter [/ASCIIHexDecode /FlateDecode]`).
fn pdf(decode_parms: &str) -> Vec<u8> {
    pdf_with(false, decode_parms)
}

/// The file, its rows deflated then hex-coded, or with `flate_first` hex-coded
/// then deflated (`/Filter [/FlateDecode /ASCIIHexDecode]`), the predictor
/// applied to the bytes the Flate filter holds either way.
fn pdf_with(flate_first: bool, decode_parms: &str) -> Vec<u8> {
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_vec(),
        {
            let mut s = format!("<< /Length {} >>\nstream\n", CONTENT.len()).into_bytes();
            s.extend_from_slice(CONTENT);
            s.extend_from_slice(b"\nendstream");
            s
        },
    ];
    let mut out = b"%PDF-1.5\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref_at = out.len();
    offsets.push(xref_at);
    // Rows of /W [1 4 2]: the free head of the list, then each object in use.
    let mut rows: Vec<[u8; 7]> = vec![[0, 0, 0, 0, 0, 0xFF, 0xFF]];
    for off in &offsets {
        let o = (*off as u32).to_be_bytes();
        rows.push([1, o[0], o[1], o[2], o[3], 0, 0]);
    }
    let raw: Vec<u8> = rows.iter().flatten().copied().collect();
    let hex = |bytes: &[u8]| -> Vec<u8> {
        let mut h: Vec<u8> = bytes
            .iter()
            .flat_map(|b| format!("{b:02X}").into_bytes())
            .collect();
        h.push(b'>');
        h
    };
    // PNG Up prediction (§7.4.4.4), a tag byte before each row of `columns`.
    let predict_and_deflate = |bytes: &[u8], columns: usize| -> Vec<u8> {
        let mut predicted = Vec::new();
        let mut prev = vec![0u8; columns];
        for row in bytes.chunks(columns) {
            predicted.push(2);
            predicted.extend(row.iter().zip(&prev).map(|(b, p)| b.wrapping_sub(*p)));
            prev = row.to_vec();
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&predicted).unwrap();
        enc.finish().unwrap()
    };
    let (coded, filters) = if flate_first {
        // The hex text is what the Flate filter holds: it is predicted in
        // rows of 14 hex digits, one row of the table each.
        let mut text = hex(&raw);
        text.pop();
        (predict_and_deflate(&text, 14), "[/FlateDecode /ASCIIHexDecode]")
    } else {
        (hex(&predict_and_deflate(&raw, 7)), "[/ASCIIHexDecode /FlateDecode]")
    };
    let n = offsets.len() + 1;
    out.extend_from_slice(
        format!(
            "{} 0 obj\n<< /Type /XRef /Size {n} /Root 1 0 R /W [1 4 2] \
             /Filter {filters} /DecodeParms {decode_parms} \
             /Length {} >>\nstream\n",
            offsets.len(),
            coded.len()
        )
        .as_bytes(),
    );
    out.extend_from_slice(&coded);
    out.extend_from_slice(format!("\nendstream\nendobj\nstartxref\n{xref_at}\n%%EOF\n").as_bytes());
    out
}

fn rebuilt(doc: &PdfDocument) -> bool {
    doc.structured_warnings()
        .iter()
        .any(|w| w.category == WarningCategory::XrefRecovery)
}

#[test]
fn test_an_xref_stream_reads_its_predictor_from_its_flate_filters_parameters() {
    let doc = PdfDocument::from_bytes(pdf("[null << /Predictor 12 /Columns 7 >>]")).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Cross referenced"), "{text:?}");
    assert!(
        !rebuilt(&doc),
        "the table was read, not rebuilt: {:?}",
        doc.structured_warnings()
    );
}

/// The check above can tell: with the parameters on the hex filter's slot the
/// Flate filter has no predictor, and the table must be rebuilt.
#[test]
fn test_an_xref_stream_with_its_predictor_on_the_wrong_filter_is_rebuilt() {
    let doc = PdfDocument::from_bytes(pdf("[<< /Predictor 12 /Columns 7 >> null]")).unwrap();
    let _ = doc.extract_text(0);
    assert!(rebuilt(&doc), "the misread table was rebuilt: {:?}", doc.structured_warnings());
}

/// A predictor is undone at its own filter's stage (§7.4.4.4): with
/// `/Filter [/FlateDecode /ASCIIHexDecode]` and the predictor on the first,
/// the inflated bytes are un-predicted before the hex is read. Undone after
/// the whole chain, it ran over the decoded table and the table was rebuilt.
#[test]
fn test_an_xref_streams_predictor_on_its_first_filter_is_undone_at_that_stage() {
    let doc =
        PdfDocument::from_bytes(pdf_with(true, "[<< /Predictor 12 /Columns 14 >> null]")).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Cross referenced"), "{text:?}");
    assert!(
        !rebuilt(&doc),
        "the table was read, not rebuilt: {:?}",
        doc.structured_warnings()
    );
}
