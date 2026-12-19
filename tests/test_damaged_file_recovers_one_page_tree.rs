//! A damaged file recovers the same page tree every time.
//!
//! When the xref is unusable, reconstruction scans the file and picks a
//! `/Root`. Objects found inside an object stream were collected into a
//! `HashMap` and walked in **hash order**, with `get_or_insert` — first one seen
//! wins. Rust seeds each `HashMap` differently, so the same damaged bytes
//! recovered a *different* `/Root` between runs of the same binary.
//!
//! The fix sorts by ascending object number before the walk, matching the order
//! the sibling non-object-stream path already uses (`smallest_object_numbers`).
//!
//! **It is already in the tree** — `xref_reconstruction.rs` carries the sort and
//! a comment naming the defect precisely — but no test named it and nothing
//! cited an earlier report, which is the same gap an earlier report had: a guard that reads as a
//! redundant `sort_by_key` to the next person simplifying the function.
//!
//! The fixture makes the choice observable: one object stream holding **two**
//! `/Catalog` objects, at object numbers 10 and 20, whose page trees carry
//! different text. Under hash order the recovered document is either of them;
//! under the fix it is always object 10's.

use pdf_oxide::document::PdfDocument;
use std::collections::BTreeSet;

/// A file whose `startxref` points nowhere, forcing reconstruction, containing
/// an object stream with two complete, competing document trees.
fn damaged_file_with_two_catalogs() -> Vec<u8> {
    let bodies: [(u32, &str); 6] = [
        (10, "<< /Type /Catalog /Pages 11 0 R >>"),
        (11, "<< /Type /Pages /Kids [12 0 R] /Count 1 >>"),
        (
            12,
            "<< /Type /Page /Parent 11 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 30 0 R >> >> /Contents 13 0 R >>",
        ),
        (20, "<< /Type /Catalog /Pages 21 0 R >>"),
        (21, "<< /Type /Pages /Kids [22 0 R] /Count 1 >>"),
        (
            22,
            "<< /Type /Page /Parent 21 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 30 0 R >> >> /Contents 23 0 R >>",
        ),
    ];

    // /ObjStm payload: the "num offset" header, then the objects.
    let mut data = Vec::new();
    let mut pairs = Vec::new();
    for (num, body) in &bodies {
        pairs.push(format!("{num} {}", data.len()));
        data.extend_from_slice(body.as_bytes());
        data.push(b' ');
    }
    let header = format!("{}\n", pairs.join(" "));
    let mut payload = header.clone().into_bytes();
    payload.extend_from_slice(&data);
    let compressed = deflate(&payload);

    let mut out = b"%PDF-1.7\n".to_vec();
    let push = |out: &mut Vec<u8>, num: u32, body: &[u8]| {
        out.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    };

    let c1 = b"BT /F1 24 Tf 20 700 Td (FIRSTCATALOG) Tj ET\n";
    let c2 = b"BT /F1 24 Tf 20 700 Td (SECONDCATALOG) Tj ET\n";
    push(
        &mut out,
        13,
        &[
            format!("<< /Length {} >>\nstream\n", c1.len()).into_bytes(),
            c1.to_vec(),
            b"endstream".to_vec(),
        ]
        .concat(),
    );
    push(
        &mut out,
        23,
        &[
            format!("<< /Length {} >>\nstream\n", c2.len()).into_bytes(),
            c2.to_vec(),
            b"endstream".to_vec(),
        ]
        .concat(),
    );
    push(&mut out, 30, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    push(
        &mut out,
        1,
        &[
            format!(
                "<< /Type /ObjStm /N {} /First {} /Length {} /Filter /FlateDecode >>\nstream\n",
                bodies.len(),
                header.len(),
                compressed.len()
            )
            .into_bytes(),
            compressed,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    );
    // The damage: startxref points past the end of the file.
    out.extend_from_slice(b"startxref\n999999\n%%EOF\n");
    out
}

/// Minimal zlib wrapper around a stored (uncompressed) deflate block, so the
/// fixture needs no compression dependency and stays byte-inspectable.
fn deflate(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01]; // zlib header, no preset dictionary
    for (i, chunk) in data.chunks(65_535).enumerate() {
        let last = (i + 1) * 65_535 >= data.len();
        out.push(if last { 1 } else { 0 });
        out.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
        out.extend_from_slice(&(!(chunk.len() as u16)).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for byte in data {
        a = (a + *byte as u32) % 65_521;
        b = (b + a) % 65_521;
    }
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

#[test]
fn test_reconstruction_recovers_the_same_document_every_time() {
    let bytes = damaged_file_with_two_catalogs();
    let mut outcomes: BTreeSet<String> = BTreeSet::new();

    // Repeated within one process: each `HashMap` gets its own seed, so hash
    // order differs between opens and the non-determinism is observable here
    // rather than only across runs.
    for _ in 0..40 {
        let doc = PdfDocument::from_bytes(bytes.clone()).expect("the file must still open");
        outcomes.insert(format!(
            "pages={} text={}",
            doc.page_count().unwrap_or(0),
            doc.extract_text(0).unwrap_or_default().trim()
        ));
    }

    // Premise: the fixture must actually recover a document, or "always the
    // same" is satisfied by always failing.
    assert!(
        outcomes.iter().any(|o| o.contains("CATALOG")),
        "premise: reconstruction must recover one of the two documents. \
         Outcomes: {outcomes:?}"
    );
    assert_eq!(
        outcomes.len(),
        1,
        "the same damaged bytes recovered {} different documents across 40 \
         opens. Objects inside an object stream must be walked in a stable \
         order, not hash order:\n  {}",
        outcomes.len(),
        outcomes.iter().cloned().collect::<Vec<_>>().join("\n  ")
    );
}

#[test]
fn test_recovered_catalog_is_the_lowest_numbered_one() {
    // Not just stable — stable on a stated rule. Ascending object number is the
    // order the sibling non-object-stream path already uses, so the two paths
    // agree about which /Root wins.
    //
    // This one is **not** a gate: on the unfixed tree it passes or fails
    // depending on the hash seed, which is the defect itself. The gate is the
    // test above; this pins *which* answer the stable order gives.
    let doc = PdfDocument::from_bytes(damaged_file_with_two_catalogs()).expect("open");
    let text = doc.extract_text(0).unwrap_or_default();
    assert!(
        text.contains("FIRSTCATALOG"),
        "object 10's catalog must win over object 20's.\nGot: {text:?}"
    );
}
