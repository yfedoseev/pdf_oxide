//! An xref whose offsets belong to a different object is rejected.
//!
//! A classic xref whose subsection header reads `1 6` while its first entry is
//! the object-0 free-list head assigns every offset to an object number one too
//! high. Opening such a file failed with **"Invalid PDF: Catalog missing /Pages
//! entry"** — an error that names neither the xref nor the offset. qpdf, poppler
//! and pdfium warn and rebuild; pikepdf opens it with four warnings. The
//! reporter measures 1.2 % real-world prevalence across 57 files.
//!
//! ## The guard that existed for this could not see it
//!
//! `validate_object_at_offset` backs the reconstruction fallback at
//! `document.rs:1225` — if the catalog is not loadable, the whole xref is
//! rebuilt by scanning. It never fired, because the guard checked only the
//! **shape** of the header at the recorded offset:
//!
//! ```text
//! let first_is_num  = parts.next().is_some_and(|t| t.parse::<u32>().is_ok());
//! ```
//!
//! Under an off-by-one every offset still lands on *some* valid `N G obj`
//! header — just the wrong object's — so `first_is_num` is true, the guard
//! passes, and the wrong object is loaded as the catalog.
//!
//! qpdf performs exactly the comparison that was missing and reports it as
//! **`expected N 0 obj`**. Comparing the id turns a syntax check into an
//! identity check, which is what makes the fallback fire on the whole class:
//! off-by-one, misaligned and stale-offset xrefs alike, not one reported shape.
//!
//! ## The file carries its own correction
//!
//! `pdf.md:3366`:
//!
//! > **For a file that has never been incrementally updated, the
//! > cross-reference section shall contain only one subsection, whose object
//! > numbering begins at 0.**
//!
//! and `pdf.md:3451`:
//!
//! > The first entry in the table (object number 0) shall always be free and
//! > shall have a generation number of 65,535; it is shall be the head of the
//! > linked list of free objects.
//!
//! `0000000000 65535 f` is reserved for object 0 alone, so a `65535 f` entry in
//! the *first* position of a subsection headed `1 N` cannot be object 1. The
//! parser now reads such a subsection as starting at 0.
//!
//! **That correction is gated on the free-head signature exactly** — offset 0,
//! generation 65535, type `f`, first entry — and never on `start_obj > 0`
//! alone. `pdf.md:3366` permits a later subsection of an incrementally updated
//! file to begin at any object number, so a bare `start_obj > 0` test would
//! corrupt every legitimate incremental update.
//! `test_a_later_subsection_starting_above_zero_is_untouched` is that control.
//!
//! ## Two independent changes, two gates
//!
//! The identity check alone opens the file, by rejecting the misaligned catalog
//! and rebuilding. The parser correction turns that full-file rescan into a
//! correct parse. Either one on its own makes the reporter's file readable, so
//! reverting just one leaves every test here green — the gates are:
//!
//! | revert | red |
//! |---|---|
//! | **both** | `subsection_starting_at_one_…_opens`, `the_correct_header_twin_still_opens_identically` |
//! | the identity check only | `an_xref_offset_pointing_at_the_wrong_object_is_rejected` |
//!
//! The second row is why that test exists. A stale offset carries no free-head
//! signature, so the parser correction never looks at it and only the id
//! comparison can notice — which makes it the half that covers the *class*
//! (off-by-one, misaligned, stale) rather than the one shape reported.

use pdf_oxide::document::PdfDocument;

/// A one-page document, with the xref subsection header supplied by `header`
/// and its entries always listing object 0's free head first.
///
/// `header` is written verbatim, so `"0 6"` is the well-formed twin and
/// `"1 6"` is the reporter's file. Every other byte is identical between the
/// two — which is what makes the pair a fixture rather than two documents.
///
/// **The catalog is object 5, not object 1, and that is load-bearing.** A first
/// version of this fixture put the catalog first with `/Root 1 0 R`. Under the
/// `1 6` header object 1 then takes the free-list head — offset 0 — and
/// `validate_object_at_offset` seeks there, reads `%PDF-1.7`, fails to parse a
/// number and rejects it *even without the identity check*. So reconstruction
/// already fired and the file already opened: the fixture was green under both
/// reverts and measured nothing.
///
/// With the catalog last, `/Root 5 0 R` resolves through the off-by-one to
/// object 4's header — a perfectly valid `4 0 obj` at a perfectly valid
/// offset. The shape check passes, the font dictionary is loaded as the
/// catalog, and the failure surfaces as the reporter's **"Catalog missing
/// /Pages entry"**. That is the shape the guard could not see.
fn document_with_xref_header(header: &str) -> Vec<u8> {
    let content = "BT /F1 24 Tf 1 0 0 1 72 700 Tm (Hello World) Tj ET\n";
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Pages /Kids [2 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 1 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 4 0 R >> >> /Contents 3 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Catalog /Pages 1 0 R >>".to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n{header}\n").as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 5 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_subsection_starting_at_one_with_the_object_zero_free_head_opens() {
    let doc = PdfDocument::from_bytes(document_with_xref_header("1 6")).expect(
        "a `1 6` header whose first entry is the object-0 free head must open — \
         every offset lands one object too high, and the guard that exists to \
         catch that compared only the header's shape",
    );
    assert_eq!(doc.page_count().expect("page count"), 1);
    let text = doc.extract_text(0).unwrap_or_default();
    assert!(text.contains("Hello World"), "got {text:?}");
}

#[test]
fn test_the_correct_header_twin_still_opens_identically() {
    // **The control the analysis asks for**: the same bytes with a well-formed
    // `0 6` header. It proves the fix did not simply force reconstruction on
    // everything — and, paired with the test above, that the two files now
    // agree.
    let ok = PdfDocument::from_bytes(document_with_xref_header("0 6")).expect("open");
    let bad = PdfDocument::from_bytes(document_with_xref_header("1 6")).expect("open");
    assert_eq!(
        ok.extract_text(0).unwrap_or_default(),
        bad.extract_text(0).unwrap_or_default(),
        "the two files differ only in the xref header and must extract the same text"
    );
    assert_eq!(ok.page_count().ok(), bad.page_count().ok());
}

#[test]
fn test_a_later_subsection_starting_above_zero_is_untouched() {
    // **The control that keeps the parser correction narrow.** `pdf.md:3366`
    // permits a later subsection of an incrementally updated file to begin at
    // any object number, so the correction is gated on the free-head signature
    // and not on `start_obj > 0`. Here the second subsection legitimately
    // starts at 5 and its first entry is a normal in-use entry, so nothing may
    // be renumbered.
    let content = "BT /F1 24 Tf 1 0 0 1 72 700 Tm (Hello World) Tj ET\n";
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    // Two subsections: `0 5` for objects 0..4, then `5 1` for object 5.
    out.extend_from_slice(b"xref\n0 5\n");
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs[..4] {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(b"5 1\n");
    out.extend_from_slice(format!("{:010} 00000 n \n", offs[4]).as_bytes());
    out.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(out).expect("a two-subsection xref must open");
    let text = doc.extract_text(0).unwrap_or_default();
    assert!(
        text.contains("Hello World"),
        "the second subsection starts at 5 legitimately and must not be \
         renumbered to 0 (pdf.md:3366).\nGot: {text:?}"
    );
}

#[test]
fn test_a_free_head_in_a_later_position_is_not_treated_as_a_correction() {
    // The signature is "first entry of the subsection", not "any `65535 f`
    // anywhere". A subsection that legitimately begins at 5 and happens to
    // carry a free entry later must be left alone.
    let content = "BT /F1 24 Tf 1 0 0 1 72 700 Tm (Hello World) Tj ET\n";
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 5\n");
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs[..4] {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    // Subsection starting at 5: a real entry, then a free one.
    out.extend_from_slice(b"5 2\n");
    out.extend_from_slice(format!("{:010} 00000 n \n", offs[4]).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    out.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(out).expect("open");
    let text = doc.extract_text(0).unwrap_or_default();
    assert!(text.contains("Hello World"), "got {text:?}");
}

/// A well-formed `0 6` header, but the entry for object 5 carries object 4's
/// offset — a **stale offset**, with no free-head anomaly anywhere.
///
/// This is the shape that gates the identity check on its own. The parser
/// correction cannot help: the header starts at 0, so it never looks. Only
/// comparing the id at the offset against the id requested can notice, which is
/// exactly what qpdf reports as `expected 5 0 obj`.
fn document_with_a_stale_root_offset() -> Vec<u8> {
    let content = "BT /F1 24 Tf 1 0 0 1 72 700 Tm (Hello World) Tj ET\n";
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Pages /Kids [2 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 1 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 4 0 R >> >> /Contents 3 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Catalog /Pages 1 0 R >>".to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 6\n");
    out.extend_from_slice(b"0000000000 65535 f \n");
    for (i, off) in offs.iter().enumerate() {
        // Object 5's entry points at object 4's header instead of its own.
        let written = if i == 4 { offs[3] } else { *off };
        out.extend_from_slice(format!("{written:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 5 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_an_xref_offset_pointing_at_the_wrong_object_is_rejected() {
    // **The gate for the identity check, and the reason it is the more valuable
    // half.** A stale offset has no free-head signature, so the parser
    // correction never looks at it; only the id comparison can notice, and
    // noticing is what lets the existing reconstruction fallback rebuild the
    // file. This covers the whole class — off-by-one, misaligned and stale
    // offsets — rather than the one shape the reporter happened to send.
    let doc = PdfDocument::from_bytes(document_with_a_stale_root_offset()).expect(
        "the entry for object 5 points at object 4's header; the guard compared          only the header's shape, so it passed and the font dictionary was          loaded as the catalog",
    );
    assert_eq!(doc.page_count().expect("page count"), 1);
    assert!(doc
        .extract_text(0)
        .unwrap_or_default()
        .contains("Hello World"));
}

#[test]
fn test_a_wholly_healthy_file_still_opens() {
    // The cost guard, in the form this level can state. The identity check must
    // not send a well-formed file down the reconstruction path; the observable
    // is simply that a normal document still reads.
    let doc = PdfDocument::from_bytes(document_with_xref_header("0 6")).expect("open");
    assert_eq!(doc.page_count().expect("count"), 1);
    assert!(doc
        .extract_text(0)
        .unwrap_or_default()
        .contains("Hello World"));
}
