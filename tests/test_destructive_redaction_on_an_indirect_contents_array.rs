//! ISO 32000-1:2008 Table 30 — `/Contents` may be an **indirect reference to an
//! array**, and redaction must not leak the original streams when it is.
//!
//! Table 30 types `/Contents` as *stream or array* with **no direct/indirect
//! qualifier** — in pointed contrast to `/Parent` in the same table, which is
//! explicitly "shall be an indirect reference". With §7.3.10 ("any object value
//! may be a direct or an indirect reference; the semantics are equivalent") and
//! §7.3.9 (null is equivalent to absent), four shapes are legal:
//!
//! | shape | form |
//! |---|---|
//! | A | absent, or null |
//! | B | reference → stream |
//! | C | direct array of references |
//! | D | **reference → array of references** |
//! | E | an array carrying nulls or dangling references |
//!
//! The editor had no shared resolver, so its three `/Contents` sites drifted
//! apart and all three assumed a reference implies a stream. Shape D therefore
//! failed with `InvalidObjectType { expected: "Stream", found: "Array" }`.
//!
//! **The crash is not the dangerous part.** `apply_redactions_destructive`
//! records the ids of the original content objects in `redacted_orphan_ids`, and
//! the writer refuses to emit those "regardless of GC reachability" — which is
//! load-bearing, because reachability does not drop them: the walk seeds from the
//! *source* trailer and the rewritten page dictionary is never inserted into
//! `modified_objects`, so it still follows `/Contents 4 0 R → [5 0 R 7 0 R]` and
//! marks 5 and 7 reachable.
//!
//! On shape D the bookkeeping recorded only `{4}` — the array's own id. Objects 5
//! and 7, the ones holding the secret, were in neither the orphan set nor the
//! unreachable set, so they would be written out verbatim. **Repairing the crash
//! alone would have turned a loud failure into a silent under-redaction**, with
//! the call returning `Ok` and a positive glyph count while the complete
//! pre-redaction streams sat in the saved file as xref-listed orphans.
//!
//! That is why the assertion below scans the **raw saved bytes** for the secret
//! rather than re-extracting text. Extraction follows `/Contents` and never
//! visits an orphan, so a text-based assertion passes on a leaking file — which
//! is exactly why the existing shape-C test did not catch this.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::redaction::RedactionOptions;

const SECRET: &str = "CLASSIFIED-XY7";
const KEPT: &str = "PublicHeading";

/// Build a one-page PDF whose `/Contents` takes the requested shape.
///
/// Object 5 draws the secret, object 7 draws the kept text. Both sit at known
/// positions so a redaction rectangle can cover exactly one of them.
fn pdf_with_contents_shape(shape: char) -> Vec<u8> {
    let secret_stream = format!("BT /F1 12 Tf 72 700 Td ({SECRET}) Tj ET\n");
    let kept_stream = format!("BT /F1 12 Tf 72 500 Td ({KEPT}) Tj ET\n");

    let contents_entry = match shape {
        'A' => "/Contents null".to_string(),
        'B' => "/Contents 5 0 R".to_string(),
        'C' => "/Contents [5 0 R 7 0 R]".to_string(),
        'D' => "/Contents 4 0 R".to_string(),
        // Shape E: an indirect array carrying a null and a dangling reference.
        'E' => "/Contents 4 0 R".to_string(),
        _ => panic!("unknown shape {shape}"),
    };

    let array_object = match shape {
        'E' => "[5 0 R null 99 0 R 7 0 R]".to_string(),
        _ => "[5 0 R 7 0 R]".to_string(),
    };

    let stream_obj = |body: &str| -> Vec<u8> {
        [
            format!("<< /Length {} >>\nstream\n", body.len()).into_bytes(),
            body.as_bytes().to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat()
    };

    let objects: Vec<Vec<u8>> = vec![
        // 1 catalog
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        // 2 page tree
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        // 3 page
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {contents_entry} \
             /Resources << /Font << /F1 6 0 R >> >> >>"
        )
        .into_bytes(),
        // 4 the content array (unreferenced for shapes A, B and C)
        array_object.into_bytes(),
        // 5 the secret stream
        stream_obj(&secret_stream),
        // 6 font
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        // 7 the kept stream
        stream_obj(&kept_stream),
    ];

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

/// The secret's rectangle, as `[x0 y0 x1 y1]`: the run at y = 700, generously
/// bounded so it covers the whole line without touching the kept run at 500.
const SECRET_RECT: [f32; 4] = [60.0, 690.0, 360.0, 720.0];

/// Redact the secret destructively and return the saved bytes.
///
/// **Saved with `compress: false`, and that is not incidental.** The writer
/// Flate-compresses streams by default, so a leaked secret is present but
/// unreadable to a plaintext scan: the assertion below would pass while the
/// complete pre-redaction stream sat in the file. Saving uncompressed is what
/// makes the scan mean what it says.
fn redact_and_save(shape: char) -> (Vec<u8>, usize) {
    let mut ed = DocumentEditor::from_bytes(pdf_with_contents_shape(shape)).expect("editor opens");
    ed.add_redaction(0, SECRET_RECT, Some([0.0, 0.0, 0.0]))
        .expect("the region is on the page");
    let report = ed
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redaction should not error on any legal /Contents shape");
    let options = SaveOptions {
        compress: false,
        ..SaveOptions::full_rewrite()
    };
    let bytes = ed
        .save_to_bytes_with_options(options)
        .expect("save succeeds");
    (bytes, report.glyphs_removed)
}

/// `haystack` contains `needle` as a raw byte run.
fn contains_bytes(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

#[test]
fn test_indirect_contents_array_redacts_without_erroring() {
    // Shape D. The reported symptom: InvalidObjectType { expected: "Stream",
    // found: "Array" }. Table 30 places no direct/indirect qualifier on
    // /Contents, so this file is legal and must be handled.
    let (_, glyphs) = redact_and_save('D');
    assert!(glyphs > 0, "the redaction must find and remove the secret's glyphs on shape D");
}

#[test]
fn test_indirect_contents_array_does_not_leak_the_secret_into_the_saved_bytes() {
    // The assertion that catches the silent leak. Scanning the saved bytes,
    // not the extracted text: extraction follows /Contents and never visits an
    // orphan, so a text assertion passes on a leaking file.
    let (bytes, _) = redact_and_save('D');
    assert!(
        !contains_bytes(&bytes, SECRET),
        "the pre-redaction content stream survived in the saved file as an \
         orphan. The orphan bookkeeping recorded the /Contents array's own id \
         instead of the ids of the streams inside it, so the writer never \
         dropped them."
    );
}

#[test]
fn test_unredacted_content_survives_on_an_indirect_contents_array() {
    // The counter-case. A "fix" that dropped every content stream on shape D
    // would pass the leak assertion above and destroy the page.
    let (bytes, _) = redact_and_save('D');
    assert!(
        contains_bytes(&bytes, KEPT),
        "the second content stream is not covered by the rectangle and must \
         survive; dropping it would pass the leak test by destroying the page"
    );
}

#[test]
fn test_direct_contents_array_still_redacts_and_does_not_leak() {
    // Shape C, the shape the existing test covers. It must stay green, and it
    // gets the raw-bytes assertion the existing one lacks.
    let (bytes, glyphs) = redact_and_save('C');
    assert!(glyphs > 0, "shape C must still redact");
    assert!(
        !contains_bytes(&bytes, SECRET),
        "shape C must not leak the pre-redaction stream either"
    );
    assert!(contains_bytes(&bytes, KEPT), "shape C keeps the other stream");
}

#[test]
fn test_single_stream_reference_still_redacts_and_does_not_leak() {
    // Shape B, the simplest legal form and the one that always worked.
    let (bytes, glyphs) = redact_and_save('B');
    assert!(glyphs > 0, "shape B must still redact");
    assert!(
        !contains_bytes(&bytes, SECRET),
        "shape B must not leak the pre-redaction stream"
    );
}

#[test]
fn test_nulls_and_dangling_references_in_the_array_are_tolerated() {
    // Shape E. §7.3.9 makes null equivalent to absent, and a producer that
    // deleted a stream may leave a hole or a reference to nothing. Neither is
    // a reason to fail, and neither may be a reason to skip the redaction.
    let (bytes, glyphs) = redact_and_save('E');
    assert!(
        glyphs > 0,
        "a null and a dangling reference in the array must be skipped, not \
         abort the redaction"
    );
    assert!(
        !contains_bytes(&bytes, SECRET),
        "shape E must not leak the pre-redaction stream"
    );
    assert!(contains_bytes(&bytes, KEPT), "shape E keeps the other stream");
}

#[test]
fn test_page_with_no_contents_is_not_an_error() {
    // Shape A. §7.3.9: null is equivalent to absent, and Table 30 makes
    // /Contents optional — a blank page redacts to nothing, without erroring.
    let mut ed = DocumentEditor::from_bytes(pdf_with_contents_shape('A')).expect("editor opens");
    ed.add_redaction(0, SECRET_RECT, Some([0.0, 0.0, 0.0]))
        .expect("the region is on the page");
    let report = ed
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("a page with no /Contents is not an error");
    assert_eq!(report.glyphs_removed, 0, "there is nothing to redact");
}

#[test]
fn test_page_images_do_not_crash_on_an_indirect_contents_array() {
    // The third site with the same defect, byte for byte. It is not on the
    // redaction path, but it fails the same way and is fixed by the same
    // resolver.
    let mut ed = DocumentEditor::from_bytes(pdf_with_contents_shape('D')).expect("editor opens");
    let images = ed
        .get_page_images(0)
        .expect("get_page_images must handle an indirect /Contents array");
    assert!(images.is_empty(), "this fixture draws no images");
}
