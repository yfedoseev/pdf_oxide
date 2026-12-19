//! ISO 32000-1:2008 — destructive redaction must not report success while the
//! secret is still in the file.
//!
//! Two classes of content survived a destructive redaction that returned `Ok`:
//! a **JPEG photo**, still recoverable by scanning for `FF D8 … FF D9`, and
//! **letters drawn as filled paths** with no font at all, which some printers
//! emit for headings — `pdftotext` finds nothing, and neither does a text-based
//! redaction engine.
//!
//! Ordinary text *is* removed, so the text path works; images and vector glyph
//! outlines were simply never considered. `redaction::image_prune`'s
//! `classify_image_placement` — which decides Keep / DeleteFull / Overwrite for
//! exactly this situation — had **no caller**.
//!
//! The reporter's framing is the right one, and it is `AGENTS.md` rule 6 on the
//! library's most consequential surface: *"If it can't wipe that data, I think
//! it should error. Success with the secret still in the file is the bad case."*
//!
//! So the requirement asserted here is **remove or refuse**, never "succeed and
//! leave it": either the bytes are gone, or the call returns `Err`. Each test
//! below accepts both outcomes and rejects only the third.
//!
//! **The byte-scan control is mandatory here more than anywhere.** A scan that
//! cannot find the secret when it *is* present would report success on every
//! file — that is how the first version of an earlier leak test passed
//! against a file that provably still contained the secret. So every assertion is paired
//! with a control proving the scan finds the bytes before redaction, and the
//! save is uncompressed so the scan sees what is actually there.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::redaction::RedactionOptions;

/// A 16x16 JPEG. Its SOI/EOI markers and its entropy-coded bytes are what the
/// scan looks for.
const TINY_JPEG: &[u8] = &[
    255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 255, 219, 0, 67, 0, 3,
    2, 2, 3, 2, 2, 3, 3, 3, 3, 4, 3, 3, 4, 5, 8, 5, 5, 4, 4, 5, 10, 7, 7, 6, 8, 12, 10, 12, 12, 11,
    10, 11, 11, 13, 14, 18, 16, 13, 14, 17, 14, 11, 11, 16, 22, 16, 17, 19, 20, 21, 21, 21, 12, 15,
    23, 24, 22, 20, 24, 18, 20, 21, 20, 255, 219, 0, 67, 1, 3, 4, 4, 5, 4, 5, 9, 5, 5, 9, 20, 13,
    11, 13, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    20, 20, 20, 20, 255, 192, 0, 17, 8, 0, 16, 0, 16, 3, 1, 34, 0, 2, 17, 1, 3, 17, 1, 255, 196, 0,
    31, 0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    255, 196, 0, 181, 16, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125, 1, 2, 3, 0, 4, 17, 5,
    18, 33, 49, 65, 6, 19, 81, 97, 7, 34, 113, 20, 50, 129, 145, 161, 8, 35, 66, 177, 193, 21, 82,
    209, 240, 36, 51, 98, 114, 130, 9, 10, 22, 23, 24, 25, 26, 37, 38, 39, 40, 41, 42, 52, 53, 54,
    55, 56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101,
    102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 131, 132, 133, 134, 135, 136,
    137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169,
    170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202,
    210, 211, 212, 213, 214, 215, 216, 217, 218, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234,
    241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 255, 196, 0, 31, 1, 0, 3, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 255, 196, 0, 181, 17, 0, 2, 1, 2,
    4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119, 0, 1, 2, 3, 17, 4, 5, 33, 49, 6, 18, 65, 81, 7, 97, 113,
    19, 34, 50, 129, 8, 20, 66, 145, 161, 177, 193, 9, 35, 51, 82, 240, 21, 98, 114, 209, 10, 22,
    36, 52, 225, 37, 241, 23, 24, 25, 26, 38, 39, 40, 41, 42, 53, 54, 55, 56, 57, 58, 67, 68, 69,
    70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115,
    116, 117, 118, 119, 120, 121, 122, 130, 131, 132, 133, 134, 135, 136, 137, 138, 146, 147, 148,
    149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181,
    182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201, 202, 210, 211, 212, 213, 214,
    215, 216, 217, 218, 226, 227, 228, 229, 230, 231, 232, 233, 234, 242, 243, 244, 245, 246, 247,
    248, 249, 250, 255, 218, 0, 12, 3, 1, 0, 2, 17, 3, 17, 0, 63, 0, 249, 87, 194, 159, 10, 126,
    231, 238, 127, 74, 246, 111, 9, 252, 41, 251, 159, 185, 253, 43, 216, 188, 39, 240, 167, 238,
    126, 231, 244, 175, 102, 240, 167, 194, 159, 185, 251, 159, 210, 186, 243, 158, 48, 223, 222,
    39, 195, 110, 61, 248, 61, 254, 199, 255, 217,
];

fn stream_obj(dict: &str, body: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes(),
        body.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

fn assemble(objects: &[Vec<u8>]) -> Vec<u8> {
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

/// A page drawing the JPEG across (20,20)-(80,80) on a 100x100 page.
fn page_with_jpeg() -> Vec<u8> {
    let content = b"q 60 0 0 60 20 20 cm /Im0 Do Q\n".to_vec();
    assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", &content),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 16 /Height 16 \
             /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
            TINY_JPEG,
        ),
    ])
}

/// A page whose "text" is filled paths — the reporter's `outlined-word.pdf`
/// shape. No font, no text operators; `pdftotext` finds nothing here either.
const OUTLINED: &[u8] = b"q 0 g 30 40 m 40 60 l 50 40 l h f 55 40 m 65 60 l 75 40 l h f Q\n";

fn page_with_outlined_glyphs() -> Vec<u8> {
    assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << >> >>"
            .to_vec(),
        stream_obj("", OUTLINED),
    ])
}

/// The control page: ordinary text, which the engine does remove.
fn page_with_text() -> Vec<u8> {
    let content = b"BT /F1 12 Tf 30 45 Td (TOPSECRET) Tj ET\n".to_vec();
    assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", &content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    needle.len() <= haystack.len() && haystack.windows(needle.len()).any(|w| w == needle)
}

/// Does the saved file still carry the outlined word's path geometry?
///
/// The writer re-serialises operands in fixed point, so `30 40 m` comes back as
/// `30.000000 40.000000 m`. Scanning for the source spelling finds nothing and
/// reports success on a file that still holds every operator — which is what
/// the first version of this test did. Accept either spelling, and pair it with
/// `the_scan_finds_the_outlined_word_before_redaction` so the scan is proved to
/// work before any assertion rests on it.
fn contains_outlined_geometry(saved: &[u8]) -> bool {
    let text = String::from_utf8_lossy(saved);
    let normalised: String = text.replace(".000000", "");
    normalised.contains("30 40 m") || normalised.contains("40 60 l")
}

/// Redact (20,20)-(80,80) destructively. Returns `Ok(saved bytes)` or the error.
fn redact(pdf: Vec<u8>) -> Result<Vec<u8>, String> {
    let mut ed = DocumentEditor::from_bytes(pdf).map_err(|e| e.to_string())?;
    ed.add_redaction(0, [20.0, 20.0, 80.0, 80.0], Some([0.0, 0.0, 0.0]))
        .map_err(|e| e.to_string())?;
    ed.apply_redactions_destructive(RedactionOptions::default())
        .map_err(|e| e.to_string())?;
    // Uncompressed: the writer Flate-compresses by default, and a compressed
    // secret is invisible to a plaintext scan while being entirely present.
    ed.save_to_bytes_with_options(SaveOptions {
        compress: false,
        ..SaveOptions::full_rewrite()
    })
    .map_err(|e| e.to_string())
}

#[test]
fn test_scan_finds_the_jpeg_before_redaction() {
    // The mandatory control. If this cannot find the image, every "no leak"
    // assertion below is vacuous.
    let pdf = page_with_jpeg();
    assert!(contains(&pdf, &[0xFF, 0xD8]), "SOI must be present to begin with");
    assert!(contains(&pdf, &[0xFF, 0xD9]), "EOI must be present to begin with");
    assert!(
        contains(&pdf, &TINY_JPEG[20..60]),
        "a run of the entropy-coded bytes must be findable to begin with"
    );
}

#[test]
fn test_redaction_over_an_image_removes_it_or_refuses() {
    match redact(page_with_jpeg()) {
        Err(_) => {
            // Refusing is the acceptable outcome: the caller is told the
            // content could not be destroyed rather than being handed a file
            // that still holds it.
        },
        Ok(saved) => {
            assert!(
                !contains(&saved, &TINY_JPEG[20..60]),
                "apply_redactions_destructive returned Ok and the original JPEG \
                 samples are still in the saved file. Success with the secret \
                 still present is the bad case: remove it or return Err."
            );
        },
    }
}

/// The control for the outlined case, and it is not optional: without it the
/// assertion below passed against a file that still contained every operator,
/// because the writer re-serialises `30 40 m` as `30.000000 40.000000 m`.
#[test]
fn test_scan_finds_the_outlined_word_before_redaction() {
    let mut ed = DocumentEditor::from_bytes(page_with_outlined_glyphs()).expect("editor opens");
    let saved = ed
        .save_to_bytes_with_options(SaveOptions {
            compress: false,
            ..SaveOptions::full_rewrite()
        })
        .expect("save succeeds");
    assert!(
        contains_outlined_geometry(&saved),
        "the scan must find the outlined word's geometry in a file that was \
         never redacted, or every assertion resting on it is vacuous"
    );
}

#[test]
fn test_redaction_over_outlined_glyphs_removes_them_or_refuses() {
    match redact(page_with_outlined_glyphs()) {
        Err(_) => {},
        Ok(saved) => {
            assert!(
                !contains_outlined_geometry(&saved),
                "the letters are drawn as filled paths, and the operators that \
                 spell them are still in the saved file after a redaction that \
                 returned Ok. Remove them or return Err."
            );
        },
    }
}

#[test]
fn test_ordinary_text_is_still_removed() {
    // The control that must stay green: the text path works, and making the
    // engine refuse on images and paths must not make it refuse on text.
    let pdf = page_with_text();
    assert!(contains(&pdf, b"TOPSECRET"), "the control's secret must be findable");
    let saved = redact(pdf).expect("ordinary text redaction must still succeed");
    assert!(
        !contains(&saved, b"TOPSECRET"),
        "ordinary text must still be physically removed"
    );
}

#[test]
fn test_region_that_misses_the_image_still_succeeds() {
    // Refusing must be scoped to content the region actually covers, or every
    // page carrying a photo anywhere becomes un-redactable.
    let mut ed = DocumentEditor::from_bytes(page_with_jpeg()).expect("editor opens");
    ed.add_redaction(0, [85.0, 85.0, 95.0, 95.0], Some([0.0, 0.0, 0.0]))
        .expect("region added");
    let r = ed.apply_redactions_destructive(RedactionOptions::default());
    assert!(r.is_ok(), "a region that does not touch the image must not refuse: {r:?}");
}

/// Redacting an already-redacted page must still work.
///
/// The overlay this engine draws is itself a filled rectangle inside the
/// region, so a naive "any painted path in the region" rule refuses on the
/// second pass — which the in-tree idempotency test caught. A uniform fill that
/// covers the whole region is exempt: the only thing recoverable from such a
/// path is where its own edges are, and those are outside the region.
#[test]
fn test_redacting_an_already_redacted_page_still_succeeds() {
    let mut ed = DocumentEditor::from_bytes(page_with_text()).expect("editor opens");
    ed.add_redaction(0, [20.0, 20.0, 80.0, 80.0], Some([0.0, 0.0, 0.0]))
        .expect("region added");
    ed.apply_redactions_destructive(RedactionOptions::default())
        .expect("first pass succeeds");
    let once = ed
        .save_to_bytes_with_options(SaveOptions {
            compress: false,
            ..SaveOptions::full_rewrite()
        })
        .expect("save succeeds");

    let mut ed2 = DocumentEditor::from_bytes(once).expect("editor reopens");
    ed2.add_redaction(0, [20.0, 20.0, 80.0, 80.0], Some([0.0, 0.0, 0.0]))
        .expect("region added");
    let r = ed2.apply_redactions_destructive(RedactionOptions::default());
    assert!(
        r.is_ok(),
        "the previous pass's own overlay must not be mistaken for content that \
         could not be removed: {r:?}"
    );
}

/// The exemption is for a *filled* rectangle only. A **stroked** one marks its
/// outline and leaves the interior showing, so it covers nothing and must still
/// be refused — otherwise a box drawn around the secret would exempt itself.
#[test]
fn test_stroked_rectangle_over_the_region_is_not_treated_as_a_cover() {
    let content = b"q 1 w 0 G 10 10 80 80 re S Q\n".to_vec();
    let pdf = assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << >> >>"
            .to_vec(),
        stream_obj("", &content),
    ]);
    let mut ed = DocumentEditor::from_bytes(pdf).expect("editor opens");
    ed.add_redaction(0, [20.0, 20.0, 80.0, 80.0], Some([0.0, 0.0, 0.0]))
        .expect("region added");
    let r = ed.apply_redactions_destructive(RedactionOptions::default());
    assert!(
        r.is_err(),
        "a stroked rectangle is an outline, not a cover, and must not exempt \
         itself from the refusal"
    );
}

/// A page background — a filled rectangle larger than the region — must not
/// make the page un-redactable. This is the case that would otherwise turn the
/// refusal into a blanket "cannot redact anything real".
#[test]
fn test_page_background_fill_does_not_block_redaction() {
    let content = b"q 0.9 g 0 0 100 100 re f Q\nBT /F1 12 Tf 30 45 Td (TOPSECRET) Tj ET\n".to_vec();
    let pdf = assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", &content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ]);
    let saved = redact(pdf).expect("a background fill must not block redaction");
    assert!(!contains(&saved, b"TOPSECRET"), "and the text under it must still be removed");
}
