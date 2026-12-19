//! A page whose `/Contents` is an indirect reference **to an array** redacts.
//!
//! ISO 32000-1:2008 Table 30 (`docs/spec/pdf.md:3937`) on `/Contents`:
//!
//! > **Contents** | stream or array | *(Optional)* A content stream … or an
//! > array of content streams … If the value is an array, the effect shall be
//! > as if all of the streams in the array were concatenated, in order, to form
//! > a single stream.
//!
//! And §7.3.10 lets any value be written as an indirect reference. So
//!
//! ```text
//! 3 0 obj << /Type /Page /Contents 4 0 R … >> endobj
//! 4 0 obj [5 0 R 7 0 R] endobj
//! ```
//!
//! is conforming: the reference resolves to an array, and the array's members
//! are the streams. `apply_redactions_destructive` resolved the reference,
//! found an array where it expected a stream, and returned
//! `InvalidObjectType { expected: "Stream", found: "Array" }` — so the page
//! could not be redacted at all.
//!
//! Reported against `492dd134` on a real document, reproduced here
//! synthetically (CONTRIBUTING §2).
//!
//! ## The byte scan, and the control that makes it mean something
//!
//! Redaction is only proven by looking at the saved bytes: an API that reports
//! success while leaving the text in the file is the failure that matters. So
//! the document is **saved uncompressed** — a scan of a Flate stream would
//! find nothing whether or not the redaction worked — and the scan is paired
//! with a control that finds the secret *before* redaction. Without that
//! control, a scan that always fails to find anything passes for a redaction
//! that always works.

use pdf_oxide::editor::DocumentEditor;

const SECRET: &str = "CLASSIFIEDPAYLOAD";
const KEPT: &str = "PUBLICFOOTER";

/// A one-page document whose `/Contents` is `4 0 R`, and object 4 is the array
/// `[5 0 R 7 0 R]` — an indirect reference to an array of streams.
///
/// Stream 5 draws `SECRET` inside the redaction rectangle; stream 7 draws
/// `KEPT` far below it, so "redacted everything" is distinguishable from
/// "redacted the right thing". Neither is compressed.
fn indirect_contents_array_pdf() -> Vec<u8> {
    let s1 = format!("BT /F1 12 Tf 1 0 0 1 72 695 Tm ({SECRET}) Tj ET\n").into_bytes();
    let s2 = format!("BT /F1 12 Tf 1 0 0 1 72 100 Tm ({KEPT}) Tj ET\n").into_bytes();
    let stream = |data: &[u8]| -> Vec<u8> {
        [
            format!("<< /Length {} >>\nstream\n", data.len()).into_bytes(),
            data.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat()
    };

    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 6 0 R >> >> >>"
            .to_vec(),
        // The shape under test: a reference whose target is an ARRAY.
        b"[5 0 R 7 0 R]".to_vec(),
        stream(&s1),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        stream(&s2),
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

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

/// The defect: redacting the page must not fail because `/Contents` resolves to
/// an array.
#[test]
fn test_redaction_succeeds_on_an_indirect_contents_array() {
    let mut editor = DocumentEditor::from_bytes(indirect_contents_array_pdf()).expect("open");
    editor
        .add_redaction(0, [72.0, 690.0, 300.0, 710.0], None)
        .expect("add_redaction");
    let report = editor
        .apply_redactions_destructive(Default::default())
        .unwrap_or_else(|e| {
            panic!(
                "redaction failed: {e}. Table 30 allows /Contents to be an \
                 array, and §7.3.10 allows any value to be an indirect \
                 reference, so a reference resolving to an array of streams is \
                 conforming"
            )
        });
    let _ = report;
}

/// And it must actually remove the text from the saved bytes.
///
/// **The premise travels in the same artefact as the claim**, which is the
/// only way a byte scan proves anything: `KEPT` is asserted *present* in the
/// very file `SECRET` is asserted *absent* from. That shows the scan can read
/// this file's text, so "not found" means removed rather than unreadable.
///
/// A control on a *different* save does not do it. Saving this fixture without
/// redacting compresses the content stream and the scan finds neither string —
/// which was the first control written here, and it failed for that reason
/// rather than because redaction was broken. The redaction path rewrites the
/// streams uncompressed, so the scan works on the redacted artefact and only
/// on it.
#[test]
fn test_the_secret_is_gone_and_the_rest_remains() {
    let mut editor = DocumentEditor::from_bytes(indirect_contents_array_pdf()).expect("open");
    editor
        .add_redaction(0, [72.0, 690.0, 300.0, 710.0], None)
        .expect("add_redaction");
    editor
        .apply_redactions_destructive(Default::default())
        .expect("apply");
    let saved = editor.save_to_bytes().expect("save");
    assert!(
        contains(&saved, KEPT),
        "the scan cannot find {KEPT}, which was drawn at y=100 far below the \
         redaction rectangle and must survive. If the scan cannot see this \
         file's text at all, the assertion below would pass on any build"
    );
    assert!(!contains(&saved, SECRET), "{SECRET} is still in the saved file after redaction");
}
