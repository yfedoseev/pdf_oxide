//! What extraction leaves out is reported as a warning, not only logged: a
//! page-tree branch that loops back to the root, a content-stream element
//! and a form that cannot be decoded. The rest of the page is still read.
//! All text is invented.

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

/// A PDF of `bodies` (object `i + 1` is `bodies[i]`); `streams` adds raw
/// stream objects after them as `(dict, data)`.
fn pdf(bodies: &[String], streams: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    for (j, (dict, data)) in streams.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(
            format!(
                "{} 0 obj\n<< {dict} /Length {} >>\nstream\n",
                bodies.len() + j + 1,
                data.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(data);
        out.extend_from_slice(b"\nendstream\nendobj\n");
    }
    let xref = out.len();
    let n = offsets.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn s(x: &str) -> String {
    x.to_string()
}

const FONT: &str =
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";
/// A stream that claims Flate and is not.
const NOT_FLATE: &[u8] = b"\x78\x9c plain words where packed data should be";

/// The document's warnings, recovery notes about the xref left out.
fn warnings(doc: &PdfDocument) -> Vec<String> {
    doc.take_structured_warnings()
        .into_iter()
        .filter(|w| w.category != WarningCategory::XrefRecovery)
        .map(|w| format!("{:?}: {}", w.category, w.message))
        .collect()
}

#[test]
fn test_a_page_tree_branch_looping_to_the_root_is_reported() {
    let bytes = pdf(
        &[
            s("<< /Type /Catalog /Pages 2 0 R >>"),
            s("<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>"),
            s("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
               /Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>"),
            s(FONT),
            s("<< /Type /Pages /Parent 2 0 R /Kids [2 0 R] /Count 1 >>"),
        ],
        &[("", b"BT /F1 12 Tf 20 100 Td (Lone page) Tj ET")],
    );
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let _ = doc.page_count();
    let _ = doc.extract_text(1);
    let notes = warnings(&doc);
    assert!(
        notes.iter().any(|m| m.to_lowercase().contains("page tree")),
        "the loop in the page tree is reported: {notes:?}"
    );
}

#[test]
fn test_a_content_element_that_cannot_be_decoded_is_reported_and_the_rest_read() {
    let bytes = pdf(
        &[
            s("<< /Type /Catalog /Pages 2 0 R >>"),
            s("<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            s("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
               /Resources << /Font << /F1 4 0 R >> >> /Contents [5 0 R 6 0 R] >>"),
            s(FONT),
        ],
        &[
            ("", b"BT /F1 12 Tf 20 100 Td (Clear water) Tj ET"),
            ("/Filter /FlateDecode", NOT_FLATE),
        ],
    );
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Clear water"), "{text:?}");
    let notes = warnings(&doc);
    assert!(
        notes.iter().any(|m| m.contains("could not be decoded")),
        "the undecodable element is reported: {notes:?}"
    );
}

#[test]
fn test_a_form_that_cannot_be_decoded_is_reported_and_the_page_read() {
    let bytes = pdf(
        &[
            s("<< /Type /Catalog /Pages 2 0 R >>"),
            s("<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            s("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
               /Resources << /Font << /F1 4 0 R >> /XObject << /Fm0 6 0 R >> >> \
               /Contents 5 0 R >>"),
            s(FONT),
        ],
        &[
            ("", b"BT /F1 12 Tf 20 100 Td (Quiet lane) Tj ET /Fm0 Do"),
            (
                "/Filter /FlateDecode /Type /XObject /Subtype /Form /BBox [0 0 200 200]",
                NOT_FLATE,
            ),
        ],
    );
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Quiet lane"), "{text:?}");
    let notes = warnings(&doc);
    assert!(
        notes.iter().any(|m| m.to_lowercase().contains("form")),
        "the undecodable form is reported: {notes:?}"
    );
}
