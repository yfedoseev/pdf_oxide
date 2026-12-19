//! A destructive redaction honours the scrub options it is given.
//!
//! `RedactionOptions` documents `scrub_metadata`, `remove_javascript` and
//! `remove_embedded_files`, each on by default, and the bindings pass them to
//! `apply_redactions_destructive` as keyword arguments. That function read
//! only the layer policy: the three scrubs ran solely through the separate
//! `sanitize_document`, so a caller who redacted with the defaults got a
//! successful report and a file that still carried its `/Info` title, its
//! document JavaScript and its embedded files.
//!
//! The fixture carries each, marked with a string that must not survive.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::RedactionOptions;

const TITLE: &str = "SECRET-TITLE-9C1";
const SCRIPT: &str = "SECRET-SCRIPT-9C1";
const ATTACHMENT: &str = "SECRET-ATTACHMENT-9C1";

fn fixture() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 720 Td (visible) Tj ET";
    let objects = [
        format!(
            "<< /Type /Catalog /Pages 2 0 R /Names << /EmbeddedFiles << /Names [(a.txt) 6 0 R] >> >> \
             /OpenAction << /S /JavaScript /JS ({SCRIPT}) >> >>"
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!("<< /Title ({TITLE}) >>"),
        "<< /Type /Filespec /F (a.txt) /EF << /F 7 0 R >> >>".to_string(),
        format!(
            "<< /Type /EmbeddedFile /Length {} >>\nstream\n{ATTACHMENT}\nendstream",
            ATTACHMENT.len()
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R /Info 5 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

/// Every string and decoded stream of the saved file: the save compresses
/// streams, so a marker inside one is invisible in the raw bytes whether or not
/// it survived.
fn every_object_decoded(saved: Vec<u8>) -> Vec<u8> {
    use pdf_oxide::object::{Object, ObjectRef};
    fn strings(obj: &Object, out: &mut Vec<u8>) {
        match obj {
            Object::String(s) => {
                out.extend_from_slice(s);
                out.push(b' ');
            },
            Object::Array(a) => a.iter().for_each(|o| strings(o, out)),
            Object::Dictionary(d) => d.values().for_each(|o| strings(o, out)),
            Object::Stream { dict, .. } => dict.values().for_each(|o| strings(o, out)),
            _ => {},
        }
    }
    let doc = pdf_oxide::PdfDocument::from_bytes(saved).expect("saved file reopens");
    let mut all = Vec::new();
    for id in doc.all_object_ids() {
        let Ok(obj) = doc.load_object(ObjectRef::new(id, 0)) else {
            continue;
        };
        strings(&obj, &mut all);
        if let Ok(data) = obj.decode_stream_data() {
            all.extend_from_slice(&data);
        }
    }
    all
}

#[test]
fn test_the_default_scrubs_run_with_the_redaction() {
    let mut editor = DocumentEditor::from_bytes(fixture()).expect("fixture opens");
    editor
        .add_redaction(0, [60.0, 700.0, 200.0, 740.0], None)
        .expect("region");
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redaction");
    let everything = every_object_decoded(editor.save_to_bytes().expect("save"));
    for (what, marker) in [
        ("/Info title", TITLE),
        ("JavaScript", SCRIPT),
        ("embedded file", ATTACHMENT),
    ] {
        assert!(!contains(&everything, marker), "the {what} survived a default redaction");
    }
}
