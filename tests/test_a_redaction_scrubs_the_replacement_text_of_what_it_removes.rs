//! A redaction scrubs the replacement text of what it removes.
//!
//! Marked content can carry a text of its own (ISO 32000-1:2008 §14.9.4
//! `/ActualText`, §14.9.3 `/Alt`, §14.9.5 `/E`), in the property list of the
//! `BDC` that opens it — inline, or named in the page's `/Properties` — and in
//! the structure element that owns it through its `/MCID` (§14.7.4). The
//! destructive redaction removed the glyphs and re-emitted every property list
//! byte for byte, and left the structure tree alone, so the secret the glyphs
//! drew was still in the file as their replacement text.
//!
//! Each of those carriers of a sequence that lost glyphs now loses the three
//! entries; a sequence the redaction did not reach keeps them.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::RedactionOptions;

const SECRETS: [&str; 4] = [
    "SECRET-INLINE-ACTUALTEXT",
    "SECRET-NAMED-ACTUALTEXT",
    "SECRET-ELEMENT-ALT",
    "SECRET-ELEMENT-ACTUALTEXT",
];
const KEPT: [&str; 2] = ["KEPT-INLINE-ACTUALTEXT", "KEPT-ELEMENT-ALT"];

fn fixture() -> Vec<u8> {
    let content = "/Span << /ActualText (SECRET-INLINE-ACTUALTEXT) /MCID 0 >> BDC \
                   BT /F1 12 Tf 72 720 Td (hidden) Tj ET EMC \
                   /Span /P0 BDC BT /F1 12 Tf 72 700 Td (also hidden) Tj ET EMC \
                   /Span << /ActualText (KEPT-INLINE-ACTUALTEXT) /MCID 1 >> BDC \
                   BT /F1 12 Tf 72 300 Td (visible) Tj ET EMC";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 5 0 R /MarkInfo << /Marked true >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /StructParents 0 \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> \
         /Properties << /P0 << /ActualText (SECRET-NAMED-ACTUALTEXT) >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /StructTreeRoot /K [6 0 R 7 0 R] >>".to_string(),
        "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 0 \
         /Alt (SECRET-ELEMENT-ALT) /ActualText (SECRET-ELEMENT-ACTUALTEXT) >>"
            .to_string(),
        "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 1 /Alt (KEPT-ELEMENT-ALT) >>".to_string(),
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
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn every_object_decoded(saved: Vec<u8>) -> Vec<u8> {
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

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

#[test]
fn test_the_replacement_text_of_redacted_content_is_gone() {
    let mut editor = DocumentEditor::from_bytes(fixture()).expect("fixture opens");
    editor
        .add_redaction(0, [60.0, 690.0, 300.0, 735.0], None)
        .expect("region");
    let mut opts = RedactionOptions::default();
    opts.scrub_metadata = false;
    opts.remove_javascript = false;
    opts.remove_embedded_files = false;
    editor
        .apply_redactions_destructive(opts)
        .expect("redaction");
    let everything = every_object_decoded(editor.save_to_bytes().expect("save"));
    let survivors: Vec<&str> = SECRETS
        .iter()
        .copied()
        .filter(|s| contains(&everything, s))
        .collect();
    assert!(survivors.is_empty(), "survived the redaction: {survivors:?}");
    for kept in KEPT {
        assert!(contains(&everything, kept), "{kept} is outside the region and must stay");
    }
}
