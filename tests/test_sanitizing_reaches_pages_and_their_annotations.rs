//! Sanitizing a document reaches its pages and their annotations.
//!
//! `RedactionOptions` names three document-wide scrubs, and they were applied
//! to the catalog alone:
//!
//! - `remove_embedded_files` documents "`/EmbeddedFiles`, file annotations and
//!   `/AF` arrays", and removed only the catalog's `/EmbeddedFiles` tree. A
//!   file attached by a FileAttachment annotation (ISO 32000-1:2008 §12.5.6.15)
//!   or listed in a catalog or page `/AF` array survived.
//! - `remove_javascript` removed the catalog's actions and JavaScript tree; a
//!   page's `/AA` and an annotation's JavaScript `/A` or `/AA` survived.
//! - `scrub_metadata` removed the catalog `/Metadata`; a page's own
//!   `/Metadata` and `/PieceInfo` survived.
//!
//! The fixture carries each, marked with a string that must not survive, beside
//! page text that must.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::RedactionOptions;

const MARKERS: [&str; 7] = [
    "SECRET-CATALOG-AF",
    "SECRET-PAGE-AF",
    "SECRET-ATTACHED",
    "SECRET-LINK-JS",
    "SECRET-PAGE-AA",
    "SECRET-PAGE-XMP",
    "SECRET-PIECEINFO",
];

fn stream(body: &str) -> String {
    format!("<< /Length {} >>\nstream\n{body}\nendstream", body.len())
}

fn fixture() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 720 Td (KEEP-THIS-TEXT) Tj ET";
    let objects = [
        // 1 catalog, 2 pages, 3 page
        "<< /Type /Catalog /Pages 2 0 R /AF [5 0 R] >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> \
         /AF [7 0 R] /Annots [9 0 R 11 0 R] \
         /AA << /O << /S /JavaScript /JS (SECRET-PAGE-AA) >> >> \
         /Metadata 12 0 R /PieceInfo << /App << /Private (SECRET-PIECEINFO) >> >> >>"
            .to_string(),
        stream(content),
        // 5-6 catalog /AF filespec and file
        "<< /Type /Filespec /F (c.txt) /EF << /F 6 0 R >> >>".to_string(),
        stream("SECRET-CATALOG-AF"),
        // 7-8 page /AF filespec and file
        "<< /Type /Filespec /F (p.txt) /EF << /F 8 0 R >> >>".to_string(),
        stream("SECRET-PAGE-AF"),
        // 9-10 FileAttachment annotation and its file
        "<< /Type /Annot /Subtype /FileAttachment /Rect [10 10 30 30] \
         /FS << /Type /Filespec /F (a.txt) /EF << /F 10 0 R >> >> >>"
            .to_string(),
        stream("SECRET-ATTACHED"),
        // 11 link with a JavaScript action
        "<< /Type /Annot /Subtype /Link /Rect [40 40 90 60] \
         /A << /S /JavaScript /JS (SECRET-LINK-JS) >> >>"
            .to_string(),
        // 12 page-level XMP
        stream("<x:xmpmeta>SECRET-PAGE-XMP</x:xmpmeta>"),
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

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

/// Every object of the saved file, strings as written and streams decoded:
/// the save compresses streams, so a marker in one is invisible in the raw
/// bytes whether or not it survived.
fn every_object_decoded(saved: Vec<u8>) -> Vec<u8> {
    let doc = pdf_oxide::PdfDocument::from_bytes(saved).expect("saved file reopens");
    let mut all = Vec::new();
    for id in doc.all_object_ids() {
        let Ok(obj) = doc.load_object(pdf_oxide::object::ObjectRef::new(id, 0)) else {
            continue;
        };
        strings(&obj, &mut all);
        if let Ok(data) = obj.decode_stream_data() {
            all.extend_from_slice(&data);
        }
    }
    all
}

fn strings(obj: &pdf_oxide::object::Object, out: &mut Vec<u8>) {
    use pdf_oxide::object::Object;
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

#[test]
fn test_the_default_scrubs_reach_every_page_channel() {
    let mut editor = DocumentEditor::from_bytes(fixture()).expect("fixture opens");
    editor
        .sanitize_document(RedactionOptions::default())
        .expect("sanitize");
    let everything = every_object_decoded(editor.save_to_bytes().expect("save"));
    let survivors: Vec<&str> = MARKERS
        .iter()
        .copied()
        .filter(|m| contains(&everything, m))
        .collect();
    assert!(survivors.is_empty(), "survived sanitizing: {survivors:?}");
    assert!(contains(&everything, "KEEP-THIS-TEXT"), "the page's own content is kept");
}
