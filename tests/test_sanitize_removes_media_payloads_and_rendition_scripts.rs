//! Sanitising with embedded-file removal takes out every embedded media
//! payload, and the JavaScript scrub reaches a script carried by a
//! Rendition action (ISO 32000-1 §12.5.6.16-18, §13.2.3, §13.5, §12.6.4.13).

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::RedactionOptions;

/// Build a one-page PDF. Objects 1-3 are catalog, page tree, page; `extra`
/// are numbered from 4.
fn pdf(catalog_extra: &str, page_extra: &str, extra: &[String]) -> Vec<u8> {
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_extra} >>"),
    ];
    objects.extend_from_slice(extra);
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn stream(marker: &str) -> String {
    format!("<< /Length {} >>\nstream\n{marker}\nendstream", marker.len())
}

fn sanitize(bytes: Vec<u8>) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(bytes).unwrap();
    editor
        .sanitize_document(RedactionOptions::default())
        .unwrap();
    editor.save_to_bytes().unwrap()
}

/// Every byte the file holds that a reader could recover: the raw file plus
/// each stream's decoded data (the writer may compress streams, which hides a
/// marker from a raw byte search).
fn recoverable(bytes: &[u8]) -> Vec<u8> {
    let mut all = bytes.to_vec();
    let doc = pdf_oxide::PdfDocument::from_bytes(bytes.to_vec()).expect("output parses");
    let size = doc
        .trailer()
        .as_dict()
        .and_then(|d| d.get("Size"))
        .and_then(|s| s.as_integer())
        .unwrap_or(0) as u32;
    for id in 1..size {
        if let Ok(obj) = doc.load_object(pdf_oxide::object::ObjectRef::new(id, 0)) {
            if let Ok(data) = obj.decode_stream_data() {
                all.extend_from_slice(&data);
            }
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
fn test_sanitize_removes_media_annotations_and_name_trees() {
    let markers = [
        "MARK_SOUND",
        "MARK_MOVIE",
        "MARK_RENDITION",
        "MARK_RICHMEDIA",
        "MARK_3D",
        "MARK_TREE_RENDITIONS",
        "MARK_TREE_PRESENTATIONS",
    ];
    // 4..=8 annotations, 9..=15 marker streams, 16/17 name tree roots.
    let mut extra: Vec<String> = vec![
        "<< /Type /Annot /Subtype /Sound /Rect [0 0 10 10] /Sound 9 0 R >>".into(),
        "<< /Type /Annot /Subtype /Movie /Rect [0 0 10 10] /Movie << /F 10 0 R >> >>".into(),
        "<< /Type /Annot /Subtype /Screen /Rect [0 0 10 10] /A << /S /Rendition /OP 0 /R << /C << /D << /Type /MediaClip /D 11 0 R >> >> >> >> >>".into(),
        "<< /Type /Annot /Subtype /RichMedia /Rect [0 0 10 10] /RichMediaContent << /Assets 12 0 R >> >>".into(),
        "<< /Type /Annot /Subtype /3D /Rect [0 0 10 10] /3DD 13 0 R >>".into(),
    ];
    extra.extend(markers.iter().map(|m| stream(m)));
    extra.push("<< /Names [(r) 14 0 R] >>".into());
    extra.push("<< /Names [(p) 15 0 R] >>".into());
    let bytes = pdf(
        "/Names << /Renditions 16 0 R /AlternatePresentations 17 0 R >>",
        "/Annots [4 0 R 5 0 R 6 0 R 7 0 R 8 0 R]",
        &extra,
    );
    for m in markers {
        assert!(contains(&bytes, m), "fixture must hold {m}");
    }
    let out = recoverable(&sanitize(bytes));
    let left: Vec<_> = markers.iter().filter(|m| contains(&out, m)).collect();
    assert!(left.is_empty(), "media payloads survived: {left:?}");
}

/// The subtype of an annotation may be an object of its own (§7.3.10).
#[test]
fn test_sanitize_removes_media_whose_subtype_is_an_object_of_its_own() {
    let is_left = |subtype: &str| {
        let annotation =
            format!("<< /Type /Annot /Subtype {subtype} /Rect [0 0 10 10] /Sound 5 0 R >>");
        let extra = [annotation, stream("MARK_SOUND"), "/Sound".into()];
        let bytes = pdf("", "/Annots [4 0 R]", &extra);
        contains(&recoverable(&sanitize(bytes)), "MARK_SOUND")
    };
    assert_eq!(["/Sound", "6 0 R", "/Square"].map(is_left), [false, false, true]);
}

/// So may the type of a metadata stream.
#[test]
fn test_sanitize_removes_metadata_whose_type_is_an_object_of_its_own() {
    let is_left = |kind: &str| {
        let resources = "/Resources << /Font << /F1 4 0 R >> >>";
        let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Metadata 5 0 R >>";
        let metadata =
            format!("<< /Type {kind} /Subtype /XML /Length 8 >>\nstream\nMARK_XMP\nendstream");
        let bytes = pdf("", resources, &[font.into(), metadata, "/Metadata".into()]);
        contains(&recoverable(&sanitize(bytes)), "MARK_XMP")
    };
    assert_eq!(["/Metadata", "6 0 R", "/Other"].map(is_left), [false, false, true]);
}

#[test]
fn test_sanitize_removes_a_script_on_a_rendition_action_and_keeps_the_goto() {
    let bytes = pdf(
        "",
        "/Annots [4 0 R 5 0 R]",
        &[
            "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A << /S /Rendition /OP 0 /JS (app.alert\\(\"MARK_SCRIPT\"\\)) >> >>".into(),
            "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A << /S /GoTo /D [3 0 R /Fit] /Next 6 0 R >> >>".into(),
            "<< /S /Rendition /OP 0 /JS (app.alert\\(\"MARK_CHAINED\"\\)) /Next 6 0 R >>".into(),
        ],
    );
    let out = sanitize(bytes);
    assert!(!contains(&out, "MARK_SCRIPT"));
    assert!(!contains(&out, "MARK_CHAINED"));
    assert!(!contains(&out, "/JS"));
    assert!(contains(&out, "/GoTo"), "the harmless action stays");
}

/// A self-referencing action chain ends and keeps its harmless actions.
#[test]
fn test_sanitize_ends_on_a_self_referencing_action_chain() {
    let bytes = pdf(
        "",
        "/Annots [4 0 R]",
        &[
            "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A 5 0 R >>".into(),
            "<< /S /GoTo /D [3 0 R /Fit] /Next 5 0 R >>".into(),
        ],
    );
    let out = sanitize(bytes);
    assert!(contains(&out, "/GoTo"));
}

/// A scripted action reached more than once through `/Next` is removed every
/// time, so no path keeps it reachable.
#[test]
fn test_sanitize_removes_a_scripted_action_listed_twice_in_next() {
    let bytes = pdf(
        "",
        "/Annots [4 0 R]",
        &[
            "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A << /S /GoTo /D [3 0 R /Fit] /Next [5 0 R 5 0 R] >> >>".into(),
            "<< /S /Rendition /OP 0 /JS (app.alert\\(\"MARK_TWICE\"\\)) >>".into(),
        ],
    );
    let out = recoverable(&sanitize(bytes));
    assert!(!contains(&out, "MARK_TWICE"));
    assert!(!contains(&out, "/JS"));
    assert!(contains(&out, "/GoTo"));
}

/// The same scripted action reached along two routes (a diamond) is removed
/// along both.
#[test]
fn test_sanitize_removes_a_scripted_action_reached_along_two_routes() {
    let bytes = pdf(
        "",
        "/Annots [4 0 R]",
        &[
            "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A << /S /GoTo /D [3 0 R /Fit] /Next [6 0 R 5 0 R] >> >>".into(),
            "<< /S /Rendition /OP 0 /JS (app.alert\\(\"MARK_DIAMOND\"\\)) >>".into(),
            "<< /S /GoTo /D [3 0 R /Fit] /Next 5 0 R >>".into(),
        ],
    );
    let out = recoverable(&sanitize(bytes));
    assert!(!contains(&out, "MARK_DIAMOND"));
    assert!(!contains(&out, "/JS"));
}

/// A loop through a scripted action ends and leaves no script behind.
#[test]
fn test_sanitize_removes_a_script_inside_an_action_loop() {
    let bytes = pdf(
        "",
        "/Annots [4 0 R]",
        &[
            "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A 5 0 R >>".into(),
            "<< /S /GoTo /D [3 0 R /Fit] /Next [6 0 R 5 0 R] >>".into(),
            "<< /S /Rendition /OP 0 /JS (app.alert\\(\"MARK_LOOP\"\\)) >>".into(),
        ],
    );
    let out = recoverable(&sanitize(bytes));
    assert!(!contains(&out, "MARK_LOOP"));
}

/// An action that is a stream (its dictionary carries the entries) is seen
/// and scrubbed, whichever owner points at it.
#[test]
fn test_sanitize_removes_a_script_on_an_action_that_is_a_stream() {
    let body = "app.alert(\"MARK_STREAM_ACTION\")";
    let bytes = pdf(
        "/Outlines 4 0 R",
        "",
        &[
            "<< /Type /Outlines /First 5 0 R /Last 5 0 R /Count 1 >>".into(),
            "<< /Title (t) /Parent 4 0 R /A 6 0 R >>".into(),
            format!(
                "<< /S /Rendition /OP 0 /JS (MARK_STREAM_ACTION) /Length {} >>\nstream\n{body}\nendstream",
                body.len()
            ),
        ],
    );
    let out = recoverable(&sanitize(bytes));
    assert!(!contains(&out, "MARK_STREAM_ACTION"));
}
