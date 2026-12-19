//! Saving a document the caller did not edit keeps its `/Info`.
//!
//! Opening a document in the editor and saving it with **no metadata changes**
//! discarded the whole document information dictionary — Title, Author,
//! Creator, Producer, CreationDate and ModDate — on 26 of 26 documents tested.
//!
//! One conditional:
//!
//! ```ignore
//! let info_ref = if self.modified_info.is_some() { … } else { None };
//! ```
//!
//! `modified_info` means *"the caller touched metadata"* — every setter
//! populates it lazily from `get_info()` — and it was read as *"the document
//! has metadata"*. On the untouched path the original was simply not written.
//!
//! ## What this is and is not
//!
//! **Not a `shall` violation.** Table 15 (`docs/spec/pdf.md:3578`) makes the
//! entry optional:
//!
//! > **Info** | dictionary | *(Optional; shall be an indirect reference)* The
//! > document's information dictionary.
//!
//! A file without `/Info` conforms. The defect is that **a save the caller has
//! every reason to believe is lossless silently destroys data**, so what is
//! asserted here is the round-trip invariant, not conformance.
//!
//! The issue also argues an §14.3.2 XMP-consistency consequence. That was not
//! verified, so it is neither asserted nor repeated here (CONTRIBUTING §7).
//!
//! ## Why the original is re-serialised rather than referenced
//!
//! A full rewrite renumbers every object, so carrying the old reference forward
//! would name an object the new file does not contain. The dictionary is
//! written afresh under a new id, which is why the assertions below read the
//! *values* back rather than comparing object numbers.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

const TITLE: &str = "ZZTITLEZZ";
const AUTHOR: &str = "ZZAUTHORZZ";
const PRODUCER: &str = "ZZPRODUCERZZ";

/// A one-page document carrying a populated `/Info`.
fn pdf_with_info(with_info: bool) -> Vec<u8> {
    let content = b"BT /F1 12 Tf 20 100 Td (INFOTEST) Tj ET";
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    if with_info {
        objects.push(
            format!(
                "<< /Title ({TITLE}) /Author ({AUTHOR}) /Producer ({PRODUCER}) \
                 /CreationDate (D:20240101000000Z) >>"
            )
            .into_bytes(),
        );
    }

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
    let info = if with_info { " /Info 6 0 R" } else { "" };
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R{info} >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

/// **The control.** The fixture's `/Info` must be readable before a save, or
/// every assertion below is about a document that never had one.
#[test]
fn test_the_fixture_carries_an_info_dictionary() {
    let mut editor = DocumentEditor::from_bytes(pdf_with_info(true)).expect("opens");
    let info = editor.get_info().expect("info");
    assert_eq!(info.title.as_deref(), Some(TITLE));
    assert_eq!(info.author.as_deref(), Some(AUTHOR));
}

/// The reported shape: open, change nothing, save.
#[test]
fn test_an_untouched_save_keeps_every_info_field() {
    let mut editor = DocumentEditor::from_bytes(pdf_with_info(true)).expect("opens");
    let saved = editor.save_to_bytes().expect("save");

    let mut reopened = DocumentEditor::from_bytes(saved).expect("the saved file reopens");
    let info = reopened.get_info().expect("info");
    assert_eq!(
        info.title.as_deref(),
        Some(TITLE),
        "/Title was dropped by a save that changed nothing"
    );
    assert_eq!(
        info.author.as_deref(),
        Some(AUTHOR),
        "/Author was dropped by a save that changed nothing"
    );
    assert_eq!(
        info.producer.as_deref(),
        Some(PRODUCER),
        "/Producer was dropped by a save that changed nothing"
    );
}

/// The trailer must actually name it, not merely leave the object behind.
#[test]
fn test_the_saved_trailer_references_the_info_dictionary() {
    let mut editor = DocumentEditor::from_bytes(pdf_with_info(true)).expect("opens");
    let saved = editor.save_to_bytes().expect("save");
    let text = String::from_utf8_lossy(&saved);
    let trailer = text
        .rfind("trailer")
        .map(|i| text[i..].to_string())
        .expect("the saved file has a trailer");
    assert!(
        trailer.contains("/Info"),
        "the trailer names no /Info, so the dictionary is unreachable even if \
         it was written:\n{trailer}"
    );
}

/// A caller who *does* set metadata still wins over the original.
#[test]
fn test_an_edited_info_replaces_the_original() {
    let mut editor = DocumentEditor::from_bytes(pdf_with_info(true)).expect("opens");
    let mut info = editor.get_info().expect("info");
    info.title = Some("REPLACEDTITLE".to_string());
    editor.set_info(info).expect("set");
    let saved = editor.save_to_bytes().expect("save");

    let mut reopened = DocumentEditor::from_bytes(saved).expect("reopens");
    let after = reopened.get_info().expect("info");
    assert_eq!(after.title.as_deref(), Some("REPLACEDTITLE"));
    assert_eq!(
        after.author.as_deref(),
        Some(AUTHOR),
        "the untouched fields must survive an edit to one of them"
    );
}

/// **The other control.** A document with no `/Info` must not acquire one.
///
/// Table 15 makes the entry optional, so inventing an empty dictionary would be
/// its own defect — and an over-eager fix that always wrote something would
/// pass every assertion above.
#[test]
fn test_a_document_without_info_does_not_gain_one() {
    let mut editor = DocumentEditor::from_bytes(pdf_with_info(false)).expect("opens");
    let saved = editor.save_to_bytes().expect("save");
    let text = String::from_utf8_lossy(&saved);
    let trailer = text
        .rfind("trailer")
        .map(|i| text[i..].to_string())
        .expect("trailer");
    assert!(
        !trailer.contains("/Info"),
        "a document with no information dictionary gained one; /Info is \
         optional (Table 15) and inventing it is not a fix:\n{trailer}"
    );
}

/// The page content is unaffected — the save is still a save.
#[test]
fn test_the_content_survives_the_save() {
    let mut editor = DocumentEditor::from_bytes(pdf_with_info(true)).expect("opens");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopens");
    let text = doc.extract_text(0).expect("extract");
    assert!(text.contains("INFOTEST"), "the page's own text must survive:\n{text:?}");
}
