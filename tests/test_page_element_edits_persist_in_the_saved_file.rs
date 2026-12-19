//! Edits to a page's own elements reach the saved file: a text erased or
//! replaced and an element removed are gone from the saved bytes and from
//! the text read back, the rest of the page stays, and a page whose content
//! is already an array of streams keeps every reference in that array
//! pointing at an object that exists. All text is invented.

use pdf_oxide::api::PdfBuilder;
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;

fn has(bytes: &[u8], needle: &str) -> bool {
    bytes.windows(needle.len()).any(|w| w == needle.as_bytes())
}

fn source(text: &str) -> Vec<u8> {
    PdfBuilder::new()
        .from_text(text)
        .expect("build")
        .to_bytes()
        .expect("bytes")
}

fn read_back(bytes: Vec<u8>) -> String {
    PdfDocument::from_bytes(bytes)
        .expect("reopen")
        .extract_text(0)
        .expect("text")
}

/// One page whose `/Contents` is an array of two streams, a line in each.
fn two_stream_page() -> Vec<u8> {
    let first = "BT /F1 12 Tf 72 700 Td (ferry leaves early) Tj ET";
    let second = "BT /F1 12 Tf 72 680 Td (lighthouse stays lit) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents [4 0 R 6 0 R] \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{first}\nendstream", first.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{second}\nendstream", second.len()),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

/// Every object `/Contents` names is defined in `bytes`.
fn assert_contents_refs_resolve(bytes: &[u8]) {
    let text = String::from_utf8_lossy(bytes);
    let at = text.find("/Contents").expect("a /Contents entry") + "/Contents".len();
    let rest = &text[at..];
    let entry = &rest[..rest.find(['/', '>']).unwrap_or(rest.len())];
    let tokens: Vec<&str> = entry.split_whitespace().collect();
    let mut ids = Vec::new();
    for i in 0..tokens.len() {
        if tokens.get(i + 1) == Some(&"0") && tokens.get(i + 2) == Some(&"R") {
            if let Ok(id) = tokens[i].trim_start_matches('[').parse::<u32>() {
                ids.push(id);
            }
        }
    }
    assert!(!ids.is_empty(), "the page names its content: {entry:?}");
    for id in ids {
        assert!(
            has(bytes, &format!("\n{id} 0 obj")),
            "/Contents names {id} 0 R, which is not defined"
        );
    }
}

#[test]
fn test_erasing_a_text_leaves_it_out_of_the_saved_file() {
    let mut editor =
        DocumentEditor::from_bytes(source("Erase this word\n\nThe tide is low.")).unwrap();
    let mut page = editor.get_page(0).unwrap();
    assert!(page.is_loaded_from_source());
    let target = page.children()[0].as_text().unwrap().id();
    page.set_text(target, "").unwrap();
    editor.save_page(page).unwrap();
    let out = editor.save_to_bytes().unwrap();
    assert!(!has(&out, "Erase this word"), "the erased text is not in the file");
    assert!(has(&out, "The tide is low"), "the other line is kept");
    let text = read_back(out);
    assert!(
        !text.contains("Erase this word") && text.contains("The tide is low"),
        "{text:?}"
    );
}

#[test]
fn test_removing_an_element_leaves_it_out_of_the_saved_file() {
    let mut editor =
        DocumentEditor::from_bytes(source("Drop this line\n\nKeep the lantern.")).unwrap();
    let mut page = editor.get_page(0).unwrap();
    let target = page.children()[0].as_text().unwrap().id();
    assert!(page.remove_element(target));
    editor.save_page(page).unwrap();
    let out = editor.save_to_bytes().unwrap();
    assert!(!has(&out, "Drop this line"), "the removed element is not in the file");
    assert!(has(&out, "Keep the lantern"), "the other line is kept");
}

#[test]
fn test_replacing_a_text_saves_the_new_text_and_reads_it_back() {
    let mut editor = DocumentEditor::from_bytes(source("Old sign")).unwrap();
    let mut page = editor.get_page(0).unwrap();
    let target = page.children()[0].as_text().unwrap().id();
    page.set_text(target, "New sign").unwrap();
    editor.save_page(page).unwrap();
    let out = editor.save_to_bytes().unwrap();
    assert!(!has(&out, "Old sign") && has(&out, "New sign"));
    let text = read_back(out);
    assert!(!text.contains("Old sign") && text.contains("New sign"), "{text:?}");
}

#[test]
fn test_replacing_a_text_on_a_page_of_two_streams_keeps_every_content_reference() {
    let mut editor = DocumentEditor::from_bytes(two_stream_page()).unwrap();
    let mut page = editor.get_page(0).unwrap();
    let children = page.children();
    assert_eq!(children.len(), 2);
    let target = children[0].as_text().unwrap().id();
    page.set_text(target, "ferry leaves late").unwrap();
    editor.save_page(page).unwrap();
    let out = editor.save_to_bytes().unwrap();
    assert_contents_refs_resolve(&out);
    let text = read_back(out);
    assert!(!text.contains("ferry leaves early"), "the old text is gone: {text:?}");
    assert!(text.contains("ferry leaves late"), "the new text is read: {text:?}");
    assert_eq!(
        text.matches("lighthouse stays lit").count(),
        1,
        "the other stream is read once: {text:?}"
    );
}

#[test]
fn test_an_edit_shows_in_the_page_elements_before_saving() {
    let mut editor = DocumentEditor::from_bytes(source("Blue door")).unwrap();
    let mut page = editor.get_page(0).unwrap();
    let target = page.children()[0].as_text().unwrap().id();
    page.set_text(target, "").unwrap();
    assert_eq!(page.get_element(target).unwrap().as_text().unwrap().text(), "");
}
