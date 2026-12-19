//! An outline item whose action goes to a destination in another file, or to
//! an article thread, does not resolve that destination against this file.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::document::PdfDocument;
use pdf_oxide::outline::{Destination, OutlineItem};

/// One page; the catalog names a local destination `intro`. Four outline
/// items go to `intro` through different actions.
fn document() -> PdfDocument {
    let items: [(&str, &str); 4] = [
        ("remote", "/A << /S /GoToR /F (other.pdf) /D (intro) >>"),
        ("local", "/A << /S /GoTo /D (intro) >>"),
        ("thread", "/A << /S /Thread /F (other.pdf) /D (intro) >>"),
        ("plain", "/Dest (intro)"),
    ];
    let mut objects = vec![
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /Outlines 5 0 R /Dests << /intro [3 0 R /Fit] >> >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_vec(),
        ),
        (4, 0, stream_body("", b"0 g")),
        (5, 0, b"<< /Type /Outlines /First 6 0 R /Last 9 0 R /Count 4 >>".to_vec()),
    ];
    for (i, (title, action)) in items.iter().enumerate() {
        let id = 6 + i as u32;
        let prev = if i > 0 {
            format!("/Prev {} 0 R", id - 1)
        } else {
            String::new()
        };
        let next = if i + 1 < items.len() {
            format!("/Next {} 0 R", id + 1)
        } else {
            String::new()
        };
        objects.push((
            id,
            0,
            format!("<< /Title ({title}) /Parent 5 0 R {prev} {next} {action} >>").into_bytes(),
        ));
    }
    PdfDocument::from_bytes(build_pdf_from_objects(&objects)).unwrap()
}

fn item<'a>(items: &'a [OutlineItem], title: &str) -> &'a OutlineItem {
    items.iter().find(|i| i.title == title).expect(title)
}

#[test]
fn test_outline_remote_goto_does_not_resolve_against_this_document() {
    let doc = document();
    let outline = doc.get_outline().unwrap().unwrap();
    let remote = item(&outline, "remote");
    assert!(
        !matches!(remote.dest, Some(Destination::PageIndex(_)) | Some(Destination::Named(_))),
        "a destination in another file is not a page or name of this one: {:?}",
        remote.dest
    );
    assert!(remote.view.is_none());
}

#[test]
fn test_outline_thread_action_does_not_resolve_a_destination() {
    let doc = document();
    let outline = doc.get_outline().unwrap().unwrap();
    let thread = item(&outline, "thread");
    assert!(thread.dest.is_none());
    assert!(thread.view.is_none());
}

#[test]
fn test_outline_local_goto_and_dest_still_resolve() {
    let doc = document();
    let outline = doc.get_outline().unwrap().unwrap();
    for title in ["local", "plain"] {
        let it = item(&outline, title);
        assert!(matches!(it.dest, Some(Destination::PageIndex(0))), "{title}: {:?}", it.dest);
        assert_eq!(it.view.as_ref().map(|v| v.fit_type.as_str()), Some("Fit"));
    }
}

fn remote_document(items: &[(&str, &str)]) -> PdfDocument {
    let mut objects = vec![
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /Outlines 5 0 R /Dests << /intro [3 0 R /Fit] >> >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_vec(),
        ),
        (4, 0, stream_body("", b"0 g")),
        (
            5,
            0,
            format!(
                "<< /Type /Outlines /First 6 0 R /Last {} 0 R /Count {} >>",
                5 + items.len(),
                items.len()
            )
            .into_bytes(),
        ),
    ];
    for (i, (title, entries)) in items.iter().enumerate() {
        let id = 6 + i as u32;
        let prev = if i > 0 {
            format!("/Prev {} 0 R", id - 1)
        } else {
            String::new()
        };
        let next = if i + 1 < items.len() {
            format!("/Next {} 0 R", id + 1)
        } else {
            String::new()
        };
        objects.push((
            id,
            0,
            format!("<< /Title ({title}) /Parent 5 0 R {prev} {next} {entries} >>").into_bytes(),
        ));
    }
    PdfDocument::from_bytes(build_pdf_from_objects(&objects)).unwrap()
}

/// A Thread action without /F reads a thread of this file: not a place in
/// another one.
#[test]
fn test_outline_thread_action_without_a_file_is_not_remote() {
    let doc = remote_document(&[("thread", "/A << /S /Thread /D 0 >>")]);
    let outline = doc.get_outline().unwrap().unwrap();
    assert!(outline[0].dest.is_none());
    assert!(
        !doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("another file")),
        "a thread of this file is not reported as a place in another file"
    );
}

/// With both /Dest and a remote action the item's /Dest is the one resolved
/// (Table 153 allows only one of them); nothing is said to be dropped.
#[test]
fn test_outline_item_with_a_dest_and_a_remote_action_resolves_the_dest_quietly() {
    let doc =
        remote_document(&[("both", "/Dest (intro) /A << /S /GoToR /F (other.pdf) /D (intro) >>")]);
    let outline = doc.get_outline().unwrap().unwrap();
    assert!(
        matches!(outline[0].dest, Some(Destination::PageIndex(0))),
        "{:?}",
        outline[0].dest
    );
    assert!(
        !doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("another file")),
        "{:?}",
        doc.structured_warnings()
    );
}

#[test]
fn test_outline_remote_action_is_still_reported() {
    let doc = remote_document(&[("remote", "/A << /S /GoToR /F (other.pdf) /D (intro) >>")]);
    doc.get_outline().unwrap();
    assert!(doc
        .structured_warnings()
        .iter()
        .any(|w| w.message.contains("another file")));
}

/// Like `remote_document`, with extra objects (numbered from 30) for items to
/// name.
fn document_with_objects(items: &[(&str, &str)], extra: &[(u32, &str)]) -> PdfDocument {
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R /Outlines 5 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_vec(),
        ),
        (4, 0, stream_body("", b"0 g")),
        (
            5,
            0,
            format!(
                "<< /Type /Outlines /First 6 0 R /Last {} 0 R /Count {} >>",
                5 + items.len(),
                items.len()
            )
            .into_bytes(),
        ),
    ];
    for (i, (title, entries)) in items.iter().enumerate() {
        let id = 6 + i as u32;
        let prev = if i > 0 {
            format!("/Prev {} 0 R", id - 1)
        } else {
            String::new()
        };
        let next = if i + 1 < items.len() {
            format!("/Next {} 0 R", id + 1)
        } else {
            String::new()
        };
        objects.push((
            id,
            0,
            format!("<< /Title ({title}) /Parent 5 0 R {prev} {next} {entries} >>").into_bytes(),
        ));
    }
    for (id, body) in extra {
        objects.push((*id, 0, body.as_bytes().to_vec()));
    }
    PdfDocument::from_bytes(build_pdf_from_objects(&objects)).unwrap()
}

fn warnings_containing(doc: &PdfDocument, text: &str) -> usize {
    doc.structured_warnings()
        .iter()
        .filter(|w| w.message.contains(text))
        .count()
}

/// A thread of this file starts at a bead whose page the item cannot name
/// from its /D: the item is kept with no destination and says so.
#[test]
fn test_outline_thread_of_this_file_is_reported_in_its_direct_and_indirect_forms() {
    let doc = document_with_objects(
        &[
            ("direct", "/A << /S /Thread /D 0 >>"),
            ("indirect", "/A 30 0 R"),
        ],
        &[(30, "<< /S /Thread /D 0 >>")],
    );
    let outline = doc.get_outline().unwrap().unwrap();
    assert!(outline.iter().all(|i| i.dest.is_none()));
    assert_eq!(warnings_containing(&doc, "thread of this file"), 2);
}

/// A URI action has no destination, direct or indirect, and nothing is
/// missing from it.
#[test]
fn test_outline_uri_action_is_quiet_in_its_direct_and_indirect_forms() {
    let doc = document_with_objects(
        &[
            ("direct", "/A << /S /URI /URI (https://example.invalid/) >>"),
            ("indirect", "/A 30 0 R"),
        ],
        &[(30, "<< /S /URI /URI (https://example.invalid/) >>")],
    );
    let outline = doc.get_outline().unwrap().unwrap();
    assert!(outline.iter().all(|i| i.dest.is_none()));
    assert_eq!(warnings_containing(&doc, "does not resolve"), 0);
    assert_eq!(warnings_containing(&doc, "thread of this file"), 0);
}
