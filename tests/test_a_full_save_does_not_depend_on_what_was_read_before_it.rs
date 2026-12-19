//! A full save writes the document, not the reader's cache.
//!
//! The objects a full rewrite writes were taken from the cross-reference
//! entries together with whatever the object cache held, so what had been
//! read before the save, and how much of it the cache still kept, decided the
//! output: a reference to an object the file does not define (read as null,
//! §7.3.10) was written out as `9 0 obj null`, and a free entry (§7.5.4) came
//! back as an object in use.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::PdfDocument;

/// A page that names an image object (9) the file does not define and a font
/// (5) whose cross-reference entry is free.
fn document() -> Vec<u8> {
    let content = b"BT /F1 12 Tf 72 720 Td (Hi) Tj ET";
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /XObject << /X 9 0 R >> /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        // Object 6: written in the file, its entry free, referenced by nothing.
        b"<< /Unreferenced true >>".to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for (i, off) in offs.iter().enumerate() {
        if i == 4 || i == 5 {
            // Objects 5 and 6 have free entries.
            out.extend_from_slice(b"0000000000 00001 f \n");
        } else {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn no_gc() -> SaveOptions {
    SaveOptions {
        garbage_collect: false,
        ..SaveOptions::full_rewrite()
    }
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn test_a_save_does_not_depend_on_what_was_read_before_it() {
    let fresh = DocumentEditor::from_bytes(document())
        .expect("open")
        .save_to_bytes_with_options(no_gc())
        .expect("save");
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let _ = doc.extract_text(0);
    let after_reading = DocumentEditor::from_document(doc)
        .expect("editor")
        .save_to_bytes_with_options(no_gc())
        .expect("save");
    assert!(
        fresh == after_reading,
        "the saved bytes depend on what was read before the save"
    );
}

#[test]
fn test_an_object_the_file_does_not_define_is_not_written() {
    let saved = DocumentEditor::from_bytes(document())
        .expect("open")
        .save_to_bytes()
        .expect("save");
    assert!(!contains(&saved, b"\n9 0 obj"), "an undefined object was written as null");
}

#[test]
fn test_a_free_entry_nothing_references_stays_free_in_a_full_save() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let _ = doc.extract_text(0);
    let saved = DocumentEditor::from_document(doc)
        .expect("editor")
        .save_to_bytes_with_options(no_gc())
        .expect("save");
    assert!(!contains(&saved, b"\n6 0 obj"), "a free entry came back as an object in use");
}

#[test]
fn test_a_saved_file_reads_as_the_source_does() {
    // The page's font has a free entry, but its object is in the file and the
    // reader finds it; the saved file keeps what the reader shows.
    let source = PdfDocument::from_bytes(document()).expect("open");
    let source_text = source.extract_text(0).expect("text");
    let saved = DocumentEditor::from_bytes(document())
        .expect("open")
        .save_to_bytes()
        .expect("save");
    let saved_text = PdfDocument::from_bytes(saved.clone())
        .expect("reopen")
        .extract_text(0)
        .expect("text");
    assert_eq!(saved_text, source_text, "the saved file does not read as the source");
    let font = PdfDocument::from_bytes(saved.clone())
        .expect("reopen")
        .load_object(pdf_oxide::object::ObjectRef::new(5, 0))
        .expect("object 5");
    assert!(
        font.as_dict().is_some_and(|d| d.contains_key("BaseFont")),
        "the font the reader found was not written: {font:?}"
    );
}

/// A page whose font (5) names a descriptor (6) written in the file with no
/// cross-reference entry at all: the table stops at object 5 and nothing
/// else is wrong. The page pass of a save writes the font itself; only the
/// reference walk reaches the descriptor.
fn document_with_an_unlisted_font_descriptor() -> Vec<u8> {
    let content = b"BT /F1 12 Tf 72 720 Td (Hi) Tj ET";
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FontDescriptor 6 0 R >>".to_vec(),
        b"<< /Type /FontDescriptor /FontName /Helvetica /Flags 32 >>".to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offs[..5] {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_an_object_the_table_leaves_out_is_kept_by_a_save_without_garbage_collection() {
    let saved = DocumentEditor::from_bytes(document_with_an_unlisted_font_descriptor())
        .expect("open")
        .save_to_bytes_with_options(no_gc())
        .expect("save");
    let font = PdfDocument::from_bytes(saved)
        .expect("reopen")
        .load_object(pdf_oxide::object::ObjectRef::new(6, 0))
        .expect("object 6");
    assert!(
        font.as_dict().is_some_and(|d| d.contains_key("FontName")),
        "the font descriptor the reader finds was dropped: {font:?}"
    );
}

/// A document whose object 5 sits in an object stream (4) at first, then is
/// replaced by an update that writes it on its own; the update also frees
/// object 6. The catalog names an object the file does not define (9),
/// which a save's walk reaches before object 5: the miss makes the reader
/// look through the object streams before object 5 is read.
fn document_with_an_updated_object_in_an_object_stream() -> Vec<u8> {
    let member = b"<< /V (earlier) >>";
    let header = b"5 0 ";
    let objstm = [
        format!(
            "<< /Type /ObjStm /N 1 /First {} /Length {} >>\nstream\n",
            header.len(),
            header.len() + member.len()
        )
        .into_bytes(),
        header.to_vec(),
        member.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat();
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /Missing 9 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Extra 5 0 R >>".to_vec(),
        objstm,
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let first_xref = out.len();
    out.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{first_xref}\n%%EOF\n").as_bytes(),
    );
    // The update: object 5 written on its own, object 6 freed.
    let five = out.len();
    out.extend_from_slice(b"5 0 obj\n<< /V (current) >>\nendobj\n");
    let second_xref = out.len();
    out.extend_from_slice(
        format!("xref\n5 2\n{five:010} 00000 n \n0000000000 00001 f \n").as_bytes(),
    );
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size 7 /Root 1 0 R /Prev {first_xref} >>\nstartxref\n{second_xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_a_save_keeps_the_current_revision_of_an_object_an_object_stream_also_holds() {
    let saved = DocumentEditor::from_bytes(document_with_an_updated_object_in_an_object_stream())
        .expect("open")
        .save_to_bytes()
        .expect("save");
    let five = PdfDocument::from_bytes(saved)
        .expect("reopen")
        .load_object(pdf_oxide::object::ObjectRef::new(5, 0))
        .expect("object 5");
    let value = five
        .as_dict()
        .and_then(|d| d.get("V"))
        .and_then(|v| v.as_string())
        .map(|v| String::from_utf8_lossy(v).into_owned());
    assert_eq!(
        value.as_deref(),
        Some("current"),
        "the save wrote an earlier revision: {five:?}"
    );
}
