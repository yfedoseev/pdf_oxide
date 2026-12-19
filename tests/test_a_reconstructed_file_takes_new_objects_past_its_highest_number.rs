//! New objects in a reconstructed file take numbers past its highest one.
//!
//! When a file's cross-reference table cannot be read, the reader rebuilds it
//! by scanning for `N G obj` and writes a trailer. Table 15 defines `/Size` as
//! "1 greater than the highest object number defined in the file", and the
//! rebuilt trailer gave the number of objects found instead. The editor takes
//! new object numbers from `/Size`, so in a file numbered sparsely an
//! incremental save gave a new object the number of an existing one, and
//! silently redefined it.
//!
//! A file whose trailer has no `/Size` fared no better: the editor fell back
//! to 100, whatever the file held.
//!
//! The first fixture's objects are 1, 2, 3 and 5, with no trailer and a
//! `startxref` that points nowhere, so the table is rebuilt: four objects,
//! where `/Size` must be 6. The second keeps a trailer without `/Size` over
//! objects numbered up to 150.
//! Object 5 is the page's content. Setting the title writes a new
//! Info dictionary, a new object.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};

const MARKER: &str = "ORIGINAL CONTENT";

fn fixture(trailer: bool, content_id: u32) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 72 720 Td ({MARKER}) Tj ET");
    let objects = [
        (1, "<< /Type /Catalog /Pages 2 0 R >>".to_string()),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string()),
        (
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R \
             /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> \
             >> >> >>"
                .to_string(),
        ),
        (
            content_id,
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    for (id, body) in &objects {
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    // No usable table: startxref points past the end of the file.
    if trailer {
        pdf.extend_from_slice(b"trailer\n<< /Root 1 0 R >>\n");
    }
    pdf.extend_from_slice(b"startxref\n999999\n%%EOF\n");
    pdf
}

/// Save with a new title, incrementally, and return what the save appended.
fn appended_by_an_incremental_save(bytes: Vec<u8>, tag: &str) -> String {
    let dir = std::env::temp_dir().join(format!("pdf_oxide_recon_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("reconstructed.pdf");
    let original_len = bytes.len();
    std::fs::write(&path, bytes).unwrap();
    let mut editor = DocumentEditor::open(&path).expect("fixture opens");
    editor.set_title("Edited");
    editor
        .save_with_options(&path, SaveOptions::incremental())
        .expect("incremental save");
    let saved = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    String::from_utf8_lossy(&saved[original_len..]).into_owned()
}

/// The numbers of the objects the update defines, and its trailer's /Size.
fn numbering(update: &str) -> (Vec<u32>, u32) {
    let objects = update
        .lines()
        .filter_map(|l| l.strip_suffix(" 0 obj"))
        .filter_map(|n| n.trim().parse().ok())
        .collect();
    let size = update
        .split("/Size")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|n| n.parse().ok())
        .expect("the update's trailer has a /Size");
    (objects, size)
}

#[test]
fn test_a_rebuilt_table_does_not_hand_out_an_existing_number() {
    let (objects, size) = numbering(&appended_by_an_incremental_save(fixture(false, 5), "rebuilt"));
    assert!(
        objects.iter().all(|&n| n > 5),
        "a new object took an existing number: {objects:?}"
    );
    assert!(size > 5, "/Size {size} is not past the highest object number");
}

#[test]
fn test_a_trailer_without_size_does_not_hand_out_an_existing_number() {
    let (objects, size) =
        numbering(&appended_by_an_incremental_save(fixture(true, 150), "no_size"));
    assert!(
        objects.iter().all(|&n| n > 150),
        "a new object took a number below the highest: {objects:?}"
    );
    assert!(size > 150, "/Size {size} is not past the highest object number");
}
