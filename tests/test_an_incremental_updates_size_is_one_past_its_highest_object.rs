//! An incremental update's `/Size` is one past its highest object number.
//!
//! Table 15: `/Size` "shall be 1 greater than the highest object number
//! defined in the file". The editor read the source's `/Size` — already one
//! past the highest — as the highest, and added one to take the next number,
//! so the first new object skipped a number; the update's trailer then added
//! one more, so `/Size` came out two past the highest. The fixture's objects
//! are 1–4 with `/Size 5`; setting the title writes one new object, which is
//! object 5, and the update's `/Size` is 6.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};

fn fixture() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 720 Td (X) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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

#[test]
fn test_the_update_numbers_its_object_next_and_sizes_itself_one_past() {
    let dir = std::env::temp_dir().join(format!("pdf_oxide_size_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("doc.pdf");
    let original = fixture();
    std::fs::write(&path, &original).unwrap();
    let mut editor = DocumentEditor::open(&path).expect("fixture opens");
    editor.set_title("Edited");
    editor
        .save_with_options(&path, SaveOptions::incremental())
        .expect("incremental save");
    let saved = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let update = String::from_utf8_lossy(&saved[original.len()..]).into_owned();

    let objects: Vec<u32> = update
        .lines()
        .filter_map(|l| l.strip_suffix(" 0 obj"))
        .filter_map(|n| n.trim().parse().ok())
        .collect();
    assert_eq!(objects, [5], "the new object is the next number, 5:\n{update}");
    let size: u32 = update
        .split("/Size")
        .nth(1)
        .and_then(|r| r.split_whitespace().next())
        .and_then(|n| n.parse().ok())
        .expect("/Size");
    assert_eq!(size, 6, "/Size is one past the highest object, 5:\n{update}");
}
