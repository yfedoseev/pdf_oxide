//! The free entries of a rewritten cross-reference table form a linked list.
//!
//! §7.5.4: "the free entries in the cross-reference table form a linked
//! list, with each free entry containing the object number of the next";
//! entry 0 heads the list and the last free entry points back to 0. A full
//! rewrite wrote every free entry as `0000000000 65535 f`, all pointing at 0.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::writer::PdfWriter;

/// The free object numbers the table's list visits from entry 0, and the
/// ones it holds, in the rewritten file's xref table.
fn free_list(pdf: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let text = String::from_utf8_lossy(pdf);
    let start = text.rfind("\nxref").expect("xref") + 1;
    let mut lines = text[start..].lines().skip(1);
    let header: Vec<u32> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|n| n.parse().unwrap())
        .collect();
    let (first, count) = (header[0], header[1]);
    let mut next_of = std::collections::HashMap::new();
    let mut free = Vec::new();
    for i in 0..count {
        let entry: Vec<&str> = lines.next().unwrap().split_whitespace().collect();
        if entry[2] == "f" {
            next_of.insert(first + i, entry[0].parse::<u32>().unwrap());
            free.push(first + i);
        }
    }
    let mut visited = Vec::new();
    let mut at = next_of[&0];
    while at != 0 && visited.len() <= free.len() {
        visited.push(at);
        match next_of.get(&at) {
            Some(&next) => at = next,
            None => break, // the list points at an entry that is not free
        }
    }
    free.retain(|&n| n != 0);
    (visited, free)
}

#[test]
fn test_every_free_entry_is_on_the_list_from_entry_zero() {
    // Deleting a page leaves its objects free in the rewritten table.
    let mut writer = PdfWriter::new();
    writer.add_page(612.0, 792.0);
    writer.add_page(612.0, 792.0);
    let mut editor = DocumentEditor::from_bytes(writer.finish().unwrap()).unwrap();
    editor.remove_page(1).unwrap();
    let bytes = editor.save_to_bytes().unwrap();
    let (visited, free) = free_list(&bytes);
    assert!(!free.is_empty(), "the rewrite left no free entries to test");
    assert_eq!(visited, free, "the free entries are not linked from entry 0");
}
