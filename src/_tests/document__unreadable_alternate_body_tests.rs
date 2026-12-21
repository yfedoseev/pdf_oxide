use super::*;

/// A damaged file with two definitions of object 1: an unreadable one first
/// (its dictionary swallows the text of an object stream) and the catalog
/// the table keeps after it. No cross-reference table, so the file is read by
/// reconstruction, and the catalog's `/Fields` names an object that is not in
/// the file, which sends the load of that object to the object-stream sweep.
fn two_definitions_of_the_catalog() -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.5\n");
    pdf.extend_from_slice(
        b"1 0 obj\n<< /Type /Catalog << /Type /ObjStm /N 1 /First 4 >>\nstream\nabcd\nendstream\nendobj\n",
    );
    pdf.extend_from_slice(
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>\nendobj\n",
    );
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    pdf
}

#[test]
fn test_an_unreadable_second_definition_does_not_null_the_object_the_table_gave() {
    let doc = PdfDocument::from_bytes(two_definitions_of_the_catalog()).unwrap();
    let before = doc.catalog().unwrap();
    assert!(before.as_dict().is_some(), "the catalog is read as a dictionary: {before:?}");

    // An object the file does not hold: its load runs the object-stream
    // sweep, which reads the unreadable definition of object 1 as a candidate.
    let missing = doc.load_object(ObjectRef::new(4, 0)).unwrap();
    assert!(matches!(missing, Object::Null), "a missing object reads as null: {missing:?}");

    let after = doc.catalog().unwrap();
    assert_eq!(
        format!("{before:?}"),
        format!("{after:?}"),
        "the catalog read before and after the sweep is the same object"
    );
}

#[cfg(feature = "signatures")]
#[test]
fn test_enumerating_signatures_twice_answers_the_same() {
    use crate::signatures::enumerate_signatures;

    let doc = PdfDocument::from_bytes(two_definitions_of_the_catalog()).unwrap();
    let first = format!("{:?}", enumerate_signatures(&doc));
    let second = format!("{:?}", enumerate_signatures(&doc));
    assert_eq!(first, second, "one document, one answer, asked twice");
}

/// A file whose cross-reference entry for the page tree points past the end
/// of the file (a table written for a longer file), the objects themselves
/// intact.
fn page_tree_offset_past_the_end() -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");
    let o1 = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    let o3 = pdf.len();
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>\nendobj\n",
    );
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    pdf.extend_from_slice(format!("{o1:010} 00000 n \n").as_bytes());
    pdf.extend_from_slice(b"0000099999 00000 n \n");
    pdf.extend_from_slice(format!("{o3:010} 00000 n \n").as_bytes());
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_an_offset_past_the_end_of_the_file_reads_the_object_from_its_own_header() {
    let doc = PdfDocument::from_bytes(page_tree_offset_past_the_end()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1, "the page tree is found by its own header");
}

/// A page tree whose `/Kids` names the catalog next to a real page, `/Count`
/// agreeing with the array's length.
fn page_tree_kid_that_is_the_catalog() -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [1 0 R 3 0 R] /Count 2 >>\nendobj\n");
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>\nendobj\n",
    );
    pdf.extend_from_slice(b"trailer\n<< /Size 4 /Root 1 0 R >>\n%%EOF\n");
    pdf
}

#[test]
fn test_a_kid_typed_as_the_catalog_is_not_a_page_for_the_count_or_the_list() {
    let doc = PdfDocument::from_bytes(page_tree_kid_that_is_the_catalog()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1, "the catalog is not a page");
    assert_eq!(
        doc.get_page_ref(0).ok().map(|r| r.id),
        Some(3),
        "the first page is the page object, not the catalog"
    );
}

/// An empty page tree (`/Kids []`) next to a page object nothing references,
/// as a file is left by taking its only page out of the tree.
fn empty_page_tree_with_an_orphan_page() -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>\nendobj\n",
    );
    pdf.extend_from_slice(b"trailer\n<< /Size 4 /Root 1 0 R >>\n%%EOF\n");
    pdf
}

#[test]
fn test_a_page_taken_out_of_the_tree_does_not_come_back_as_a_page() {
    let doc = PdfDocument::from_bytes(empty_page_tree_with_an_orphan_page()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 0, "the tree holds no pages");
}

/// A page tree whose only kid is object 8, which the file does not hold; the
/// trailer's `/Size` stops short of it.
fn page_tree_naming_an_object_the_file_lacks() -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [8 0 R] /Count 1 >>\nendobj\n");
    pdf.extend_from_slice(b"trailer\n<< /Size 3 /Root 1 0 R >>\n%%EOF\n");
    pdf
}

#[test]
fn test_a_new_object_does_not_take_a_number_the_page_tree_names() {
    let mut editor =
        crate::editor::DocumentEditor::from_bytes(page_tree_naming_an_object_the_file_lacks())
            .unwrap();
    let id = editor.alloc_id();
    assert!(id > 8, "object {id} would read as the missing page");
}

/// A file with no Catalog and no cross-reference table, whose only page names
/// a content stream (object 5) the file lost. The rebuilt Catalog must not be
/// numbered 5, or the page's `/Contents` would read as the Catalog.
fn lost_catalog_and_a_page_naming_a_lost_stream() -> Vec<u8> {
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.7\n");
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /MediaBox [0 0 612 792] /Contents 5 0 R >>\nendobj\n",
    );
    pdf.extend_from_slice(
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    );
    pdf
}

#[test]
fn test_a_rebuilt_catalog_does_not_take_a_number_a_page_names() {
    let bytes = lost_catalog_and_a_page_naming_a_lost_stream();
    let doc = PdfDocument::from_bytes(bytes.clone()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
    let root = doc
        .trailer()
        .as_dict()
        .unwrap()
        .get("Root")
        .and_then(Object::as_reference)
        .unwrap();
    assert!(
        root.id > 5,
        "the rebuilt Catalog is object {}, the number the page names",
        root.id
    );

    let mut editor = crate::editor::DocumentEditor::from_bytes(bytes).unwrap();
    let saved = editor.save_to_bytes().unwrap();
    let reread = PdfDocument::from_bytes(saved).unwrap();
    assert_eq!(reread.page_count().unwrap(), 1, "the saved file keeps its page");
}

#[test]
fn test_a_named_object_number_is_found_across_a_chunk_edge() {
    let mut data = vec![b' '; (1 << 20) - 6];
    data.extend_from_slice(b"/K 1234 56 R /L 7 0 R (8388608 0 R 4294967295 0 R) >>");
    let mut cursor = std::io::Cursor::new(data);
    let named = crate::xref_reconstruction::referenced_object_numbers_above(&mut cursor, 7);
    assert_eq!(named.into_iter().collect::<Vec<_>>(), [1234]);
}

#[test]
fn test_text_that_looks_like_a_reference_does_not_set_a_rebuilt_catalogs_number() {
    // The numbers are page text, not references: a u32's last value, one past
    // every legal object number, and a legal one the file never uses.
    for number in ["4294967295", "20000000", "8000000"] {
        let mut bytes = lost_catalog_and_a_page_naming_a_lost_stream();
        let at = bytes
            .windows(9)
            .position(|w| w == b"startxref")
            .unwrap_or(bytes.len());
        let text = format!("% see {number} 0 R\n");
        bytes.splice(at..at, text.into_bytes());
        let doc = PdfDocument::from_bytes(bytes.clone()).unwrap();
        assert_eq!(doc.page_count().unwrap(), 1, "{number}");

        let mut editor = crate::editor::DocumentEditor::from_bytes(bytes).unwrap();
        let saved = editor.save_to_bytes().unwrap();
        assert!(saved.len() < 10_000, "{number}: the saved file is {} bytes", saved.len());
        let reread = PdfDocument::from_bytes(saved).unwrap();
        assert_eq!(reread.page_count().unwrap(), 1, "{number}: the saved file keeps its page");
    }
}

#[test]
fn test_a_page_tree_kid_of_another_type_is_reported() {
    let doc = PdfDocument::from_bytes(page_tree_kid_that_is_the_catalog()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
    let warnings = doc.structured_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.message.contains("/Type /Catalog")),
        "the kid left out is not reported: {warnings:?}"
    );
}

/// A one-page file whose cross-reference entries for the page (object 3) and
/// its content (object 4) say `n` but carry a generation and an offset that
/// cannot be read. The page tree's `/Kids` is misspelled too, so the page is
/// found by looking through the table's objects, and `startxref` is a few
/// bytes off, so an update cannot point back to the table and lists its
/// objects itself.
fn damaged_entries_for_objects_in_use() -> Vec<u8> {
    let mut pdf = Vec::new();
    let mut at = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");
    for body in [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        "2 0 obj\n<< /Type /Pages /Kid! [3 0 R] /Count 1 >>\nendobj\n",
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /Resources << /Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> \
         >>\nendobj\n",
        "4 0 obj\n<< /Length 32 >>\nstream\nBT /F 12 Tf 9 9 Td (Kept) Tj ET  \nendstream\nendobj\n",
    ] {
        at.push(pdf.len());
        pdf.extend_from_slice(body.as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    pdf.extend_from_slice(format!("{:010} 00000 n \n", at[0]).as_bytes());
    pdf.extend_from_slice(format!("{:010} 00000 n \n", at[1]).as_bytes());
    pdf.extend_from_slice(format!("{:010} 0x\u{1}00 n \n", at[2]).as_bytes());
    pdf.extend_from_slice(b"00000x\x01%%% 00000 n \n");
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n", xref + 3).as_bytes(),
    );
    pdf
}

#[test]
fn test_an_object_whose_table_entry_is_damaged_is_read_and_kept_by_a_save() {
    let bytes = damaged_entries_for_objects_in_use();
    let doc = PdfDocument::from_bytes(bytes.clone()).unwrap();
    assert_eq!(doc.extract_text(0).unwrap().trim(), "Kept");
    let mut editor = crate::editor::DocumentEditor::from_bytes(bytes).unwrap();
    // An incremental update, as a signed file is saved: it lists the table's
    // objects again, and used to leave the page out.
    let update = crate::editor::SaveOptions::incremental();
    let saved = editor.save_to_bytes_with_options(update).unwrap();
    let saved = PdfDocument::from_bytes(saved).unwrap();
    assert_eq!(saved.page_count().unwrap(), 1);
    assert_eq!(saved.extract_text(0).unwrap().trim(), "Kept");
}

#[test]
fn test_a_body_tried_during_recovery_does_not_replace_the_answer_already_given() {
    // Three bodies of object 1: an array the object-stream sweep looks at, the
    // catalog, and the one in force, which cannot be read. No table, so the
    // last is the object's; the catalog is what stands in for it.
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.5\n");
    pdf.extend_from_slice(b"1 0 obj\n[ /Type /ObjStm ]\nendobj\n");
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>\nendobj\n",
    );
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Ann n\nendobj\n");
    pdf.extend_from_slice(b"trailer\n<< /Root 1 0 R >>\n%%EOF\n");

    // Whatever is read first, the catalog is the catalog.
    for missing_first in [false, true] {
        let doc = PdfDocument::from_bytes(pdf.clone()).unwrap();
        if missing_first {
            // An object the file lacks: looking for it runs the sweep.
            doc.load_object(ObjectRef::new(9, 0)).unwrap();
        }
        for read in 0..3 {
            let catalog = doc.catalog().unwrap();
            assert!(
                catalog.as_dict().is_some_and(|c| c.contains_key("Pages")),
                "read {read} (missing object first: {missing_first}): {catalog:?}"
            );
        }
        assert_eq!(doc.page_count().unwrap(), 1);
    }
}

#[test]
fn test_one_object_numbered_in_the_millions_does_not_make_a_saved_file_huge() {
    let file = |number: u32| {
        format!(
            "%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R /Extra {number} 0 R >>\nendobj\n\
             2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\
             3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>\nendobj\n\
             {number} 0 obj\n(kept)\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n"
        )
        .into_bytes()
    };
    for (number, one_section) in [(9, true), (8_000_000, false)] {
        let mut editor = crate::editor::DocumentEditor::from_bytes(file(number)).unwrap();
        let saved = editor.save_to_bytes().unwrap();
        assert!(saved.len() < 5_000, "object {number}: {} bytes", saved.len());
        // §7.5.4: one subsection, unless it would be nearly all gap.
        let table = saved.windows(6).rposition(|w| w == b"\nxref\n").unwrap();
        let headers = String::from_utf8_lossy(&saved[table + 6..])
            .lines()
            .take_while(|l| *l != "trailer")
            .filter(|l| l.split(' ').count() == 2)
            .count();
        assert_eq!(headers == 1, one_section, "object {number}: {headers} subsections");

        let reread = PdfDocument::from_bytes(saved).unwrap();
        assert_eq!(reread.page_count().unwrap(), 1);
        let kept = reread.load_object(ObjectRef::new(number, 0)).unwrap();
        assert_eq!(kept.as_string(), Some(&b"kept"[..]), "object {number}");
    }
}
