use super::*;
use std::io::Cursor;

#[test]
fn test_reconstruct_simple_pdf() {
    let pdf_data = b"%PDF-1.4\n\
            1 0 obj\n\
            << /Type /Catalog /Pages 2 0 R >>\n\
            endobj\n\
            2 0 obj\n\
            << /Type /Pages /Count 0 /Kids [] >>\n\
            endobj\n\
            trailer\n\
            << /Root 1 0 R /Size 3 >>\n\
            startxref\n\
            0\n\
            %%EOF";

    let mut cursor = Cursor::new(pdf_data);
    let result = reconstruct_xref(&mut cursor);

    assert!(result.is_ok());
    let (xref, trailer, _synthetic) = result.unwrap();

    // Should find objects 1 and 2
    assert!(xref.contains(1));
    assert!(xref.contains(2));

    // Trailer should have Root entry
    if let Some(dict) = trailer.as_dict() {
        assert!(dict.contains_key("Root"));
    } else {
        panic!("Trailer is not a dictionary");
    }
}

/// Annex C (Table C.1) caps a file at 8,388,607 indirect objects, so a
/// larger number before `0 obj` is not an object header: here it is a
/// date string's digits followed by the next object's header text. Kept,
/// it made every object number up to it part of the file.
#[test]
fn test_reconstruction_skips_an_object_number_past_the_file_limit() {
    let pdf_data = b"%PDF-1.4\n\
            1 0 obj\n\
            << /Type /Catalog /Pages 2 0 R /M (D:20240102 0 obj\n<< >>) >>\n\
            endobj\n\
            2 0 obj\n\
            << /Type /Pages /Count 0 /Kids [] >>\n\
            endobj\n\
            8388607 0 obj\n\
            << >>\n\
            endobj\n\
            trailer\n\
            << /Root 1 0 R /Size 3 >>\n\
            %%EOF";

    let (xref, _, _) = reconstruct_xref(&mut Cursor::new(&pdf_data[..])).unwrap();
    assert!(xref.contains(1) && xref.contains(2));
    assert!(xref.contains(8_388_607), "the largest object number a file may use is kept");
    assert!(!xref.contains(20_240_102), "a number past the limit is not an object");
}

/// A file with no cross-reference table whose object headers and
/// trailer fall on the scan's window boundaries.
fn spanning_windows(headers_at: &[usize], trailer_at: usize) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let put = |pdf: &mut Vec<u8>, at: usize, bytes: &[u8]| {
        assert!(pdf.len() < at, "the fixture's parts are in order");
        pdf.push(b'%');
        pdf.resize(at - 1, b'.');
        pdf.push(b'\n');
        pdf.extend_from_slice(bytes);
    };
    let bodies: [&[u8]; 3] = [
        b"12 0 obj\n<< /Type /Catalog /Pages 13 0 R >>\nendobj\n",
        b"13 0 obj\n<< /Type /Pages /Kids [14 0 R] /Count 1 >>\nendobj\n",
        b"14 0 obj % the page\n<< /Type /Page /Parent 13 0 R /MediaBox [0 0 9 9] >>\nendobj\n",
    ];
    for (at, body) in headers_at.iter().zip(bodies) {
        put(&mut pdf, *at, body);
    }
    put(&mut pdf, trailer_at, b"trailer\n<< /Size 15 /Root 12 0 R >>\n");
    // The trailer is not in the last window: the file runs on past the
    // window it ends.
    let end = trailer_at + SCAN_OVERLAP + 16;
    put(&mut pdf, end, b"%%EOF\n");
    pdf
}

/// The scan reads the file a window at a time; a header or trailer cut
/// by a window's end is found once, at its own offset, and a header
/// whose number the cut splits is not read as a smaller number.
#[test]
fn test_reconstruction_finds_what_straddles_its_windows() {
    let step = SCAN_STEP;
    let headers = [step - 1, 2 * step - 4, 2 * step + SCAN_OVERLAP - 2];
    let pdf = spanning_windows(&headers, 3 * step - 3);
    let (xref, trailer, synthetic) =
        reconstruct_xref(&mut Cursor::new(&pdf)).expect("reconstructed");
    assert!(synthetic.is_empty());
    for (id, at) in [12u32, 13, 14].into_iter().zip(headers) {
        assert_eq!(xref.get(id).map(|e| e.offset), Some(at as u64), "object {id}");
    }
    assert!(!xref.contains(2) && !xref.contains(3) && !xref.contains(4));
    assert_eq!(
        trailer
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|r| r.as_reference()),
        Some(ObjectRef::new(12, 0))
    );
}

#[test]
fn test_is_catalog() {
    let mut dict = HashMap::new();
    dict.insert("Type".to_string(), Object::Name("Catalog".to_string()));
    let catalog = Object::Dictionary(dict);

    assert!(is_catalog(&catalog));

    let not_catalog = Object::Integer(42);
    assert!(!is_catalog(&not_catalog));
}

#[test]
fn test_reconstruct_no_objects() {
    let pdf_data = b"%PDF-1.4\n\
            This is not a valid PDF with objects\n\
            %%EOF";

    let mut cursor = Cursor::new(pdf_data);
    let result = reconstruct_xref(&mut cursor);

    assert!(result.is_err());
}

/// What a damaged file has in its object streams is named, each object by its stream, and
/// not kept: only what the file lacks is made up and returned as an object.
#[test]
fn test_objects_packed_in_streams_are_read_from_them() {
    let pack = |id: u32, objects: &[(u32, &str)]| {
        let (mut pairs, mut bodies) = (String::new(), String::new());
        for (number, body) in objects {
            pairs += &format!("{number} {} ", bodies.len());
            bodies += &format!("{body} ");
        }
        format!(
            "{id} 0 obj\n<< /Type /ObjStm /N {} /First {} /Length {} >>\nstream\n{pairs}{bodies}\n\
             endstream\nendobj\n",
            objects.len(),
            pairs.len(),
            pairs.len() + bodies.len()
        )
    };
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] >>";
    let pages = "<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
    // The second stream says that it holds the first.
    let file = |catalog: &[(u32, &str)]| {
        let first = pack(10, &[&[(2, pages), (3, page)], catalog].concat());
        format!("%PDF-1.7\n{first}{}", pack(11, &[(4, "[0 0 0 0]"), (10, "null")]))
    };
    let read = |file: String| {
        let (xref, trailer, synthetic) =
            reconstruct_xref(&mut std::io::Cursor::new(file.into_bytes())).expect("rebuilt");
        let packed: Vec<(u32, u64)> = (0..20)
            .filter_map(|id| Some((id, xref.get(id)?)))
            .filter(|(_, entry)| entry.entry_type == crate::xref::XRefEntryType::Compressed)
            .map(|(id, entry)| (id, entry.offset))
            .collect();
        let root = trailer
            .as_dict()
            .and_then(|t| t.get("Root")?.as_reference());
        let made_up: Vec<u32> = synthetic.iter().map(|(at, _)| at.id).collect();
        (packed, root.map(|root| root.id), made_up)
    };
    assert_eq!(
        read(file(&[(1, "<< /Type /Catalog /Pages 2 0 R >>")])),
        (vec![(1, 10), (2, 10), (3, 10), (4, 11)], Some(1), vec![])
    );
    assert_eq!(read(file(&[])), (vec![(2, 10), (3, 10), (4, 11)], Some(12), vec![12]));
    // An object written after the streams is newer than the one packed in them.
    let updated = file(&[]) + "4 0 obj\n[1 1 1 1]\nendobj\n";
    assert_eq!(read(updated), (vec![(2, 10), (3, 10)], Some(12), vec![12]));
    let earlier = file(&[]).replacen("\n", "\n4 0 obj\n[1 1 1 1]\nendobj\n", 1);
    assert_eq!(read(earlier), (vec![(2, 10), (3, 10), (4, 11)], Some(12), vec![12]));
}
