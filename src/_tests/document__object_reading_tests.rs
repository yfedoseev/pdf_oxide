use super::*;

/// An offset that lands on a byte no token begins with, inside an
/// object's body a few bytes past its header, is recovered by the header
/// nearby, the one the body belongs to, not another definition of the
/// same number elsewhere in the file.
#[test]
fn test_an_unreadable_offset_is_recovered_by_the_header_just_before_it() {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let catalog = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let pages = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    pdf.extend_from_slice(b"4 0 obj\n(elsewhere)\nendobj\n");
    let near = pdf.len();
    pdf.extend_from_slice(b"4 0 obj\n(near)\nendobj\n");
    // The closing parenthesis of `(near)`: no token begins there.
    let listed = near + b"4 0 obj\n(near".len();
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!(
            "xref\n0 5\n0000000000 65535 f \n{catalog:010} 00000 n \n{pages:010} 00000 n \n\
                 0000000000 65535 f \n{listed:010} 00000 n \n\
                 trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let four = doc.load_object(ObjectRef::new(4, 0)).unwrap();
    assert_eq!(four, Object::String(b"near".to_vec()));
}

/// A catalog, an empty page tree and object 3 — a string — that the
/// cross-reference table leaves out, its header at `header_at` after
/// `filler` bytes of a comment line.
fn with_unlisted_object(header_at: usize) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let catalog = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let pages = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n%");
    pdf.resize(header_at - 1, b'.');
    pdf.push(b'\n');
    pdf.extend_from_slice(b"3 0 obj\n(unlisted)\nendobj\n");
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!(
            "xref\n0 3\n0000000000 65535 f \n{catalog:010} 00000 n \n{pages:010} 00000 n \n\
                 trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    pdf
}

/// A document opened from a path reads its file, and reads there what
/// the same bytes in memory give.
// A path to open: the wasm32 build has no files.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_a_document_opened_from_a_path_reads_its_file_not_a_copy() {
    let pdf = with_unlisted_object(200);
    let mut file = tempfile::NamedTempFile::new().unwrap();
    std::io::Write::write_all(&mut file, &pdf).unwrap();
    let from_file = PdfDocument::open(file.path()).unwrap();
    let from_memory = PdfDocument::from_bytes(pdf.clone()).unwrap();
    assert!(from_file.reads_from_file());
    assert!(!from_memory.reads_from_file());
    for id in 1..=3 {
        let r = ObjectRef::new(id, 0);
        assert_eq!(from_file.load_object(r).unwrap(), from_memory.load_object(r).unwrap());
    }
}

/// The scan for an object the cross-reference table leaves out reads a
/// file a window at a time; a header that straddles two windows is
/// found, at its offset, as a scan of the whole file finds it.
// A path to open: the wasm32 build has no files.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_the_scan_for_an_unlisted_object_finds_a_header_across_two_windows() {
    for header_at in [SCAN_WINDOW_STEP - 3, SCAN_WINDOW_STEP, SCAN_WINDOW_STEP + 1] {
        let pdf = with_unlisted_object(header_at);
        let mut file = tempfile::NamedTempFile::new().unwrap();
        std::io::Write::write_all(&mut file, &pdf).unwrap();
        let doc = PdfDocument::open(file.path()).unwrap();
        let r = ObjectRef::new(3, 0);
        assert_eq!(doc.scan_for_object(r).unwrap(), header_at as u64, "at {header_at}");
        assert_eq!(doc.load_object(r).unwrap(), Object::String(b"unlisted".to_vec()));
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        assert_eq!(doc.scan_for_object(r).unwrap(), header_at as u64);
    }
}

/// A reader that counts the bytes read through it.
struct Counting<R> {
    inner: R,
    read: usize,
}

impl<R: Read> Read for Counting<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read += n;
        Ok(n)
    }
}

/// The trailer after a cross-reference table is read by reading as far
/// as it, not to the end of the file: a linearized file's first table
/// is at its start (Annex F).
#[test]
fn test_the_trailer_is_read_without_reading_the_rest_of_the_file() {
    let mut data = b"xref\n0 1\n0000000000 65535 f \ntrailer\n<< /Size 1 /Root 1 0 R >>\n\
                         startxref\n0\n%%EOF\n"
        .to_vec();
    data.resize(16 << 20, b' ');
    let mut reader = Counting {
        inner: std::io::Cursor::new(&data),
        read: 0,
    };
    let trailer = parse_trailer(&mut reader).unwrap();
    assert!(trailer.as_dict().unwrap().contains_key("Root"));
    assert!(reader.read < 1 << 20, "read {} bytes", reader.read);
    // A trailer past the first read, after a long table, is still found.
    let mut long = b"xref\n0 1\n".to_vec();
    long.resize(300_000, b'\n');
    long.extend_from_slice(b"trailer\n<< /Size 1 /Root 1 0 R /Info 2 0 R >>\nstartxref\n0\n");
    let trailer = parse_trailer(&mut std::io::Cursor::new(&long)).unwrap();
    assert!(trailer.as_dict().unwrap().contains_key("Info"));
    // And a dictionary cut by the end of the file is still an error.
    let cut = b"xref\n0 1\ntrailer\n<< /Size 1 /Root 1 0".to_vec();
    assert!(parse_trailer(&mut std::io::Cursor::new(&cut)).is_err());
}

/// The reader serves an object's bytes from the document's own bytes:
/// reading an object does not first copy a buffer's worth of the file
/// after it. A tagged page's structure tree is thousands of small
/// objects, each read from its own offset.
#[test]
fn test_the_reader_serves_the_document_bytes_without_copying_them() {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let catalog = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let pages = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!(
            "xref\n0 3\n0000000000 65535 f \n{catalog:010} 00000 n \n{pages:010} 00000 n \n\
                 trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let source = doc.source_bytes().unwrap().as_ptr();
    let mut reader = doc.reader.lock_or_recover();
    reader.seek(SeekFrom::Start(pages as u64)).unwrap();
    let served = reader.fill_buf().unwrap();
    assert!(served.starts_with(b"2 0 obj"));
    assert_eq!(served.as_ptr(), source.wrapping_add(pages), "the bytes were copied");
}

/// A catalog, an empty page tree, a stream (object 3), and objects 4
/// and 5, two strings. `listed` gives the offset the cross-reference
/// table records for object 4 from its real header offset and object
/// 5's.
fn with_object_4_listed_at(listed: impl Fn(usize, usize) -> usize) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut off = Vec::new();
    off.push(pdf.len());
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    off.push(pdf.len());
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    off.push(pdf.len());
    let data = b"line one of the stream\nline two\nline three\nline four\n";
    let head = format!("3 0 obj\n<< /Length {} >>\nstream\n", data.len());
    pdf.extend_from_slice(head.as_bytes());
    pdf.extend_from_slice(data);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    off.push(pdf.len());
    pdf.extend_from_slice(b"4 0 obj\n(four)\nendobj\n");
    off.push(pdf.len());
    pdf.extend_from_slice(b"5 0 obj\n(five)\nendobj\n");
    off[3] = listed(off[3], off[4]);
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in &off {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// An offset that lands in the tail of the object before, further from
/// the header than a nearby search reaches, is recovered by the header
/// the object carries.
#[test]
fn test_an_offset_inside_the_previous_object_reads_the_object_from_its_header() {
    let doc = PdfDocument::from_bytes(with_object_4_listed_at(|own, _| own - 40)).unwrap();
    let four = doc.load_object(ObjectRef::new(4, 0)).unwrap();
    assert_eq!(four, Object::String(b"four".to_vec()));
}

/// An offset that holds another object's header reads the object
/// listed, from its own header, not the other object.
#[test]
fn test_an_offset_holding_another_object_reads_the_listed_object() {
    let doc = PdfDocument::from_bytes(with_object_4_listed_at(|_, next| next)).unwrap();
    let four = doc.load_object(ObjectRef::new(4, 0)).unwrap();
    assert_eq!(four, Object::String(b"four".to_vec()));
    let five = doc.load_object(ObjectRef::new(5, 0)).unwrap();
    assert_eq!(five, Object::String(b"five".to_vec()));
}

/// A catalog, an empty page tree, and object 4 written `bodies.len()`
/// times as `(body)` under the header `4 {gen} obj`, one after another as
/// incremental updates append them; the table lists object 4 (generation
/// 0) inside the catalog, where no header stands.
fn with_object_4_written(bodies: &[(&str, u16)]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let catalog = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let pages = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    for (body, gen) in bodies {
        pdf.extend_from_slice(format!("4 {gen} obj\n({body})\nendobj\n").as_bytes());
    }
    let stale = catalog + 12;
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!(
            "xref\n0 5\n0000000000 65535 f \n{catalog:010} 00000 n \n{pages:010} 00000 n \n\
                 0000000000 65535 f \n{stale:010} 00000 n \n\
                 trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    pdf
}

/// An object written twice, the second time by an incremental update, is
/// recovered from a stale offset as its second body: the last definition
/// is the one in force.
#[test]
fn test_a_stale_offset_recovers_the_last_definition_of_an_object() {
    let pdf = with_object_4_written(&[("superseded", 0), ("current", 0)]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let four = doc.load_object(ObjectRef::new(4, 0)).unwrap();
    assert_eq!(four, Object::String(b"current".to_vec()));
}

/// A stale offset whose object the file holds only under another
/// generation finds no object: that header is another object's.
#[test]
fn test_a_stale_offset_does_not_recover_an_object_of_another_generation() {
    let pdf = with_object_4_written(&[("other generation", 1)]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let four = doc.load_object(ObjectRef::new(4, 0));
    assert_ne!(four.ok(), Some(Object::String(b"other generation".to_vec())));
}

/// §7.3.10: a reference to an object that is not in the file is null, also
/// where the table leads to another object. An entry that is off and an
/// object that has its own header still find it.
#[test]
fn test_entries_that_lead_to_another_object_do_not_repeat_it() {
    let mut pdf = b"%PDF-1.4
"
    .to_vec();
    let mut offsets = Vec::new();
    for body in [
        "1 0 obj
<< /Type /Catalog /Pages 2 0 R >>",
        "2 0 obj
<< /Type /Pages /Kids [] /Count 0 >>",
        "3 0 obj
(the third)",
        "5 0 obj
(the fifth)",
    ] {
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            format!(
                "{body}
endobj
"
            )
            .as_bytes(),
        );
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        b"xref
0 7
0000000000 65535 f 
",
    );
    // Objects 4, 5 and 6 are listed where object 3 is.
    for at in [0, 1, 2, 2, 2, 2].map(|i: usize| offsets[i]) {
        pdf.extend_from_slice(
            format!(
                "{at:010} 00000 n 
"
            )
            .as_bytes(),
        );
    }
    let trailer = format!(
        "trailer
<< /Size 7 /Root 1 0 R >>
startxref
{xref}
%%EOF
"
    );
    pdf.extend_from_slice(trailer.as_bytes());
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let read = [3, 4, 5, 6].map(|n| doc.load_object(ObjectRef::new(n, 0)).unwrap());
    let string = |text: &str| Object::String(text.as_bytes().to_vec());
    assert_eq!(
        read,
        [
            string("the third"),
            Object::Null,
            string("the fifth"),
            Object::Null
        ]
    );
}

/// A catalog, an empty page tree and `others`, each written under its header;
/// the table lists objects 1 and 2 and then `listed`, by the place of an
/// object in the file.
fn with_entries(others: &[&str], listed: &[(u32, usize)]) -> PdfDocument {
    let mut pdf = b"%PDF-1.5\n".to_vec();
    let mut offsets = Vec::new();
    for body in [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>",
        "2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>",
    ]
    .iter()
    .chain(others)
    {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{body}\nendobj\n").as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 1\n0000000000 65535 f \n");
    for (number, place) in [(1, 0), (2, 1)].iter().chain(listed) {
        let at = offsets[*place];
        pdf.extend_from_slice(format!("{number} 1\n{at:010} 00000 n \n").as_bytes());
    }
    let trailer = format!("trailer\n<< /Size 20 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n");
    pdf.extend_from_slice(trailer.as_bytes());
    PdfDocument::from_bytes(pdf).unwrap()
}

fn text_of(doc: &PdfDocument, number: u32) -> Object {
    doc.load_object(ObjectRef::new(number, 0)).unwrap()
}

/// §7.5.7: an object in an object stream is defined, so an entry for it that
/// leads to another object does not make it null.
#[test]
fn test_an_entry_that_leads_to_another_object_gives_the_copy_in_an_object_stream() {
    let packed = "4 0 obj\n<< /Type /ObjStm /N 1 /First 4 /Length 12 >>\nstream\n\
                  7 0 (packed)\nendstream";
    let doc = with_entries(&["3 0 obj\n(the third)", packed], &[(3, 2), (4, 3), (7, 2)]);
    assert_eq!(text_of(&doc, 7), Object::String(b"packed".to_vec()));
    assert_eq!(text_of(&doc, 3), Object::String(b"the third".to_vec()));
}

/// An object whose header states a wrong number is read by the entry that
/// leads to it, and by one only.
#[test]
fn test_an_object_under_a_wrong_number_is_read_by_the_entry_that_leads_to_it() {
    let doc = with_entries(&["17 0 obj\n(misnumbered)"], &[(7, 2), (8, 2)]);
    for _ in 0..2 {
        assert_eq!(text_of(&doc, 7), Object::String(b"misnumbered".to_vec()));
        assert_eq!(text_of(&doc, 8), Object::Null);
    }
}
