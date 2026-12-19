//! Saving with `SaveOptions::linearize` writes a linearized file
//! (ISO 32000-1 Annex F): a linearization dictionary first, whose /L /H /O
//! /E /N /T describe the file; a first-page cross-reference table that
//! indexes the catalog and every object page 0 needs, all of them before
//! /E; and a hint stream whose page offset and shared object hint tables
//! (F.4.1, F.4.2) match where the pages' objects really are. The checks here
//! read the file with an Annex F reader of their own, independent of the
//! writer.

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;
use std::collections::{BTreeMap, BTreeSet};

const PAGE_TEXT: [&str; 3] = ["First page words", "Middle page words", "Last page words"];

fn stream_obj(dict: &str, body: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes(),
        body.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

fn assemble(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {n} /Root 1 0 R /Info {} 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            n - 1
        )
        .as_bytes(),
    );
    pdf
}

/// Three pages. Font 9 is used by the first and the last page, font 10 by
/// the middle and the last page, so the file has an object the first page
/// shares and one only later pages share. The media box is inherited from
/// the page tree. The first page has a link annotation to the last page.
fn three_pages() -> Vec<u8> {
    three_pages_with(None)
}

/// [`three_pages`], with a document outline of two items when `page_mode`
/// is given (`/PageMode` set to it unless it is empty).
fn three_pages_with(page_mode: Option<&str>) -> Vec<u8> {
    let content = |i: usize, font: &str| {
        stream_obj("", format!("BT /{font} 12 Tf 72 700 Td ({}) Tj ET", PAGE_TEXT[i]).as_bytes())
    };
    let catalog = match page_mode {
        None => "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        Some("") => "<< /Type /Catalog /Pages 2 0 R /Outlines 12 0 R >>".to_string(),
        Some(mode) => {
            format!("<< /Type /Catalog /Pages 2 0 R /Outlines 12 0 R /PageMode /{mode} >>")
        },
    };
    let mut objects = vec![
        catalog.into_bytes(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 /MediaBox [0 0 612 792] >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /Contents 6 0 R /Resources << /Font << /F1 9 0 R >> >> \
           /Annots [11 0 R] >>"
            .to_vec(),
        b"<< /Type /Page /Parent 2 0 R /Contents 7 0 R /Resources << /Font << /F2 10 0 R >> >> >>"
            .to_vec(),
        b"<< /Type /Page /Parent 2 0 R /Contents 8 0 R \
           /Resources << /Font << /F1 9 0 R /F2 10 0 R >> >> >>"
            .to_vec(),
        content(0, "F1"),
        content(1, "F2"),
        content(2, "F2"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>".to_vec(),
        b"<< /Type /Annot /Subtype /Link /Rect [72 600 200 620] /Dest [5 0 R /Fit] >>".to_vec(),
    ];
    if page_mode.is_some() {
        objects.push(b"<< /Type /Outlines /First 13 0 R /Last 14 0 R /Count 2 >>".to_vec());
        objects.push(
            b"<< /Title (Opening) /Parent 12 0 R /Next 14 0 R /Dest [3 0 R /Fit] >>".to_vec(),
        );
        objects.push(
            b"<< /Title (Closing) /Parent 12 0 R /Prev 13 0 R /Dest [5 0 R /Fit] >>".to_vec(),
        );
    }
    objects.push(b"<< /Title (Linearized title) /Producer (synthetic) >>".to_vec());
    assemble(&objects)
}

fn linearized() -> SaveOptions {
    SaveOptions {
        linearize: true,
        compress: false,
        ..SaveOptions::full_rewrite()
    }
}

fn save(source: Vec<u8>, options: SaveOptions) -> Vec<u8> {
    DocumentEditor::from_bytes(source)
        .expect("editor opens")
        .save_to_bytes_with_options(options)
        .expect("linearized save")
}

fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + from)
}

/// The integer after `/key ` in `text`.
fn int_after(text: &str, key: &str) -> u64 {
    let at = text
        .find(&format!("/{key} "))
        .unwrap_or_else(|| panic!("no /{key} in {text}"));
    text[at + key.len() + 2..]
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .and_then(|d| d.parse().ok())
        .unwrap_or_else(|| panic!("/{key} is not an integer in {text}"))
}

/// What an Annex F reader takes from the front of the file.
struct Front {
    l: u64,
    h: (u64, u64),
    o: u32,
    e: u64,
    n: u64,
    t: u64,
    /// The first-page cross-reference table: object number to offset.
    first_xref: BTreeMap<u32, u64>,
    /// The first-page trailer's /Prev.
    prev: u64,
}

fn read_front(bytes: &[u8]) -> Front {
    let first_obj = find(bytes, b" 0 obj", 0).expect("an object");
    assert!(first_obj < 1024, "the linearization dictionary starts past byte 1024");
    let dict_end = find(bytes, b">>", first_obj).unwrap();
    assert!(dict_end < 1024, "the linearization dictionary ends past byte 1024");
    let dict = String::from_utf8_lossy(&bytes[first_obj..dict_end]).into_owned();
    assert!(dict.contains("/Linearized 1"), "the first object is not linearization: {dict}");
    let h_at = dict.find("/H [").expect("/H");
    let h: Vec<u64> = dict[h_at + 4..]
        .split(']')
        .next()
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();

    let xref_at = find(bytes, b"xref\n", dict_end).expect("first-page table");
    let trailer_at = find(bytes, b"trailer", xref_at).unwrap();
    let table = String::from_utf8_lossy(&bytes[xref_at..trailer_at]).into_owned();
    let mut lines = table.lines().skip(1);
    let mut header = lines.next().unwrap().split_whitespace();
    let start: u32 = header.next().unwrap().parse().unwrap();
    let count: u32 = header.next().unwrap().parse().unwrap();
    assert!(header.next().is_none(), "the first-page table has one subsection");
    let mut first_xref = BTreeMap::new();
    for (i, line) in lines.enumerate() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(fields[2], "n", "the first-page table has a free entry: {line}");
        first_xref.insert(start + i as u32, fields[0].parse().unwrap());
    }
    assert_eq!(first_xref.len() as u32, count);
    let trailer_end = find(bytes, b">>", trailer_at).unwrap();
    let trailer = String::from_utf8_lossy(&bytes[trailer_at..trailer_end]).into_owned();
    Front {
        l: int_after(&dict, "L"),
        h: (h[0], h[1]),
        o: int_after(&dict, "O") as u32,
        e: int_after(&dict, "E"),
        n: int_after(&dict, "N"),
        t: int_after(&dict, "T"),
        first_xref,
        prev: int_after(&trailer, "Prev"),
    }
}

/// The main cross-reference table at `prev`: object number to offset.
fn read_main_xref(bytes: &[u8], prev: u64) -> BTreeMap<u32, u64> {
    let at = prev as usize;
    assert!(bytes[at..].starts_with(b"xref\n0 "), "/Prev does not lead to the main table");
    let trailer_at = find(bytes, b"trailer", at).unwrap();
    let table = String::from_utf8_lossy(&bytes[at..trailer_at]).into_owned();
    let mut lines = table.lines().skip(1);
    let count: u32 = lines
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let mut main = BTreeMap::new();
    for (i, line) in lines.enumerate() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if i == 0 {
            assert_eq!(fields[2], "f", "the main table starts with the free object 0");
            continue;
        }
        assert_eq!(fields[2], "n", "the main table has a free entry past 0: {line}");
        main.insert(i as u32, fields[0].parse().unwrap());
    }
    assert_eq!(main.len() as u32 + 1, count);
    let trailer_end = find(bytes, b">>", trailer_at).unwrap();
    let trailer = String::from_utf8_lossy(&bytes[trailer_at..trailer_end]).into_owned();
    assert!(!trailer.contains("/Prev"), "the main trailer has a /Prev: {trailer}");
    main
}

/// The object number at `offset` (`N 0 obj`).
fn number_at(bytes: &[u8], offset: u64) -> u32 {
    let text = String::from_utf8_lossy(&bytes[offset as usize..offset as usize + 20]).into_owned();
    let mut parts = text.split_whitespace();
    let n = parts.next().unwrap().parse().unwrap();
    assert_eq!(parts.next(), Some("0"));
    assert!(parts.next().unwrap().starts_with("obj"), "no object at {offset}: {text:?}");
    n
}

/// Every object `page` reaches, not entering other pages or page tree nodes
/// and not following the page's /Parent (F.3.7).
fn page_objects(doc: &PdfDocument, page: ObjectRef) -> BTreeSet<u32> {
    fn walk(doc: &PdfDocument, obj: &Object, out: &mut BTreeSet<u32>, top: bool) {
        match obj {
            Object::Reference(r) => {
                if out.contains(&r.id) {
                    return;
                }
                let loaded = doc.load_object(*r).expect("reference resolves");
                let kind = loaded
                    .as_dict()
                    .and_then(|d| d.get("Type"))
                    .and_then(|t| t.as_name());
                if matches!(kind, Some("Page" | "Pages")) {
                    return;
                }
                out.insert(r.id);
                walk(doc, &loaded, out, false);
            },
            Object::Array(items) => items.iter().for_each(|i| walk(doc, i, out, false)),
            Object::Dictionary(d) | Object::Stream { dict: d, .. } => {
                let mut keys: Vec<&String> = d.keys().collect();
                keys.sort();
                for k in keys {
                    if top && (k == "Parent" || k == "Thumb") {
                        continue;
                    }
                    walk(doc, &d[k], out, false);
                }
            },
            _ => {},
        }
    }
    let mut out = BTreeSet::from([page.id]);
    let dict = doc.load_object(page).unwrap();
    walk(doc, &dict, &mut out, true);
    out
}

fn page_refs(doc: &PdfDocument) -> Vec<ObjectRef> {
    let catalog = doc.catalog().unwrap();
    let pages = catalog.as_dict().unwrap()["Pages"].as_reference().unwrap();
    let tree = doc.load_object(pages).unwrap();
    tree.as_dict().unwrap()["Kids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k.as_reference().unwrap())
        .collect()
}

#[test]
fn test_a_linearized_save_starts_with_a_linearization_dictionary_that_matches_the_file() {
    let bytes = save(three_pages(), linearized());
    let front = read_front(&bytes);
    assert_eq!(front.l, bytes.len() as u64, "/L is not the file length");
    assert_eq!(front.n, 3, "/N is not the page count");

    let doc = PdfDocument::from_bytes(bytes.clone()).expect("reopens");
    let pages = page_refs(&doc);
    assert_eq!(front.o, pages[0].id, "/O is not the first page's object");
    assert_eq!(
        front
            .first_xref
            .get(&front.o)
            .copied()
            .map(|o| number_at(&bytes, o)),
        Some(front.o)
    );

    // /H: the hint stream object, the last number of the first-page table.
    let hint_number = *front.first_xref.keys().next_back().unwrap();
    assert_eq!(front.first_xref[&hint_number], front.h.0, "/H does not lead to the hint stream");
    assert_eq!(number_at(&bytes, front.h.0), hint_number);
    let hint = &bytes[front.h.0 as usize..(front.h.0 + front.h.1) as usize];
    assert!(hint.ends_with(b"endobj\n"), "/H's length does not end at the stream's endobj");

    // /T: the white space before the main table's first entry.
    assert!(bytes[front.t as usize].is_ascii_whitespace());
    assert!(bytes[front.t as usize + 1..].starts_with(b"0000000000 65535 f"));

    // /Prev and the main table: objects 1.. up to the first group.
    let main = read_main_xref(&bytes, front.prev);
    let first_group_start = *front.first_xref.keys().next().unwrap();
    assert_eq!(
        main.len() as u32 + 1,
        first_group_start,
        "the groups are not numbered back to back"
    );
    for (&n, &offset) in main.iter().chain(&front.first_xref) {
        assert_eq!(number_at(&bytes, offset), n, "the entry of object {n} is wrong");
    }
    // The final startxref names the first-page table.
    let tail = String::from_utf8_lossy(&bytes[bytes.len() - 40..]).into_owned();
    let first_table = find(&bytes, b"xref\n", 0).unwrap();
    assert!(tail.contains(&format!("startxref\n{first_table}\n%%EOF")), "{tail}");
}

#[test]
fn test_a_linearized_save_puts_every_first_page_object_before_the_end_of_the_first_page() {
    let bytes = save(three_pages(), linearized());
    let front = read_front(&bytes);
    let doc = PdfDocument::from_bytes(bytes.clone()).unwrap();
    let pages = page_refs(&doc);
    let first = page_objects(&doc, pages[0]);
    assert!(first.len() >= 4, "page, contents, font, annotation: {first:?}");
    let catalog = doc.trailer().as_dict().unwrap()["Root"]
        .as_reference()
        .unwrap();
    assert!(
        front.first_xref.contains_key(&catalog.id),
        "the catalog is not in the first section"
    );
    for id in &first {
        let offset = front.first_xref.get(id).unwrap_or_else(|| {
            panic!("object {id} of the first page is not in the first-page table")
        });
        assert!(*offset < front.e, "object {id} of the first page lies past /E");
    }
    // The page object is the first object of the first-page section.
    let page_offset = front.first_xref[&front.o];
    for id in &first {
        assert!(front.first_xref[id] >= page_offset, "object {id} precedes the page object");
    }
    // Later pages are past /E, and their page objects state the media box
    // they inherited.
    let main = read_main_xref(&bytes, front.prev);
    for page in &pages[1..] {
        assert!(main[&page.id] >= front.e, "page object {} lies before /E", page.id);
    }
    for page in &pages {
        let dict = doc.load_object(*page).unwrap();
        assert!(dict.as_dict().unwrap().contains_key("MediaBox"), "page {} inherits", page.id);
    }
}

#[test]
fn test_the_first_page_section_alone_holds_page_zero() {
    let bytes = save(three_pages(), linearized());
    let front = read_front(&bytes);
    let prefix = &bytes[..front.e as usize];
    // The page object, found through the first-page table, names its
    // contents; that stream is in the prefix and draws the first page.
    let page_at = front.first_xref[&front.o] as usize;
    let page_end = find(prefix, b"endobj", page_at).expect("the page object is in the prefix");
    let page = String::from_utf8_lossy(&prefix[page_at..page_end]).into_owned();
    let contents = int_after(&page, "Contents") as u32;
    let contents_at = front.first_xref[&contents] as usize;
    let stream_end = find(prefix, b"endstream", contents_at).expect("contents in the prefix");
    let stream = String::from_utf8_lossy(&prefix[contents_at..stream_end]).into_owned();
    assert!(stream.contains(&format!("({}) Tj", PAGE_TEXT[0])), "{stream}");
    for later in &PAGE_TEXT[1..] {
        assert!(find(prefix, later.as_bytes(), 0).is_none(), "{later} is in the first section");
    }
}

/// Reads fields of any width, high-order bit first.
struct Bits<'a> {
    data: &'a [u8],
    bit: usize,
}

impl Bits<'_> {
    fn read(&mut self, width: u32) -> u64 {
        let mut value = 0;
        for _ in 0..width {
            let byte = self.data[self.bit / 8];
            value = (value << 1) | u64::from((byte >> (7 - self.bit % 8)) & 1);
            self.bit += 1;
        }
        value
    }

    fn align(&mut self) {
        self.bit = self.bit.div_ceil(8) * 8;
    }

    fn column(&mut self, count: usize, width: u32) -> Vec<u64> {
        let values = (0..count).map(|_| self.read(width)).collect();
        self.align();
        values
    }
}

#[test]
fn test_the_hint_tables_describe_where_the_pages_and_shared_objects_are() {
    let bytes = save(three_pages(), linearized());
    let front = read_front(&bytes);
    let doc = PdfDocument::from_bytes(bytes.clone()).unwrap();
    let pages = page_refs(&doc);
    let main = read_main_xref(&bytes, front.prev);
    let offset_of = |n: u32| front.first_xref.get(&n).or(main.get(&n)).copied().unwrap();
    // F.4: a position in a hint table counts as if the hint stream were not
    // there; past it, the real offset is the position plus its length.
    let real = |position: u64| {
        if position >= front.h.0 {
            position + front.h.1
        } else {
            position
        }
    };

    let hint_number = *front.first_xref.keys().next_back().unwrap();
    let hint = doc.load_object(ObjectRef::new(hint_number, 0)).unwrap();
    let shared_at = hint.as_dict().unwrap()["S"].as_integer().unwrap() as usize;
    let data = hint.decode_stream_data().expect("hint data");

    // Table F.3.
    let mut b = Bits {
        data: &data,
        bit: 0,
    };
    let least_objects = b.read(32);
    let first_location = b.read(32);
    let objects_bits = b.read(16) as u32;
    let least_length = b.read(32);
    let length_bits = b.read(16) as u32;
    let _least_content_offset = b.read(32);
    let content_offset_bits = b.read(16) as u32;
    let _least_content_length = b.read(32);
    let content_length_bits = b.read(16) as u32;
    let shared_count_bits = b.read(16) as u32;
    let shared_id_bits = b.read(16) as u32;
    let numerator_bits = b.read(16) as u32;
    let denominator = b.read(16);
    assert!(denominator > 0);

    // Table F.4.
    let objects: Vec<u64> = b
        .column(3, objects_bits)
        .iter()
        .map(|d| d + least_objects)
        .collect();
    let lengths: Vec<u64> = b
        .column(3, length_bits)
        .iter()
        .map(|d| d + least_length)
        .collect();
    let shared_counts = b.column(3, shared_count_bits);
    assert_eq!(shared_counts[0], 0, "the first page lists no shared objects");
    let total_shared: u64 = shared_counts.iter().sum();
    let shared_ids = b.column(total_shared as usize, shared_id_bits);
    let _numerators = b.column(total_shared as usize, numerator_bits);
    let _content_offsets = b.column(3, content_offset_bits);
    let _content_lengths = b.column(3, content_length_bits);

    // The first page starts at its page object (object /O).
    assert_eq!(real(first_location), offset_of(front.o));
    // The other pages follow in order, numbered from 1, each page object
    // first; their lengths accumulate from the first page's position.
    let mut position = first_location + lengths[0];
    let mut number = 1u64;
    for (k, page) in pages.iter().enumerate().skip(1) {
        assert_eq!(real(position), offset_of(page.id), "page {k} is not where the hints say");
        assert_eq!(u64::from(page.id), number, "page {k}'s object number");
        position += lengths[k];
        number += objects[k];
    }
    // The first page's object count spans its section.
    assert_eq!(objects[0] as usize, page_objects(&doc, pages[0]).len());

    // Table F.5, F.6.
    let mut b = Bits {
        data: &data[shared_at..],
        bit: 0,
    };
    let first_shared_number = b.read(32);
    let first_shared_location = b.read(32);
    let first_page_entries = b.read(32) as usize;
    let all_entries = b.read(32) as usize;
    let group_objects_bits = b.read(16) as u32;
    let least_group = b.read(32);
    let group_length_bits = b.read(16) as u32;
    let group_lengths: Vec<u64> = b
        .column(all_entries, group_length_bits)
        .iter()
        .map(|d| d + least_group)
        .collect();
    let signatures = b.column(all_entries, 1);
    assert!(signatures.iter().all(|s| *s == 0));
    let group_objects: Vec<u64> = b
        .column(all_entries, group_objects_bits)
        .iter()
        .map(|d| d + 1)
        .collect();

    // The first page's groups cover its section exactly.
    let first_page_length: u64 = group_lengths[..first_page_entries].iter().sum();
    assert_eq!(first_page_length, lengths[0]);
    let first_page_count: u64 = group_objects[..first_page_entries].iter().sum();
    assert_eq!(first_page_count, objects[0]);
    // The shared section: one object, the font only the later pages use.
    assert_eq!(all_entries - first_page_entries, 1, "one object is shared past the first page");
    assert_eq!(number_at(&bytes, real(first_shared_location)) as u64, first_shared_number);
    let shared = doc
        .load_object(ObjectRef::new(first_shared_number as u32, 0))
        .unwrap();
    assert_eq!(
        shared.as_dict().unwrap()["BaseFont"],
        Object::Name("Courier".to_string()),
        "the shared section holds the font of pages two and three"
    );
    // Page two references the shared font; page three the shared font and
    // the font it shares with the first page, which is a first-page group.
    assert_eq!(shared_counts[1], 1);
    assert_eq!(shared_counts[2], 2);
    let page_three = &shared_ids[1..3];
    assert!(page_three
        .iter()
        .any(|&id| (id as usize) < first_page_entries));
    assert!(page_three.contains(&(first_page_entries as u64)));
}

#[test]
fn test_a_linearized_file_reads_back_the_same_pages_and_information() {
    let source = three_pages();
    let original = PdfDocument::from_bytes(source.clone()).unwrap();
    let doc = PdfDocument::from_bytes(save(source, linearized())).expect("reopens");
    assert_eq!(doc.page_count().unwrap(), 3);
    for i in 0..3 {
        assert_eq!(doc.extract_text(i).unwrap(), original.extract_text(i).unwrap());
        assert!(doc.extract_text(i).unwrap().contains(PAGE_TEXT[i]));
    }
    let mut editor = DocumentEditor::from_document(doc).unwrap();
    assert_eq!(editor.title().unwrap().as_deref(), Some("Linearized title"));
}

#[test]
fn test_a_compressed_linearized_save_reads_back() {
    let bytes = save(
        three_pages(),
        SaveOptions {
            linearize: true,
            ..SaveOptions::full_rewrite()
        },
    );
    let front = read_front(&bytes);
    assert_eq!(front.l, bytes.len() as u64);
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    assert!(doc.extract_text(2).unwrap().contains(PAGE_TEXT[2]));
}

#[test]
fn test_an_encrypted_linearized_save_opens_with_its_password() {
    let options = SaveOptions {
        linearize: true,
        ..SaveOptions::with_encryption(
            EncryptionConfig::new("user", "owner").with_algorithm(EncryptionAlgorithm::Aes256),
        )
    };
    let bytes = save(three_pages(), options);
    let front = read_front(&bytes);
    assert_eq!(front.l, bytes.len() as u64);
    assert!(find(&bytes, b"Linearized title", 0).is_none(), "the title is in the clear");
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    assert!(doc.authenticate(b"user").unwrap());
    for (i, text) in PAGE_TEXT.iter().enumerate() {
        assert!(doc.extract_text(i).unwrap().contains(text));
    }
    // AES-256 in a file older than 2.0 is declared as an extension (§7.12),
    // as the classic encrypted save declares it.
    let catalog = doc.catalog().unwrap();
    let adbe = catalog
        .as_dict()
        .unwrap()
        .get("Extensions")
        .and_then(|e| match e {
            Object::Reference(r) => doc.load_object(*r).ok(),
            other => Some(other.clone()),
        });
    let level = adbe.as_ref().and_then(|e| {
        e.as_dict()?
            .get("ADBE")?
            .as_dict()?
            .get("ExtensionLevel")
            .cloned()
    });
    assert_eq!(level, Some(Object::Integer(8)), "no AES-256 extension declaration");
}

#[test]
fn test_a_one_page_document_linearizes() {
    let source = assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_vec(),
        stream_obj("", b"0 0 m 10 10 l S"),
        b"<< /Producer (synthetic) >>".to_vec(),
    ]);
    let bytes = save(source, linearized());
    let front = read_front(&bytes);
    assert_eq!(front.n, 1);
    assert_eq!(front.l, bytes.len() as u64);
    read_main_xref(&bytes, front.prev);
}

#[test]
fn test_a_linearized_incremental_save_is_refused() {
    let mut editor = DocumentEditor::from_bytes(three_pages()).unwrap();
    let err = editor
        .save_to_bytes_with_options(SaveOptions {
            linearize: true,
            ..SaveOptions::incremental()
        })
        .unwrap_err();
    assert!(matches!(err, pdf_oxide::Error::InvalidOperation(_)), "{err:?}");
}

#[test]
fn test_linearized_output_with_object_streams_is_refused() {
    let mut editor = DocumentEditor::from_bytes(three_pages()).unwrap();
    let err = editor
        .save_to_bytes_with_options(SaveOptions {
            linearize: true,
            object_streams: true,
            ..SaveOptions::full_rewrite()
        })
        .unwrap_err();
    assert!(matches!(err, pdf_oxide::Error::Unsupported(_)), "{err:?}");
}

#[test]
fn test_the_default_save_is_not_linearized() {
    let bytes = save(three_pages(), SaveOptions::full_rewrite());
    assert!(find(&bytes, b"/Linearized", 0).is_none());
}

/// The outline hint table (F.4.4, Table F.9) of `bytes`: first object
/// number, location (as if the hint stream were absent), count, length.
fn outline_hints(bytes: &[u8]) -> Option<[u64; 4]> {
    let front = read_front(bytes);
    let doc = PdfDocument::from_bytes(bytes.to_vec()).unwrap();
    let hint_number = *front.first_xref.keys().next_back().unwrap();
    let hint = doc.load_object(ObjectRef::new(hint_number, 0)).unwrap();
    let at = hint.as_dict().unwrap().get("O")?.as_integer().unwrap() as usize;
    let data = hint.decode_stream_data().unwrap();
    let mut b = Bits {
        data: &data[at..],
        bit: 0,
    };
    Some([b.read(32), b.read(32), b.read(32), b.read(32)])
}

#[test]
fn test_the_outline_hint_table_describes_the_outline_where_it_lies() {
    for (mode, in_first_section) in [("", false), ("UseOutlines", true)] {
        let bytes = save(three_pages_with(Some(mode)), linearized());
        let front = read_front(&bytes);
        let [number, location, count, length] =
            outline_hints(&bytes).unwrap_or_else(|| panic!("{mode:?}: no outline hint table"));
        assert_eq!(count, 3, "{mode:?}: the outline root and its two items");
        let real = |p: u64| if p >= front.h.0 { p + front.h.1 } else { p };
        let main = read_main_xref(&bytes, front.prev);
        let table = if in_first_section {
            &front.first_xref
        } else {
            &main
        };
        assert_eq!(table.get(&(number as u32)).copied(), Some(real(location)), "{mode:?}");
        assert_eq!(number_at(&bytes, real(location)) as u64, number);
        let end = real(location) + length;
        assert!(
            String::from_utf8_lossy(&bytes[..end as usize]).ends_with("endobj\n"),
            "{mode:?}: the outline group does not end at an object's end"
        );
        assert_eq!(in_first_section, end <= front.e, "{mode:?}: outline on the wrong side of /E");
        let doc = PdfDocument::from_bytes(bytes.clone()).unwrap();
        let root = doc.load_object(ObjectRef::new(number as u32, 0)).unwrap();
        assert_eq!(
            root.as_dict().unwrap().get("Type"),
            Some(&Object::Name("Outlines".to_string())),
            "{mode:?}: the group starts at the outline root"
        );
    }
    assert!(outline_hints(&save(three_pages(), linearized())).is_none());
}

/// The object count of each page in the page offset hint table (Table F.4
/// item 1), first page first.
fn page_object_counts(bytes: &[u8]) -> Vec<u64> {
    let front = read_front(bytes);
    let doc = PdfDocument::from_bytes(bytes.to_vec()).unwrap();
    let hint_number = *front.first_xref.keys().next_back().unwrap();
    let data = doc
        .load_object(ObjectRef::new(hint_number, 0))
        .unwrap()
        .decode_stream_data()
        .unwrap();
    let mut b = Bits {
        data: &data,
        bit: 0,
    };
    let least = b.read(32);
    b.read(32);
    let bits = b.read(16) as u32;
    // Items 4 to 13 of the header.
    for width in [32, 16, 32, 16, 32, 16, 16, 16, 16, 16] {
        b.read(width);
    }
    b.column(front.n as usize, bits)
        .iter()
        .map(|d| d + least)
        .collect()
}

/// Three pages: the middle one holds a form field's widget, the last a link
/// that the structure tree also names (an object reference, §14.7.4.3).
fn form_and_structure() -> Vec<u8> {
    let content = |ops: &[u8]| stream_obj("", ops);
    assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [9 0 R] >> \
           /StructTreeRoot 11 0 R /MarkInfo << /Marked true >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 /MediaBox [0 0 612 792] >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /Contents 6 0 R >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /Contents 7 0 R /Annots [9 0 R] >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /Contents 8 0 R /Annots [10 0 R] /StructParents 0 >>"
            .to_vec(),
        content(b"0 0 m 100 100 l S"),
        content(b"0 0 m 200 200 l S"),
        content(b"0 0 m 300 300 l S"),
        b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (field) /Rect [72 600 200 620] /P 4 0 R \
           /F 4 >>"
            .to_vec(),
        b"<< /Type /Annot /Subtype /Link /Rect [72 600 200 620] /StructParent 1 \
           /A << /S /URI /URI (https://example.invalid/) >> >>"
            .to_vec(),
        b"<< /Type /StructTreeRoot /K 12 0 R >>".to_vec(),
        b"<< /Type /StructElem /S /Link /P 11 0 R /Pg 5 0 R /K << /Type /OBJR /Obj 10 0 R >> >>"
            .to_vec(),
        b"<< /Producer (synthetic) >>".to_vec(),
    ])
}

fn number_of(doc: &PdfDocument, numbers: impl Iterator<Item = u32>, subtype: &str) -> u32 {
    numbers
        .into_iter()
        .find(|&n| {
            doc.load_object(ObjectRef::new(n, 0))
                .ok()
                .and_then(|o| o.as_dict().and_then(|d| d.get("Subtype")).cloned())
                == Some(Object::Name(subtype.to_string()))
        })
        .unwrap_or_else(|| panic!("no {subtype} object"))
}

#[test]
fn test_a_form_field_is_laid_out_with_the_document_level_objects() {
    let bytes = save(form_and_structure(), linearized());
    let front = read_front(&bytes);
    let doc = PdfDocument::from_bytes(bytes.clone()).unwrap();
    let widget = number_of(&doc, 1..200, "Widget");
    // The interactive form is needed on opening (F.3.5): the field, here
    // also its widget, is indexed by the first-page table, ahead of the
    // hint stream, and not counted with the page that shows it.
    let offset = front.first_xref.get(&widget).copied();
    assert!(offset.is_some_and(|o| o < front.h.0), "the widget is at {offset:?}");
    assert_eq!(page_object_counts(&bytes)[1], 2, "the middle page: its page and contents");
}

#[test]
fn test_an_annotation_the_structure_tree_names_is_not_counted_with_its_page() {
    let bytes = save(form_and_structure(), linearized());
    let front = read_front(&bytes);
    let doc = PdfDocument::from_bytes(bytes.clone()).unwrap();
    let main = read_main_xref(&bytes, front.prev);
    let link = number_of(&doc, main.keys().copied(), "Link");
    let pages = page_refs(&doc);
    // Used by its page and by the structure tree, the link is not the last
    // page's own object, so it lies outside that page's section.
    let counts = page_object_counts(&bytes);
    assert_eq!(counts[2], 2, "the last page: its page and contents");
    let section = u64::from(pages[2].id)..u64::from(pages[2].id) + counts[2];
    assert!(!section.contains(&u64::from(link)), "the link {link} is in {section:?}");
}

#[test]
fn test_an_outline_entry_naming_the_null_object_writes_no_outline_hints() {
    let content = stream_obj("", b"0 0 m 10 10 l S");
    let source = assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R /Outlines 5 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_vec(),
        content,
        b"null".to_vec(),
        b"<< /Producer (synthetic) >>".to_vec(),
    ]);
    let bytes = save(source, linearized());
    assert!(outline_hints(&bytes).is_none(), "a null outline has no hint table");
}
