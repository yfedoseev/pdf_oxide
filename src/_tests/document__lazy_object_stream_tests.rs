use super::*;

fn deflated(data: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    encoder.write_all(data).unwrap();
    encoder.finish().unwrap()
}

/// A one-page document whose object stream 7 holds object 10, an array of
/// `count` nulls, and object 11, a short string.
fn document(count: usize) -> Vec<u8> {
    document_with(count, false)
}

/// [`document`], its object stream deflated when `is_deflated`.
fn document_with(count: usize, is_deflated: bool) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = std::collections::BTreeMap::new();
    let mut put = |pdf: &mut Vec<u8>, id: u32, body: &[u8]| {
        offsets.insert(id, pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    put(&mut pdf, 1, b"<< /Type /Catalog /Pages 2 0 R >>");
    put(&mut pdf, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    put(&mut pdf, 3, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>");
    let array = format!("[{}]", "null ".repeat(count));
    let header = format!("10 0 11 {} ", array.len());
    let mut body = [header.as_bytes(), array.as_bytes(), b"(small)"].concat();
    let mut filter = "";
    if is_deflated {
        body = deflated(&body);
        filter = "/Filter /FlateDecode";
    }
    put(
        &mut pdf,
        7,
        &[
            format!(
                "<< /Type /ObjStm /N 2 /First {} {filter} /Length {} >>\nstream\n",
                header.len(),
                body.len()
            )
            .into_bytes(),
            body,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    );
    let xref_offset = pdf.len();
    let mut rows = Vec::new();
    for id in 0..=12u32 {
        let (t, f2, f3): (u8, u64, u16) = match id {
            10 => (2, 7, 0),
            11 => (2, 7, 1),
            12 => (1, xref_offset as u64, 0),
            _ => match offsets.get(&id) {
                Some(&off) => (1, off as u64, 0),
                None => (0, 0, if id == 0 { 65535 } else { 0 }),
            },
        };
        rows.push(t);
        rows.extend_from_slice(&f2.to_be_bytes());
        rows.extend_from_slice(&f3.to_be_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "12 0 obj\n<< /Type /XRef /Size 13 /W [1 8 2] /Root 1 0 R /Length {} >>\nstream\n",
            rows.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&rows);
    pdf.extend_from_slice(
        format!("\nendstream\nendobj\nstartxref\n{xref_offset}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// Loading a short object from a large object stream does not parse the
/// stream's other objects; each still loads as the whole stream gives it.
#[test]
fn test_one_object_of_a_large_object_stream_is_read_alone() {
    let doc = PdfDocument::from_bytes(document(300_000)).unwrap();
    let small = doc.load_object(ObjectRef::new(11, 0)).unwrap();
    assert_eq!(small.as_string().map(|s| s.to_vec()), Some(b"small".to_vec()));
    assert!(
        doc.object_cache
            .lock_or_recover()
            .get(&ObjectRef::new(10, 0))
            .is_none(),
        "the large array was parsed to read the short string"
    );
    let array = doc.load_object(ObjectRef::new(10, 0)).unwrap();
    assert_eq!(array.as_array().map(|a| a.len()), Some(300_000));
}

/// An object of a stream has the generation 0 (§7.5.7); named with another one, it is still
/// read from the stream once.
#[test]
fn test_an_object_of_a_stream_named_with_another_generation_is_read_once() {
    let doc = PdfDocument::from_bytes(document(10)).unwrap();
    let other = ObjectRef::new(11, 1);
    let first = doc.load_object_shared(other).unwrap();
    assert_eq!(*first, Object::String(b"small".to_vec()));
    let again = doc.load_object_shared(other).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &again,
        &doc.load_object_shared(ObjectRef::new(11, 0)).unwrap()
    ));
    assert!(std::sync::Arc::ptr_eq(&again, &doc.load_object_shared(other).unwrap()));
}

/// The same in an encrypted document, whose object streams were parsed whole
/// for each object.
#[cfg(legacy_crypto)]
#[test]
fn test_one_object_of_a_large_stream_is_read_alone_when_encrypted() {
    let doc = PdfDocument::from_bytes(document(300_000)).unwrap();
    let encrypt = HashMap::from([
        ("Filter".to_string(), Object::Name("Standard".into())),
        ("V".to_string(), Object::Integer(4)),
        ("R".to_string(), Object::Integer(4)),
        ("Length".to_string(), Object::Integer(128)),
        ("P".to_string(), Object::Integer(-4)),
        ("O".to_string(), Object::String(vec![0; 32])),
        ("U".to_string(), Object::String(vec![0; 32])),
    ]);
    // This one was left in clear text, which a stream may be (§7.6.5).
    let handler = EncryptionHandler::new(&Object::Dictionary(encrypt), b"id".to_vec()).unwrap();
    *doc.encryption_handler.lock_or_recover() = Some(handler);
    let small = doc.load_object(ObjectRef::new(11, 0)).unwrap();
    assert!(small.as_string().is_some());
    let decoded = doc
        .decoded_object_streams
        .lock_or_recover()
        .get(&7)
        .is_some();
    assert!(decoded, "the decoded stream is not kept for its other objects");
    let array = doc
        .object_cache
        .lock_or_recover()
        .get(&ObjectRef::new(10, 0))
        .is_none();
    assert!(array, "the large array was parsed to read the short string");
}

/// A large object stream that others keep pushing out of the decoded-stream
/// cache is, after a few decodes, parsed whole like a small one, so
/// reading its objects does not inflate it again for each.
#[test]
fn test_a_large_object_stream_decoded_again_and_again_is_parsed_whole() {
    let doc = PdfDocument::from_bytes(document(300_000)).unwrap();
    let load_again = || {
        doc.object_cache.lock_or_recover().clear();
        doc.load_object(ObjectRef::new(11, 0)).unwrap();
        let objects = doc.object_cache.lock_or_recover();
        objects.get(&ObjectRef::new(10, 0)).is_some()
    };
    assert!(!load_again());
    let mut kept = doc.decoded_object_streams.lock_or_recover();
    let of_stream = kept.keys()[0];
    let decoded = kept.get(&of_stream).unwrap().clone();
    drop(kept);

    // Dropped, but with room for it in the cache: it is kept again.
    for _ in 0..=MAX_LAZY_DECODES_PER_STREAM {
        doc.decoded_object_streams.lock_or_recover().clear();
        assert!(!load_again());
    }
    // Others have taken the room.
    let mut kept = doc.decoded_object_streams.lock_or_recover();
    kept.clear();
    for other in (1_000..).take(8) {
        kept.insert(other, decoded.clone());
    }
    drop(kept);
    assert!(load_again(), "the stream was not parsed whole after repeated decodes");
}

/// Reading every object of a large stream of many small objects costs
/// about one parse per object: a member is found through an index built
/// once, not by walking every pair of the stream for each.
#[test]
fn test_every_member_of_a_large_stream_of_many_objects_loads_promptly() {
    const MEMBERS: u32 = 70_000;
    let mut header = String::new();
    let mut objects = String::new();
    for k in 0..MEMBERS {
        header.push_str(&format!("{} {} ", 100 + k, objects.len()));
        objects.push_str("(member string) ");
    }
    let body = [header.as_bytes(), objects.as_bytes()].concat();
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = std::collections::BTreeMap::new();
    let mut put = |pdf: &mut Vec<u8>, id: u32, body: &[u8]| {
        offsets.insert(id, pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    put(&mut pdf, 1, b"<< /Type /Catalog /Pages 2 0 R >>");
    put(&mut pdf, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    put(&mut pdf, 3, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>");
    put(
        &mut pdf,
        7,
        &[
            format!(
                "<< /Type /ObjStm /N {MEMBERS} /First {} /Length {} >>\nstream\n",
                header.len(),
                body.len()
            )
            .into_bytes(),
            body,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    );
    let size = 100 + MEMBERS + 1;
    let xref_id = size - 1;
    let xref_offset = pdf.len();
    let mut rows = Vec::new();
    for id in 0..size {
        let (t, f2, f3): (u8, u64, u16) = if (100..100 + MEMBERS).contains(&id) {
            (2, 7, (id - 100) as u16)
        } else if id == xref_id {
            (1, xref_offset as u64, 0)
        } else {
            match offsets.get(&id) {
                Some(&off) => (1, off as u64, 0),
                None => (0, 0, if id == 0 { 65535 } else { 0 }),
            }
        };
        rows.push(t);
        rows.extend_from_slice(&f2.to_be_bytes());
        rows.extend_from_slice(&f3.to_be_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "{xref_id} 0 obj\n<< /Type /XRef /Size {size} /W [1 8 2] /Root 1 0 R /Length {} >>\nstream\n",
            rows.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&rows);
    pdf.extend_from_slice(
        format!("\nendstream\nendobj\nstartxref\n{xref_offset}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let start = crate::test_clock::thread_cpu();
    for k in (0..MEMBERS).step_by(7) {
        let obj = doc.load_object(ObjectRef::new(100 + k, 0)).unwrap();
        assert!(obj.as_string().is_some(), "member {k}");
    }
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(start) < std::time::Duration::from_secs(60),
        "loading the members took {:?}",
        crate::test_clock::thread_cpu().saturating_sub(start)
    );
}

/// A small object stream is still parsed whole and its objects cached.
#[test]
fn test_a_small_object_stream_is_parsed_whole() {
    let doc = PdfDocument::from_bytes(document(10)).unwrap();
    doc.load_object(ObjectRef::new(11, 0)).unwrap();
    assert!(doc
        .object_cache
        .lock_or_recover()
        .get(&ObjectRef::new(10, 0))
        .is_some());
}

/// Comments that read like the header of an object stream make the search for
/// object streams read one stream from each of them. What it decodes is
/// bounded as a whole, and said.
#[test]
fn test_the_search_for_object_streams_stops_at_a_bound() {
    let member = [b"7 0 (".as_slice(), &vec![b'a'; 16 << 20], b")"].concat();
    let data = deflated(&member);
    // What is decoded counts also when no object can be read from it.
    for (lines, first, is_cut) in [(3, 4, false), (60, 4, true), (60, 99_999_999, true)] {
        let mut pdf = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
            2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n6 0 obj\n"
            .to_vec();
        pdf.extend_from_slice("% /Type /ObjStm 6 0 obj\n".repeat(lines).as_bytes());
        pdf.extend_from_slice(
            format!(
                "<< /Type /ObjStm /N 1 /First {first} /Filter /FlateDecode /Length {} >>\nstream\n",
                data.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&data);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
        pdf.extend_from_slice(b"trailer\n<< /Size 8 /Root 1 0 R >>\n%%EOF");
        let most = 16 * pdf.len() as u64 + (256 << 20);
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        doc.recover_from_object_streams();
        let said: Vec<String> = doc
            .structured_warnings()
            .into_iter()
            .map(|warning| warning.message)
            .filter(|message| message.starts_with("the search"))
            .collect();
        let expected = format!(
            "the search for object streams stopped after reading {most} bytes; objects only a \
             later stream holds are missing"
        );
        assert_eq!(said, if is_cut { vec![expected] } else { Vec::new() });
        let text = doc.load_object(ObjectRef::new(7, 0)).unwrap();
        assert_eq!(text.as_string().map(<[u8]>::len), (first == 4).then_some(16 << 20));
    }
}

/// What the large object streams of a document cost is counted, a stream that
/// fails included, and bounded; a small one costs nothing.
#[test]
fn test_large_object_streams_are_not_decoded_without_end() {
    let cost = |doc: &PdfDocument| doc.large_object_stream_bytes.load(Ordering::Relaxed);
    let small = PdfDocument::from_bytes(document_with(1_000, true)).unwrap();
    small.load_object(ObjectRef::new(11, 0)).unwrap();
    assert_eq!(cost(&small), 0);

    let pdf = document_with(300_000, true);
    let most = 16 * pdf.len() as u64 + (4 << 30);
    let large = PdfDocument::from_bytes(pdf).unwrap();
    large.load_object(ObjectRef::new(11, 0)).unwrap();
    assert_eq!(cost(&large), 1_500_000 + 2 + 7 + "10 0 11 1500002 ".len() as u64);

    large
        .large_object_stream_bytes
        .store(most + 1, Ordering::Relaxed);
    // What is kept decoded is still read from.
    assert!(large.load_object(ObjectRef::new(10, 0)).is_ok());
    large.decoded_object_streams.lock_or_recover().clear();
    large.object_cache.lock_or_recover().clear();
    let message = format!(
        "the large object streams were decoded again and again, over {most} bytes in all; \
         objects still to be read from one are missing"
    );
    let refused = large.load_object(ObjectRef::new(11, 0)).unwrap_err();
    assert_eq!(refused.to_string(), format!("Invalid PDF: {message}"));
    let said: Vec<String> = large
        .structured_warnings()
        .into_iter()
        .map(|warning| warning.message)
        .collect();
    assert_eq!(said, [message]);
}

/// A document that is read for long gets back what each operation may decode, and no more.
#[test]
fn test_an_operation_gives_back_a_part_of_what_large_object_streams_cost() {
    let doc = PdfDocument::from_bytes(document_with(1_000, true)).unwrap();
    let cost = &doc.large_object_stream_bytes;
    cost.store((1 << 30) + 5, Ordering::Relaxed);
    {
        let _outer = doc.sink_scope();
        assert_eq!(cost.load(Ordering::Relaxed), (768 << 20) + 5);
        let _within = doc.sink_scope();
        assert_eq!(cost.load(Ordering::Relaxed), (768 << 20) + 5, "the same operation");
    }
    doc.load_object(ObjectRef::new(11, 0)).unwrap();
    assert_eq!(cost.load(Ordering::Relaxed), (768 << 20) + 5, "the load of an object");
    cost.store(5, Ordering::Relaxed);
    let _next = doc.sink_scope();
    assert_eq!(cost.load(Ordering::Relaxed), 0);
}

/// A document whose object streams 7 and 8 hold objects 10 and 11, and whose table places
/// objects 20 and up in them too, which they do not hold. The filter of each stream takes
/// parameters from `count` of those, in the stream that `places` gives for it.
fn document_of_absent_parameters(count: u32, places: [u32; 2]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut rows = Vec::new();
    let mut row = |of: u8, at: u64, last: u16| {
        rows.push(of);
        rows.extend_from_slice(&at.to_be_bytes());
        rows.extend_from_slice(&last.to_be_bytes());
    };
    let first_of = |stream: u32| 20 + (stream - 7) * 20;
    row(0, 0, 65535);
    for id in 1..60_u32 {
        let body = match id {
            1 => "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
            2 => "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
            3 => "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_owned(),
            7 | 8 => {
                let first = first_of(places[id as usize - 7]);
                let parameters: String = crate::object::FILTER_PARAMETERS
                    .iter()
                    .zip(first..first + count)
                    .map(|(key, at)| format!("/{key} {at} 0 R "))
                    .collect();
                let data = format!("{} 0 (held)", id + 3);
                format!(
                    "<< /Type /ObjStm /N 1 /First 5 /DecodeParms << {parameters} >> \
                     /Length {} >>\nstream\n{data}\nendstream",
                    data.len()
                )
            },
            10 | 20..40 => {
                row(2, 7, 0);
                continue;
            },
            11 | 40..60 => {
                row(2, 8, 0);
                continue;
            },
            _ => {
                row(0, 0, 0);
                continue;
            },
        };
        row(1, pdf.len() as u64, 0);
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let at = pdf.len();
    row(1, at as u64, 0);
    pdf.extend_from_slice(
        format!(
            "60 0 obj\n<< /Type /XRef /Size 61 /W [1 8 2] /Root 1 0 R /Length {} >>\nstream\n",
            rows.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&rows);
    pdf.extend_from_slice(format!("\nendstream\nendobj\nstartxref\n{at}\n%%EOF\n").as_bytes());
    pdf
}

/// What the filter of an object stream refers to is not read from that very stream: each of
/// the references had the stream decoded again, and that had all the others read.
#[test]
fn test_parameters_of_an_object_stream_do_not_have_it_decoded_again() {
    for places in [[7, 8], [8, 7]] {
        for count in [3, 6, 16] {
            let pdf = document_of_absent_parameters(count, places);
            let doc = PdfDocument::from_bytes(pdf).unwrap();
            let before = crate::work::count(crate::work::Work::ObjectLineBuffers);
            let held = [10, 11].map(|id| doc.load_object(ObjectRef::new(id, 0)).unwrap());
            let read = crate::work::count(crate::work::Work::ObjectLineBuffers) - before;
            assert_eq!(held, [(); 2].map(|()| Object::String(b"held".to_vec())), "{places:?}");
            // The lines of each stream, up to its data and after it. A stream is read once
            // for each object that another's filter names and it does not hold; the sixteenth
            // key is that of a stream, which is not read for this.
            let streams = if places == [7, 8] {
                2
            } else {
                count.min(15) as usize + 1
            };
            assert_eq!(read, 2 * streams, "{places:?}, {count} parameters");
        }
    }
}

/// An object that its object stream does not hold is null, and the next load of it does not
/// decode the stream again.
#[test]
fn test_an_object_that_its_stream_does_not_hold_is_looked_for_once() {
    let doc = PdfDocument::from_bytes(document_of_absent_parameters(0, [7, 8])).unwrap();
    assert_eq!(doc.load_object(ObjectRef::new(20, 0)).unwrap(), Object::Null);
    let before = crate::work::count(crate::work::Work::ObjectLineBuffers);
    for generation in [0, 1, 7] {
        let absent = ObjectRef::new(20, generation);
        assert_eq!(doc.load_object(absent).unwrap(), Object::Null);
    }
    assert_eq!(crate::work::count(crate::work::Work::ObjectLineBuffers), before);
}

/// The filter of an object stream may be an object of its own.
#[test]
fn test_the_filter_of_an_object_stream_is_read_from_its_own_object() {
    let pdf = document_with(3, true);
    let replace = |pdf: &[u8], from: &[u8], to: &[u8]| {
        let at = pdf.windows(from.len()).position(|w| w == from).unwrap();
        let mut replaced = pdf.to_vec();
        replaced[at..at + from.len()].fill(b' ');
        replaced[at..at + to.len()].copy_from_slice(to);
        replaced
    };
    // The page is replaced by the name of the filter; both keep their offsets.
    let pdf = replace(&pdf, b"/Filter /FlateDecode", b"/Filter 3 0 R");
    let page = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>";
    let pdf = replace(&pdf, page, b"/FlateDecode");
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let held = doc.load_object(ObjectRef::new(11, 0)).unwrap();
    assert_eq!(held, Object::String(b"small".to_vec()));
}

/// A file whose table lists objects 1 to 30: object streams hold `streams`, each with its
/// entries, its number, and the one object it holds; `plain` are objects of their own.
fn document_of_streams(streams: &[(u32, &str, u32, &str)], plain: &[(u32, &str)]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let last = streams.iter().map(|stream| stream.2);
    let last = last.chain(plain.iter().map(|object| object.0)).max();
    let table_id = last.unwrap_or(0).max(29) as usize + 1;
    let mut rows = vec![(0u8, 0u64, 0u16); table_id + 1];
    let pages = [
        (1, "<< /Type /Catalog /Pages 2 0 R >>"),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>"),
    ];
    for &(id, body) in pages.iter().chain(plain) {
        rows[id as usize] = (1, pdf.len() as u64, 0);
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    for &(id, entries, held, object) in streams {
        rows[id as usize] = (1, pdf.len() as u64, 0);
        rows[held as usize] = (2, u64::from(id), 0);
        let header = format!("{held} 0 ");
        let data = deflated(format!("{header}{object}").as_bytes());
        let first = header.len();
        pdf.extend_from_slice(
            format!(
                "{id} 0 obj\n<< /Type /ObjStm /N 1 /First {first} {entries} /Length {} >>\n\
                 stream\n",
                data.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&data);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
    }
    let at = pdf.len();
    rows[table_id] = (1, at as u64, 0);
    let table: Vec<u8> = rows
        .iter()
        .flat_map(|(of, at, last)| {
            [&[*of][..], &at.to_be_bytes()[..], &last.to_be_bytes()[..]].concat()
        })
        .collect();
    pdf.extend_from_slice(
        format!(
            "{table_id} 0 obj\n<< /Type /XRef /Size {} /W [1 8 2] /Root 1 0 R /Length {} >>\nstream\n",
            table_id + 1,
            table.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&table);
    pdf.extend_from_slice(format!("\nendstream\nendobj\nstartxref\n{at}\n%%EOF\n").as_bytes());
    pdf
}

/// The parameters of an object stream's filter may be an object that the file does not have,
/// which is null, one of its own, or one in another object stream.
#[test]
fn test_an_object_stream_is_read_wherever_its_parameters_are() {
    let parameters = "/Filter /FlateDecode /DecodeParms 20 0 R";
    let held = (7, parameters, 10, "(held)");
    let none = "<< /Predictor 1 >>";
    let other = (8, "/Filter /FlateDecode", 20, none);
    let absent = document_of_streams(&[held], &[]);
    let own = document_of_streams(&[held], &[(20, none)]);
    let in_another = document_of_streams(&[held, other], &[]);
    for (pdf, place) in [(absent, "absent"), (own, "own"), (in_another, "in another")] {
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let read = doc.load_object(ObjectRef::new(10, 0));
        assert!(matches!(&read, Ok(Object::String(s)) if s == b"held"), "{place}: {read:?}");
    }
}

/// Parameters that several object streams name are read from the file once.
#[test]
fn test_parameters_that_object_streams_share_are_read_once() {
    let parameters = crate::object::FILTER_PARAMETERS
        .iter()
        .map(|key| format!("/{key} 21 0 R "))
        .collect::<String>();
    let parameters = format!("<< {parameters} >>");
    let shared = "/Filter /FlateDecode /DecodeParms 20 0 R";
    let streams = [
        (7, shared, 10, "(first)"),
        (8, shared, 11, "(second)"),
        (9, shared, 12, "(third)"),
    ];
    let plain = [(20, parameters.as_str()), (21, "1")];
    let doc = PdfDocument::from_bytes(document_of_streams(&streams, &plain)).unwrap();
    let before = crate::work::count(crate::work::Work::ObjectLineBuffers);
    let held = [10, 11, 12].map(|id| doc.load_object(ObjectRef::new(id, 0)).unwrap());
    let read = crate::work::count(crate::work::Work::ObjectLineBuffers) - before;
    let texts = [&b"first"[..], b"second", b"third"];
    assert_eq!(held, texts.map(|text| Object::String(text.to_vec())));
    // Three streams, two line buffers for each, and the two objects.
    assert_eq!(read, 3 * 2 + 2);
}

/// A damaged file is searched for object streams while the filter of one is read, and that
/// search reads the filters of the others.
#[test]
fn test_a_search_begun_for_a_filter_finds_what_other_streams_hold() {
    let streams = [
        (7, "/Filter /FlateDecode /DecodeParms 20 0 R", 10, "(held)"),
        (8, "/Filter 21 0 R", 11, "(found)"),
    ];
    let pdf = document_of_streams(&streams, &[(21, "/FlateDecode")]);
    // The table does not say where object 11 is.
    let row = [&[2u8][..], &8u64.to_be_bytes(), &[0, 0]].concat();
    let at = pdf.windows(row.len()).rposition(|w| w == row).unwrap();
    let mut pdf = pdf;
    pdf[at..at + row.len()].fill(0);
    for order in [[10, 11], [11, 10]] {
        let doc = PdfDocument::from_bytes(pdf.clone()).unwrap();
        let mut read = order.map(|id| (id, doc.load_object(ObjectRef::new(id, 0)).unwrap()));
        read.sort_by_key(|(id, _)| *id);
        let strings = [(10, &b"held"[..]), (11, b"found")];
        assert_eq!(read, strings.map(|(id, text)| (id, Object::String(text.to_vec()))));
    }
}

/// What the filter of one object stream names may be in another whose filter names an object
/// too. Each object is read, whichever is asked for first.
#[test]
fn test_an_object_stream_that_another_leads_to_is_read_as_well() {
    let parameters = "/Filter /FlateDecode /DecodeParms 20 0 R";
    let none = "<< /Predictor 1 >>";
    for entries in ["/Filter /FlateDecode /DecodeParms 21 0 R", "/Filter 22 0 R"] {
        let streams = [(7, parameters, 10, "(held)"), (8, entries, 20, none)];
        let plain = [(21, none), (22, "/FlateDecode")];
        let pdf = document_of_streams(&streams, &plain);
        for order in [[10, 20], [20, 10]] {
            let doc = PdfDocument::from_bytes(pdf.clone()).unwrap();
            let mut read = order.map(|id| (id, doc.load_object(ObjectRef::new(id, 0)).unwrap()));
            read.sort_by_key(|(id, _)| *id);
            let predictor = ("Predictor".to_string(), Object::Integer(1));
            let parameters = Object::Dictionary([predictor].into_iter().collect());
            let held = Object::String(b"held".to_vec());
            assert_eq!(read, [(10, held), (20, parameters)], "{entries} {order:?}");
        }
    }
}

/// An object that no filter can take is read once for all the streams that name it.
#[test]
fn test_a_stream_named_as_a_parameter_is_read_once() {
    let parameters = crate::object::FILTER_PARAMETERS
        .iter()
        .map(|key| format!("/{key} 21 0 R "))
        .collect::<String>();
    let parameters = format!("<< {parameters} >>");
    let shared = "/DecodeParms 20 0 R";
    let held = [(7, shared, 10, "(a)"), (8, shared, 11, "(b)")];
    let stream = "<< /Length 1 >>\nstream\nx\nendstream";
    let plain = [(20, parameters.as_str()), (21, stream)];
    let doc = PdfDocument::from_bytes(document_of_streams(&held, &plain)).unwrap();
    let before = crate::work::count(crate::work::Work::ObjectLineBuffers);
    for id in [10, 11] {
        // The data is deflated and no filter says so.
        assert!(!matches!(doc.load_object(ObjectRef::new(id, 0)), Ok(Object::String(_))));
    }
    let read = crate::work::count(crate::work::Work::ObjectLineBuffers) - before;
    // Two line buffers for each of three streams, and the parameters.
    assert_eq!(read, 3 * 2 + 1);
}

/// An object that is asked for again while it is read is not one that no filter can take.
#[test]
fn test_parameters_asked_for_while_they_are_read_are_read_later() {
    let shared = "/Filter /FlateDecode /DecodeParms 20 0 R";
    let held = [(7, shared, 10, "(a)"), (8, shared, 11, "(b)")];
    let pdf = document_of_streams(&held, &[(20, "<< /Predictor 1 >>")]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let parameters = ObjectRef::new(20, 0);
    RESOLVING_STACK.with_borrow_mut(|stack| stack.insert(parameters));
    assert!(doc.load_for_a_filter(parameters).is_none());
    RESOLVING_STACK.with_borrow_mut(|stack| stack.remove(&parameters));
    for (id, text) in [(10, "a"), (11, "b")] {
        let read = doc.load_object(ObjectRef::new(id, 0)).unwrap();
        assert_eq!(read, Object::String(text.as_bytes().to_vec()));
    }
}

/// Object streams of which each has its parameters in the next are read, or refused where
/// they go too deep, without an end of the stack.
#[test]
fn test_a_long_chain_of_object_streams_does_not_exhaust_the_stack() {
    let chain = std::thread::Builder::new().stack_size(2 << 20).spawn(|| {
        let entries: Vec<String> = (0..120)
            .map(|i| format!("/Filter /FlateDecode /DecodeParms {} 0 R", 151 + i))
            .collect();
        let streams: Vec<(u32, &str, u32, &str)> = (0..120)
            .map(|i| (30 + i, entries[i as usize].as_str(), 150 + i, "<< /Predictor 1 >>"))
            .collect();
        let doc =
            PdfDocument::from_bytes(document_of_streams(&streams, &[(270, "<< >>")])).unwrap();
        let first = doc.load_object(ObjectRef::new(150, 0)).is_ok();
        let last = doc.load_object(ObjectRef::new(269, 0)).is_ok();
        (first, last)
    });
    assert_eq!(chain.unwrap().join().unwrap(), (false, true));
}
