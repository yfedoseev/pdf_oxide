//! Saving with `SaveOptions::object_streams` packs the objects that are not
//! streams into compressed object streams, indexed by a cross-reference
//! stream (ISO 32000-1 §7.5.7, §7.5.8). The file must read back object for
//! object and page for page, be smaller on a document of many small
//! objects, keep working encrypted (an object inside an object stream is not
//! encrypted on its own, the stream is: §7.6.2) and as an incremental
//! update, and the default save must stay the classic table.

use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::{DocumentBuilder, PageSize};
use pdf_oxide::PdfDocument;

const PAGE_ONE: &str = "First page words";
const PAGE_TWO: &str = "Second page words";
const TITLE: &str = "Packed title marker";
const NOTES: usize = 150;

fn stream_obj(dict: &str, body: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes(),
        body.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

/// A classic-table file of `version` from `objects`, numbered from 1, with
/// object 1 the catalog and the last object the information dictionary.
fn assemble(version: &str, objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = format!("%PDF-{version}\n").into_bytes();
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

/// Two pages of text; the first carries many small text annotations, each
/// an object of its own, as a form or a reviewed document does.
fn many_small_objects(version: &str) -> Vec<u8> {
    let first_note = 8;
    let notes: Vec<String> = (0..NOTES)
        .map(|i| format!("{} 0 R", first_note + i))
        .collect();
    let mut objects = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 7 0 R >> >> /Annots [{}] >>",
            notes.join(" ")
        )
        .into_bytes(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
           /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_vec(),
        stream_obj("", format!("BT /F1 12 Tf 72 700 Td ({PAGE_ONE}) Tj ET").as_bytes()),
        stream_obj("", format!("BT /F1 12 Tf 72 700 Td ({PAGE_TWO}) Tj ET").as_bytes()),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    for i in 0..NOTES {
        let y = 20 + (i % 60) * 12;
        objects.push(
            format!(
                "<< /Type /Annot /Subtype /Text /Rect [10 {y} 30 {}] /Contents (Note {i}) \
                 /P 3 0 R /Open false /Name /Comment >>",
                y + 10
            )
            .into_bytes(),
        );
    }
    objects.push(format!("<< /Title ({TITLE}) /Producer (synthetic) >>").into_bytes());
    assemble(version, &objects)
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

fn packed() -> SaveOptions {
    SaveOptions {
        object_streams: true,
        ..SaveOptions::full_rewrite()
    }
}

fn page_texts(doc: &PdfDocument) -> Vec<String> {
    (0..doc.page_count().expect("page count"))
        .map(|i| doc.extract_text(i).expect("page text"))
        .collect()
}

fn saved(source: Vec<u8>, options: SaveOptions) -> Vec<u8> {
    DocumentEditor::from_bytes(source)
        .expect("editor opens")
        .save_to_bytes_with_options(options)
        .expect("save")
}

#[test]
fn test_a_save_with_object_streams_packs_objects_behind_a_cross_reference_stream() {
    let bytes = saved(many_small_objects("1.7"), packed());
    assert!(contains(&bytes, "/Type /ObjStm"), "no object stream was written");
    assert!(contains(&bytes, "/Type /XRef"), "no cross-reference stream was written");
    assert!(!contains(&bytes, "\nxref\n"), "a classic table was written as well");
    assert!(!contains(&bytes, "\ntrailer"), "a classic trailer was written as well");
    // The annotations' text is inside a deflated object stream now.
    assert!(
        !contains(&bytes, "(Note 7)"),
        "an annotation was left outside the object streams"
    );
}

#[test]
fn test_every_object_and_page_reads_back_the_same_from_object_streams() {
    let source = many_small_objects("1.7");
    let classic = PdfDocument::from_bytes(saved(source.clone(), SaveOptions::full_rewrite()))
        .expect("classic save opens");
    let packed = PdfDocument::from_bytes(saved(source, packed())).expect("packed save opens");

    let mut compared = 0;
    for id in classic.all_object_ids() {
        if id == 0 {
            continue;
        }
        let r = ObjectRef::new(id, 0);
        let expected = classic.load_object(r).expect("classic object");
        let got = packed
            .load_object(r)
            .unwrap_or_else(|e| panic!("object {id}: {e}"));
        assert_eq!(got, expected, "object {id} changed");
        compared += 1;
    }
    assert!(compared > NOTES, "only {compared} objects compared");
    assert_eq!(page_texts(&packed), page_texts(&classic));
    assert!(page_texts(&packed)[1].contains(PAGE_TWO));
    assert_eq!(
        packed.trailer().as_dict().and_then(|t| t.get("Root")),
        classic.trailer().as_dict().and_then(|t| t.get("Root"))
    );
}

#[test]
fn test_object_streams_make_a_file_of_many_small_objects_smaller() {
    let source = many_small_objects("1.7");
    let classic = saved(source.clone(), SaveOptions::full_rewrite());
    let packed = saved(source, packed());
    assert!(
        packed.len() * 2 < classic.len(),
        "packed {} bytes against classic {} bytes",
        packed.len(),
        classic.len()
    );
}

#[test]
fn test_object_streams_raise_an_older_header_to_one_point_five() {
    let bytes = saved(many_small_objects("1.4"), packed());
    assert!(bytes.starts_with(b"%PDF-1.5\n"), "{:?}", String::from_utf8_lossy(&bytes[..9]));
    let newer = saved(many_small_objects("1.7"), packed());
    assert!(newer.starts_with(b"%PDF-1.7\n"));
}

#[test]
fn test_the_default_save_writes_a_classic_cross_reference_table() {
    let bytes = saved(many_small_objects("1.7"), SaveOptions::full_rewrite());
    assert!(!contains(&bytes, "/ObjStm"));
    assert!(!contains(&bytes, "/Type /XRef"));
    assert!(contains(&bytes, "\nxref\n0 "));
    assert!(contains(&bytes, "\ntrailer\n"));
    assert!(!SaveOptions::default().object_streams);
    assert!(!SaveOptions::full_rewrite().object_streams);
    assert!(!SaveOptions::incremental().object_streams);
}

#[test]
fn test_an_encrypted_save_with_object_streams_opens_with_its_password() {
    // The FIPS provider refuses the MD5-derived keys of RC4 and AES-128.
    #[cfg(not(feature = "fips"))]
    let algorithms = [
        EncryptionAlgorithm::Rc4_128,
        EncryptionAlgorithm::Aes128,
        EncryptionAlgorithm::Aes256,
    ];
    #[cfg(feature = "fips")]
    let algorithms = [EncryptionAlgorithm::Aes256];
    for algorithm in algorithms {
        let source = many_small_objects("1.7");
        let plain_texts =
            page_texts(&PdfDocument::from_bytes(source.clone()).expect("source opens"));
        let options = SaveOptions {
            object_streams: true,
            ..SaveOptions::with_encryption(
                EncryptionConfig::new("user", "owner").with_algorithm(algorithm),
            )
        };
        let bytes = saved(source, options);
        assert!(contains(&bytes, "/ObjStm"), "{algorithm:?}: no object stream");
        assert!(contains(&bytes, "/Encrypt"), "{algorithm:?}: no /Encrypt");
        assert!(!contains(&bytes, TITLE), "{algorithm:?}: the title is in the clear");

        let doc = PdfDocument::from_bytes(bytes).expect("opens");
        assert!(doc.authenticate(b"user").expect("authenticate"), "{algorithm:?}");
        assert_eq!(page_texts(&doc), plain_texts, "{algorithm:?}");
        let info = doc
            .trailer()
            .as_dict()
            .and_then(|t| t.get("Info"))
            .and_then(|i| i.as_reference())
            .expect("info");
        let title = doc.load_object(info).expect("info dict");
        assert_eq!(
            title.as_dict().and_then(|d| d.get("Title")),
            Some(&Object::String(TITLE.as_bytes().to_vec())),
            "{algorithm:?}"
        );
    }
}

fn update_section(source: &[u8], bytes: &[u8]) -> Vec<u8> {
    assert!(bytes.starts_with(source), "the update rewrote the source's bytes");
    bytes[source.len()..].to_vec()
}

#[test]
fn test_an_incremental_update_with_object_streams_appends_a_packed_section() {
    let source = many_small_objects("1.7");
    let mut editor = DocumentEditor::from_bytes(source.clone()).expect("editor");
    editor.set_title("Changed title");
    let bytes = editor
        .save_to_bytes_with_options(SaveOptions {
            object_streams: true,
            ..SaveOptions::incremental()
        })
        .expect("incremental save");
    let update = update_section(&source, &bytes);
    assert!(contains(&update, "/Type /ObjStm"), "{}", String::from_utf8_lossy(&update));
    assert!(contains(&update, "/Type /XRef"));
    assert!(contains(&update, "/Prev "));
    assert!(!contains(&update, "\nxref\n"));

    let doc = PdfDocument::from_bytes(bytes).expect("updated file opens");
    assert_eq!(page_texts(&doc), page_texts(&PdfDocument::from_bytes(source).unwrap()));
    let mut reopened = DocumentEditor::from_document(doc).expect("editor");
    assert_eq!(reopened.title().expect("title").as_deref(), Some("Changed title"));
}

#[test]
fn test_an_incremental_update_with_object_streams_declares_its_version_in_the_catalog() {
    let source = many_small_objects("1.4");
    let mut editor = DocumentEditor::from_bytes(source.clone()).expect("editor");
    editor.set_title("Changed title");
    let bytes = editor
        .save_to_bytes_with_options(SaveOptions {
            object_streams: true,
            ..SaveOptions::incremental()
        })
        .expect("incremental save");
    assert!(bytes.starts_with(b"%PDF-1.4\n"), "the header is the source's");
    let doc = PdfDocument::from_bytes(bytes).expect("opens");
    let catalog = doc.catalog().expect("catalog");
    assert_eq!(
        catalog.as_dict().and_then(|d| d.get("Version")),
        Some(&Object::Name("1.5".to_string()))
    );
}

#[test]
fn test_an_incremental_update_with_object_streams_of_an_encrypted_file_keeps_its_key() {
    let encrypted = saved(
        many_small_objects("1.7"),
        SaveOptions::with_encryption(
            EncryptionConfig::new("user", "owner").with_algorithm(EncryptionAlgorithm::Aes256),
        ),
    );
    let doc = PdfDocument::from_bytes(encrypted.clone()).expect("opens");
    assert!(doc.authenticate(b"user").unwrap());
    let mut editor = DocumentEditor::from_document(doc).expect("editor");
    editor.set_title("Second secret title");
    let bytes = editor
        .save_to_bytes_with_options(SaveOptions {
            object_streams: true,
            ..SaveOptions::incremental()
        })
        .expect("incremental save");
    let update = update_section(&encrypted, &bytes);
    assert!(contains(&update, "/ObjStm"));
    assert!(!contains(&update, "Second secret title"), "the new title is in the clear");

    let doc = PdfDocument::from_bytes(bytes).expect("opens");
    assert!(doc.authenticate(b"user").unwrap());
    assert!(page_texts(&doc)[0].contains(PAGE_ONE));
    let mut reopened = DocumentEditor::from_document(doc).expect("editor");
    assert_eq!(reopened.title().unwrap().as_deref(), Some("Second secret title"));
}

#[test]
fn test_a_save_to_a_file_with_object_streams_matches_the_bytes_save() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("packed.pdf");
    let source = many_small_objects("1.7");
    DocumentEditor::from_bytes(source.clone())
        .unwrap()
        .save_with_options(&path, packed())
        .expect("save to file");
    assert_eq!(std::fs::read(&path).unwrap(), saved(source, packed()));
}

#[test]
fn test_document_builder_writes_object_streams_when_asked() {
    let build = |on: bool| {
        let mut builder = DocumentBuilder::new().object_streams(on);
        builder
            .page(PageSize::Letter)
            .at(72.0, 700.0)
            .text(PAGE_ONE)
            .done();
        builder.build().expect("build")
    };
    let packed = build(true);
    assert!(contains(&packed, "/Type /ObjStm"));
    assert!(contains(&packed, "/Type /XRef"));
    let doc = PdfDocument::from_bytes(packed).expect("opens");
    assert!(doc.extract_text(0).unwrap().contains(PAGE_ONE));
    assert!(!contains(&build(false), "/ObjStm"));
}

/// The catalog's AES-256 extension declaration (§7.12), as the classic
/// encrypted save writes it to a file older than 2.0.
fn declares_aes256_extension(bytes: Vec<u8>) -> bool {
    let doc = PdfDocument::from_bytes(bytes).expect("opens");
    assert!(doc.authenticate(b"user").expect("authenticate"));
    let catalog = doc.catalog().expect("catalog");
    let extensions = catalog.as_dict().and_then(|d| d.get("Extensions")).cloned();
    let extensions = match extensions {
        Some(Object::Reference(r)) => doc.load_object(r).ok(),
        other => other,
    };
    extensions
        .as_ref()
        .and_then(|e| e.as_dict())
        .and_then(|e| e.get("ADBE"))
        .and_then(|a| a.as_dict())
        .and_then(|a| a.get("ExtensionLevel"))
        == Some(&Object::Integer(8))
}

#[test]
fn test_an_aes256_save_with_object_streams_declares_the_extension_level() {
    let encryption = || {
        SaveOptions::with_encryption(
            EncryptionConfig::new("user", "owner").with_algorithm(EncryptionAlgorithm::Aes256),
        )
    };
    assert!(declares_aes256_extension(saved(many_small_objects("1.7"), encryption())));
    let options = SaveOptions {
        object_streams: true,
        ..encryption()
    };
    assert!(declares_aes256_extension(saved(many_small_objects("1.7"), options)));
}
