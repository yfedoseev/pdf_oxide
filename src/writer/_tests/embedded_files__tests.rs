use super::*;

#[test]
fn test_embedded_file_new() {
    let file = EmbeddedFile::new("test.txt", b"Hello, World!".to_vec());
    assert_eq!(file.name, "test.txt");
    assert_eq!(file.size(), 13);
    assert!(file.description.is_none());
    assert!(file.mime_type.is_none());
}

#[test]
fn test_embedded_file_builder() {
    let file = EmbeddedFile::new("data.csv", b"a,b,c".to_vec())
        .with_description("Test CSV file")
        .with_mime_type("text/csv")
        .with_creation_date("2024-01-15T10:30:00Z")
        .with_af_relationship(AFRelationship::Data);

    assert_eq!(file.description, Some("Test CSV file".to_string()));
    assert_eq!(file.mime_type, Some("text/csv".to_string()));
    assert_eq!(file.af_relationship, Some(AFRelationship::Data));
}

#[test]
fn test_af_relationship_pdf_name() {
    assert_eq!(AFRelationship::Source.pdf_name(), "Source");
    assert_eq!(AFRelationship::Data.pdf_name(), "Data");
    assert_eq!(AFRelationship::Alternative.pdf_name(), "Alternative");
}

#[test]
fn test_embedded_files_builder() {
    let mut builder = EmbeddedFilesBuilder::new();
    assert!(builder.is_empty());

    builder.add_file(EmbeddedFile::new("file1.txt", b"content1".to_vec()));
    builder.add_file(EmbeddedFile::new("file2.txt", b"content2".to_vec()));

    assert_eq!(builder.len(), 2);
    assert!(!builder.is_empty());
}

#[test]
fn test_build_stream_dict() {
    let file = EmbeddedFile::new("test.txt", b"Hello".to_vec()).with_mime_type("text/plain");

    let dict = file.build_stream_dict();

    assert!(dict.contains_key("Type"));
    assert!(dict.contains_key("Subtype"));
    assert!(dict.contains_key("Params"));

    if let Some(Object::Dictionary(params)) = dict.get("Params") {
        assert!(params.contains_key("Size"));
        #[cfg(legacy_crypto)]
        assert!(params.contains_key("CheckSum"));
    } else {
        panic!("Params should be a dictionary");
    }
}

#[test]
fn test_names_array_is_sorted_by_written_key_bytes() {
    // U+FF5E sorts before U+1F600 in UTF-8 (EF.. < F0..) but after it in
    // UTF-16BE (FF 5E > D8 3D), which is how the keys are written.
    let builder = EmbeddedFilesBuilder::new();
    let refs = vec![
        ("\u{FF5E}.txt".to_string(), ObjectRef { id: 10, gen: 0 }),
        ("\u{1F600}.txt".to_string(), ObjectRef { id: 11, gen: 0 }),
        ("plain.txt".to_string(), ObjectRef { id: 12, gen: 0 }),
    ];
    let Object::Array(arr) = builder.build_names_array(&refs) else {
        panic!("the Names entry is an array");
    };
    let keys: Vec<Vec<u8>> = arr
        .iter()
        .step_by(2)
        .map(|k| match k {
            Object::String(b) => b.clone(),
            other => panic!("a name tree key is a string, got {other:?}"),
        })
        .collect();
    assert_eq!(keys.len(), 3);
    assert!(keys.windows(2).all(|w| w[0] <= w[1]), "keys are not in byte order: {keys:?}");
    // Each key still sits next to its own file specification.
    let smile = crate::object::encode_pdf_text_string("\u{1F600}.txt");
    let pos = arr
        .iter()
        .position(|o| matches!(o, Object::String(b) if *b == smile))
        .expect("the key is written");
    assert_eq!(arr[pos + 1], Object::Reference(ObjectRef { id: 11, gen: 0 }));
}

#[test]
fn test_encode_utf16_be() {
    let result = encode_utf16_be("test");
    assert_eq!(&result[0..2], &[0xFE, 0xFF]); // BOM
    assert!(result.len() > 2);
}

#[cfg(legacy_crypto)]
#[test]
fn test_md5_hash() {
    let hash = md5_hash(b"test data");
    assert_eq!(hash.len(), 16);

    // Same input should produce same output
    let hash2 = md5_hash(b"test data");
    assert_eq!(hash, hash2);

    // Different input should produce different output
    let hash3 = md5_hash(b"different data");
    assert_ne!(hash, hash3);
}

/// A date that does not exist is left out, not written in another form.
#[test]
fn test_a_file_keeps_only_dates_that_exist() {
    for (given, written) in [
        ("2024-02-29T10:30:00+02:00", Some("D:20240229103000+02'00'")),
        ("2024-02-29 10:30:00", Some("D:20240229103000")),
        ("2024-02-29 10:30:00.25-0530", Some("D:20240229103000-05'30'")),
        ("2024-02-29T10:30:00+02", Some("D:20240229103000+02'00'")),
        ("2024-02-29 25:30:00", None),
        ("2024-02-29 10:30:00+02é", None),
        ("D:20240229103000Z", Some("D:20240229103000Z")),
        ("20240229", Some("D:20240229")),
        (" D:20240229\n", Some("D:20240229")),
        ("2023-02-29", None),
        ("D:20230229", None),
        ("January 5", None),
    ] {
        let dict = EmbeddedFile::new("a.txt", Vec::new())
            .with_creation_date(given)
            .with_modification_date(given)
            .build_stream_dict();
        let params = dict["Params"].as_dict().unwrap();
        for entry in ["CreationDate", "ModDate"] {
            let date = params.get(entry).and_then(Object::as_string);
            assert_eq!(date, written.map(str::as_bytes), "{given}");
        }
    }
}
