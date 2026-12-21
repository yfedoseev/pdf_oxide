use super::*;

#[test]
fn test_linearization_params() {
    let params = LinearizationParams::new(5);
    assert_eq!(params.num_pages, 5);
    assert_eq!(params.version, 1.0);
}

#[test]
fn test_linearization_params_to_object() {
    let mut params = LinearizationParams::new(10);
    params.file_length = 50000;
    params.hint_stream = [1024, 512];
    params.first_page_object = 4;
    params.end_of_first_page = 5000;
    params.main_xref_offset = 45000;

    let obj = params.to_object();

    if let Object::Dictionary(dict) = obj {
        assert!(dict.contains_key("Linearized"));
        assert!(dict.contains_key("L"));
        assert!(dict.contains_key("H"));
        assert!(dict.contains_key("O"));
        assert!(dict.contains_key("E"));
        assert!(dict.contains_key("N"));
        assert!(dict.contains_key("T"));
        // P should not be present when first_page_num is 0
        assert!(!dict.contains_key("P"));
    } else {
        panic!("Expected dictionary");
    }
}

#[test]
fn test_bits_needed() {
    assert_eq!(bits_needed(0), 0);
    assert_eq!(bits_needed(1), 1);
    assert_eq!(bits_needed(2), 2);
    assert_eq!(bits_needed(3), 2);
    assert_eq!(bits_needed(4), 3);
    assert_eq!(bits_needed(255), 8);
    assert_eq!(bits_needed(256), 9);
}

#[test]
fn test_delta_encoding() {
    let values = vec![10, 15, 20, 25];
    let (min, bits) = calculate_delta_encoding(&values);
    assert_eq!(min, 10);
    assert_eq!(bits, 4); // max delta is 15, needs 4 bits
}

#[test]
fn test_bit_writer() {
    let mut writer = BitWriter::new();
    writer.write_bits(0b101, 3);
    writer.write_bits(0b1100, 4);
    writer.write_bits(0b1, 1);

    let data = writer.finish();
    assert_eq!(data, vec![0b10111001]);
}

#[test]
fn test_linearization_analyzer() {
    let mut analyzer = LinearizationAnalyzer::new(3, 0);

    // Add some test objects
    let mut first_page_refs = HashSet::new();
    first_page_refs.insert(0);

    analyzer.add_object(ObjectInfo {
        obj_ref: ObjectRef::new(1, 0),
        offset: 100,
        length: 50,
        referenced_by_pages: first_page_refs.clone(),
        is_content_stream: false,
        is_page_object: true,
    });

    let mut shared_refs = HashSet::new();
    shared_refs.insert(0);
    shared_refs.insert(1);

    analyzer.add_object(ObjectInfo {
        obj_ref: ObjectRef::new(2, 0),
        offset: 200,
        length: 100,
        referenced_by_pages: shared_refs,
        is_content_stream: false,
        is_page_object: false,
    });

    analyzer.analyze();

    assert!(analyzer.first_page_objects.contains(&1));
    assert!(analyzer.shared_objects.contains(&2));
}

#[test]
fn test_linearized_builder() {
    let config = LinearizationConfig::default();
    let mut builder = LinearizedPdfBuilder::new(5, config);

    builder.set_first_page_object(4);
    builder.set_file_length(50000);
    builder.set_hint_stream_info(1024, 512);
    builder.set_end_of_first_page(5000);
    builder.set_main_xref_offset(45000);

    let params = builder.params();
    assert_eq!(params.first_page_object, 4);
    assert_eq!(params.file_length, 50000);
}

#[test]
fn test_hint_tables_serialization() {
    let mut tables = HintTables::new();

    tables.page_offset_header.min_object_num = 1;
    tables.page_offset_header.bits_page_length = 8;
    tables.page_offset_header.min_page_length = 1000;

    let bytes = tables.to_bytes();
    assert!(!bytes.is_empty());
}
