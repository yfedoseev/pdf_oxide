use super::*;

#[test]
fn test_empty_and_null_options_are_the_defaults() {
    assert_eq!(ConversionOptions::from_json("").unwrap(), ConversionOptions::default());
    assert_eq!(ConversionOptions::from_json("null").unwrap(), ConversionOptions::default());
    assert_eq!(ConversionOptions::from_json("{}").unwrap(), ConversionOptions::default());
}

#[test]
fn test_every_key_sets_its_option() {
    let o = ConversionOptions::from_json(
        r#"{"preserve_layout": true, "detect_headings": false, "extract_tables": false,
                "table_mode": "ruled-only", "include_images": true,
                "image_output_dir": "out", "embed_images": false,
                "include_form_fields": false, "include_artifacts": false,
                "strip_running_headers_footers": true, "expand_ligatures": true,
                "max_image_pixels": 10, "reading_order": "column_aware"}"#,
    )
    .unwrap();
    assert!(o.preserve_layout && !o.detect_headings && !o.extract_tables);
    assert_eq!(o.table_mode, TableMode::RuledOnly);
    assert!(o.include_images && !o.embed_images);
    assert_eq!(o.image_output_dir.as_deref(), Some("out"));
    assert!(!o.include_form_fields && !o.include_artifacts);
    assert!(o.strip_running_headers_footers && o.expand_ligatures);
    assert_eq!(o.max_image_pixels, Some(10));
    assert_eq!(o.reading_order_mode, ReadingOrderMode::ColumnAware);
}

#[test]
fn test_an_unknown_key_or_a_wrong_type_is_refused() {
    for bad in [
        r#"{"include_artefacts": false}"#,
        r#"{"preserve_layout": "yes"}"#,
        r#"{"table_mode": "some"}"#,
        r#"{"max_image_pixels": -1}"#,
        r#"{"reading_order": "content_stream"}"#,
        r#"[true]"#,
        "{not json",
    ] {
        assert!(
            matches!(ConversionOptions::from_json(bad), Err(Error::InvalidOperation(_))),
            "{bad} was accepted"
        );
    }
}
