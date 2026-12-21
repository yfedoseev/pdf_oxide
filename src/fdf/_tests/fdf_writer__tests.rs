use super::*;

#[test]
fn test_encode_pdf_string() {
    assert_eq!(encode_pdf_string("Hello"), "(Hello)");
    assert_eq!(encode_pdf_string("Hello (World)"), "(Hello \\(World\\))");
    assert_eq!(encode_pdf_string("Line1\nLine2"), "(Line1\\nLine2)");
}

#[test]
fn test_fdf_field_to_dict() {
    let field = FdfField::new("name", FdfValue::Text("John".into()));
    let dict = field.to_fdf_dict();
    assert!(dict.contains("/T (name)"));
    assert!(dict.contains("/V (John)"));
}

#[test]
fn test_fdf_writer_to_bytes() {
    let mut writer = FdfWriter::new();
    writer.add_field(FdfField::new("test", FdfValue::Text("value".into())));

    let bytes = writer.to_bytes().unwrap();
    let content = String::from_utf8_lossy(&bytes);

    assert!(content.contains("%FDF-1.2"));
    assert!(content.contains("/Fields"));
    assert!(content.contains("/T (test)"));
    assert!(content.contains("/V (value)"));
    assert!(content.contains("%%EOF"));
}

#[test]
fn test_fdf_boolean_value() {
    let field_yes = FdfField::new("check", FdfValue::Boolean(true));
    let dict_yes = field_yes.to_fdf_dict();
    assert!(dict_yes.contains("/V /Yes"));

    let field_no = FdfField::new("check", FdfValue::Boolean(false));
    let dict_no = field_no.to_fdf_dict();
    assert!(dict_no.contains("/V /Off"));
}
