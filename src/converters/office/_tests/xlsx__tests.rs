use super::*;

#[test]
fn test_cell_to_string_empty() {
    let converter = XlsxConverter::new(OfficeConfig::default());
    assert_eq!(converter.cell_to_string(&Data::Empty), "");
}

#[test]
fn test_cell_to_string_int() {
    let converter = XlsxConverter::new(OfficeConfig::default());
    assert_eq!(converter.cell_to_string(&Data::Int(42)), "42");
}

#[test]
fn test_cell_to_string_float() {
    let converter = XlsxConverter::new(OfficeConfig::default());
    assert_eq!(converter.cell_to_string(&Data::Float(1.23)), "1.23");
    assert_eq!(converter.cell_to_string(&Data::Float(10.0)), "10");
}

#[test]
fn test_cell_to_string_bool() {
    let converter = XlsxConverter::new(OfficeConfig::default());
    assert_eq!(converter.cell_to_string(&Data::Bool(true)), "TRUE");
    assert_eq!(converter.cell_to_string(&Data::Bool(false)), "FALSE");
}

#[test]
fn test_cell_to_string_string() {
    let converter = XlsxConverter::new(OfficeConfig::default());
    assert_eq!(converter.cell_to_string(&Data::String("Hello".to_string())), "Hello");
}
