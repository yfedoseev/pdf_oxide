use super::*;

#[test]
fn test_placeholder_size() {
    let calc = ByteRangeCalculator::new(1024);
    // 1024 bytes * 2 (hex) + 2 (brackets) = 2050
    assert_eq!(calc.placeholder_size(), 2050);
}

#[test]
fn test_generate_placeholder() {
    let calc = ByteRangeCalculator::with_placeholder_size(10);
    let placeholder = calc.generate_placeholder();
    assert_eq!(placeholder, "<00000000>");
    assert_eq!(placeholder.len(), 10);
}

#[test]
fn test_calculate_byte_range() {
    let calc = ByteRangeCalculator::with_placeholder_size(100);
    let byte_range = calc.calculate_byte_range(1000, 400);

    assert_eq!(byte_range[0], 0); // Start of file
    assert_eq!(byte_range[1], 400); // Before signature
    assert_eq!(byte_range[2], 500); // After signature (400 + 100)
    assert_eq!(byte_range[3], 500); // Remaining (1000 - 500)
}

#[test]
fn test_format_byte_range() {
    let byte_range = [0, 100, 200, 300];
    let formatted = ByteRangeCalculator::format_byte_range(&byte_range);
    assert_eq!(formatted, "[0 100 200 300]");
}

#[test]
fn test_extract_signed_bytes() {
    let pdf_data = b"AAABBBCCC"; // 9 bytes
    let byte_range = [0, 3, 6, 3]; // "AAA" + "CCC"

    let signed = ByteRangeCalculator::extract_signed_bytes(pdf_data, &byte_range).unwrap();
    assert_eq!(signed, b"AAACCC");
}

#[test]
fn test_validate_byte_range_valid() {
    let byte_range = [0, 100, 150, 50];
    let result = ByteRangeCalculator::validate_byte_range(&byte_range, 200);
    assert!(result.is_ok());
}

#[test]
fn test_validate_byte_range_invalid_start() {
    let byte_range = [10, 100, 150, 50];
    let result = ByteRangeCalculator::validate_byte_range(&byte_range, 200);
    assert!(result.is_err());
}

#[test]
fn test_validate_byte_range_invalid_end() {
    let byte_range = [0, 100, 150, 100];
    let result = ByteRangeCalculator::validate_byte_range(&byte_range, 200);
    assert!(result.is_err());
}

#[test]
fn test_insert_signature() {
    let calc = ByteRangeCalculator::with_placeholder_size(10);
    let mut pdf_data = b"XX<00000000>YY".to_vec();
    let contents_offset = 2;
    let signature_hex = "ABCD";

    calc.insert_signature(&mut pdf_data, contents_offset, signature_hex)
        .unwrap();

    // Placeholder is 10 chars total: < + 8 hex chars + >
    // Signature is "ABCD" (4 chars), so padded with 4 zeros: "ABCD0000"
    // Result: <ABCD0000>
    assert_eq!(&pdf_data, b"XX<ABCD0000>YY");
}

#[test]
fn test_insert_signature_too_large() {
    let calc = ByteRangeCalculator::with_placeholder_size(10);
    let mut pdf_data = b"XX<00000000>YY".to_vec();
    let signature_hex = "AABBCCDDEE"; // 10 chars + 2 brackets = 12 > 10

    let result = calc.insert_signature(&mut pdf_data, 2, signature_hex);
    assert!(result.is_err());
}
