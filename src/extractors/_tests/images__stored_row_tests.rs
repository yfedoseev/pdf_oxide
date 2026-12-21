#[test]
fn test_a_stored_row_is_its_packed_samples_padded_to_a_byte() {
    assert_eq!(super::stored_row_bytes(20_000, 1, 1), 2_500);
    assert_eq!(super::stored_row_bytes(9, 1, 1), 2);
    assert_eq!(super::stored_row_bytes(10, 3, 8), 30);
    assert_eq!(super::stored_row_bytes(10, 4, 16), 80);
    assert_eq!(super::stored_row_bytes(u32::MAX, 32, 16), u32::MAX);
}
