use super::*;

#[test]
fn test_ordinary_sizes_pass_and_their_length_is_the_product() {
    assert_eq!(sample_buffer_len(4960, 7016, 3, "t").unwrap(), 4960 * 7016 * 3);
    assert_eq!(sample_buffer_len(0, 7016, 3, "t").unwrap(), 0);
}

#[test]
fn test_over_the_limit_is_an_error_naming_the_size() {
    let e = sample_buffer_len(300_000, 300_000, 1, "grey").unwrap_err();
    assert!(e.to_string().contains("300000x300000"), "{e}");
}

#[test]
fn test_overflow_is_an_error_not_a_wrapped_length() {
    assert!(sample_buffer_len(u32::MAX, u32::MAX, usize::MAX, "t").is_err());
}
