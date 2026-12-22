use super::*;

/// A long-form length at the top of the range is refused, not added to
/// the header's end: the sum overflowed, which panics wherever overflow
/// is checked.
#[test]
fn test_a_length_at_the_top_of_the_range_is_refused() {
    let huge = [0xFF; 8];
    // Primitive OCTET STRING, then constructed SEQUENCE.
    for tag in [0x04u8, 0x30] {
        let mut data = vec![tag, 0x88];
        data.extend_from_slice(&huge);
        assert!(normalize_contents(&data).is_err(), "tag {tag:#04x} accepted");
    }
}

#[test]
fn der_input_is_returned_borrowed_and_whole() {
    let der = [0x30, 0x03, 0x02, 0x01, 0x05];
    let n = normalize_contents(&der).unwrap();
    assert!(matches!(n, Cow::Borrowed(_)));
    assert_eq!(&*n, &der);
}

#[test]
fn bytes_after_the_first_value_are_dropped() {
    let mut padded = vec![0x30, 0x03, 0x02, 0x01, 0x05];
    padded.extend_from_slice(&[0; 32]);
    assert_eq!(&*normalize_contents(&padded).unwrap(), &[0x30, 0x03, 0x02, 0x01, 0x05]);
}

#[test]
fn indefinite_length_becomes_definite() {
    let ber = [0x30, 0x80, 0x02, 0x01, 0x05, 0x04, 0x01, 0xAA, 0x00, 0x00];
    assert_eq!(
        &*normalize_contents(&ber).unwrap(),
        &[0x30, 0x06, 0x02, 0x01, 0x05, 0x04, 0x01, 0xAA]
    );
}

#[test]
fn nested_indefinite_values_are_closed_at_their_own_markers() {
    let ber = [
        0x30, 0x80, 0xA0, 0x80, 0x02, 0x01, 0x01, 0x00, 0x00, 0x02, 0x01, 0x02, 0x00, 0x00,
    ];
    assert_eq!(
        &*normalize_contents(&ber).unwrap(),
        &[0x30, 0x08, 0xA0, 0x03, 0x02, 0x01, 0x01, 0x02, 0x01, 0x02]
    );
}

#[test]
fn constructed_octet_string_is_joined() {
    let ber = [
        0x24, 0x80, 0x04, 0x02, 0x01, 0x02, 0x04, 0x01, 0x03, 0x00, 0x00,
    ];
    assert_eq!(&*normalize_contents(&ber).unwrap(), &[0x04, 0x03, 0x01, 0x02, 0x03]);
}

#[test]
fn non_minimal_length_is_shortened() {
    let ber = [0x04, 0x82, 0x00, 0x02, 0xAA, 0xBB];
    assert_eq!(&*normalize_contents(&ber).unwrap(), &[0x04, 0x02, 0xAA, 0xBB]);
}

#[test]
fn truncated_and_unclosed_values_are_errors() {
    assert!(normalize_contents(&[0x30, 0x05, 0x02, 0x01]).is_err());
    assert!(normalize_contents(&[0x30, 0x80, 0x02, 0x01, 0x05]).is_err());
    assert!(normalize_contents(&[0x04, 0x80, 0x00, 0x00]).is_err());
    assert!(normalize_contents(&[]).is_err());
}
