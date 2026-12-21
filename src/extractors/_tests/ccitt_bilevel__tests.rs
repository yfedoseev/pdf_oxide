use super::*;

/// Group 4 data whose first code is the extension code, which no row
/// starts with: nothing in it decodes.
fn undecodable() -> (Vec<u8>, CcittParams) {
    let params = CcittParams {
        k: -1,
        columns: 16,
        rows: Some(16),
        ..Default::default()
    };
    (vec![0x02, 0x02], params)
}

/// Data the decoder cannot read is an error, not a blank bitmap of the
/// declared size returned as a decoded image.
#[test]
fn test_undecodable_fax_data_is_an_error_not_a_blank_image() {
    let (data, params) = undecodable();
    let result = decompress_ccitt(&data, &params);
    assert!(result.is_err(), "undecodable data came back as {:?}", result.map(|v| v.len()));
}

/// The reporting form keeps its blank substitute for the renderer, and
/// says that none of its rows came from the stream.
#[test]
fn test_the_reporting_form_marks_its_substitute_as_holding_no_decoded_row() {
    let (data, params) = undecodable();
    let (out, rows_valid) = decompress_ccitt_reporting(&data, &params).unwrap();
    assert_eq!(rows_valid, 0);
    assert_eq!(out.len(), 2 * 16);
}

/// A stream whose first code ends the block is a blank image the file
/// describes, and still decodes.
#[test]
fn test_a_fax_stream_ending_at_once_is_still_a_blank_image() {
    let params = CcittParams {
        k: -1,
        columns: 8,
        rows: Some(1),
        ..Default::default()
    };
    // EOFB: two end-of-line codes, 000000000001 twice.
    let eofb = [0x00, 0x10, 0x01, 0x00];
    assert!(decompress_ccitt(&eofb, &params).is_ok());
}

#[test]
fn test_bilevel_to_grayscale() {
    // Test converting 1-bit bilevel to 8-bit grayscale
    // Pattern: 10000001 (black, white, white, white, white, white, white, black)
    let bilevel = vec![0b10000001];
    let grayscale = bilevel_to_grayscale(&bilevel, 8, 1).unwrap();

    assert_eq!(grayscale.len(), 8);
    assert_eq!(grayscale[0], 0x00, "Pixel 0 should be black");
    assert_eq!(grayscale[1], 0xFF, "Pixel 1 should be white");
    assert_eq!(grayscale[7], 0x00, "Pixel 7 should be black");
}

#[test]
fn test_bilevel_to_grayscale_padding() {
    // Test with non-byte-aligned width
    // Pattern: 10000001
    // Pixels 0-4: 1=black, 0=white, 0=white, 0=white, 0=white
    let bilevel = vec![0b10000001];
    let grayscale = bilevel_to_grayscale(&bilevel, 5, 1).unwrap();

    assert_eq!(grayscale.len(), 5);
    assert_eq!(grayscale[0], 0x00); // bit 7 = 1 (black)
    assert_eq!(grayscale[1], 0xFF); // bit 6 = 0 (white)
    assert_eq!(grayscale[4], 0xFF); // bit 3 = 0 (white)
}

#[test]
fn test_transitions_to_bytes() {
    // Test transitions to build pattern: WW|BBB|WW|B
    // Transitions at positions [2, 5, 7]:
    // - White from 0-2 (2 pixels)
    // - Black from 2-5 (3 pixels)
    // - White from 5-7 (2 pixels)
    // - Black from 7-8 (1 pixel)
    // Should produce: 0b00111001 = 57 (0x39)
    // Exercised for both transition scalars the packer is generic over.
    let row_u16 = transitions_to_bytes(&[2u16, 5, 7], 8).expect("pack u16 row");
    assert_eq!(row_u16.len(), 1);
    assert_eq!(row_u16[0], 0b00111001);

    let row_u32 = transitions_to_bytes(&[2u32, 5, 7], 8).expect("pack u32 row");
    assert_eq!(row_u32, row_u16, "u32 and u16 transitions must pack identically");
}

/// A transition beyond u16::MAX must not wrap: positions are compared in
/// usize.
#[test]
fn test_transitions_to_bytes_beyond_u16() {
    let width = 70_000usize;
    // black run from 65_536 to 65_544 - a position that u16 could not hold
    let row = transitions_to_bytes(&[65_536u32, 65_544], width).expect("pack wide row");
    assert_eq!(row.len(), width.div_ceil(8));
    assert_eq!(row[65_536 / 8], 0xFF, "the 8 pixels at 65536.. must be black");
    assert!(row[..65_536 / 8].iter().all(|&b| b == 0), "everything before must stay white");
}
