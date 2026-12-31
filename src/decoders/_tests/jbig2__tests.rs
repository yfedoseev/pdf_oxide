use super::*;

#[test]
fn test_jbig2_decode_passthrough() {
    let decoder = Jbig2Decoder;
    let jbig2_data = b"\x97\x4A\x42\x32\x0D\x0A\x1A\x0A"; // JBIG2 magic header
    let output = decoder.decode(jbig2_data).unwrap();
    assert_eq!(output, jbig2_data);
}

#[test]
fn test_jbig2_decode_empty() {
    let decoder = Jbig2Decoder;
    let input = b"";
    let output = decoder.decode(input).unwrap();
    assert_eq!(output, b"");
}

#[test]
fn test_jbig2_decoder_name() {
    let decoder = Jbig2Decoder;
    assert_eq!(decoder.name(), "JBIG2Decode");
}

/// A segment header (§7.2): number, flags (type), no referred-to segments,
/// a one-byte page association, then the data length.
fn segment(number: u32, kind: u8, body: &[u8]) -> Vec<u8> {
    let mut out = number.to_be_bytes().to_vec();
    out.extend_from_slice(&[kind, 0x00, 0x01]);
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(body);
    out
}

/// A page-information segment body (§7.4.8) for a `width` x `height` page.
fn page_information(width: u32, height: u32) -> Vec<u8> {
    let mut body = width.to_be_bytes().to_vec();
    body.extend_from_slice(&height.to_be_bytes());
    body.extend_from_slice(&[0; 11]);
    body
}

/// A region segment body: the region's size and position (§7.4.1), then
/// `data`.
fn region(width: u32, height: u32, data: &[u8]) -> Vec<u8> {
    let mut body = width.to_be_bytes().to_vec();
    body.extend_from_slice(&height.to_be_bytes());
    body.extend_from_slice(&[0; 9]);
    body.extend_from_slice(data);
    body
}

#[test]
fn test_a_region_far_larger_than_the_decode_budget_is_refused_before_it_is_decoded() {
    let mut stream = segment(0, 0x30, &page_information(8, 7));
    stream.extend(segment(1, 0x26, &region(45_064, 37_896, &[0; 8])));
    let refused = decodable_part(&stream, None);
    assert!(
        refused.is_err(),
        "a 45064 x 37896 region on an 8 x 7 page is refused: {refused:?}"
    );
}

#[test]
fn test_a_region_inside_the_decode_budget_is_accepted() {
    let mut stream = segment(0, 0x30, &page_information(8, 7));
    stream.extend(segment(1, 0x26, &region(8, 7, &[0; 8])));
    stream.extend(segment(2, 0x26, &region(8, 7, &[0; 8])));
    decodable_part(&stream, None).unwrap();
}

#[test]
fn test_region_sizes_after_an_unreadable_segment_header_are_not_read() {
    assert_eq!(decodable_part(&[0, 0, 0], None).unwrap(), [0, 0, 0]);
    assert!(decodable_part(&[], None).unwrap().is_empty());
}

#[test]
fn test_a_region_inside_the_budget_but_far_larger_than_its_page_is_refused() {
    // 2056 x 33410 pixels is under the sample budget but eight thousand
    // times the 8 x 8 page it is drawn on; decoding it takes seconds.
    let mut stream = segment(0, 0x30, &page_information(8, 8));
    stream.extend(segment(1, 0x26, &region(2_056, 33_410, &[0x82; 8])));
    assert!(decodable_part(&stream, None).is_err());
}

#[test]
fn test_a_region_on_a_page_of_unknown_height_is_not_held_to_the_page() {
    let mut stream = segment(0, 0x30, &page_information(8, u32::MAX));
    stream.extend(segment(1, 0x26, &region(8, 64, &[0; 8])));
    decodable_part(&stream, None).unwrap();
}

#[test]
fn test_a_region_padded_past_its_page_is_accepted() {
    // An encoder that works in bytes writes a 16-pixel region on a 10-pixel page.
    let mut stream = segment(0, 0x30, &page_information(10, 8));
    stream.extend(segment(1, 0x26, &region(16, 8, &[0; 8])));
    assert_eq!(decodable_part(&stream, None).unwrap(), stream);
}

#[test]
fn test_the_regions_before_one_that_does_not_fit_are_kept() {
    let mut stream = segment(0, 0x30, &page_information(8, 8));
    stream.extend(segment(1, 0x26, &region(8, 8, &[0; 8])));
    let kept = stream.len();
    stream.extend(segment(2, 0x26, &region(2_056, 33_410, &[0x82; 8])));
    assert_eq!(decodable_part(&stream, None).unwrap(), &stream[..kept]);
}

/// An intermediate region (type 36) draws nothing yet, so there is nothing to
/// keep when the next one is refused.
#[test]
fn test_a_region_that_is_not_drawn_is_nothing_to_keep() {
    let mut stream = segment(0, 0x30, &page_information(8, 8));
    stream.extend(segment(1, 36, &region(8, 8, &[0; 8])));
    stream.extend(segment(2, 0x26, &region(2_056, 33_410, &[0x82; 8])));
    assert!(decodable_part(&stream, None).is_err());
}

/// An immediate generic region of unknown length (§7.2.7): MMR data, the end
/// marker, then the number of rows it really holds.
fn region_of_unknown_length(width: u32, declared: u32, rows: u32) -> Vec<u8> {
    let mut out = segment(1, 0x26, &[]);
    let length_at = out.len() - 4;
    out[length_at..].fill(0xFF);
    let mut body = region(width, declared, &[]);
    body.extend_from_slice(&[0x01, 0x55, 0x55, 0x00, 0x00]);
    body.extend_from_slice(&rows.to_be_bytes());
    out.extend(body);
    out
}

#[test]
fn test_a_region_of_unknown_length_is_held_to_the_rows_it_has() {
    for declared in [8, 4_096, u32::MAX] {
        let mut stream = segment(0, 0x30, &page_information(8, 8));
        stream.extend(region_of_unknown_length(8, declared, 8));
        assert_eq!(decodable_part(&stream, None).unwrap(), stream, "declared height {declared}");
    }
    let mut stream = segment(0, 0x30, &page_information(8, 8));
    stream.extend(region_of_unknown_length(60_000, u32::MAX, 1_000));
    assert!(decodable_part(&stream, None).is_err(), "60000 x 1000 real pixels");
}

#[test]
fn test_what_follows_a_region_of_unknown_length_is_read() {
    let mut stream = segment(0, 0x30, &page_information(8, 8));
    stream.extend(region_of_unknown_length(8, 8, 8));
    let kept = stream.len();
    stream.extend(segment(2, 0x26, &region(2_056, 33_410, &[0x82; 8])));
    assert_eq!(decodable_part(&stream, None).unwrap(), &stream[..kept]);
}

/// A halftone region's data (§7.4.5.1): the flags, then the grid's size and
/// its place and vector.
fn halftone_grid(width: u32, height: u32) -> Vec<u8> {
    let mut data = vec![0];
    data.extend(width.to_be_bytes());
    data.extend(height.to_be_bytes());
    data.extend([0; 12]);
    data
}

#[test]
fn test_a_halftone_grid_far_larger_than_its_page_is_refused() {
    let page = segment(0, 0x30, &page_information(8, 7));
    for (width, height, accepted) in [(4, 4, true), (60_000, 60_000, false)] {
        for kind in [20, 22, 23] {
            let halftone = region(8, 7, &halftone_grid(width, height));
            let stream = [page.clone(), segment(1, kind, &halftone)].concat();
            assert_eq!(decodable_part(&stream, None).is_ok(), accepted, "{width}x{height}, {kind}");
        }
    }
}

#[test]
fn test_a_pattern_dictionary_of_far_more_patterns_than_a_page_holds_is_refused() {
    let page = segment(0, 0x30, &page_information(8, 7));
    for (last, accepted) in [(16_u32, true), (0x00FF_FFFF, false), (u32::MAX, false)] {
        let mut body = vec![0, 8, 8];
        body.extend(last.to_be_bytes());
        let stream = [
            page.clone(),
            segment(1, 16, &body),
            segment(2, 0x26, &region(8, 7, &[0; 8])),
        ];
        assert_eq!(decodable_part(&stream.concat(), None).is_ok(), accepted, "{last}");
    }
}

/// Each region fits its page, and hundreds of them do not.
#[test]
fn test_regions_of_far_more_pixels_together_than_any_image_are_refused() {
    let side = 10_000;
    let page = segment(0, 0x30, &page_information(side, side));
    let stream = |regions: u32| {
        let regions = (1..=regions).map(|i| segment(i, 0x24, &region(side, side, &[0; 8])));
        [page.clone(), regions.collect::<Vec<_>>().concat()].concat()
    };
    assert_eq!(decodable_part(&stream(8), None).unwrap(), stream(8));
    let refused = decodable_part(&stream(100), None).unwrap_err().to_string();
    assert_eq!(
        refused,
        "Stream decoding error: JBIG2 regions of 2200000000 pixels in all are too many"
    );
}

#[cfg(feature = "rendering")]
#[test]
fn test_a_page_far_larger_than_its_image_is_refused() {
    let checked = |page, image| check_page(page, image).map_err(|e| e.to_string());
    assert_eq!(checked((65_544, 1_792), 65_544 * 1_792), Ok(()), "its own size");
    assert_eq!(checked((65_544, 1_792), 65_544 * 448), Ok(()), "four times the image");
    assert_eq!(checked((2_048, 2_048), 64), Ok(()), "a page that costs little");
    assert_eq!(
        checked((65_544, 1_792), 64),
        Err("Stream decoding error: JBIG2 page of 65544x1792 pixels is far larger than its \
             64-pixel image"
            .to_string())
    );
}

/// A striped page states no height, so its regions are held to the image.
#[test]
fn test_a_region_on_a_page_of_unknown_height_is_held_to_its_image() {
    let mut stream = segment(0, 0x30, &page_information(65_544, u32::MAX));
    stream.extend(segment(1, 0x26, &region(65_544, 1_792, &[0; 8])));
    assert_eq!(decodable_part(&stream, Some(65_544 * 1_792)).unwrap(), stream);
    assert_eq!(
        decodable_part(&stream, Some(64)).unwrap_err().to_string(),
        "Stream decoding error: JBIG2 region of 65544x1792 pixels is far larger than its \
         64-pixel image"
    );
}

/// The decoder takes the first page and leaves the second out.
#[test]
fn test_a_second_page_does_not_let_a_larger_region_through() {
    let large = segment(1, 0x30, &page_information(65_544, 1_792));
    let region = segment(2, 0x26, &region(65_544, 1_792, &[0; 8]));
    for (height, whose) in [(8, "page"), (u32::MAX, "image")] {
        let first = segment(0, 0x30, &page_information(8, height));
        for pages in [[first.clone(), large.clone()], [large.clone(), first]] {
            let stream = [pages.concat(), region.clone()].concat();
            assert_eq!(
                decodable_part(&stream, Some(64)).unwrap_err().to_string(),
                format!(
                    "Stream decoding error: JBIG2 region of 65544x1792 pixels is far larger than \
                     its 64-pixel {whose}"
                )
            );
        }
    }
}
