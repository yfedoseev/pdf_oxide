use super::*;

/// A `cmap` of `records` encoding records that all name one subtable, with
/// `groups` groups of the given format.
fn cmap(records: u16, format: u16, groups: u32) -> Vec<u8> {
    let mut table = vec![0, 0];
    table.extend(records.to_be_bytes());
    let subtable = 4 + 8 * u32::from(records);
    for _ in 0..records {
        table.extend([0, 3, 0, 1]);
        table.extend(subtable.to_be_bytes());
    }
    table.extend(format.to_be_bytes());
    table.extend([0; 10]);
    table.extend(groups.to_be_bytes());
    table
}

#[test]
fn test_only_groups_searched_one_by_one_count_as_entries() {
    assert_eq!(entries_per_lookup(&cmap(3, 12, 500)), 3);
    assert_eq!(entries_per_lookup(&cmap(3, 13, 500)), 3 * 501);
    let most = (u32::MAX as usize).saturating_add(1);
    assert_eq!(entries_per_lookup(&cmap(1, 13, u32::MAX)), most);
}

#[test]
fn test_a_damaged_cmap_is_counted_without_panic() {
    let whole = cmap(2, 13, 7);
    for length in 0..whole.len() {
        entries_per_lookup(&whole[..length]);
    }
}

/// `font` with its `cmap` table replaced, put at the end of the file.
fn with_cmap(font: &[u8], cmap: &[u8]) -> Vec<u8> {
    let mut out = font.to_vec();
    let entry = font[12..]
        .chunks(16)
        .position(|entry| entry.starts_with(b"cmap"))
        .map(|index| 12 + 16 * index)
        .expect("a cmap table");
    out[entry + 8..entry + 12].copy_from_slice(&(font.len() as u32).to_be_bytes());
    out[entry + 12..entry + 16].copy_from_slice(&(cmap.len() as u32).to_be_bytes());
    out.extend(cmap);
    out
}

#[test]
fn test_a_font_whose_lookups_cost_too_much_is_refused() {
    let font = include_bytes!("../../../tests/fixtures/fonts/DejaVuSans.ttf");
    assert!(parse_face(font, 0).is_ok());
    assert!(parse_face(&with_cmap(font, &cmap(3, 13, 400)), 0).is_ok());
    assert!(parse_face(&with_cmap(font, &cmap(1000, 13, 400)), 0).is_err());
}
