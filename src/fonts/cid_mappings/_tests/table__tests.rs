use super::*;

/// Two single code points, the second below the first (a negative delta), a
/// gap in the CIDs, and one sequence.
fn sample_bytes() -> Vec<u8> {
    // 2 ones: CID 1 -> 0x20 (+0x20 is zigzag 64), CID 4 -> 0x10 (-0x10 is zigzag 31);
    // 1 sequence: CID 6 -> [0x6B63, 0xE0100], of length 2.
    let mut b = vec![2, 1, 64, 3, 31, 1, 6, 2];
    b.extend([0xE3, 0xD6, 0x01]); // 0x6B63
    b.extend([0x80, 0x82, 0x38]); // 0xE0100
    b
}

fn sample() -> &'static Table {
    Box::leak(Box::new(Table::decode(&sample_bytes())))
}

#[test]
fn test_a_decoded_table_maps_its_cids_and_nothing_else() {
    let t = sample();
    assert_eq!(t.lookup(1), Some(CidUnicode::One(0x20)));
    assert_eq!(t.lookup(4), Some(CidUnicode::One(0x10)));
    assert_eq!(t.lookup(6), Some(CidUnicode::Sequence(&[0x6B63, 0xE0100])));
    for cid in [0, 2, 3, 5, 7, 1000, u16::MAX] {
        assert_eq!(t.lookup(cid), None, "CID {cid}");
    }
    assert_eq!(t.len(), 3);
    assert_eq!(t.entries().collect::<Vec<_>>(), [(1, 0x20), (4, 0x10)]);
}

#[test]
#[should_panic(expected = "trailing bytes")]
fn test_a_table_with_trailing_bytes_is_refused() {
    let mut b = sample_bytes();
    b.push(0);
    Table::decode(&b);
}
