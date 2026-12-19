//! Overlapping `cidrange` entries in an embedded CMap are resolved in
//! bounded time, and at the top of the code range without overflow.
//!
//! Where two `cidrange` entries overlap, the codes of the overlapping one were
//! written out one by one — up to 65,536 per entry — so a CMap of a few
//! thousand overlapping entries wrote out hundreds of millions. Overlaps are
//! now resolved as disjoint ranges, the later entry keeping the codes it
//! shares with an earlier one, and no code is written out. The span of an
//! entry was also found by adding 0xFFFF to its first code, which overflowed
//! for a code near the top of the 32-bit range.

use pdf_oxide::fonts::parse_cid_cmap;
use std::sync::mpsc;
use std::time::Duration;

fn cmap(ranges: &str, count: usize) -> Vec<u8> {
    format!(
        "begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange \
         {count} begincidrange {ranges} endcidrange endcmap"
    )
    .into_bytes()
}

#[test]
fn test_many_overlapping_cid_ranges_parse_in_bounded_time() {
    // Two thousand entries, each covering every two-byte code.
    let count = 2_000;
    let data = cmap(&"<0000> <FFFF> 1 ".repeat(count), count);
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let map = parse_cid_cmap(&data);
        let _ = tx.send(map.cid(0x0041));
    });
    let cid = rx
        .recv_timeout(Duration::from_secs(20))
        .expect("parsing did not finish");
    assert_eq!(cid, Some(0x42));
}

#[test]
fn test_overlapping_cid_ranges_at_the_top_of_the_code_range_parse() {
    let data = cmap("<FFFFFFF0> <FFFFFFFF> 1 <FFFFFFF8> <FFFFFFFF> 100", 2);
    let map = parse_cid_cmap(&data);
    assert_eq!(map.cid(0xFFFF_FFF0), Some(1));
}
