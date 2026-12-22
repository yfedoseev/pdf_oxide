use super::*;

/// §7.5.6 and Table 15: the update carries the previous trailer's
/// entries, not a cross-reference stream's own keys (Table 17, Table 5),
/// and writes /Size, /Prev, /Root, /Info and /ID itself.
#[test]
fn test_stream_only_keys_are_not_carried_into_a_classic_trailer() {
    let stream_only = [
        "Type",
        "W",
        "Index",
        "Filter",
        "DecodeParms",
        "Length",
        "DL",
    ];
    for key in stream_only.into_iter().chain(["XRefStm"]) {
        assert!(!incremental_trailer_carries(key), "{key}");
    }
    for key in ["Size", "Prev", "Root", "Info", "ID"] {
        assert!(!incremental_trailer_carries(key), "{key} is written by the update");
    }
    assert!(incremental_trailer_carries("Encrypt"));
    assert!(incremental_trailer_carries("AdditionalKey"));
}
