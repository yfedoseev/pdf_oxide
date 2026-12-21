use super::*;

#[test]
fn test_rank_orders_most_to_least_authoritative() {
    let ordered = [
        MappingProvenance::ActualText,
        MappingProvenance::ToUnicode,
        MappingProvenance::EncodingName,
        MappingProvenance::PredefinedCMap,
        MappingProvenance::EmbeddedCmap,
        MappingProvenance::Fallback,
    ];
    for pair in ordered.windows(2) {
        assert!(pair[0].rank() < pair[1].rank(), "{:?} must outrank {:?}", pair[0], pair[1]);
    }
}

#[test]
fn test_only_fallback_is_not_from_file() {
    assert!(!MappingProvenance::Fallback.is_from_file());
    for p in [
        MappingProvenance::ActualText,
        MappingProvenance::ToUnicode,
        MappingProvenance::EncodingName,
        MappingProvenance::PredefinedCMap,
        MappingProvenance::EmbeddedCmap,
    ] {
        assert!(p.is_from_file(), "{p:?} is a real mapping tier");
    }
}

#[test]
fn test_weaker_summarises_a_run_by_its_least_trustworthy_char() {
    // A span with one fabricated char is, as a whole, fabricated.
    let span = MappingProvenance::ToUnicode
        .weaker(MappingProvenance::ToUnicode)
        .weaker(MappingProvenance::Fallback);
    assert_eq!(span, MappingProvenance::Fallback);
    // A clean span keeps its strongest-consistent provenance.
    let clean = MappingProvenance::ToUnicode.weaker(MappingProvenance::ActualText);
    assert_eq!(clean, MappingProvenance::ToUnicode);
}
