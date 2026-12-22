use super::*;

#[test]
fn test_pdf_date_to_xmp() {
    let d = parse_pdf_date("D:20240102030405+01'00'").unwrap();
    assert_eq!(to_xmp_date(d), "2024-01-02T03:04:05+01:00");
    assert_eq!(
        to_xmp_date(parse_pdf_date("D:20240203040506Z").unwrap()),
        "2024-02-03T04:05:06Z"
    );
    assert_eq!(to_xmp_date(parse_pdf_date("D:2024").unwrap()), "2024-01-01T00:00:00");
}

#[test]
fn test_same_moment_across_zones() {
    assert!(same_moment("D:20240102030405+01'00'", "2024-01-02T02:04:05Z"));
    assert!(same_moment("D:20240102030405+01'00'", "2024-01-02T03:04:05.250+01:00"));
    assert!(!same_moment("D:20240102030405Z", "2024-01-02T03:04:06Z"));
}
