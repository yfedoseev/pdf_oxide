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
    // What names no moment is not copied.
    assert_eq!(parse_pdf_date("D:20230229"), None);
    assert_eq!(parse_pdf_date("D:20240102030405+99'00'"), None);
    assert_eq!(parse_pdf_date("D:20240102030405+"), None);
    assert_eq!(parse_pdf_date("D:20240102030405-5'00'"), None);
}

/// Every way to write a zone is read whole; what is no zone, or stands where
/// none can (after less than the hour, ISO 32000-1 §7.9.4), is no date.
#[test]
fn test_a_time_zone_is_read_whole_or_refused() {
    let offset = |zone: &str| {
        let date = format!("D:20240102030405{zone}");
        parse_pdf_date(&date).map(|d| d.offset_minutes)
    };
    for zone in ["+05", "+05'", "+0500", "+05'00", "+05'00'"] {
        assert_eq!(offset(zone), Some(Some(300)), "{zone}");
    }
    assert_eq!(offset("-23'59'"), Some(Some(-(23 * 60 + 59))));
    for zone in ["Z", "Z'", "Z00'00'", "Z\0"] {
        assert_eq!(offset(zone), Some(Some(0)), "{zone}");
    }
    for zone in [
        "+24'00'", "+05'60'", "+05xy", "+05'00'1", "+05'112'", "+05'1", "Zjunk", "Z05'00'",
        " +05'00'",
    ] {
        assert_eq!(offset(zone), None, "{zone}");
    }
    for date in ["2024-12-24", "202412-12", "D:20241224-15", "D:2024Z"] {
        assert_eq!(parse_pdf_date(date), None, "{date}");
    }
}

/// A leap second is the last one of a day in UT, whatever the zone says.
#[test]
fn test_a_leap_second_is_read_in_its_zone() {
    let date = xmp_date_to_pdf("2017-01-01T05:29:60+05:30");
    assert_eq!(date.as_deref(), Some("D:20170101052959+05'30'"));
    assert_eq!(xmp_date_to_pdf("2017-01-01T05:30:60+05:30"), None);
}

/// An XMP date that does not exist is not written as a PDF date either.
#[test]
fn test_an_xmp_date_that_does_not_exist_is_refused() {
    assert_eq!(xmp_date_to_pdf("2023-02-29"), None);
    assert_eq!(xmp_date_to_pdf("2024-02-29T10:00+99:00"), None);
    let last = xmp_date_to_pdf("2024-02-29T10:00-23:59");
    assert_eq!(last.as_deref(), Some("D:20240229100000-23'59'"));
    assert_eq!(xmp_date_to_pdf("2024-02-29").as_deref(), Some("D:20240229000000"));
    for broken in [
        "2024-12-24 10:30:00",
        "2024-12-24T10:30.5",
        "2024-12-24T10:30+24:00",
        "2024-12-24T10:30+05:60",
        "2024-12-24T10:30+05:301",
        "2024-12-24T10:30+05300",
        "2024-12-24T10",
        "2024-12-24T10:00 +02:00",
        "2024-12-24T10:00+0200",
        "2024-1224",
        "2024-12-24Z",
        "2024-12-24T10:30:00.Z",
        "2024-12-24T10:30:60Z",
        "2024-12-",
    ] {
        assert_eq!(parse_xmp_date(broken), None, "{broken}");
    }
    assert_eq!(xmp_date_to_pdf("2016-12-31T23:59:60.5Z").as_deref(), Some("D:20161231235959Z"));
}

#[test]
fn test_same_moment_across_zones() {
    assert!(same_moment("D:20240102030405+01'00'", "2024-01-02T02:04:05Z"));
    assert!(same_moment("D:20240102030405+01'00'", "2024-01-02T03:04:05.250+01:00"));
    assert!(!same_moment("D:20240102030405Z", "2024-01-02T03:04:06Z"));
}
