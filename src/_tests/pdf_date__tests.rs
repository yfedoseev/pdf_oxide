use super::*;

#[test]
fn test_iso_utc_dates_are_written_to_the_second_for_any_year() {
    assert_eq!(iso_utc_from_unix_secs(0), "1970-01-01T00:00:00Z");
    assert_eq!(iso_utc_from_unix_secs(-1), "1969-12-31T23:59:59Z");
    assert_eq!(iso_utc_from_unix_secs(1_705_307_445), "2024-01-15T08:30:45Z");
    assert_eq!(iso_utc_from_unix_secs(951_782_400), "2000-02-29T00:00:00Z");
    assert_eq!(iso_utc_from_unix_secs(-157_766_400), "1965-01-01T00:00:00Z");
    // Year 0, year -1 and year 10000 (proleptic Gregorian).
    assert_eq!(iso_utc_from_unix_secs(-62_167_219_200), "0000-01-01T00:00:00Z");
    assert_eq!(iso_utc_from_unix_secs(-62_198_755_200), "-0001-01-01T00:00:00Z");
    assert_eq!(iso_utc_from_unix_secs(253_402_300_800), "+10000-01-01T00:00:00Z");
}

#[test]
fn test_rfc3339_times_carry_as_much_fraction_as_they_need() {
    let t = 1_705_307_445;
    assert_eq!(rfc3339_utc(t, 0), "2024-01-15T08:30:45+00:00");
    assert_eq!(rfc3339_utc(t, 120_000_000), "2024-01-15T08:30:45.120+00:00");
    assert_eq!(rfc3339_utc(t, 1_000), "2024-01-15T08:30:45.000001+00:00");
    assert_eq!(rfc3339_utc(t, 123_456_000), "2024-01-15T08:30:45.123456+00:00");
    assert_eq!(rfc3339_utc(t, 1), "2024-01-15T08:30:45.000000001+00:00");
    assert_eq!(rfc3339_utc(t, 999_999_999), "2024-01-15T08:30:45.999999999+00:00");
}

#[test]
fn test_local_date_and_time_follow_the_offset_across_midnight() {
    // 2024-01-15 23:30:00 UTC.
    let t = 1_705_361_400;
    assert_eq!(local_date_and_time_at(t, 0), ("2024-01-15".into(), "23:30".into()));
    assert_eq!(local_date_and_time_at(t, 7_200), ("2024-01-16".into(), "01:30".into()));
    assert_eq!(local_date_and_time_at(t, -9 * 3_600), ("2024-01-15".into(), "14:30".into()));
    assert_eq!(local_date_and_time_at(t, 20_700), ("2024-01-16".into(), "05:15".into()));
    // 2024-01-01 00:10:00 UTC, a year back west of UTC.
    assert_eq!(
        local_date_and_time_at(1_704_067_800, -3_600),
        ("2023-12-31".into(), "23:10".into())
    );
}

/// A zone's offset is its whole offset, a quarter hour included, and
/// follows its daylight-saving changes to the second.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_a_zones_offset_is_read_to_the_second_across_a_change() {
    let zone = |name| jiff::tz::TimeZone::get(name).expect("the zone database has it");
    assert_eq!(offset_in(&zone("Asia/Kathmandu"), 1_705_361_400), Some(20_700));
    // 2024-03-10 07:00:00 UTC: New York moves from -5 h to -4 h.
    let ny = zone("America/New_York");
    assert_eq!(offset_in(&ny, 1_710_053_999), Some(-5 * 3_600));
    assert_eq!(offset_in(&ny, 1_710_054_000), Some(-4 * 3_600));
    assert_eq!(offset_in(&zone("UTC"), 0), Some(0));
}

#[test]
fn test_the_clock_with_its_fraction_agrees_with_the_clock() {
    let (secs, nanos) = now_unix_secs_nanos();
    assert!(nanos < 1_000_000_000);
    assert!((secs - now_unix_secs()).abs() < 5);
}

#[test]
fn test_a_given_time_is_formatted_and_none_reads_the_clock() {
    assert_eq!(format_pdf_date_at(Some(1_776_772_800)).unwrap(), "D:20260421120000Z");
    assert_eq!(format_pdf_date_at(Some(0)).unwrap(), "D:19700101000000Z");
    let now = now_unix_secs();
    let read = parse_pdf_date_to_epoch(&format_pdf_date_at(None).unwrap()).expect("parses");
    assert!((read - now).abs() < 5, "clock read {read} vs {now}");
}

// 2026-04-21 12:00:00 UTC → 1_776_772_800 s since epoch.
const APR21_NOON_UTC: i64 = 1_776_772_800;
// 2026-04-21 00:00:00 UTC → 1_776_729_600 s since epoch.
const APR21_MIDNIGHT_UTC: i64 = 1_776_729_600;

#[test]
fn utc_z_suffix() {
    assert_eq!(parse_pdf_date_to_epoch("D:20260421120000Z"), Some(APR21_NOON_UTC));
}

#[test]
fn no_d_prefix_still_parses() {
    assert_eq!(parse_pdf_date_to_epoch("20260421120000Z"), Some(APR21_NOON_UTC));
}

#[test]
fn positive_offset_converts_to_utc() {
    // 14:00 +02 = 12:00 UTC.
    assert_eq!(parse_pdf_date_to_epoch("D:20260421140000+02'00'"), Some(APR21_NOON_UTC));
}

#[test]
fn negative_offset_converts_to_utc() {
    // 08:00 -04 = 12:00 UTC.
    assert_eq!(parse_pdf_date_to_epoch("D:20260421080000-04'00'"), Some(APR21_NOON_UTC));
}

#[test]
fn partial_date_defaults_zero_midnight_utc() {
    assert_eq!(parse_pdf_date_to_epoch("D:20260421"), Some(APR21_MIDNIGHT_UTC));
}

#[test]
fn epoch_itself() {
    assert_eq!(parse_pdf_date_to_epoch("D:19700101000000Z"), Some(0));
}

#[test]
fn rejects_garbage() {
    assert_eq!(parse_pdf_date_to_epoch(""), None);
    assert_eq!(parse_pdf_date_to_epoch("D:not-a-date"), None);
    assert_eq!(parse_pdf_date_to_epoch("D:"), None);
}

#[test]
fn rejects_invalid_month_day() {
    assert_eq!(parse_pdf_date_to_epoch("D:20260099"), None);
    assert_eq!(parse_pdf_date_to_epoch("D:20260400"), None);
}

/// The example of §7.9.4 leaves out the seconds and states a zone; a zone after
/// the hour is read too. One after the day tells no moment.
#[test]
fn test_the_time_zone_follows_the_last_field_given() {
    let day = 1_734_998_400; // 2024-12-24T00:00:00Z
    let (fifteen, half_past) = (day + 15 * 3600, day + 15 * 3600 + 30 * 60);
    for (fields, local) in [
        ("D:20241224153000", half_past),
        ("D:202412241530", half_past),
        ("D:2024122415", fifteen),
    ] {
        for (zone, offset) in [("", 0), ("Z", 0), ("+02'00'", 7_200), ("-05'30'", -19_800)] {
            let date = format!("{fields}{zone}");
            assert_eq!(parse_pdf_date_to_epoch(&date), Some(local - offset), "{date}");
        }
    }
    assert_eq!(parse_pdf_date_to_epoch("D:20241224"), Some(day));
    assert_eq!(parse_pdf_date_to_epoch("D:20241224Z"), None);
    assert_eq!(parse_pdf_date_to_epoch("D:20241224+02'00'"), None);
}

#[test]
fn test_a_moment_that_does_not_exist_is_no_date() {
    for date in [
        "D:20230229",
        "2024/12/24",
        "D:20241224T153000",
        "D:2024122",
        "D:20240431",
        "D:19000229",
        "D:20241224990000Z",
        "D:20241224120000-5'00'",
        "D:20241224120000+",
        "D:20241224120000+01'60'",
        "2024-12-24",
    ] {
        assert_eq!(parse_pdf_date_to_epoch(date), None, "{date}");
    }
    assert!(parse_pdf_date_to_epoch("D:20240229").is_some());
    assert!(parse_pdf_date_to_epoch("D:20000229").is_some());
}

// ── format_pdf_date: leap-year-correct dates ─────────────────────

#[test]
fn unix_epoch_formats_exactly() {
    assert_eq!(pdf_date_from_unix_secs(0), "D:19700101000000Z");
}

#[test]
fn formats_real_date_not_hardcoded_jan_1() {
    // The bug hard-coded month/day to "0101" and approximated the
    // year as 1970 + days/365. Assert a real mid-year date with a
    // time-of-day round-trips through the module's own inverse.
    for s in [
        "D:20260516123456Z",
        "D:20240229080000Z", // leap day — old code could never emit 0229
        "D:20250301000001Z", // day after non-leap Feb
        "D:19991231235959Z",
        "D:20000101000000Z", // leap-century boundary
    ] {
        let epoch = parse_pdf_date_to_epoch(s).expect("parse fixture");
        assert!(epoch >= 0);
        assert_eq!(
            pdf_date_from_unix_secs(epoch as u64),
            s,
            "format/parse round-trip must be exact for {s}"
        );
    }
}

#[test]
fn format_pdf_date_utc_is_well_formed_and_current() {
    let d = format_pdf_date_utc();
    assert!(d.starts_with("D:") && d.ends_with('Z') && d.len() == 17);
    // Year is the real current year, not a leap-drifted
    // 1970+days/365. Derive the expected year from the system
    // clock (independently of the code under test) so this never
    // becomes a hard-coded calendar time-bomb and tolerates a
    // year-boundary / clock-skew race with a ±1 window.
    let yr: i64 = d[2..6].parse().expect("year digits");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock before UNIX epoch")
        .as_secs();
    // 31_556_952 = mean Gregorian year length in seconds.
    let approx_year = 1970 + (now / 31_556_952) as i64;
    assert!(
        (approx_year - 1..=approx_year + 1).contains(&yr),
        "year {yr} in {d} is not within ±1 of the current year (~{approx_year})"
    );
    // Month/day are real (not the old constant 0101 unless it truly is).
    let mo: u32 = d[6..8].parse().unwrap();
    let dy: u32 = d[8..10].parse().unwrap();
    assert!((1..=12).contains(&mo) && (1..=31).contains(&dy));
    // Must round-trip back to the same instant.
    let e = parse_pdf_date_to_epoch(&d).expect("self-parse");
    assert_eq!(pdf_date_from_unix_secs(e as u64), d);
}

#[test]
fn test_a_time_outside_the_pdf_date_range_is_an_error_not_a_nearby_date() {
    assert!(format_pdf_date_at(Some(-1)).is_err());
    assert!(format_pdf_date_at(Some(MAX_PDF_DATE_UNIX_SECS + 1)).is_err());
    assert_eq!(format_pdf_date_at(Some(MAX_PDF_DATE_UNIX_SECS)).unwrap(), "D:99991231235959Z");
}
