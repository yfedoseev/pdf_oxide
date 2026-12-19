//! PDF date-string parsing (ISO 32000-1 §7.9.4 "Dates").
//!
//! PDF dates look like `D:YYYYMMDDHHmmSSOHH'mm'` where `O` is the UTC
//! offset sign (`+`, `-`, or `Z` for UTC). Trailing components after
//! the year are optional; missing ones default to zero/UTC.
//!
//! Shared by the signature code (the /M entry of a signature dictionary) and
//! the annotation getters, which serve numeric timestamps rather than the raw
//! string. It is also the one place the library reads the clock and writes
//! dates: the PDF dates of signatures and modification stamps, the ISO 8601
//! dates of XMP metadata, the RFC 3339 time of the cryptographic inventory,
//! and the local date and time a page template draws.
#![cfg_attr(not(feature = "signatures"), allow(dead_code))]

/// Parse a PDF date string into a Unix timestamp (seconds since epoch).
///
/// Returns `None` if the string doesn't match the PDF date grammar.
/// Leading `D:` prefix is optional (as seen in some producers). Time
/// components are optional and default to zero. Timezone defaults to
/// UTC when absent.
pub fn parse_pdf_date_to_epoch(s: &str) -> Option<i64> {
    let raw = s.strip_prefix("D:").unwrap_or(s);
    let bytes = raw.as_bytes();
    if bytes.len() < 4 {
        return None;
    }

    let year = parse_digits(bytes, 0, 4)?;
    let month = parse_digits(bytes, 4, 2).unwrap_or(1);
    let day = parse_digits(bytes, 6, 2).unwrap_or(1);
    let hour = parse_digits(bytes, 8, 2).unwrap_or(0);
    let minute = parse_digits(bytes, 10, 2).unwrap_or(0);
    let second = parse_digits(bytes, 12, 2).unwrap_or(0);

    // Offset handling starts after the seconds field.
    let tz_offset = parse_offset(bytes, 14)?;

    let days = days_from_civil(year, month, day)?;
    let seconds_utc =
        days * 86_400 + i64::from(hour) * 3600 + i64::from(minute) * 60 + i64::from(second);

    // PDF offsets are local - UTC; subtract to convert the local wall
    // time into UTC epoch seconds.
    Some(seconds_utc - tz_offset)
}

fn parse_digits(bytes: &[u8], start: usize, len: usize) -> Option<u32> {
    if start + len > bytes.len() {
        return None;
    }
    let mut value: u32 = 0;
    for b in &bytes[start..start + len] {
        if !b.is_ascii_digit() {
            return None;
        }
        value = value * 10 + u32::from(*b - b'0');
    }
    Some(value)
}

fn parse_offset(bytes: &[u8], start: usize) -> Option<i64> {
    if start >= bytes.len() {
        return Some(0);
    }
    match bytes[start] {
        b'Z' => Some(0),
        sign @ (b'+' | b'-') => {
            let hours = parse_digits(bytes, start + 1, 2)?;
            // Minutes can be `mm'` or `mm'mm'` variants; we skip the
            // apostrophe and read two more digits if present.
            let minutes_start = start + 3;
            let minutes_start = if bytes.get(minutes_start) == Some(&b'\'') {
                minutes_start + 1
            } else {
                minutes_start
            };
            let minutes = parse_digits(bytes, minutes_start, 2).unwrap_or(0);
            let total = i64::from(hours) * 3600 + i64::from(minutes) * 60;
            Some(if sign == b'-' { -total } else { total })
        },
        _ => Some(0),
    }
}

/// Days from 1970-01-01 to the given civil date, following the
/// "date algorithms" by Howard Hinnant (public domain).
fn days_from_civil(year: u32, month: u32, day: u32) -> Option<i64> {
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let y = if month <= 2 {
        i64::from(year) - 1
    } else {
        i64::from(year)
    };
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let m = i64::from(month);
    let doy = ((153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + i64::from(day) - 1) as u64;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe as i64 - 719_468)
}

/// Civil date `(year, month, day)` from days since 1970-01-01 — the
/// exact inverse of [`days_from_civil`] (Howard Hinnant, public
/// domain). Leap-year-correct for all dates.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
                                                   // Parens make the cast apply to the whole `if` (both arms already
                                                   // share a type, so this is a readability fix, not a behaviour one).
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32; // [1, 12]
    (y + i64::from(m <= 2), m, d)
}

/// Format a Unix timestamp (seconds since 1970-01-01 UTC) as a
/// PDF date string `D:YYYYMMDDHHmmSSZ` (ISO 32000-1 §7.9.4). Pure
/// and leap-year-correct — replaces the prior buggy code that
/// hard-coded month/day to `0101` and approximated the year as
/// `1970 + days/365`.
pub(crate) fn pdf_date_from_unix_secs(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let tod = secs % 86_400;
    let (y, m, d) = civil_from_days(days);
    format!(
        "D:{:04}{:02}{:02}{:02}{:02}{:02}Z",
        y,
        m,
        d,
        tod / 3600,
        (tod % 3600) / 60,
        tod % 60
    )
}

/// Seconds since the Unix epoch, now. The one place the signature code reads
/// the clock. `std::time::SystemTime::now()` panics on
/// `wasm32-unknown-unknown`, which has no clock in `std`; there the time
/// comes from the host's `Date`.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(crate) fn now_unix_secs() -> i64 {
    (js_sys::Date::now() / 1000.0).floor() as i64
}

/// Seconds since the Unix epoch, now (see the wasm variant).
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(crate) fn now_unix_secs() -> i64 {
    use std::time::SystemTime;
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

/// Seconds and nanoseconds since the Unix epoch, now: [`now_unix_secs`]
/// with the fraction of the second. The host's `Date` counts milliseconds,
/// so on `wasm32-unknown-unknown` the fraction is whole milliseconds.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
pub(crate) fn now_unix_secs_nanos() -> (i64, u32) {
    let ms = js_sys::Date::now().floor() as i64;
    (ms.div_euclid(1000), (ms.rem_euclid(1000) * 1_000_000) as u32)
}

/// Seconds and nanoseconds since the Unix epoch, now (see the wasm variant).
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(crate) fn now_unix_secs_nanos() -> (i64, u32) {
    use std::time::SystemTime;
    let since = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    (since.as_secs() as i64, since.subsec_nanos())
}

/// The civil date and time of `secs` Unix seconds: year, month, day, hour,
/// minute, second. Any `i64`, before 1970 included.
fn civil_from_unix_secs(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    let tod = secs.rem_euclid(86_400) as u32;
    (y, m, d, tod / 3600, tod % 3600 / 60, tod % 60)
}

/// A year as ISO 8601 writes it: four digits from 0 to 9999, and a sign
/// and at least four digits outside them (`-0001`, `+10000`).
fn iso_year(y: i64) -> String {
    if (0..=9999).contains(&y) {
        format!("{y:04}")
    } else {
        format!("{y:+05}")
    }
}

/// `secs` Unix seconds as an ISO 8601 date and time in UTC to the second,
/// `YYYY-MM-DDTHH:MM:SSZ`: the form XMP dates are written in.
pub(crate) fn iso_utc_from_unix_secs(secs: i64) -> String {
    let (y, mo, d, h, mi, s) = civil_from_unix_secs(secs);
    format!("{}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z", iso_year(y))
}

/// `secs` Unix seconds and `nanos` as an RFC 3339 time at UTC, written
/// `+00:00`, with as many digits of fraction as the time needs: none for a
/// whole second, then 3, 6 or 9 for whole milli-, micro- or nanoseconds.
pub(crate) fn rfc3339_utc(secs: i64, nanos: u32) -> String {
    let (y, mo, d, h, mi, s) = civil_from_unix_secs(secs);
    let fraction = if nanos == 0 {
        String::new()
    } else if nanos.is_multiple_of(1_000_000) {
        format!(".{:03}", nanos / 1_000_000)
    } else if nanos.is_multiple_of(1_000) {
        format!(".{:06}", nanos / 1_000)
    } else {
        format!(".{nanos:09}")
    };
    format!("{}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}{fraction}+00:00", iso_year(y))
}

/// The local date `YYYY-MM-DD` and time `HH:MM` at `secs` Unix seconds,
/// `offset` seconds east of UTC.
fn local_date_and_time_at(secs: i64, offset: i32) -> (String, String) {
    let (y, mo, d, h, mi, _) = civil_from_unix_secs(secs + i64::from(offset));
    (format!("{}-{mo:02}-{d:02}", iso_year(y)), format!("{h:02}:{mi:02}"))
}

/// The system's UTC offset in seconds at `secs` Unix seconds, from the zone
/// files, `TZ` and the system's zone name, read in Rust: never through the C
/// library's `localtime`, which keeps global zone state and does not take
/// the standard library's environment lock, so it races a Rust thread that
/// calls `std::env::set_var`. (A host thread that sets the environment
/// through the C library races any read of it, Rust's included.) Where the
/// zone cannot be read, the date is UTC: see [`utc_with_a_warning`].
#[cfg(not(target_arch = "wasm32"))]
fn local_offset_secs(secs: i64) -> i32 {
    jiff::tz::TimeZone::try_system()
        .ok()
        .and_then(|zone| offset_in(&zone, secs))
        .unwrap_or_else(utc_with_a_warning)
}

/// The offset of `zone` in seconds at `secs` Unix seconds; one value even in
/// a daylight-saving change, an instant having one local time.
#[cfg(not(target_arch = "wasm32"))]
fn offset_in(zone: &jiff::tz::TimeZone, secs: i64) -> Option<i32> {
    jiff::Timestamp::from_second(secs)
        .ok()
        .map(|at| zone.to_offset(at).seconds())
}

/// The host's UTC offset in seconds at `secs` Unix seconds, from its `Date`:
/// `getTimezoneOffset` counts minutes west of UTC.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn local_offset_secs(secs: i64) -> i32 {
    let at = js_sys::Date::new_0();
    at.set_time(secs as f64 * 1000.0);
    let west = at.get_timezone_offset();
    if west.is_finite() {
        (-west * 60.0).round() as i32
    } else {
        utc_with_a_warning()
    }
}

/// A wasm32 target other than `wasm32-unknown-unknown` (WASI, Emscripten):
/// no zone is read, so local dates are UTC.
#[cfg(all(target_arch = "wasm32", not(target_os = "unknown")))]
fn local_offset_secs(_secs: i64) -> i32 {
    utc_with_a_warning()
}

/// Offset zero, for a system whose time zone cannot be read (a WASI
/// runtime, a host with no zone data): local dates are UTC, as they were
/// before, and a warning says so once.
fn utc_with_a_warning() -> i32 {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        log::warn!("the local time zone cannot be read; local dates are written in UTC")
    });
    0
}

/// The local date `YYYY-MM-DD` and time `HH:MM` now.
pub(crate) fn local_date_and_time_now() -> (String, String) {
    let now = now_unix_secs();
    local_date_and_time_at(now, local_offset_secs(now))
}

/// The last Unix second a PDF date can name: `D:99991231235959Z`, the year
/// being four digits (§7.9.4).
pub(crate) const MAX_PDF_DATE_UNIX_SECS: i64 = 253_402_300_799;

/// A PDF date string for `time` (Unix seconds), or for now when it is `None`.
/// The single source for signature `/M` dates.
///
/// A given time before 1970 or past year 9999 has no PDF date here and is an
/// error, not a nearby date.
pub(crate) fn format_pdf_date_at(time: Option<i64>) -> crate::error::Result<String> {
    match time {
        Some(t) if !(0..=MAX_PDF_DATE_UNIX_SECS).contains(&t) => {
            Err(crate::error::Error::InvalidPdf(format!(
                "signing time {t} has no PDF date (years 1970 to 9999 only)"
            )))
        },
        Some(t) => Ok(pdf_date_from_unix_secs(t as u64)),
        None => Ok(format_pdf_date_utc()),
    }
}

/// Current UTC time as a PDF date string (the clock, held within the range a
/// PDF date can name).
pub(crate) fn format_pdf_date_utc() -> String {
    pdf_date_from_unix_secs(now_unix_secs().clamp(0, MAX_PDF_DATE_UNIX_SECS) as u64)
}

#[cfg(test)]
mod tests {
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
}
