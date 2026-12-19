//! PDF dates (ISO 32000-1 §7.9.4) and XMP dates (ISO 8601 as XMP uses it),
//! for mirroring the Info dictionary into XMP (ISO 19005-1 §6.7.3).

/// A date as either form writes it: every field after the year optional in
/// the source, defaulted here; `offset_minutes` is `None` when the source gave
/// no time zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DateParts {
    pub(crate) year: u32,
    pub(crate) month: u32,
    pub(crate) day: u32,
    pub(crate) hour: u32,
    pub(crate) minute: u32,
    pub(crate) second: u32,
    pub(crate) offset_minutes: Option<i32>,
}

fn digits(s: &[u8], at: usize, len: usize) -> Option<u32> {
    let field = s.get(at..at + len)?;
    field
        .iter()
        .try_fold(0u32, |v, b| b.is_ascii_digit().then(|| v * 10 + u32::from(b - b'0')))
}

/// Parse `D:YYYYMMDDHHmmSSOHH'mm'`, every part after the year optional.
pub(crate) fn parse_pdf_date(s: &str) -> Option<DateParts> {
    let b = s.trim().strip_prefix("D:").unwrap_or(s.trim()).as_bytes();
    let year = digits(b, 0, 4)?;
    let mut at = 4;
    let mut next = |len| {
        let v = digits(b, at, len);
        if v.is_some() {
            at += len;
        }
        v
    };
    let month = next(2).unwrap_or(1);
    let day = next(2).unwrap_or(1);
    let hour = next(2).unwrap_or(0);
    let minute = next(2).unwrap_or(0);
    let second = next(2).unwrap_or(0);
    let offset_minutes = match b.get(at) {
        Some(b'Z') => Some(0),
        Some(&sign @ (b'+' | b'-')) => {
            let h = digits(b, at + 1, 2).unwrap_or(0);
            let m = digits(b, at + 4, 2)
                .or_else(|| digits(b, at + 3, 2))
                .unwrap_or(0);
            let v = i32::try_from(h * 60 + m).ok()?;
            Some(if sign == b'-' { -v } else { v })
        },
        _ => None,
    };
    Some(DateParts {
        year,
        month,
        day,
        hour,
        minute,
        second,
        offset_minutes,
    })
}

/// Parse an XMP date, `YYYY[-MM[-DD[Thh:mm[:ss[.s+]][TZD]]]]`.
pub(crate) fn parse_xmp_date(s: &str) -> Option<DateParts> {
    let b = s.trim().as_bytes();
    let year = digits(b, 0, 4)?;
    let month = if b.get(4) == Some(&b'-') {
        digits(b, 5, 2)?
    } else {
        1
    };
    let day = if b.get(7) == Some(&b'-') {
        digits(b, 8, 2)?
    } else {
        1
    };
    let (mut hour, mut minute, mut second, mut offset_minutes) = (0, 0, 0, None);
    if b.get(10) == Some(&b'T') {
        hour = digits(b, 11, 2)?;
        minute = digits(b, 14, 2)?;
        let mut at = 16;
        if b.get(16) == Some(&b':') {
            second = digits(b, 17, 2)?;
            at = 19;
            if b.get(at) == Some(&b'.') {
                at += 1;
                while b.get(at).is_some_and(u8::is_ascii_digit) {
                    at += 1;
                }
            }
        }
        offset_minutes = match b.get(at) {
            Some(b'Z') => Some(0),
            Some(&sign @ (b'+' | b'-')) => {
                let v = i32::try_from(digits(b, at + 1, 2)? * 60 + digits(b, at + 4, 2)?).ok()?;
                Some(if sign == b'-' { -v } else { v })
            },
            _ => None,
        };
    }
    Some(DateParts {
        year,
        month,
        day,
        hour,
        minute,
        second,
        offset_minutes,
    })
}

/// The date as XMP writes it, with seconds, and its time zone when it has one.
pub(crate) fn to_xmp_date(d: DateParts) -> String {
    let zone = match d.offset_minutes {
        None => String::new(),
        Some(0) => "Z".to_string(),
        Some(m) => {
            let sign = if m < 0 { '-' } else { '+' };
            format!("{sign}{:02}:{:02}", m.abs() / 60, m.abs() % 60)
        },
    };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}{zone}",
        d.year, d.month, d.day, d.hour, d.minute, d.second
    )
}

/// Minutes since 1970-01-01 in UTC, taking a date with no zone as UTC.
fn instant(d: DateParts) -> i64 {
    // Days from civil (Howard Hinnant's algorithm).
    let y = i64::from(d.year) - i64::from(d.month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = i64::from(d.month);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + i64::from(d.day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    days * 1440 + i64::from(d.hour) * 60 + i64::from(d.minute) + i64::from(d.second) / 60
        - i64::from(d.offset_minutes.unwrap_or(0))
}

/// Whether a PDF date names a later moment than an XMP date, to the second;
/// `None` when either does not parse.
pub(crate) fn pdf_date_is_later(pdf: &str, xmp: &str) -> Option<bool> {
    let (a, b) = (parse_pdf_date(pdf)?, parse_xmp_date(xmp)?);
    Some((instant(a), a.second) > (instant(b), b.second))
}

/// An XMP date in the PDF date form, `D:YYYYMMDDHHmmSS` with its zone.
pub(crate) fn xmp_date_to_pdf(xmp: &str) -> Option<String> {
    let d = parse_xmp_date(xmp)?;
    let zone = match d.offset_minutes {
        None => String::new(),
        Some(0) => "Z".to_string(),
        Some(m) => {
            format!("{}{:02}'{:02}'", if m < 0 { '-' } else { '+' }, m.abs() / 60, m.abs() % 60)
        },
    };
    Some(format!(
        "D:{:04}{:02}{:02}{:02}{:02}{:02}{zone}",
        d.year, d.month, d.day, d.hour, d.minute, d.second
    ))
}

/// Whether a PDF date and an XMP date name the same moment, to the second.
pub(crate) fn same_moment(pdf: &str, xmp: &str) -> bool {
    match (parse_pdf_date(pdf), parse_xmp_date(xmp)) {
        (Some(a), Some(b)) => instant(a) == instant(b) && a.second == b.second,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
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
}
