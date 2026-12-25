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

impl DateParts {
    /// The date itself, unless a field is out of its range.
    fn if_it_exists(self) -> Option<Self> {
        let exists = (1..=12).contains(&self.month)
            && (1..=days_in_month(self.year, self.month)).contains(&self.day)
            && self.hour <= 23
            && self.minute <= 59
            && self.second <= 59;
        exists.then_some(self)
    }
}

fn digits(s: &[u8], at: usize, len: usize) -> Option<u32> {
    let field = s.get(at..at + len)?;
    field
        .iter()
        .try_fold(0u32, |v, b| b.is_ascii_digit().then(|| v * 10 + u32::from(b - b'0')))
}

/// The number of days of a month, 1 to 12, in the Gregorian calendar.
fn days_in_month(year: u32, month: u32) -> u32 {
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    match month {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Parse `D:YYYYMMDDHHmmSSOHH'mm'`, every part after the year optional and a
/// time zone only after the hour (ISO 32000-1 §7.9.4). `None` when a field is
/// out of its range or what follows the last field is no time zone: the moment
/// meant is not known then.
pub(crate) fn parse_pdf_date(s: &str) -> Option<DateParts> {
    let s = s.trim_matches(|c: char| c.is_whitespace() || c == '\0');
    let b = s.strip_prefix("D:").unwrap_or(s).as_bytes();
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
    let hour = next(2);
    let minute = next(2).unwrap_or(0);
    let second = next(2).unwrap_or(0);
    let offset_minutes = match b.get(at) {
        None => None,
        Some(&sign) => {
            hour?;
            Some(zone_offset(sign, &b[at + 1..])?)
        },
    };
    DateParts {
        year,
        month,
        day,
        hour: hour.unwrap_or(0),
        minute,
        second,
        offset_minutes,
    }
    .if_it_exists()
}

/// The offset in minutes of a PDF date's time zone: `sign` is `Z`, `+` or `-`
/// and `rest` is `HH'mm'`, whose minutes and apostrophes may be missing. After
/// `Z` the hours may be missing too, and an offset other than zero is refused.
fn zone_offset(sign: u8, rest: &[u8]) -> Option<i32> {
    fn after_quote(b: &[u8]) -> &[u8] {
        b.strip_prefix(b"'").unwrap_or(b)
    }
    if sign == b'Z' && after_quote(rest).is_empty() {
        return Some(0);
    }
    let hours = digits(rest, 0, 2)?;
    let rest = after_quote(&rest[2..]);
    let minutes = if rest.is_empty() {
        0
    } else {
        digits(rest, 0, 2).filter(|_| after_quote(&rest[2..]).is_empty())?
    };
    if hours > 23 || minutes > 59 {
        return None;
    }
    let offset = i32::try_from(hours * 60 + minutes).ok()?;
    match sign {
        b'+' => Some(offset),
        b'-' => Some(-offset),
        b'Z' if offset == 0 => Some(0),
        _ => None,
    }
}

/// Parse an XMP date, `YYYY[-MM[-DD[Thh:mm[:ss[.s+]][TZD]]]]`; `None` when a
/// field is out of its range or anything else follows the last one. A leap
/// second, which a PDF date has no number for, is the second before it.
pub(crate) fn parse_xmp_date(s: &str) -> Option<DateParts> {
    let b = s.trim().as_bytes();
    let year = digits(b, 0, 4)?;
    let mut at = 4;
    let mut next = |separator: u8| match b.get(at) {
        Some(&found) if found == separator => {
            at += 3;
            digits(b, at - 2, 2).map(Some)
        },
        _ => Some(None),
    };
    let month = next(b'-')?;
    let day = if month.is_some() { next(b'-')? } else { None };
    let hour = if day.is_some() { next(b'T')? } else { None };
    let minute = if hour.is_some() {
        Some(next(b':')??)
    } else {
        None
    };
    let second = if minute.is_some() { next(b':')? } else { None };
    if second.is_some() && b.get(at) == Some(&b'.') {
        let fraction = b[at + 1..].iter().take_while(|c| c.is_ascii_digit());
        let length = fraction.count();
        if length == 0 {
            return None;
        }
        at += 1 + length;
    }
    let offset_minutes = match b.get(at..)? {
        [] => None,
        _ if minute.is_none() => return None,
        b"Z" => Some(0),
        &[sign @ (b'+' | b'-'), ref zone @ ..] if zone.len() == 5 && zone[2] == b':' => {
            let (h, m) = (digits(zone, 0, 2)?, digits(zone, 3, 2)?);
            if h > 23 || m > 59 {
                return None;
            }
            let v = i32::try_from(h * 60 + m).ok()?;
            Some(if sign == b'-' { -v } else { v })
        },
        _ => return None,
    };
    let (hour, minute) = (hour.unwrap_or(0), minute.unwrap_or(0));
    let second = match second {
        // The last minute of a day, in UT, is the one that may have 61.
        Some(60) => {
            let local = i32::try_from(hour * 60 + minute).ok()?;
            let ut = (local - offset_minutes.unwrap_or(0)).rem_euclid(24 * 60);
            (ut == 24 * 60 - 1).then_some(59)?
        },
        second => second.unwrap_or(0),
    };
    DateParts {
        year,
        month: month.unwrap_or(1),
        day: day.unwrap_or(1),
        hour,
        minute,
        second,
        offset_minutes,
    }
    .if_it_exists()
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
#[path = "_tests/dates__tests.rs"]
mod tests;
