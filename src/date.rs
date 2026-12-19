//! PDF date strings (ISO 32000-1 §7.9.4): `D:YYYYMMDDHHmmSSOHH'mm'`.

use std::fmt;

/// A date as a PDF date string gives it (§7.9.4). Every field after the year
/// is optional in the string and defaults here as the clause says: month and
/// day to 1, hour, minute and second to 0. `offset_minutes` is the offset of
/// local time from UT, `None` when the string states no relationship.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct PdfDate {
    /// Year, `YYYY`.
    pub year: u32,
    /// Month, 1–12.
    pub month: u32,
    /// Day, 1–31.
    pub day: u32,
    /// Hour, 0–23.
    pub hour: u32,
    /// Minute, 0–59.
    pub minute: u32,
    /// Second, 0–59.
    pub second: u32,
    /// Local time's offset from UT in minutes (`Z` is 0); `None` when unknown.
    pub offset_minutes: Option<i32>,
}

impl PdfDate {
    /// Parse a PDF date string. The `D:` prefix is optional (§7.9.4 makes it
    /// recommended), and the apostrophe after the offset hours may be absent.
    /// `None` when the string does not start with a four-digit year or a
    /// field is out of range.
    pub fn parse(s: &str) -> Option<Self> {
        let d = crate::compliance::dates::parse_pdf_date(s)?;
        let date = Self {
            year: d.year,
            month: d.month,
            day: d.day,
            hour: d.hour,
            minute: d.minute,
            second: d.second,
            offset_minutes: d.offset_minutes,
        };
        let valid = (1..=12).contains(&date.month)
            && (1..=31).contains(&date.day)
            && date.hour <= 23
            && date.minute <= 59
            && date.second <= 59
            && date.offset_minutes.is_none_or(|m| m.abs() < 24 * 60);
        valid.then_some(date)
    }

    /// Seconds since 1970-01-01T00:00:00 UT, taking a date with no stated
    /// offset as UT.
    pub fn unix_timestamp(&self) -> i64 {
        // Days from civil (Howard Hinnant's algorithm).
        let y = i64::from(self.year) - i64::from(self.month <= 2);
        let era = y.div_euclid(400);
        let yoe = y - era * 400;
        let m = i64::from(self.month);
        let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + i64::from(self.day) - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = era * 146_097 + doe - 719_468;
        days * 86_400
            + i64::from(self.hour) * 3600
            + i64::from(self.minute) * 60
            + i64::from(self.second)
            - i64::from(self.offset_minutes.unwrap_or(0)) * 60
    }
}

/// The date in PDF form, `D:YYYYMMDDHHmmSS` followed by `Z`, `+HH'mm'` or
/// `-HH'mm'`, or nothing when the offset is unknown.
impl fmt::Display for PdfDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "D:{:04}{:02}{:02}{:02}{:02}{:02}",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )?;
        match self.offset_minutes {
            None => Ok(()),
            Some(0) => write!(f, "Z"),
            Some(m) => write!(
                f,
                "{}{:02}'{:02}'",
                if m < 0 { '-' } else { '+' },
                m.abs() / 60,
                m.abs() % 60
            ),
        }
    }
}
