//! SASLprep (RFC 4013), the stringprep profile (RFC 3454) a revision 5 or 6
//! password is prepared with before it is hashed (ISO 32000-2:2020
//! §7.6.4.3.3).
//!
//! The steps are RFC 4013 §2 in order: map, normalise with NFKC, refuse the
//! prohibited characters, check the bidirectional rule, and refuse code
//! points unassigned in Unicode 3.2. The tables are RFC 3454's, by section.

use unicode_bidi::{bidi_class, BidiClass};
use unicode_normalization::UnicodeNormalization;

/// Prepare `s` with SASLprep, or `None` when it holds a character the profile
/// prohibits or breaks the bidirectional rule.
pub(crate) fn saslprep(s: &str) -> Option<String> {
    // §2.1: non-ASCII space (C.1.2) maps to SPACE, and B.1 to nothing.
    // ZERO WIDTH SPACE is in both tables; it maps to SPACE, as the deployed
    // implementations map it, so a password hashes as theirs does.
    let mapped: String = s
        .chars()
        .map(|c| if non_ascii_space(c) { ' ' } else { c })
        .filter(|&c| !mapped_to_nothing(c))
        .collect();
    // §2.2: Unicode normalisation form KC.
    let normalized: String = mapped.nfkc().collect();
    // §2.3 prohibited output, §2.5 unassigned code points.
    if normalized.chars().any(|c| prohibited(c) || unassigned(c)) {
        return None;
    }
    // §2.4, RFC 3454 §6.
    if prohibited_bidi(&normalized) {
        return None;
    }
    Some(normalized)
}

/// RFC 3454 B.1: commonly mapped to nothing.
fn mapped_to_nothing(c: char) -> bool {
    matches!(
        c as u32,
        0x00AD
            | 0x034F
            | 0x1806
            | 0x180B..=0x180D
            | 0x200B..=0x200D
            | 0x2060
            | 0xFE00..=0xFE0F
            | 0xFEFF
    )
}

/// RFC 3454 C.1.2: non-ASCII space characters.
fn non_ascii_space(c: char) -> bool {
    matches!(c as u32, 0x00A0 | 0x1680 | 0x2000..=0x200B | 0x202F | 0x205F | 0x3000)
}

/// RFC 4013 §2.3: the prohibited output, RFC 3454 C.1.2 and C.2.1–C.9 (C.5,
/// the surrogates, cannot occur in a `char`).
fn prohibited(c: char) -> bool {
    let u = c as u32;
    non_ascii_space(c)
        // C.2.1 ASCII control characters.
        || matches!(u, 0x0000..=0x001F | 0x007F)
        // C.2.2 non-ASCII control characters.
        || matches!(
            u,
            0x0080..=0x009F
                | 0x06DD
                | 0x070F
                | 0x180E
                | 0x200C
                | 0x200D
                | 0x2028
                | 0x2029
                | 0x2060..=0x2063
                | 0x206A..=0x206F
                | 0xFEFF
                | 0xFFF9..=0xFFFC
                | 0x1D173..=0x1D17A
        )
        // C.3 private use.
        || matches!(u, 0xE000..=0xF8FF | 0xF0000..=0xFFFFD | 0x100000..=0x10FFFD)
        // C.4 non-character code points.
        || matches!(u, 0xFDD0..=0xFDEF)
        || (u & 0xFFFE) == 0xFFFE
        // C.6 inappropriate for plain text.
        || matches!(u, 0xFFF9..=0xFFFD)
        // C.7 inappropriate for canonical representation.
        || matches!(u, 0x2FF0..=0x2FFB)
        // C.8 change display properties or deprecated.
        || matches!(u, 0x0340 | 0x0341 | 0x200E | 0x200F | 0x202A..=0x202E | 0x206A..=0x206F)
        // C.9 tagging characters.
        || matches!(u, 0xE0001 | 0xE0020..=0xE007F)
}

/// RFC 3454 A.1: unassigned in Unicode 3.2.
fn unassigned(c: char) -> bool {
    let u = c as u32;
    let table = super::saslprep_unassigned::UNASSIGNED;
    let i = table.partition_point(|&(_, end)| end < u);
    table.get(i).is_some_and(|&(start, _)| start <= u)
}

/// RFC 3454 §6: a string with a right-to-left character (D.1) holds no
/// left-to-right character (D.2), and begins and ends with a right-to-left
/// one.
fn prohibited_bidi(s: &str) -> bool {
    let rtl = |c: char| matches!(bidi_class(c), BidiClass::R | BidiClass::AL);
    if !s.chars().any(rtl) {
        return false;
    }
    s.chars().any(|c| bidi_class(c) == BidiClass::L)
        || !s.chars().next().is_some_and(rtl)
        || !s.chars().last().is_some_and(rtl)
}

#[cfg(test)]
mod tests {
    use super::saslprep;

    /// RFC 4013 §3, the profile's own examples.
    #[test]
    fn test_rfc_4013_examples() {
        assert_eq!(saslprep("I\u{00AD}X").as_deref(), Some("IX"));
        assert_eq!(saslprep("user").as_deref(), Some("user"));
        assert_eq!(saslprep("USER").as_deref(), Some("USER"));
        assert_eq!(saslprep("\u{00AA}").as_deref(), Some("a"));
        assert_eq!(saslprep("\u{2168}").as_deref(), Some("IX"));
        assert_eq!(saslprep("\u{0007}"), None);
        assert_eq!(saslprep("\u{0627}\u{0031}"), None);
    }

    /// Every Unicode scalar value, alone, prepares as the reference
    /// implementation prepares it; and so does every fourth between
    /// left-to-right and between right-to-left letters.
    #[test]
    fn test_matches_the_reference_on_every_character() {
        for u in 0..=0x10FFFFu32 {
            let Some(c) = char::from_u32(u) else { continue };
            let contexts = if u % 4 == 0 {
                vec![
                    c.to_string(),
                    format!("a{c}b"),
                    format!("\u{05D0}{c}\u{05D0}"),
                ]
            } else {
                vec![c.to_string()]
            };
            for s in contexts {
                let reference = stringprep::saslprep(&s).ok().map(|p| p.into_owned());
                assert_eq!(saslprep(&s), reference, "U+{u:04X} in {s:?}");
            }
        }
    }
}
