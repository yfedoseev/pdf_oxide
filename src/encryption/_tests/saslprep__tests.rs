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
