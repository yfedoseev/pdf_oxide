use super::*;

#[test]
fn test_findings_are_listed_up_to_a_number() {
    let listed = |count: usize| {
        let mut findings = Vec::new();
        for finding in 0..count {
            add_finding(&mut findings, finding.to_string(), |rest| rest);
        }
        (findings.len(), findings.pop())
    };
    assert_eq!(listed(MAX_FINDINGS), (MAX_FINDINGS, Some("99999".to_string())));
    let rest = "there are more than 100000 findings; the others are not listed";
    assert_eq!(listed(MAX_FINDINGS + 1), (MAX_FINDINGS + 1, Some(rest.to_string())));
    assert_eq!(listed(MAX_FINDINGS + 9), (MAX_FINDINGS + 1, Some(rest.to_string())));
}

#[test]
fn test_what_a_finding_quotes_is_cut() {
    let whole = "a".repeat(MAX_FINDING_BYTES);
    assert_eq!(finding_text(whole.clone()), whole);
    let long = "a".to_string() + &"\u{e9}".repeat(MAX_FINDING_BYTES);
    let cut = "a".to_string() + &"\u{e9}".repeat((MAX_FINDING_BYTES - 1) / 2) + "\u{2026}";
    assert_eq!(finding_text(long), cut);
}
