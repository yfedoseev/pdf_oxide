use super::*;

#[test]
fn plain_titles_pass_through() {
    assert_eq!(slugify_title("Patient A"), "Patient-A");
    assert_eq!(slugify_title("Chapter 1"), "Chapter-1");
    assert_eq!(slugify_title("Already-Safe_Name.v2"), "Already-Safe_Name.v2");
}

#[test]
fn forbidden_and_path_chars_become_dash_collapsed() {
    assert_eq!(slugify_title(r#"Patient B / X-Ray"#), "Patient-B-X-Ray");
    assert_eq!(slugify_title(r#"a:*?"<>|\\/b"#), "a-b");
    assert_eq!(slugify_title("a\u{0007}\u{0000}b"), "a-b"); // control chars
    assert_eq!(slugify_title("a\t\n  b"), "a-b"); // whitespace run
    assert_eq!(slugify_title("a---b   c"), "a-b-c"); // collapse runs
}

#[test]
fn empty_and_whitespace_become_untitled() {
    assert_eq!(slugify_title(""), "untitled");
    assert_eq!(slugify_title("    "), "untitled");
    assert_eq!(slugify_title("\t\n"), "untitled");
    assert_eq!(slugify_title("///"), "untitled");
    assert_eq!(slugify_title("- - -"), "untitled");
}

#[test]
fn trailing_dot_and_space_stripped() {
    assert_eq!(slugify_title("report."), "report");
    assert_eq!(slugify_title("report . "), "report");
    assert_eq!(slugify_title("name..."), "name");
}

#[test]
fn windows_reserved_names_are_prefixed_case_insensitive() {
    assert_eq!(slugify_title("CON"), "_CON");
    assert_eq!(slugify_title("con"), "_con");
    assert_eq!(slugify_title("CoM1"), "_CoM1");
    assert_eq!(slugify_title("LPT9"), "_LPT9");
    // Not reserved: COM10, a CON substring.
    assert_eq!(slugify_title("COM10"), "COM10");
    assert_eq!(slugify_title("CONTRACT"), "CONTRACT");
}

#[test]
fn truncates_at_byte_budget_without_splitting_codepoints() {
    let long = "x".repeat(200);
    assert_eq!(slugify_title(&long).len(), DEFAULT_MAX_SLUG_BYTES);

    // Multibyte: 'é' is 2 bytes; budget 5 must not split it.
    let s = slugify_title_with("ééééé", 5);
    assert!(s.is_char_boundary(s.len()));
    assert!(s.len() <= 5);
    assert!(!s.is_empty());

    // A budget that would land mid-codepoint never panics and
    // never yields invalid UTF-8 (String guarantees this; assert
    // the boundary logic held).
    for b in 1..12 {
        let r = slugify_title_with("αβγδε", b);
        assert!(r.is_char_boundary(r.len()));
        assert!(!r.is_empty());
    }
}

#[test]
fn zero_budget_falls_back_to_default() {
    assert_eq!(slugify_title_with(&"y".repeat(300), 0).len(), DEFAULT_MAX_SLUG_BYTES);
}

#[test]
fn pure_and_deterministic() {
    let t = r#"Combined / Record: "Final"."#;
    assert_eq!(slugify_title(t), slugify_title(t));
    // No collision suffixing here — that is the caller's job.
    assert_eq!(slugify_title("Record"), "Record");
    assert_eq!(slugify_title("Record"), "Record");
}

/// Windows takes a name for a device by what stands before its first dot.
#[test]
fn test_a_device_name_with_a_dot_is_not_used() {
    let titles = [
        ("NUL.1", "_NUL.1"),
        ("Con.-Law", "_Con.-Law"),
        ("lpt\u{b9}", "_lpt\u{b9}"),
        ("CONOUT$", "_CONOUT$"),
        ("Console.1", "Console.1"),
        ("1.NUL", "1.NUL"),
    ];
    for (title, slug) in titles {
        assert_eq!(slugify_title(title), slug);
        assert_eq!(safe_attachment_name(title), slug);
    }
    assert_eq!(safe_attachment_name("NUL .txt"), "_NUL .txt");
}

/// Nor does cutting a title to its length leave one, or a dot at the end.
#[test]
fn test_a_cut_title_is_still_a_safe_name() {
    assert_eq!(slugify_title_with("NULL", 3), "_UL");
    assert_eq!(slugify_title_with("ab.c", 3), "ab");
}

/// No name ends with a dot, which would be lost on Windows, whatever stands before it;
/// and none is made of dots alone.
#[test]
fn test_a_name_ends_with_no_dot_or_dash() {
    for (title, slug) in [
        ("a-.", "a"),
        ("a.-.-", "a"),
        ("a . - .", "a"),
        ("-.-a", ".-a"),
    ] {
        assert_eq!(slugify_title(title), slug, "{title}");
    }
    assert_eq!(slugify_title(".-."), slugify_title(""));
    assert_eq!(slugify_title("..-"), slugify_title(""));
}
