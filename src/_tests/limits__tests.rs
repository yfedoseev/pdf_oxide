use super::*;

#[test]
fn test_ordinary_sizes_pass_and_their_length_is_the_product() {
    assert_eq!(sample_buffer_len(4960, 7016, 3, "t").unwrap(), 4960 * 7016 * 3);
    assert_eq!(sample_buffer_len(0, 7016, 3, "t").unwrap(), 0);
}

#[test]
fn test_over_the_limit_is_an_error_naming_the_size() {
    let e = sample_buffer_len(300_000, 300_000, 1, "grey").unwrap_err();
    assert!(e.to_string().contains("300000x300000"), "{e}");
}

#[test]
fn test_overflow_is_an_error_not_a_wrapped_length() {
    assert!(sample_buffer_len(u32::MAX, u32::MAX, usize::MAX, "t").is_err());
}

/// The content of a form is held while the forms it draws are walked, and no longer.
#[test]
fn test_forms_within_one_another_have_a_bounded_content_together() {
    const STREAM: usize = 200 * 1024 * 1024;
    crate::extractors::warnings::drain_global_warnings();
    let form = |id| Some(crate::object::ObjectRef::new(id, 0));
    let mut budget = FormBudget::default();
    // Side by side there may be as many as the page has.
    for id in 1..=10 {
        assert!(budget.enter(form(id)) && budget.read_content(STREAM), "{id}");
        budget.leave();
    }
    assert!(budget.enter(form(11)) && budget.read_content(STREAM));
    assert!(budget.enter(form(12)) && budget.read_content(STREAM));
    for id in 13..=14 {
        assert!(budget.enter(form(id)));
        assert!(!budget.read_content(STREAM), "{id}");
        assert_eq!(budget.depth(), 2);
    }
    assert!(budget.enter(form(15)) && budget.read_content(1000));
    let warnings = crate::extractors::warnings::drain_global_warnings();
    let messages: Vec<_> = warnings.into_iter().map(|w| w.message).collect();
    assert_eq!(
        messages,
        ["form XObjects drawn within one another have more than 536870912 bytes of content; the \
          innermost are left out"]
    );
}

/// A name is cut between two characters.
#[test]
fn test_a_name_in_a_graphics_state_is_bounded() {
    let short = "a".repeat(MAX_STATE_NAME_BYTES);
    assert_eq!(name_in_state(short.clone()), short);
    assert_eq!(name_in_state(format!("{short}b")), short);
    let wide = name_in_state(format!("a{}", "\u{20ac}".repeat(5000)));
    assert_eq!(wide, format!("a{}", "\u{20ac}".repeat(1365)));
}
