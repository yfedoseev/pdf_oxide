use super::*;

#[test]
fn test_is_continuation_hyphen_basic() {
    assert!(HyphenationHandler::is_continuation_hyphen("Govern-"));
    assert!(HyphenationHandler::is_continuation_hyphen("content-"));
    assert!(HyphenationHandler::is_continuation_hyphen("word-  ")); // with trailing space
}

#[test]
fn test_is_continuation_hyphen_negative() {
    assert!(!HyphenationHandler::is_continuation_hyphen("- bullet"));
    assert!(!HyphenationHandler::is_continuation_hyphen(""));
    assert!(!HyphenationHandler::is_continuation_hyphen("no hyphen"));
    assert!(!HyphenationHandler::is_continuation_hyphen("123-")); // number before hyphen
}

#[test]
fn test_is_continuation_hyphen_soft_hyphen() {
    // Soft hyphen (U+00AD) should be treated as continuation
    assert!(HyphenationHandler::is_continuation_hyphen("Govern\u{00AD}"));
    assert!(HyphenationHandler::is_continuation_hyphen("busi\u{00AD}"));
    assert!(HyphenationHandler::is_continuation_hyphen("word\u{00AD}  ")); // with trailing space
}

#[test]
fn test_is_continuation_hyphen_soft_hyphen_negative() {
    // Soft hyphen without alphabetic char before should not be continuation
    assert!(!HyphenationHandler::is_continuation_hyphen("123\u{00AD}"));
    assert!(!HyphenationHandler::is_continuation_hyphen("\u{00AD}")); // just soft hyphen
}

fn attesting(words: &[&str]) -> HyphenationHandler {
    HyphenationHandler::new()
        .with_compounds(Some(std::sync::Arc::new(words.iter().map(|w| w.to_string()).collect())))
}

/// A compound is one the document draws with its hyphen mid-line, not
/// one that starts with a familiar English prefix.
#[test]
fn test_is_compound_word_reads_the_documents_own_spelling() {
    let handler = attesting(&["self-regulation", "out-of-scope"]);
    assert!(handler.is_compound_word("self", "regulation"));
    assert!(handler.is_compound_word("Out", "of-scope"));
    assert!(!handler.is_compound_word("non", "linear"));
    assert!(!HyphenationHandler::new().is_compound_word("self", "regulation"));
}

#[test]
fn test_process_line_pair_join() {
    let handler = HyphenationHandler::new();
    let (result, consumed) = handler.process_line_pair("Govern-", "ment of the");
    assert!(consumed);
    assert_eq!(result, "Government of the");
}

#[test]
fn test_process_line_pair_preserve_compound() {
    let handler = attesting(&["self-regulation"]);
    let (result, consumed) = handler.process_line_pair("self-", "regulation");
    assert!(!consumed, "the document writes self-regulation");
    assert_eq!(result, "self-");
}

/// Wraps outside any list of English words join: the line-end hyphen is
/// a wrap unless the document says otherwise.
#[test]
fn test_genuine_wraps_join_in_any_language() {
    let handler = HyphenationHandler::new();
    for (head, tail, joined) in [
        ("infra-", "structure", "infrastructure"),
        ("yester-", "day", "yesterday"),
        ("Ver-", "kehr", "Verkehr"),
        ("infor-", "mation", "information"),
    ] {
        let (result, consumed) = handler.process_line_pair(head, tail);
        assert!(consumed, "{head}{tail}");
        assert_eq!(result, joined);
    }
}

#[test]
fn test_process_line_pair_soft_hyphen() {
    let handler = HyphenationHandler::new();
    // Soft hyphen should ALWAYS join (never a compound word marker)
    let (result, consumed) = handler.process_line_pair("busi\u{00AD}", "ness today");
    assert!(consumed);
    assert_eq!(result, "business today");
}

#[test]
fn test_process_line_pair_soft_hyphen_always_joins() {
    let handler = HyphenationHandler::new();
    // Even compound-looking words with soft hyphen should join
    // because soft hyphen is ONLY used for optional line breaks
    let (result, consumed) = handler.process_line_pair("self\u{00AD}", "regulation");
    assert!(consumed);
    assert_eq!(result, "selfregulation");
}

#[test]
fn test_process_text_multiple_lines() {
    let handler = HyphenationHandler::new();
    let text = "The Govern-\nment issued a\nstate-\nment today.";
    let result = handler.process_text(text);
    // Should join "Govern-ment" but preserve "state-ment" as separate lines
    // (state-ment is a common word, should be joined)
    assert!(result.contains("Government"));
}

#[test]
fn test_process_text_no_hyphen() {
    let handler = HyphenationHandler::new();
    let text = "Normal text\nwith no hyphens\nat line ends.";
    let result = handler.process_text(text);
    assert_eq!(result, text);
}
