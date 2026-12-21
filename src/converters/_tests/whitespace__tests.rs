/// The loops that collapse blank lines and runs of spaces give what the
/// patterns `\n{3,}` and ` {2,}` gave, on strings of newlines, spaces,
/// tabs, letters and a two-byte letter in every mix.
#[test]
fn test_the_whitespace_loops_give_what_the_patterns_gave() {
    let multi_space = Regex::new(r" {2,}").unwrap();
    let pieces = ["\n", " ", "\t", "a", "é", "\r\n"];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..20_000 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let mut s = String::new();
        let mut x = seed;
        for _ in 0..(x % 24) {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            s.push_str(pieces[(x >> 33) as usize % pieces.len()]);
        }
        assert_eq!(normalize_whitespace(&s), RE_MULTI_NEWLINE.replace_all(&s, "\n\n\n"), "{s:?}");
        // The function as it was, with the pattern: a line break is
        // put in only once something has been written.
        let mut by_pattern = String::new();
        for line in s.lines() {
            if !by_pattern.is_empty() {
                by_pattern.push('\n');
            }
            let rest = line.trim_start();
            by_pattern.push_str(&" ".repeat(line.len() - rest.len()));
            by_pattern.push_str(&multi_space.replace_all(rest, " "));
        }
        assert_eq!(normalize_horizontal_whitespace(&s), by_pattern, "{s:?}");
    }
}

use super::*;

/// A wrap closes on letters of any script; a capital after the break
/// still keeps it open, as a proper-noun fragment.
#[test]
fn test_a_wrap_closes_on_letters_of_any_script() {
    for (text, joined) in [
        ("обра-\nзование", "образование"),
        ("μαθη-\nματικά", "μαθηματικά"),
        ("dé-\nveloppement", "développement"),
        ("hyphen-\nété", "hyphenété"),
        ("हिं-\nदी", "हिंदी"),
    ] {
        assert_eq!(dehyphenate_line_breaks(text), joined, "{text}");
    }
    for text in ["Jean-\nPierre", "Жан-\nПьер", "2020-\n2021"] {
        assert_eq!(dehyphenate_line_breaks(text), text, "{text}");
    }
    // Across a change of script the hyphen is a compound's: the break
    // closes and the hyphen stays.
    for (text, joined) in [
        ("α-\nsynuclein", "α-synuclein"),
        ("the φ-\nnodes", "the φ-nodes"),
        ("𝑑-\ndimensional", "𝑑-dimensional"),
    ] {
        assert_eq!(dehyphenate_line_breaks(text), joined, "{text}");
    }
}

#[test]
fn test_dehyphenate_keeps_the_hyphen_of_a_compound_the_document_draws() {
    let words: std::collections::HashSet<String> =
        ["single-pass".to_string(), "out-of-scope".to_string()].into();
    let run = |t: &str| dehyphenate_line_breaks_with_words(t, false, Some(&words));
    assert_eq!(run("a single-\npass method"), "a single-pass method");
    assert_eq!(run("are Out-\nof-scope here"), "are Out-of-scope here");
    assert_eq!(run("the infor-\nmation"), "the information");
    assert_eq!(dehyphenate_line_breaks_with("a single-\npass", false), "a singlepass");
}

#[test]
fn test_dehyphenate_keeping_the_hyphen_closes_only_the_break() {
    assert_eq!(dehyphenate_line_breaks_with("frozen-\nthawed", true), "frozen-thawed");
    assert_eq!(dehyphenate_line_breaks_with("frozen-\nthawed", false), "frozenthawed");
    // What is not a wrap is left as it is either way.
    assert_eq!(dehyphenate_line_breaks_with("co-\nWorker", true), "co-\nWorker");
}

#[test]
fn dehyphenate_rejoins_soft_hyphen_line_break() {
    assert_eq!(dehyphenate_line_breaks("scruti-\nneer"), "scrutineer");
    assert_eq!(dehyphenate_line_breaks("scruti-\r\nneer"), "scrutineer");
    assert_eq!(dehyphenate_line_breaks("scruti-   \n   neer"), "scrutineer");
}

#[test]
fn test_dehyphenate_keeps_the_digits_of_a_hyphenated_number_at_a_line_end() {
    // A hyphenated name with a number, its clause's comma, then the
    // next line: nothing is deleted.
    assert_eq!(dehyphenate_line_breaks("gpt-4,\nwhich"), "gpt-4,\nwhich");
    assert_eq!(dehyphenate_line_breaks("covid-19,\nwhich"), "covid-19,\nwhich");
    // A number on the continuation line is the compound's own.
    assert_eq!(dehyphenate_line_breaks("step-\n2 below"), "step-\n2 below");
    // A citation list in the seam is still skipped.
    assert_eq!(dehyphenate_line_breaks("formu-58,59\nlations"), "formulations");
}

#[test]
fn dehyphenate_rejoins_when_a_citation_sits_in_the_hyphen_seam() {
    // Journal line wrap: `formu-` then the superscript `58,59` then
    // `lations` on the next line. The converters already emit
    // `formulations`; extract_text went through the same cleanup and
    // left `formu-58,59\nlations` because the citation blocked the
    // lowercase-newline rule.
    assert_eq!(dehyphenate_line_breaks("formu-58,59\nlations"), "formulations");
    assert_eq!(dehyphenate_line_breaks("formu-\n58,59\nlations"), "formulations");
    // A lone number on its own line between the halves is set between
    // the lines: the word is joined and the number kept after it.
    assert_eq!(dehyphenate_line_breaks("multi-\n1\nvalued"), "multivalued\n1");
    assert_eq!(
        dehyphenate_line_breaks("in der Um-\n168\ngebung von\nnext line"),
        "in der Umgebung von\n168\nnext line"
    );
    // A line number on the same line as the hyphen is not a citation.
    assert_eq!(dehyphenate_line_breaks("theo- 18\nrem"), "theo- 18\nrem");
}

#[test]
fn test_dehyphenate_keeps_a_number_in_digit_groups_after_the_hyphen() {
    // Groups of three digits after each comma make a quantity, not a
    // list of citations: it is text, and the wrap is not closed over it.
    assert_eq!(dehyphenate_line_breaks("at-1,000,000\nunits"), "at-1,000,000\nunits");
    assert_eq!(dehyphenate_line_breaks("at-\n12,500\nunits"), "at-\n12,500\nunits");
    // A citation list still is.
    assert_eq!(dehyphenate_line_breaks("formu-58,59\nlations"), "formulations");
}

#[test]
fn dehyphenate_does_not_merge_proper_noun_fragment() {
    // Uppercase start on next line: likely a new sentence / proper noun.
    assert_eq!(dehyphenate_line_breaks("co-\nWorker"), "co-\nWorker");
}

#[test]
fn dehyphenate_requires_hyphen_and_lowercase_both_sides() {
    assert_eq!(dehyphenate_line_breaks("no\nhyphen"), "no\nhyphen");
    assert_eq!(dehyphenate_line_breaks("bullet-\n• point"), "bullet-\n• point");
}

#[test]
fn dehyphenate_preserves_intentional_hyphens() {
    // No line break after hyphen → leave it alone.
    assert_eq!(
        dehyphenate_line_breaks("state-of-the-art solution"),
        "state-of-the-art solution"
    );
}

#[test]
fn test_normalize_whitespace_reduces_excessive_blanks() {
    let input = "Line 1\n\n\n\n\n\n\n\nLine 2";
    let output = normalize_whitespace(input);
    assert_eq!(output, "Line 1\n\n\nLine 2");
    assert!(!output.contains("\n\n\n\n")); // No 4+ consecutive newlines
}

#[test]
fn test_normalize_whitespace_preserves_single_and_double_blanks() {
    let input = "A\nB\n\nC\n\n\nD";
    let output = normalize_whitespace(input);
    assert_eq!(output, "A\nB\n\nC\n\n\nD");
}

#[test]
fn test_normalize_whitespace_handles_no_blanks() {
    let input = "Line 1\nLine 2\nLine 3";
    let output = normalize_whitespace(input);
    assert_eq!(output, input);
}

#[test]
fn test_remove_page_artifacts_page_numbers() {
    let input = "Content\n\nPage 1\n\nMore content\n\nPage 2\n\nEnd";
    let output = remove_page_artifacts(input);
    assert!(output.contains("Content"));
    assert!(output.contains("More content"));
    assert!(output.contains("End"));
    assert!(!output.contains("Page 1"));
    assert!(!output.contains("Page 2"));
}

#[test]
fn test_remove_page_artifacts_dash_style() {
    let input = "Content\n\n- 1 -\n\nMore content\n\n- 2 -\n\nEnd";
    let output = remove_page_artifacts(input);
    assert!(!output.contains("- 1 -"));
    assert!(!output.contains("- 2 -"));
}

#[test]
fn test_remove_page_artifacts_bracket_style() {
    let input = "Content\n\n[1]\n\nMore\n\n(2)\n\nEnd";
    let output = remove_page_artifacts(input);
    assert!(!output.contains("[1]"));
    assert!(!output.contains("(2)"));
}

#[test]
fn test_remove_page_artifacts_standalone_numbers() {
    let input = "Content\n\n1\n\nMore\n\n42\n\nEnd";
    let output = remove_page_artifacts(input);
    // Standalone numbers should be removed
    assert!(!output.contains("\n1\n"));
    assert!(!output.contains("\n42\n"));
}

#[test]
fn test_remove_page_artifacts_preserves_inline_numbers() {
    let input = "There are 42 items in the list.";
    let output = remove_page_artifacts(input);
    // Inline numbers should be preserved
    assert_eq!(output, input);
}

#[test]
fn test_remove_page_artifacts_separators() {
    let input = "Section 1\n\n-----------\n\nSection 2\n\n===========\n\nEnd";
    let output = remove_page_artifacts(input);
    assert!(!output.contains("-----------"));
    assert!(!output.contains("==========="));
}

#[test]
fn test_cleanup_markdown_full_pipeline() {
    let input = "Content\n\n\n\n\n\nPage 1\n\n\n\n\n\nMore content\n\n-----------\n\n\n\n\nEnd";
    let output = cleanup_markdown(input);

    // Lines that look like page furniture are content here
    assert!(output.contains("Page 1"));
    assert!(output.contains("-----------"));

    // Whitespace normalized (max 3 newlines = 2 blank lines)
    assert!(!output.contains("\n\n\n\n"));

    // Content preserved
    assert!(output.contains("Content"));
    assert!(output.contains("More content"));
    assert!(output.contains("End"));
}

#[test]
fn test_cleanup_markdown_empty_string() {
    let output = cleanup_markdown("");
    assert_eq!(output, "");
}

#[test]
fn test_cleanup_markdown_no_changes_needed() {
    let input = "Line 1\n\nLine 2\n\nLine 3";
    let output = cleanup_markdown(input);
    assert_eq!(output, input);
}
