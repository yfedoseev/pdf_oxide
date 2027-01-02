use super::*;

/// Whether `tokens` spell `word`, and what is left of them after.
fn spelled<'a>(tokens: &[(&'a str, usize)], word: &str) -> (bool, Vec<(&'a str, usize)>) {
    let mut work: HashMap<&str, usize> = tokens.iter().copied().collect();
    let found = take_concatenation(&mut work, word, &Allowance::of(SPELLING_BYTES));
    let mut left: Vec<_> = work.into_iter().collect();
    left.sort_unstable();
    (found, left)
}

#[test]
fn test_a_word_is_spelled_by_the_longest_tokens_that_fit() {
    let cell = [("ab", 1), ("abc", 1), ("c", 1), ("de", 2)];
    assert_eq!(
        spelled(&cell, "abcde"),
        (true, vec![("ab", 1), ("abc", 0), ("c", 1), ("de", 1)])
    );
    // The longest first token is a wrong turn here.
    let cell = [("ab", 1), ("abc", 1), ("cd", 1)];
    assert_eq!(spelled(&cell, "abcd"), (true, vec![("ab", 0), ("abc", 1), ("cd", 0)]));
    // Lengths that fall inside a letter of the word.
    let cell = [("é", 1), ("x", 1), ("éa", 1)];
    assert_eq!(spelled(&cell, "éx"), (true, vec![("x", 0), ("é", 0), ("éa", 1)]));
}

#[test]
fn test_a_word_that_is_not_spelled_takes_nothing() {
    for (cell, word) in [
        (vec![("ab", 1), ("c", 1)], "abcc"),
        (vec![("a", 0), ("b", 1)], "ab"),
        (vec![("", 3), ("a", 1)], "b"),
        // As many ways to spell the start as there are sums of ones and twos.
        (vec![("A", 42), ("AA", 42)], &*format!("{}B", "A".repeat(59))),
    ] {
        let mut whole = cell.clone();
        whole.sort_unstable();
        assert_eq!(spelled(&cell, word), (false, whole), "{word}");
    }
}

/// A script without spaces may be set letter by letter.
#[test]
fn test_a_word_of_thousands_of_single_letters_is_spelled() {
    const LETTERS: usize = 20_000;
    assert_eq!(spelled(&[("字", LETTERS + 1)], &"字".repeat(LETTERS)), (true, vec![("字", 1)]));
}
