//! A word wrapped after an accented letter is rejoined like any other.
//!
//! A hard hyphen at a line end is rejoined when both fragments are
//! lowercase: `modali-` / `ties`. The fragment before the hyphen was tested
//! with an ASCII-only check while the continuation was tested for any
//! lowercase letter, so French `dé-` / `fense` — `é` is lowercase, just not
//! ASCII — kept its hyphen and its line break.

use pdf_oxide::converters::TextPostProcessor;

#[test]
fn test_a_wrap_after_an_accented_letter_is_rejoined() {
    assert_eq!(TextPostProcessor::rejoin_hyphenated_words("la dé-\nfense"), "la défense");
    assert_eq!(TextPostProcessor::rejoin_hyphenated_words("пере-\nвод"), "перевод");
}

#[test]
fn test_an_ascii_wrap_is_rejoined() {
    // **The control.**
    assert_eq!(TextPostProcessor::rejoin_hyphenated_words("modali-\nties"), "modalities");
}

#[test]
fn test_a_capital_before_the_hyphen_keeps_it() {
    // **The other side.** `TYPE-` / `a` is a label, not a wrap.
    assert_eq!(TextPostProcessor::rejoin_hyphenated_words("TYPE-\na"), "TYPE-\na");
}
