use super::PdfDocument;

fn strip(s: &str) -> String {
    let mut out = String::new();
    PdfDocument::push_str_without_soft_hyphens(&mut out, s);
    out
}

/// Appending `b` after `a`, the way the span assembler does.
fn strip_seam(a: &str, sep: &str, b: &str) -> String {
    let mut out = String::new();
    PdfDocument::push_str_without_soft_hyphens(&mut out, a);
    out.push_str(sep);
    PdfDocument::push_str_without_soft_hyphens(&mut out, b);
    out
}

/// A fragment-final marker is **kept** when the fragment is taken alone,
/// because at that point it cannot be told from a line-wrap marker — and
/// `TextPostProcessor::rejoin_hyphenated_words` needs the wrap marker to
/// rejoin the next line without inserting a space.
#[test]
fn test_fragment_final_marker_is_kept_on_its_own() {
    assert_eq!(strip("ultrasonographi\u{00AD}"), "ultrasonographi\u{00AD}");
}

/// ... and is removed once the next fragment proves it was a mid-word
/// split on the same line, with nothing between the two halves.
#[test]
fn test_marker_between_two_adjacent_fragments_is_kept() {
    assert_eq!(
        strip_seam("ultrasonographi\u{00AD}", "", "cally"),
        "ultrasonographi\u{00AD}cally"
    );
}

/// A line break between the fragments means it was a wrap marker, so it
/// survives for the converter to act on.
#[test]
fn test_marker_before_a_line_break_survives_as_the_wrap_marker() {
    assert_eq!(strip_seam("wonder\u{00AD}", "\n", "ful"), "wonder\u{00AD}\nful");
}

/// At the seam, only fragments with **nothing** between them are joined.
///
/// A space means the assembler decided these were separate runs, and it
/// decided that from the span rectangles. `prin<shy>` + `from` on a
/// multi-column scan is textually identical to `wonder<shy>` + `ful` on a
/// wrapped line, so this function — which sees only text — cannot tell
/// them apart and must not guess. Closing the wrap across a space fused
/// words from different columns and cost 464 words against poppler on one
/// newspaper.
///
/// The genuine wrap is still closed, one level up, by
/// `join_soft_hyphen_wraps` on assembled text.
#[test]
fn test_seam_never_joins_on_adjacency_alone() {
    assert_eq!(strip_seam("wonder\u{00AD}", "", "ful"), "wonder\u{00AD}ful");
    assert_eq!(strip_seam("wonder\u{00AD}", " ", "ful"), "wonder\u{00AD} ful");
}

/// But a soft hyphen that does not follow a letter is not a hyphenation
/// point at all — it is a glyph or a misdecoded byte — and nothing is
/// joined across it.
#[test]
fn test_marker_not_preceded_by_a_letter_joins_nothing() {
    assert_eq!(strip_seam("log \u{00AD}", " ", "p"), "log \u{00AD} p");
}

fn join(s: &str) -> String {
    PdfDocument::join_soft_hyphen_wraps(s)
}

/// A marker separated from its continuation by whitespace is **kept**, and
/// so is the whitespace.
///
/// This pass used to close such a wrap on a lowercase continuation. That
/// guess is wrong on a re-ordered page, where the fragment following a
/// marker is lowercase but unrelated, and it invented `conthe`, `rewas`
/// and `locomoshe` on a scrambled scan. Whether the halves belong together
/// is a question about column geometry, which is gone by the time the text
/// is assembled — so this pass no longer guesses.
///
/// v0.3.77 did not close these either, and on the document that exposed it
/// the previous release agreed with pymupdf and pypdf **exactly** while
/// closing the wrap moved us away from poppler, pymupdf and pypdf at once.
#[test]
fn test_wrap_separated_by_whitespace_is_left_alone() {
    assert_eq!(join("a truly wonder\u{00AD} ful example"), "a truly wonder\u{00AD} ful example");
    assert_eq!(join("modali\u{00AD}\nties"), "modali\u{00AD}\nties");
}

/// Contiguous fragments do NOT join. With nothing between them the two
/// sit on one line, so nothing wrapped there and Annex D Note 5
/// (`docs/spec/pdf.md`:41814) makes the marker a painted hyphen. A real
/// wrap always has whitespace between its halves, which the adjacency test
/// excludes — so this branch never closed one. Wraps close at the span
/// seam, where the geometry still exists.
#[test]
fn test_contiguous_fragments_do_not_join() {
    assert_eq!(join("ultrasonographi\u{00AD}cally"), "ultrasonographi\u{00AD}cally");
}

/// A misdecoded GBK sequence puts 0xAD after a non-letter; those bytes are
/// content and must survive.
#[test]
fn test_mojibake_byte_is_not_treated_as_hyphenation() {
    assert_eq!(join("\u{00A1}\u{00AD} \u{00A1}\u{00AD}"), "\u{00A1}\u{00AD} \u{00A1}\u{00AD}");
}

/// A font that maps U+00AD to a delimiter glyph leaves it between spaces,
/// so it is not hyphenation either.
#[test]
fn test_delimiter_glyph_is_not_treated_as_hyphenation() {
    assert_eq!(join("log \u{00AD} p \u{00AE}"), "log \u{00AD} p \u{00AE}");
}

/// A paragraph break is never swallowed, even after a marker.
#[test]
fn test_blank_line_after_a_marker_is_preserved() {
    assert_eq!(join("word\u{00AD}\n\nNext"), "word\u{00AD}\n\nNext");
}

/// An **uppercase** continuation after the wrap is not the rest of the
/// word — it is a new sentence, a heading, or the next column of a scan.
/// Gluing them produced "preThe" across a multi-column newspaper scan.
#[test]
fn test_uppercase_continuation_across_a_wrap_is_not_joined() {
    assert_eq!(
        join("The bill to pre\u{00AD} The clerk of laid bill"),
        "The bill to pre\u{00AD} The clerk of laid bill"
    );
    assert_eq!(join("word\u{00AD}\nNext"), "word\u{00AD}\nNext");
}

/// ... and adjacent fragments do not join either, whatever the case. The
/// marker between them was drawn, and `Mac-Donald` is a name with a
/// hyphen in it — deleting the hyphen invents a different word.
#[test]
fn test_adjacent_fragments_do_not_join_either() {
    assert_eq!(join("Mac\u{00AD}Donald"), "Mac\u{00AD}Donald");
    assert_eq!(strip_seam("Mac\u{00AD}", "", "Donald"), "Mac\u{00AD}Donald");
}

/// ... so an uppercase continuation across a space is refused, while an
/// adjacent one joins on the same grounds as `Mac` + `Donald`: with
/// nothing between them the two fragments are contiguous glyphs, and the
/// marker between contiguous glyphs is a hyphenation point whatever case
/// follows.
#[test]
fn test_seam_refuses_an_uppercase_continuation_either_way() {
    assert_eq!(strip_seam("pre\u{00AD}", " ", "The"), "pre\u{00AD} The");
    // This produced `preThe` for one release, which is the defect the
    // uppercase guard above was written to prevent and could not.
    assert_eq!(strip_seam("pre\u{00AD}", "", "The"), "pre\u{00AD}The");
}

/// The column-boundary case this restriction exists for: a wrap that ends
/// a column, followed by a fragment from the next column.
#[test]
fn test_column_ending_wrap_does_not_swallow_the_next_column() {
    assert_eq!(
        strip_seam("the prin\u{00AD}", " ", "from the icene"),
        "the prin\u{00AD} from the icene"
    );
}

/// And between two letters within one fragment, which is the same case:
/// the fragment is one run on one line, so nothing wrapped there and the
/// glyph was painted. This asserted removal for one release, which was
/// inconsistent with the letter-and-digit case immediately below — both
/// rest on the same Annex D note, and both markers are equally drawn.
#[test]
fn test_marker_between_two_letters_is_kept_too() {
    assert_eq!(strip("Pharmaceu\u{00AD}ticals"), "Pharmaceu\u{00AD}ticals");
}

/// Annex D note 5: WinAnsi 255 is a soft hyphen "typographically the same
/// as hyphen", so a producer using it in a part number draws a visible
/// hyphen. Removing it deletes a character the reader sees.
#[test]
fn test_marker_between_a_letter_and_a_digit_is_kept() {
    assert_eq!(strip("SS\u{00AD}2541"), "SS\u{00AD}2541");
}

#[test]
fn test_marker_between_two_digits_is_kept() {
    assert_eq!(strip("2023\u{00AD}06\u{00AD}15"), "2023\u{00AD}06\u{00AD}15");
}

/// A 0xAD that is the low half of a misdecoded multi-byte sequence, and a
/// maths font mapping U+00AD to a delimiter glyph: neither is hyphenation.
#[test]
fn test_marker_next_to_punctuation_or_space_is_kept() {
    assert_eq!(strip("\u{00A1}\u{00AD}"), "\u{00A1}\u{00AD}");
    assert_eq!(strip("log \u{00AD} p"), "log \u{00AD} p");
}

/// The existing exemption: a marker directly after a hyphen-minus at the
/// end of a fragment is the wrap marker for an already-hyphenated
/// compound, and must survive so the rejoiner keeps the real hyphen.
#[test]
fn test_marker_after_a_hyphen_minus_still_survives() {
    assert_eq!(strip("Cross-\u{00AD}"), "Cross-\u{00AD}");
}
