//! Hyphenation-aware text reconstruction for PDF extraction.
//!
//! This module handles the reconstruction of words that have been split across
//! line breaks with hyphens. ISO 32000-1:2008 §14.8.2.2.3, "Incidental
//! Artifacts" (`docs/spec/pdf.md:37185`): a word divided at a line break is
//! represented by a soft hyphen, U+00AD, "distinct from an ordinary hard
//! hyphen, whose Unicode value is U+002D", and a producer "shall distinguish
//! explicitly between soft and hard hyphens so that the consumer does not have
//! to guess which type a given character represents".
//!
//! # Problem
//!
//! PDFs often contain text like:
//! - "Govern-" (line 1) + "ment" (line 2) → Should become "Government"
//! - "content-" (line 1) + "coding" (line 2) → Should remain "content-coding" (compound)
//!
//! # Solution
//!
//! This module provides post-processing to:
//! 1. Detect line-ending hyphens that indicate word continuation
//! 2. Distinguish between soft hyphens (word breaks) and hard hyphens (compound words)
//! 3. Reconstruct complete words while preserving intentional hyphenation
//!
//! # PDF Spec References
//!
//! - Section 5.3.4: String Objects (soft vs hard hyphens)
//! - Section 14.6: Marked Content (ActualText for true character sequences)

/// Hyphenation handler for reconstructing split words.
///
/// Processes text to join words that were split across line breaks with hyphens.
#[derive(Debug, Clone)]
pub struct HyphenationHandler {
    /// Minimum word length for the second part to trigger joining
    /// (prevents joining single letters that might be list markers)
    min_continuation_length: usize,

    /// Whether to preserve compound words (e.g., "content-coding")
    preserve_compounds: bool,

    /// The hyphenated words the document draws with the hyphen mid-line: a
    /// line-end hyphen forming one of them is part of the word.
    compounds: Option<std::sync::Arc<std::collections::HashSet<String>>>,
}

impl Default for HyphenationHandler {
    fn default() -> Self {
        Self::new()
    }
}

impl HyphenationHandler {
    /// Create a new hyphenation handler with default settings.
    pub fn new() -> Self {
        Self {
            min_continuation_length: 2,
            preserve_compounds: true,
            compounds: None,
        }
    }

    /// Set minimum continuation length for word joining.
    pub fn with_min_continuation_length(mut self, len: usize) -> Self {
        self.min_continuation_length = len;
        self
    }

    /// Set whether to preserve compound words.
    pub fn with_preserve_compounds(mut self, preserve: bool) -> Self {
        self.preserve_compounds = preserve;
        self
    }

    /// The hyphenated words the document draws with the hyphen mid-line —
    /// the compounds whose hyphen a wrap keeps.
    pub(crate) fn with_compounds(
        mut self,
        compounds: Option<std::sync::Arc<std::collections::HashSet<String>>>,
    ) -> Self {
        self.compounds = compounds;
        self
    }

    /// Check if a line ends with a continuation hyphen.
    ///
    /// A continuation hyphen is:
    /// - A soft hyphen (U+00AD) - ALWAYS indicates word continuation
    /// - A hard hyphen (U+002D) at the end of a line with alphabetic text before
    /// - NOT a hyphen followed by whitespace (e.g., "- " is not continuation)
    ///
    /// ISO 32000-1:2008 §14.8.2.2.3, "Incidental Artifacts"
    /// (`docs/spec/pdf.md:37185`), which is where the specification places
    /// U+00AD: a hyphen inserted by the layout engine at a line break, and one
    /// of the "incidental artifacts" a consumer removes to recover the text.
    ///
    /// This cited §5.3.4, which is Adobe's old PDF Reference numbering and
    /// names nothing in ISO 32000-1 — where text is §9.4 and this rule is in
    /// §14.8. Also per the Unicode Standard:
    /// - Soft hyphen (U+00AD) marks an optional line break point
    /// - When a word is broken at a soft hyphen, it should be rejoined without the hyphen
    ///
    /// # Arguments
    ///
    /// * `text` - The text to check
    ///
    /// # Returns
    ///
    /// `true` if the text ends with a continuation hyphen
    pub fn is_continuation_hyphen(text: &str) -> bool {
        let trimmed = text.trim_end();
        if trimmed.is_empty() {
            return false;
        }

        // Check for soft hyphen (U+00AD) - ALWAYS a continuation marker
        // Per PDF spec, soft hyphens indicate optional line breaks
        if trimmed.ends_with('\u{00AD}') {
            // Verify there's alphabetic content before the soft hyphen
            let before_hyphen = &trimmed[..trimmed.len() - '\u{00AD}'.len_utf8()];
            return before_hyphen
                .chars()
                .last()
                .is_some_and(|c| c.is_alphabetic());
        }

        // Check for hard hyphen (U+002D)
        if !trimmed.ends_with('-') {
            return false;
        }

        // Check that there's at least one letter before the hyphen
        // (avoids matching bullet points like "- item")
        let before_hyphen = &trimmed[..trimmed.len() - 1];
        before_hyphen
            .chars()
            .last()
            .is_some_and(|c| c.is_alphabetic())
    }

    /// Whether `first_part` + hyphen + `second_part` is a compound the
    /// document itself draws with the hyphen mid-line.
    ///
    /// The document's own spelling is the only evidence: whether a word is
    /// "common" or begins with a familiar prefix is a guess about one language
    /// (ISO 32000-1 §14.8.2.5 leaves word boundaries to the purpose, and this
    /// project segments by what the file draws). A list of English words
    /// refused `infra-structure`, `Ver-kehr` and every wrap outside its 35
    /// entries.
    fn is_compound_word(&self, first_part: &str, second_part: &str) -> bool {
        self.compounds.as_ref().is_some_and(|words| {
            words.contains(&format!("{first_part}-{second_part}").to_lowercase())
        })
    }

    /// Process a single line pair to potentially join hyphenated words.
    ///
    /// # Arguments
    ///
    /// * `current_line` - The line that may end with a hyphen
    /// * `next_line` - The line that may continue the word
    ///
    /// # Returns
    ///
    /// A tuple of (processed_text, consumed_next_line) where:
    /// - `processed_text` is the current line (possibly with word joined)
    /// - `consumed_next_line` is true if the next line was consumed (joined)
    pub fn process_line_pair(&self, current_line: &str, next_line: &str) -> (String, bool) {
        let trimmed_current = current_line.trim_end();

        // Check if current line ends with continuation hyphen
        if !Self::is_continuation_hyphen(trimmed_current) {
            return (current_line.to_string(), false);
        }

        let trimmed_next = next_line.trim_start();

        // Get the first word of next line
        let next_word = trimmed_next.split_whitespace().next().unwrap_or("");

        // Check minimum length for continuation, and that it continues a
        // word: a capital opens a name or a new word (see
        // `continues_a_wrapped_word`).
        if next_word.chars().count() < self.min_continuation_length
            || !next_word
                .chars()
                .next()
                .is_some_and(crate::pipeline::converters::continues_a_wrapped_word)
        {
            return (current_line.to_string(), false);
        }

        // Get the last word (before hyphen) of current line
        // Handle both soft hyphen (U+00AD, 2 bytes UTF-8) and hard hyphen (U+002D, 1 byte)
        let without_hyphen = if trimmed_current.ends_with('\u{00AD}') {
            &trimmed_current[..trimmed_current.len() - '\u{00AD}'.len_utf8()]
        } else {
            &trimmed_current[..trimmed_current.len() - 1]
        };
        let last_word = without_hyphen
            .split_whitespace()
            .next_back()
            .unwrap_or(without_hyphen);

        // Check if this is a compound word that should keep hyphen
        // Note: Soft hyphens are NEVER compound word markers, only hard hyphens
        let is_soft_hyphen = trimmed_current.ends_with('\u{00AD}');
        if !is_soft_hyphen && self.preserve_compounds && self.is_compound_word(last_word, next_word)
        {
            return (current_line.to_string(), false);
        }

        // Join the words (remove hyphen, concatenate)
        let hyphen_len = if is_soft_hyphen {
            '\u{00AD}'.len_utf8()
        } else {
            1
        };
        let prefix = &trimmed_current[..trimmed_current.len() - last_word.len() - hyphen_len];
        let joined_word = format!("{}{}", last_word, next_word);

        // Reconstruct the line with joined word
        let rest_of_next = trimmed_next[next_word.len()..].trim_start();
        let mut result = if prefix.is_empty() {
            joined_word
        } else {
            format!("{} {}", prefix.trim_end(), joined_word)
        };

        // Add remaining text from next line if any
        if !rest_of_next.is_empty() {
            result.push(' ');
            result.push_str(rest_of_next);
        }

        (result, true)
    }

    /// Process a complete text block and join hyphenated words.
    ///
    /// # Arguments
    ///
    /// * `text` - The complete text block to process
    ///
    /// # Returns
    ///
    /// The text with hyphenated words joined
    pub fn process_text(&self, text: &str) -> String {
        let lines: Vec<&str> = text.lines().collect();
        if lines.is_empty() {
            return String::new();
        }

        let mut result = Vec::with_capacity(lines.len());
        let mut i = 0;

        while i < lines.len() {
            if i + 1 < lines.len() {
                let (processed, consumed) = self.process_line_pair(lines[i], lines[i + 1]);
                result.push(processed);
                if consumed {
                    i += 2;
                    continue;
                }
            } else {
                result.push(lines[i].to_string());
            }
            i += 1;
        }

        let mut output = result.join("\n");

        // Preserve trailing newline if the original had one
        if text.ends_with('\n') && !output.ends_with('\n') {
            output.push('\n');
        }

        output
    }
}

#[cfg(test)]
mod tests {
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
        HyphenationHandler::new().with_compounds(Some(std::sync::Arc::new(
            words.iter().map(|w| w.to_string()).collect(),
        )))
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
}
