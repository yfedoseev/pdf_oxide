/// Parser configuration for controlling lenient/strict parsing modes.
/// Parser options for controlling error handling and recovery behavior.
///
/// Only `strict`, `max_decompression_ratio` and `max_decompressed_size` are
/// read. `strict` is read by [`crate::PdfDocument`] when text is extracted
/// from a page; the other two by
/// [`crate::decoders::decode_stream_with_options`], which opening a document
/// does not call. No other field affects how a document is opened or read:
/// that is lenient, with the parser's own fixed bounds, whatever these say.
///
/// # Example
///
/// ```
/// use pdf_oxide::parser_config::ParserOptions;
///
/// // Strict values; `Default` is `lenient()`.
/// let strict = ParserOptions::strict();
///
/// // Lenient values (the default)
/// let lenient = ParserOptions::lenient();
///
/// // Custom configuration
/// let custom = ParserOptions {
///     strict: false,
///     skip_invalid_objects: true,
///     max_errors: 100,
///     max_nesting: 100,
///     allow_missing_endobj: true,
///     allow_malformed_streams: true,
///     max_decompression_ratio: 100,
///     max_decompressed_size: 100 * 1024 * 1024,
///     max_recursion_depth: 100,
///     max_file_size: 500 * 1024 * 1024,
/// };
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ParserOptions {
    /// Refuse to recover from an unreadable resource (true) or recover and
    /// report it (false).
    ///
    /// With `strict` set on a document (through
    /// [`PdfDocument::open_with_config`](crate::PdfDocument::open_with_config)
    /// or [`PdfDocument::with_parser_options`](crate::PdfDocument::with_parser_options)),
    /// page extraction (`extract_text`, `extract_spans`, `extract_chars`,
    /// `to_markdown`, `to_html`) returns
    /// [`Error::ResourceUnreadable`](crate::error::Error::ResourceUnreadable)
    /// where it would otherwise recover from either of:
    ///
    /// - a form XObject whose `/Resources` entry is present but does not
    ///   resolve to a dictionary (lenient extraction uses the enclosing
    ///   resources and raises a `ResourcesUnresolved` warning);
    /// - a font in a resource dictionary that cannot be built (lenient
    ///   extraction continues without it and raises a `FontLoadFailed`
    ///   warning).
    ///
    /// A form with no `/Resources` entry at all inherits the page's
    /// resources, which ISO 32000-1 §7.8.3 allows, and is not an error.
    /// Parsing of the file itself is lenient whatever this says.
    pub strict: bool,

    /// Skip malformed objects and replace with Null
    ///
    /// Not currently read by the parser; has no effect.
    pub skip_invalid_objects: bool,

    /// Maximum number of errors before giving up (0 = unlimited)
    ///
    /// Not currently read by the parser; has no effect.
    pub max_errors: usize,

    /// Maximum object nesting depth (DoS protection)
    ///
    /// Prevents stack overflow from deeply nested arrays/dictionaries
    /// in malicious PDFs. ISO 32000-1:2008 Annex C lists the limits a reader
    /// is expected to meet.
    ///
    /// PDF Spec: ISO 32000-1:2008, Annex C - Implementation Limits
    ///
    /// Not currently read by the parser; has no effect.
    pub max_nesting: usize,

    /// Allow objects without "endobj" keyword
    ///
    /// Not currently read by the parser; has no effect.
    pub allow_missing_endobj: bool,

    /// Allow streams with missing or incorrect Length
    ///
    /// Not currently read by the parser; has no effect.
    pub allow_malformed_streams: bool,

    /// Maximum decompression ratio (compressed:decompressed) for
    /// [`crate::decoders::decode_stream_with_options`].
    ///
    /// Default: 100 (100:1 ratio). Set to 0 to disable check.
    ///
    /// **Applies only to that function.** A document's streams are not
    /// decoded through it and are not held to a ratio — a page of zeros
    /// legitimately compresses far past 100:1. What bounds them is the
    /// per-filter output limit every expanding filter applies while it
    /// decodes: 256 MiB, or `PDF_OXIDE_MAX_DECOMPRESS_MB`.
    pub max_decompression_ratio: u32,

    /// Maximum decompressed stream size in bytes for
    /// [`crate::decoders::decode_stream_with_options`].
    ///
    /// Default: 100 MB. Set to 0 to disable check.
    ///
    /// **Applies only to that function.** A document's streams are bounded
    /// instead by the per-filter output limit (256 MiB, or
    /// `PDF_OXIDE_MAX_DECOMPRESS_MB`); see `max_decompression_ratio`.
    pub max_decompressed_size: usize,

    /// Maximum recursion depth (same as max_nesting, for clarity)
    ///
    /// PDF Spec: ISO 32000-1:2008, Annex C - Implementation Limits
    ///
    /// Not currently read by the parser; has no effect.
    pub max_recursion_depth: u32,

    /// Maximum PDF file size in bytes
    ///
    /// Default: 500 MB. Set to 0 to disable check.
    ///
    /// Not currently read by the parser; has no effect.
    pub max_file_size: usize,
}

impl Default for ParserOptions {
    /// Default configuration: lenient mode with error limits
    fn default() -> Self {
        Self::lenient()
    }
}

impl ParserOptions {
    /// Strict values: fail on the first error.
    ///
    /// Differs from [`Self::lenient`] only in fields the parser does not read
    /// (see the type's documentation).
    pub fn strict() -> Self {
        Self {
            strict: true,
            skip_invalid_objects: false,
            max_errors: 1,
            max_nesting: 100, // PDF spec recommended limit
            allow_missing_endobj: false,
            allow_malformed_streams: false,
            max_decompression_ratio: 100,
            max_decompressed_size: 100 * 1024 * 1024, // 100 MB
            max_recursion_depth: 100,
            max_file_size: 500 * 1024 * 1024, // 500 MB
        }
    }

    /// Lenient values: recover from errors. The default.
    ///
    /// Differs from [`Self::strict`] only in fields the parser does not read
    /// (see the type's documentation).
    pub fn lenient() -> Self {
        Self {
            strict: false,
            skip_invalid_objects: true,
            max_errors: 1000, // Reasonable limit to prevent infinite loops
            max_nesting: 100, // PDF spec recommended limit
            allow_missing_endobj: true,
            allow_malformed_streams: true,
            max_decompression_ratio: 100,
            max_decompressed_size: 100 * 1024 * 1024, // 100 MB
            max_recursion_depth: 100,
            max_file_size: 500 * 1024 * 1024, // 500 MB
        }
    }

    /// Very lenient values.
    ///
    /// Of the fields it raises, only the two decode limits are read (see the
    /// type's documentation).
    pub fn very_lenient() -> Self {
        Self {
            strict: false,
            skip_invalid_objects: true,
            max_errors: 0,    // Unlimited
            max_nesting: 200, // Higher limit for very lenient mode
            allow_missing_endobj: true,
            allow_malformed_streams: true,
            max_decompression_ratio: 200, // Higher for damaged PDFs
            max_decompressed_size: 200 * 1024 * 1024, // 200 MB
            max_recursion_depth: 200,
            max_file_size: 1024 * 1024 * 1024, // 1 GB
        }
    }

    /// Check if we should continue parsing after an error
    #[allow(dead_code)]
    pub(crate) fn should_continue(&self, error_count: usize) -> bool {
        if self.strict {
            return false;
        }

        if self.max_errors == 0 {
            return true; // Unlimited errors
        }

        error_count < self.max_errors
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field nothing outside this file reads says so in its documentation,
    /// so the options do not promise behaviour the parser lacks.
    #[test]
    fn test_every_option_the_parser_ignores_says_so() {
        let this = include_str!("parser_config.rs");
        let start = this.find("pub struct ParserOptions {").expect("struct");
        let body = &this[start + "pub struct ParserOptions {".len()..];
        let body = &body[..body.find("\n}\n").expect("end of struct")];
        let mut others = String::new();
        let mut dirs = vec![std::path::PathBuf::from("src")];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).expect("src").flatten() {
                let path = entry.path();
                if path.is_dir() {
                    dirs.push(path);
                } else if path.extension().is_some_and(|e| e == "rs")
                    && !path.ends_with("parser_config.rs")
                {
                    others.push_str(&std::fs::read_to_string(&path).unwrap_or_default());
                }
            }
        }
        let mut doc = String::new();
        for line in body.lines().map(str::trim) {
            if let Some(d) = line.strip_prefix("///") {
                doc.push_str(d);
            } else if let Some(field) = line.strip_prefix("pub ").and_then(|l| l.split(':').next())
            {
                let read = others.contains(&format!(".{field}"));
                assert!(
                    read || doc.contains("has no effect"),
                    "`{field}` is read nowhere and its documentation does not say so"
                );
                doc.clear();
            }
        }
    }

    #[test]
    fn test_strict_mode() {
        let opts = ParserOptions::strict();
        assert!(opts.strict);
        assert!(!opts.skip_invalid_objects);
        assert!(!opts.allow_missing_endobj);
    }

    #[test]
    fn test_lenient_mode() {
        let opts = ParserOptions::lenient();
        assert!(!opts.strict);
        assert!(opts.skip_invalid_objects);
        assert!(opts.allow_missing_endobj);
    }

    #[test]
    fn test_should_continue() {
        let strict = ParserOptions::strict();
        assert!(!strict.should_continue(0));

        let lenient = ParserOptions::lenient();
        assert!(lenient.should_continue(0));
        assert!(lenient.should_continue(999));
        assert!(!lenient.should_continue(1000));

        let very_lenient = ParserOptions::very_lenient();
        assert!(very_lenient.should_continue(0));
        assert!(very_lenient.should_continue(10000));
    }
}
