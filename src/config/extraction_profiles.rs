//! PDF Text Extraction Profiles
//!
//! This module defines extraction profiles for different document types.
//! Each profile specifies thresholds and heuristics optimized for particular PDF types.
//!
//! Per ISO 32000-1:2008, word boundary detection involves heuristic thresholds
//! for converting geometric/positioning data to semantic word boundaries.
//! This module provides pre-tuned profiles for common document types.

/// Document type classification for extraction profile selection
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocumentType {
    /// Academic papers, research documents, technical reports
    /// Characteristics: Tight spacing, mathematical symbols, citations
    /// Typical fonts: Times New Roman, Computer Modern
    /// Strategy: Aggressive space insertion, preserve tight formatting
    Academic,

    /// Policy documents, legal text, regulations (e.g., GDPR)
    /// Characteristics: Justified text, dense paragraphs, formal language
    /// Typical fonts: Helvetica, Times
    /// Strategy: Conservative thresholds, handle justified text well
    Policy,

    /// Government documents, forms, official reports
    /// Characteristics: Consistent layout, fixed spacing, structured content
    /// Typical fonts: Arial, Courier
    /// Strategy: Maintain field alignment, handle form boundaries
    Government,

    /// Forms (tax forms, applications, questionnaires)
    /// Characteristics: Structured fields, precise positioning, checkboxes
    /// Typical fonts: Helvetica, Arial
    /// Strategy: Preserve field structure, handle form boundaries
    Form,

    /// Scanned documents with OCR text layer
    /// Characteristics: OCR artifacts, variable spacing, occasional errors
    /// Typical fonts: Custom OCR fonts
    /// Strategy: More lenient spacing, handle OCR noise
    ScannedOCR,

    /// Mixed or unknown document type
    /// Uses balanced default profile
    Mixed,
}

/// Extraction profile with document-type-specific thresholds.
///
/// # Which knobs take effect
///
/// [`TextExtractionConfig::with_profile`](crate::extractors::TextExtractionConfig::with_profile)
/// applies three of them, and they decide when a `TJ` offset (ISO 32000-1:2008
/// §9.4.4) is a word gap:
///
/// - `tj_offset_threshold` — the fixed threshold, in thousandths of an em,
///   used when `use_adaptive_threshold` is false;
/// - `use_adaptive_threshold` — when true, the threshold is computed per
///   `TJ` from the current font instead: its space glyph width × font size ×
///   `word_margin_ratio` (three times the ratio on a line whose offsets
///   vary like justified text);
/// - `word_margin_ratio` — that ratio.
///
/// The other five — `space_threshold_em_ratio`, `space_char_multiplier`,
/// `enable_document_type_detection`, `enable_email_detection` and
/// `enable_citation_detection` — are read by no extraction code. They are
/// deprecated, kept so existing code compiles, and no built-in profile
/// switches a detection on.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractionProfile {
    /// Human-readable name for the profile
    pub name: &'static str,

    /// TJ offset threshold (thousandths of em)
    /// Negative values indicate word boundary signal
    /// Range: -80 to -150 (0.08em to 0.15em)
    /// Lower (more negative) = more conservative, fewer spaces
    /// Higher (less negative) = more aggressive, more spaces
    pub tj_offset_threshold: f32,

    /// Word margin ratio for geometric gap detection
    /// Ratio of space glyph width to use as threshold
    /// Range: 0.05 to 0.2 (5% to 20%)
    /// Lower = tighter spacing (academic), Higher = looser spacing
    pub word_margin_ratio: f32,

    /// Fallback space threshold as a ratio of font size.
    ///
    /// **Not read by the extractor; setting it has no effect.**
    #[deprecated(
        since = "0.3.79",
        note = "no extraction code reads it; word gaps come from the `TJ` offset threshold and the page geometry, so setting it has no effect"
    )]
    pub space_threshold_em_ratio: f32,

    /// Multiplier for the space character's width.
    ///
    /// **Not read by the extractor; setting it has no effect.**
    #[deprecated(
        since = "0.3.79",
        note = "no extraction code reads it; word gaps come from the `TJ` offset threshold and the page geometry, so setting it has no effect"
    )]
    pub space_char_multiplier: f32,

    /// Compute the `TJ` word-gap threshold from the current font rather than
    /// use `tj_offset_threshold`: space glyph width × font size ×
    /// `word_margin_ratio`, tripled on a line whose offsets vary like
    /// justified text. Decided per `TJ`; nothing is analysed ahead of time.
    pub use_adaptive_threshold: bool,

    /// Classify the document and choose a profile for it.
    ///
    /// **Not implemented; setting it has no effect.** Choose a profile with
    /// [`ExtractionProfile::for_document_type`].
    #[deprecated(
        since = "0.3.79",
        note = "the detection it names is not implemented, so setting it has no effect"
    )]
    pub enable_document_type_detection: bool,

    /// Spacing rules for text shaped like an e-mail address.
    ///
    /// **Not implemented; setting it has no effect.** Word gaps are decided
    /// from geometry and `TJ` offsets, not from what the text looks like.
    #[deprecated(
        since = "0.3.79",
        note = "the detection it names is not implemented, so setting it has no effect"
    )]
    pub enable_email_detection: bool,

    /// Spacing rules for raised citation markers.
    ///
    /// **Not implemented; setting it has no effect.** A smaller, raised run
    /// takes the same word-gap rule as any other.
    #[deprecated(
        since = "0.3.79",
        note = "the detection it names is not implemented, so setting it has no effect"
    )]
    pub enable_citation_detection: bool,
}

#[allow(deprecated)] // the constants initialise the knobs kept for compatibility
impl ExtractionProfile {
    /// Conservative profile - current default behavior
    /// Minimal space insertion, matches established behavior
    pub const CONSERVATIVE: Self = Self {
        name: "Conservative (Default)",
        tj_offset_threshold: -120.0,    // Most conservative TJ threshold
        word_margin_ratio: 0.1,         // Very tight geometric gap
        space_threshold_em_ratio: 0.25, // Large fallback threshold
        space_char_multiplier: 0.5,     // Treat spaces normally
        use_adaptive_threshold: false,
        enable_document_type_detection: false,
        enable_email_detection: false,
        enable_citation_detection: false,
    };

    /// TJ-heavy profile — calibrated for documents
    /// that emit entire paragraphs as one `TJ` array with kerning
    /// between every glyph (the kreuzberg `tiny.pdf` /
    /// `Loremipsumdolorsitamet` shape). The threshold of -100.0
    /// catches word-boundary kerning these PDFs use while staying
    /// safely above the in-word adjustment range. Callers opt in
    /// via `TextExtractionConfig::with_profile(ExtractionProfile::TJ_HEAVY)`.
    pub const TJ_HEAVY: Self = Self {
        name: "TJ-Heavy (Lorem-Ipsum-style PDFs)",
        tj_offset_threshold: -100.0,
        word_margin_ratio: 0.1,
        space_threshold_em_ratio: 0.25,
        space_char_multiplier: 0.5,
        use_adaptive_threshold: false,
        enable_document_type_detection: false,
        enable_email_detection: false,
        enable_citation_detection: false,
    };

    /// Aggressive profile - liberal space insertion
    /// More spaces, helps with documents that suppress spacing
    pub const AGGRESSIVE: Self = Self {
        name: "Aggressive",
        tj_offset_threshold: -80.0,     // Less conservative
        word_margin_ratio: 0.2,         // More generous geometric gap
        space_threshold_em_ratio: 0.15, // Smaller fallback threshold
        space_char_multiplier: 0.8,     // Emphasize space characters
        use_adaptive_threshold: false,
        enable_document_type_detection: false,
        enable_email_detection: false,
        enable_citation_detection: false,
    };

    /// Balanced profile - middle ground
    /// Reasonable for general documents
    pub const BALANCED: Self = Self {
        name: "Balanced",
        tj_offset_threshold: -100.0,
        word_margin_ratio: 0.15,
        space_threshold_em_ratio: 0.2,
        space_char_multiplier: 0.65,
        use_adaptive_threshold: false,
        enable_document_type_detection: false,
        enable_email_detection: false,
        enable_citation_detection: false,
    };

    /// Academic profile - optimized for research papers
    /// Tight spacing: a slightly lower `TJ` threshold and margin ratio
    /// Per analysis: arxiv papers, conference proceedings, technical reports
    pub const ACADEMIC: Self = Self {
        name: "Academic",
        tj_offset_threshold: -105.0, // More aggressive for tight spacing
        word_margin_ratio: 0.12,     // Tight geometric gaps
        space_threshold_em_ratio: 0.18, // Smaller threshold
        space_char_multiplier: 0.6,  // Normal space handling
        use_adaptive_threshold: true,
        enable_document_type_detection: false,
        enable_email_detection: false,
        enable_citation_detection: false,
    };

    /// Policy profile - optimized for legal/policy documents
    /// Handles justified text, dense paragraphs (GDPR, regulations)
    /// Per analysis: GDPR, government regulations, policy documents
    pub const POLICY: Self = Self {
        name: "Policy",
        tj_offset_threshold: -110.0,    // Conservative for justified text
        word_margin_ratio: 0.18,        // More generous gaps
        space_threshold_em_ratio: 0.22, // Moderate fallback
        space_char_multiplier: 0.7,     // Emphasize spaces slightly
        use_adaptive_threshold: true,
        enable_document_type_detection: false,
        enable_email_detection: false,
        enable_citation_detection: false,
    };

    /// Form profile - optimized for structured forms
    /// Preserves field alignment and boundaries
    /// Per analysis: IRS forms, applications, questionnaires
    pub const FORM: Self = Self {
        name: "Form",
        tj_offset_threshold: -120.0,   // Conservative for forms
        word_margin_ratio: 0.08,       // Very tight spacing
        space_threshold_em_ratio: 0.2, // Standard fallback
        space_char_multiplier: 0.5,    // Normal space handling
        use_adaptive_threshold: false,
        enable_document_type_detection: false,
        enable_email_detection: false,
        enable_citation_detection: false,
    };

    /// Government profile - optimized for government documents
    /// Handles mixed formats: reports, tables, structured content
    pub const GOVERNMENT: Self = Self {
        name: "Government",
        tj_offset_threshold: -105.0,
        word_margin_ratio: 0.14,
        space_threshold_em_ratio: 0.2,
        space_char_multiplier: 0.65,
        use_adaptive_threshold: true,
        enable_document_type_detection: false,
        enable_email_detection: false,
        enable_citation_detection: false,
    };

    /// OCR profile - optimized for scanned documents
    /// More lenient spacing, handles OCR artifacts
    pub const SCANNED_OCR: Self = Self {
        name: "Scanned OCR",
        tj_offset_threshold: -85.0,     // More aggressive for OCR spacing
        word_margin_ratio: 0.2,         // Generous for OCR variability
        space_threshold_em_ratio: 0.15, // Smaller threshold
        space_char_multiplier: 0.75,    // Emphasize spaces
        use_adaptive_threshold: true,
        enable_document_type_detection: false,
        enable_email_detection: false,
        enable_citation_detection: false,
    };

    /// Adaptive profile: the word-gap threshold follows each `TJ`'s font
    /// (`use_adaptive_threshold`) with a middle `word_margin_ratio`.
    pub const ADAPTIVE: Self = Self {
        name: "Adaptive",
        tj_offset_threshold: -100.0,
        word_margin_ratio: 0.15,
        space_threshold_em_ratio: 0.2,
        space_char_multiplier: 0.65,
        use_adaptive_threshold: true,
        enable_document_type_detection: false,
        enable_email_detection: false,
        enable_citation_detection: false,
    };

    /// Create a profile for a specific document type
    pub fn for_document_type(doc_type: DocumentType) -> Self {
        match doc_type {
            DocumentType::Academic => Self::ACADEMIC,
            DocumentType::Policy => Self::POLICY,
            DocumentType::Government => Self::GOVERNMENT,
            DocumentType::Form => Self::FORM,
            DocumentType::ScannedOCR => Self::SCANNED_OCR,
            DocumentType::Mixed => Self::BALANCED,
        }
    }

    /// List all available profiles for user selection
    pub fn all_profiles() -> &'static [&'static str] {
        &[
            Self::CONSERVATIVE.name,
            Self::AGGRESSIVE.name,
            Self::BALANCED.name,
            Self::ACADEMIC.name,
            Self::POLICY.name,
            Self::FORM.name,
            Self::GOVERNMENT.name,
            Self::SCANNED_OCR.name,
            Self::ADAPTIVE.name,
        ]
    }

    /// Get a profile by name
    pub fn by_name(name: &str) -> Option<Self> {
        match name {
            "Conservative (Default)" => Some(Self::CONSERVATIVE),
            "Aggressive" => Some(Self::AGGRESSIVE),
            "Balanced" => Some(Self::BALANCED),
            "Academic" => Some(Self::ACADEMIC),
            "Policy" => Some(Self::POLICY),
            "Form" => Some(Self::FORM),
            "Government" => Some(Self::GOVERNMENT),
            "Scanned OCR" => Some(Self::SCANNED_OCR),
            "Adaptive" => Some(Self::ADAPTIVE),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_creation() {
        assert_eq!(ExtractionProfile::CONSERVATIVE.name, "Conservative (Default)");
        assert_eq!(ExtractionProfile::ACADEMIC.name, "Academic");
        assert_eq!(ExtractionProfile::POLICY.name, "Policy");
    }

    #[test]
    fn test_profiles_by_document_type() {
        assert_eq!(
            ExtractionProfile::for_document_type(DocumentType::Academic),
            ExtractionProfile::ACADEMIC
        );
        assert_eq!(
            ExtractionProfile::for_document_type(DocumentType::Policy),
            ExtractionProfile::POLICY
        );
    }

    /// Email, citation and document-type detection are not implemented, so
    /// a profile that switches one on promises a behaviour that never runs.
    #[test]
    #[allow(deprecated)] // reads the deprecated switches on purpose
    fn test_no_built_in_profile_switches_on_an_unimplemented_detection() {
        for name in ExtractionProfile::all_profiles() {
            let p = ExtractionProfile::by_name(name).unwrap();
            assert!(
                !p.enable_email_detection
                    && !p.enable_citation_detection
                    && !p.enable_document_type_detection,
                "{name}"
            );
        }
    }

    #[test]
    fn test_profile_by_name() {
        assert!(ExtractionProfile::by_name("Academic").is_some());
        assert!(ExtractionProfile::by_name("InvalidProfile").is_none());
    }
}
