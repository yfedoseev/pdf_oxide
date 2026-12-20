//! PDF/A conversion functionality.
//!
//! This module provides the ability to convert PDF documents to PDF/A compliance.
//!
//! ## Overview
//!
//! PDF/A conversion involves:
//! - Validating current compliance state
//! - Embedding all fonts
//! - Adding required XMP metadata
//! - Setting output intent with ICC profile
//! - Removing prohibited features (JavaScript, encryption, etc.)
//! - Flattening transparency (for PDF/A-1)
//!
//! ## Example
//!
//! ```ignore
//! use pdf_oxide::api::Pdf;
//! use pdf_oxide::compliance::{PdfAConverter, PdfALevel};
//!
//! let mut pdf = Pdf::open("document.pdf")?;
//! let converter = PdfAConverter::new(PdfALevel::A2b);
//! let result = converter.convert(&mut pdf)?;
//!
//! if result.success {
//!     pdf.save("document_pdfa.pdf")?;
//! }
//! ```
//!
//! ## Standards Reference
//!
//! - ISO 19005-1:2005 (PDF/A-1)
//! - ISO 19005-2:2011 (PDF/A-2)
//! - ISO 19005-3:2012 (PDF/A-3)

use super::types::{ComplianceError, ErrorCode, PdfALevel, ValidationResult};
use super::PdfAValidator;
use crate::actions::{self, OwnerSite, Trigger};
use crate::document::PdfDocument;
use crate::editor::DocumentEditor;
use crate::error::Result;
use crate::object::{Object, ObjectRef};

/// Configuration options for PDF/A conversion.
#[derive(Debug, Clone)]
pub struct ConversionConfig {
    /// Whether to embed fonts that are not embedded.
    pub embed_fonts: bool,
    /// Whether to remove JavaScript.
    pub remove_javascript: bool,
    /// Whether to remove encryption.
    pub remove_encryption: bool,
    /// Whether to flatten transparency (for PDF/A-1).
    pub flatten_transparency: bool,
    /// Whether to remove embedded files (for PDF/A-1/2).
    pub remove_embedded_files: bool,
    /// Has no effect: a structure tree cannot be added without tagging the
    /// content, which conversion cannot do, so an untagged document is
    /// reported as unfixable for the level A conformance levels.
    pub add_structure: bool,
    /// sRGB ICC profile data (optional, built-in default used if None).
    pub icc_profile: Option<Vec<u8>>,
}

impl Default for ConversionConfig {
    fn default() -> Self {
        Self {
            embed_fonts: true,
            remove_javascript: true,
            remove_encryption: true,
            flatten_transparency: true,
            remove_embedded_files: true,
            add_structure: false,
            icc_profile: None,
        }
    }
}

impl ConversionConfig {
    /// Create a new default configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set whether to embed fonts.
    pub fn embed_fonts(mut self, embed: bool) -> Self {
        self.embed_fonts = embed;
        self
    }

    /// Set whether to remove JavaScript.
    pub fn remove_javascript(mut self, remove: bool) -> Self {
        self.remove_javascript = remove;
        self
    }

    /// Set whether to flatten transparency.
    pub fn flatten_transparency(mut self, flatten: bool) -> Self {
        self.flatten_transparency = flatten;
        self
    }

    /// Has no effect; see [`ConversionConfig::add_structure`](Self#structfield.add_structure).
    #[deprecated(
        since = "0.3.80",
        note = "tagging cannot be added by conversion; an untagged document is reported as \
                unfixable for level A"
    )]
    pub fn add_structure(mut self, add: bool) -> Self {
        self.add_structure = add;
        self
    }

    /// Set custom ICC profile data.
    pub fn with_icc_profile(mut self, profile: Vec<u8>) -> Self {
        self.icc_profile = Some(profile);
        self
    }
}

/// Result of PDF/A conversion.
#[derive(Debug, Clone)]
pub struct ConversionResult {
    /// Whether conversion was successful: the converted document fails no
    /// rule the validator checks. Whether every rule was checked is
    /// `validation.status` (`Incomplete` while some are not).
    pub success: bool,
    /// Target PDF/A level.
    pub level: PdfALevel,
    /// Validation result after conversion.
    pub validation: ValidationResult,
    /// Actions taken during conversion.
    pub actions: Vec<ConversionAction>,
    /// Errors that prevented conversion.
    pub errors: Vec<ConversionError>,
}

impl ConversionResult {
    /// Create a new conversion result.
    fn new(level: PdfALevel) -> Self {
        Self {
            success: false,
            level,
            validation: ValidationResult::new(level),
            actions: Vec::new(),
            errors: Vec::new(),
        }
    }

    /// Add an action to the result.
    fn add_action(&mut self, action: ConversionAction) {
        self.actions.push(action);
    }

    /// Add an error to the result.
    fn add_error(&mut self, error: ConversionError) {
        self.errors.push(error);
    }
}

/// Action taken during conversion.
#[derive(Debug, Clone)]
pub struct ConversionAction {
    /// Type of action.
    pub action_type: ActionType,
    /// Description of what was done.
    pub description: String,
    /// Related error code that was fixed (if any).
    pub fixed_error: Option<ErrorCode>,
}

impl ConversionAction {
    /// Create a new conversion action.
    fn new(action_type: ActionType, description: impl Into<String>) -> Self {
        Self {
            action_type,
            description: description.into(),
            fixed_error: None,
        }
    }

    /// Set the fixed error code.
    fn with_fixed_error(mut self, code: ErrorCode) -> Self {
        self.fixed_error = Some(code);
        self
    }
}

/// Types of conversion actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionType {
    /// Added XMP metadata.
    AddedXmpMetadata,
    /// Added PDF/A identification to XMP.
    AddedPdfaIdentification,
    /// Embedded a font.
    EmbeddedFont,
    /// Added output intent.
    AddedOutputIntent,
    /// Removed JavaScript.
    RemovedJavaScript,
    /// Removed encryption.
    RemovedEncryption,
    /// Flattened transparency.
    FlattenedTransparency,
    /// Removed embedded files.
    RemovedEmbeddedFiles,
    /// Added structure tree.
    AddedStructure,
    /// Fixed annotation appearance.
    FixedAnnotation,
    /// Added document language.
    AddedLanguage,
    /// Wrote the file as the earlier PDF version the level is based on.
    WroteEarlierPdfVersion,
    /// Removed alternate presentations and page presentation steps.
    RemovedAlternatePresentations,
}

/// Error during conversion.
#[derive(Debug, Clone)]
pub struct ConversionError {
    /// The error that could not be fixed.
    pub error_code: ErrorCode,
    /// Description of why it couldn't be fixed.
    pub reason: String,
}

impl ConversionError {
    /// Create a new conversion error.
    fn new(error_code: ErrorCode, reason: impl Into<String>) -> Self {
        Self {
            error_code,
            reason: reason.into(),
        }
    }
}

/// PDF/A converter for transforming documents to PDF/A compliance.
#[derive(Debug, Clone)]
pub struct PdfAConverter {
    /// Target PDF/A level.
    level: PdfALevel,
    /// Conversion configuration.
    config: ConversionConfig,
    /// Validator for checking compliance.
    validator: PdfAValidator,
}

impl PdfAConverter {
    /// Create a new PDF/A converter for the specified level.
    pub fn new(level: PdfALevel) -> Self {
        Self {
            level,
            config: ConversionConfig::default(),
            validator: PdfAValidator::new(),
        }
    }

    /// Set the conversion configuration.
    pub fn with_config(mut self, config: ConversionConfig) -> Self {
        self.config = config;
        self
    }

    /// Get the target PDF/A level.
    pub fn level(&self) -> PdfALevel {
        self.level
    }

    /// Convert a PDF document to PDF/A compliance.
    ///
    /// Internally builds a [`DocumentEditor`] from the document bytes, stages
    /// all mutations, commits them in a single save+reparse, then replaces the
    /// caller's document with the updated version.
    pub fn convert(&self, document: &mut PdfDocument) -> Result<ConversionResult> {
        // A document still locked by its password is refused before any
        // work: the conversion would read ciphertext throughout.
        if !document.is_authenticated() {
            return Err(crate::error::Error::EncryptedPdf);
        }
        // The conversion rewrites the whole document, so its bytes are read
        // whole: shared when in memory, read from the file otherwise.
        let mut editor = DocumentEditor::from_bytes(document.source_bytes()?)?;
        // A document opened with its password (or certificate) is converted
        // with that access; one not yet opened is refused at the save.
        editor.share_access_from(document)?;
        let result = self.convert_with_editor(&mut editor)?;
        // Commit staged changes and propagate the updated document to the caller.
        editor.commit_in_place()?;
        // The converted document keeps how the caller asked it to be read
        // (strict mode, page-read options): it replaces the caller's document.
        let parser_options = document.parser_options();
        let page_read_options = document.page_read_options();
        let mut converted = editor.into_source();
        converted.set_parser_options(parser_options);
        converted.set_page_read_options(page_read_options);
        *document = converted;
        Ok(result)
    }

    /// Core conversion logic operating on a [`DocumentEditor`].
    fn convert_with_editor(&self, editor: &mut DocumentEditor) -> Result<ConversionResult> {
        use std::collections::HashSet;

        let mut result = ConversionResult::new(self.level);
        let initial_validation = self.validator.validate(editor.source_mut(), self.level)?;

        // Nothing a check can see is wrong: there is nothing to convert. The
        // validation's own status says whether every rule was checked.
        if !initial_validation.has_errors() {
            result.success = true;
            result.validation = initial_validation;
            return Ok(result);
        }

        // Apply each fix once even if the same ErrorCode appears multiple times.
        let mut applied: HashSet<ErrorCode> = HashSet::new();
        let mut errors = initial_validation.errors;

        // Flattening replaces the whole document with page renders. A fix made
        // before it is thrown away with the old document (the XMP metadata
        // stream was), and the old document's errors — its unembedded fonts —
        // no longer describe the new one. So it goes first, and the rest is
        // fixed against what the flattened document is found to need.
        if let Some(transparency) = errors
            .iter()
            .find(|e| e.code == ErrorCode::TransparencyNotAllowed)
            .cloned()
        {
            let before = result.actions.len();
            self.try_fix_error(editor, &transparency, &mut result, &mut applied)?;
            let flattened = result.actions[before..]
                .iter()
                .any(|a| matches!(a.action_type, ActionType::FlattenedTransparency));
            if flattened {
                editor.commit_in_place()?;
                errors = self
                    .validator
                    .validate(editor.source_mut(), self.level)?
                    .errors;
            }
        }
        for error in &errors {
            self.try_fix_error(editor, error, &mut result, &mut applied)?;
        }

        // OutputIntents are required unconditionally for PDF/A-2/3.
        // The validator only reports DeviceColorWithoutIntent when it recognises
        // explicit RGB/CMYK operators, but many PDFs embed colour via images or
        // external graphics states that our content parser doesn't inspect.
        // Call add_output_intent always; it no-ops if OutputIntents already exists.
        if !applied.contains(&ErrorCode::MissingOutputIntent)
            && !applied.contains(&ErrorCode::DeviceColorWithoutIntent)
        {
            self.add_output_intent(editor, &mut result)?;
        }

        // Commit staged mutations so the validator reads the updated document.
        editor.commit_in_place()?;
        let mut final_validation = self.validator.validate(editor.source_mut(), self.level)?;

        // Some standard-14 fonts have no embeddable program with their
        // metrics on most systems. The `FontNotEmbedded` error stays — the
        // file is not PDF/A without the font — with a warning saying why
        // conversion could not fix it.
        explain_known_unembeddable_fonts(&mut final_validation);

        result.validation = final_validation.clone();
        result.success = !final_validation.has_errors();

        Ok(result)
    }

    /// Try to fix a compliance error.
    fn try_fix_error(
        &self,
        editor: &mut DocumentEditor,
        error: &ComplianceError,
        result: &mut ConversionResult,
        applied: &mut std::collections::HashSet<ErrorCode>,
    ) -> Result<()> {
        // FontNotEmbedded is location-specific (each font is a separate error);
        // all other codes are document-level and only need to be applied once.
        if error.code != ErrorCode::FontNotEmbedded && !applied.insert(error.code) {
            return Ok(());
        }
        match error.code {
            ErrorCode::MissingXmpMetadata
            | ErrorCode::MissingPdfaIdentification
            | ErrorCode::InvalidPdfaIdentification
            | ErrorCode::XmpMetadataMismatch => {
                self.write_pdfa_xmp(editor, result, error.code)?;
            },
            ErrorCode::FontNotEmbedded => {
                if self.config.embed_fonts {
                    self.embed_font(editor, error, result)?;
                } else {
                    result.add_error(ConversionError::new(
                        error.code,
                        "Font embedding disabled in configuration",
                    ));
                }
            },
            ErrorCode::MissingOutputIntent => {
                self.add_output_intent(editor, result)?;
            },
            ErrorCode::DeviceColorWithoutIntent => {
                self.add_output_intent(editor, result)?;
            },
            ErrorCode::JavaScriptNotAllowed => {
                if self.config.remove_javascript {
                    self.remove_javascript(editor, result)?;
                } else {
                    result.add_error(ConversionError::new(
                        error.code,
                        "JavaScript removal disabled in configuration",
                    ));
                }
            },
            ErrorCode::EncryptionNotAllowed => {
                if self.config.remove_encryption {
                    self.remove_encryption(editor, result)?;
                } else {
                    result.add_error(ConversionError::new(
                        error.code,
                        "Document is encrypted and encryption removal is disabled",
                    ));
                }
            },
            ErrorCode::TransparencyNotAllowed => {
                if self.config.flatten_transparency && !self.level.allows_transparency() {
                    self.flatten_transparency(editor, result)?;
                } else if !self.level.allows_transparency() {
                    result.add_error(ConversionError::new(
                        error.code,
                        "Transparency flattening disabled for PDF/A-1",
                    ));
                }
            },
            ErrorCode::AlternatePresentationNotAllowed => {
                self.remove_alternate_presentations(editor, result)?;
            },
            ErrorCode::EmbeddedFileNotAllowed => {
                if self.config.remove_embedded_files && !self.level.allows_embedded_files() {
                    self.remove_embedded_files(editor, result)?;
                } else if !self.level.allows_embedded_files() {
                    result.add_error(ConversionError::new(
                        error.code,
                        "Embedded file removal disabled",
                    ));
                }
            },
            ErrorCode::MissingDocumentStructure => {
                // Tagging is a statement about the content — which marks are
                // which structure elements — and cannot be made up: a
                // `/MarkInfo` and an empty structure tree over untagged
                // content is a shell a validator rejects.
                result.add_error(ConversionError::new(
                    error.code,
                    "The document is not tagged, and tagging cannot be added automatically; \
                     tag it at the source, or convert to a level b or u conformance level",
                ));
            },
            ErrorCode::MissingLanguage => {
                self.add_language(editor, result)?;
            },
            ErrorCode::MissingAppearanceStream => {
                self.fix_annotation_appearance(editor, error, result)?;
            },
            ErrorCode::FileStructureNotAllowed => {
                self.write_as_pdf14(editor, result)?;
            },
            // Errors that cannot be automatically fixed
            ErrorCode::FontMissingTables
            | ErrorCode::FontInvalidEncoding
            | ErrorCode::FontMissingToUnicode
            | ErrorCode::InvalidIccProfile
            | ErrorCode::IccProfileVersionMismatch
            | ErrorCode::InvalidImageColorSpace
            | ErrorCode::UnsupportedImageCompression
            | ErrorCode::LzwCompressionNotAllowed
            | ErrorCode::InvalidStructureTree
            | ErrorCode::MultimediaNotAllowed
            | ErrorCode::ExternalContentNotAllowed
            | ErrorCode::InvalidAnnotation
            | ErrorCode::InvalidAction
            | ErrorCode::LaunchActionNotAllowed
            | ErrorCode::MissingAfRelationship
            | ErrorCode::PostScriptNotAllowed
            | ErrorCode::ReferenceXObjectNotAllowed
            | ErrorCode::OptionalContentIssue
            | ErrorCode::UnreadableContent => {
                result.add_error(ConversionError::new(
                    error.code,
                    format!("Cannot automatically fix: {}", error.message),
                ));
            },
        }

        Ok(())
    }

    /// Write the document's XMP packet for the target level, from a parsed
    /// model of the packet it has (or an empty one): the PDF/A identification
    /// replaced, not appended beside an old one, `dc:format` set, and every
    /// property of a schema PDF/A does not predefine dropped (§6.7.8 would
    /// otherwise require an extension schema for it), which the action reports.
    fn write_pdfa_xmp(
        &self,
        editor: &mut DocumentEditor,
        result: &mut ConversionResult,
        fixed: ErrorCode,
    ) -> Result<()> {
        use crate::extractors::xmp::XmpExtractor;
        let mut catalog = load_catalog_for_edit(editor)?;
        let existing_ref = catalog.get("Metadata").and_then(Object::as_reference);
        let existing_xml = existing_ref
            .and_then(|r| editor.current_object(r))
            .and_then(|o| o.decode_stream_data().ok())
            .map(|b| String::from_utf8_lossy(&b).into_owned());
        let mut model = existing_xml
            .and_then(|xml| XmpExtractor::parse_xmp(&xml).ok().flatten())
            .unwrap_or_default();
        model.raw_xml = None;

        let mut dropped: Vec<String> = model
            .custom
            .keys()
            .filter(|k| !pdfa_predefined_property(k))
            .cloned()
            .collect();
        dropped.sort();
        for key in &dropped {
            model.custom.remove(key);
        }
        model.custom.remove("pdfaid:amd");
        model
            .custom
            .insert("pdfaid:part".to_string(), self.level.xmp_part().to_string());
        model
            .custom
            .insert("pdfaid:conformance".to_string(), self.level.xmp_conformance().to_string());
        model.dc_format = Some("application/pdf".to_string());
        mirror_info_into_xmp(&super::validators::info_entries(editor.source()), &mut model);

        let xmp_bytes = crate::writer::XmpWriter::new(model).build_bytes();
        let mut stream_dict = std::collections::HashMap::new();
        stream_dict.insert("Type".to_string(), Object::Name("Metadata".to_string()));
        stream_dict.insert("Subtype".to_string(), Object::Name("XML".to_string()));
        stream_dict.insert("Length".to_string(), Object::Integer(xmp_bytes.len() as i64));
        // No /Filter: PDF/A requires the XMP stream in plain text.
        let stream = Object::Stream {
            dict: stream_dict,
            data: bytes::Bytes::from(xmp_bytes),
        };
        let action_type = match existing_ref {
            Some(r) => {
                editor.insert_modified(r.id, stream);
                ActionType::AddedPdfaIdentification
            },
            None => {
                let xmp_id = editor.alloc_id();
                editor.insert_modified(xmp_id, stream);
                catalog
                    .insert("Metadata".to_string(), Object::Reference(ObjectRef::new(xmp_id, 0)));
                let catalog_id = catalog_object_id(editor)?;
                editor.insert_modified(catalog_id, Object::Dictionary(catalog));
                ActionType::AddedXmpMetadata
            },
        };
        let mut message = format!(
            "Wrote XMP metadata identifying PDF/A-{}{}",
            self.level.xmp_part(),
            self.level.xmp_conformance().to_lowercase()
        );
        if !dropped.is_empty() {
            message.push_str(&format!(
                "; dropped properties of schemas PDF/A does not predefine: {}",
                dropped.join(", ")
            ));
        }
        result.add_action(ConversionAction::new(action_type, message).with_fixed_error(fixed));
        Ok(())
    }

    /// Embed a missing font by loading it from the system font database.
    ///
    /// Walks every page's /Resources/Font dict to find the font object whose /BaseFont
    /// matches `error.location`, then loads the matching face from fontdb and writes a
    /// FontFile2 stream + updated FontDescriptor back to the editor.
    #[cfg(feature = "rendering")]
    fn embed_font(
        &self,
        editor: &mut DocumentEditor,
        error: &ComplianceError,
        result: &mut ConversionResult,
    ) -> Result<()> {
        let font_name = error.location.as_deref().unwrap_or("Unknown").to_string();
        let font_objects = collect_font_objects_by_name(editor.source_mut(), &font_name)?;
        if font_objects.is_empty() {
            result.add_error(ConversionError::new(
                ErrorCode::FontNotEmbedded,
                format!("Font '{}' not found in document resources", font_name),
            ));
            return Ok(());
        }

        // Load font bytes from the system font database.
        let font_bytes = match load_system_font_bytes(&font_name) {
            Some(b) => b,
            None => {
                result.add_error(ConversionError::new(
                    ErrorCode::FontNotEmbedded,
                    format!(
                        "Font '{}' not found in system fonts; install the font to embed it",
                        font_name
                    ),
                ));
                return Ok(());
            },
        };

        if let Err(why) = embed_font_program(editor, font_objects, font_bytes, self.level) {
            result.add_error(ConversionError::new(
                ErrorCode::FontNotEmbedded,
                format!("Font '{font_name}' was not embedded: {why}"),
            ));
            return Ok(());
        }

        result.add_action(
            ConversionAction::new(
                ActionType::EmbeddedFont,
                format!("Embedded system font '{}'", font_name),
            )
            .with_fixed_error(ErrorCode::FontNotEmbedded),
        );
        Ok(())
    }

    /// Font embedding requires the `rendering` feature (provides fontdb).
    #[cfg(not(feature = "rendering"))]
    fn embed_font(
        &self,
        _editor: &mut DocumentEditor,
        error: &ComplianceError,
        result: &mut ConversionResult,
    ) -> Result<()> {
        let font_name = error.location.as_deref().unwrap_or("Unknown");
        result.add_error(ConversionError::new(
            ErrorCode::FontNotEmbedded,
            format!(
                "Font '{}' cannot be embedded without the `rendering` feature \
                 (rebuild with --features rendering)",
                font_name
            ),
        ));
        Ok(())
    }

    /// Write a real /OutputIntents array with an embedded sRGB ICC profile stream.
    fn add_output_intent(
        &self,
        editor: &mut DocumentEditor,
        result: &mut ConversionResult,
    ) -> Result<()> {
        let mut catalog = load_catalog_for_edit(editor)?;
        // ISO 19005-2 §6.2.3: the intent is /S /GTS_PDFA1 with an embedded
        // profile, and every intent embedding a profile embeds the same one.
        // An intent of another kind — a PDF/X file's GTS_PDFX — does not
        // count, but its profile characterises the document's colours, so the
        // PDF/A intent shares it.
        if crate::compliance::validators::pdfa_output_intent_channels(editor.source(), &catalog)
            .is_some()
        {
            return Ok(());
        }
        let mut existing: Vec<Object> = match catalog.get("OutputIntents") {
            Some(Object::Array(a)) => a.clone(),
            Some(Object::Reference(r)) => match editor.current_object(*r) {
                Some(Object::Array(a)) => a,
                _ => Vec::new(),
            },
            _ => Vec::new(),
        };
        let shared_profile = existing.iter().find_map(|intent| {
            let intent = match intent {
                Object::Reference(r) => editor.current_object(*r)?,
                other => other.clone(),
            };
            let intent = intent.as_dict()?;
            let profile = intent.get("DestOutputProfile")?.as_reference()?;
            let identifier = intent
                .get("OutputConditionIdentifier")
                .and_then(|i| i.as_string())
                .map(|i| String::from_utf8_lossy(i).into_owned())
                .unwrap_or_else(|| "Custom".to_string());
            Some((profile, identifier))
        });

        let (profile_ref, condition) = match shared_profile {
            Some((profile, identifier)) => (profile, identifier),
            None => {
                // With no profile to share and none configured, a document
                // drawn in DeviceCMYK and no DeviceRGB needs a CMYK one; an
                // sRGB intent would describe its device colours wrongly.
                if self.config.icc_profile.is_none() {
                    use crate::compliance::colour_use::{colour_uses, Family};
                    let (uses, _) = colour_uses(editor.source());
                    let cmyk = uses.iter().any(|u| u.family == Family::DeviceCmyk);
                    let rgb = uses.iter().any(|u| u.family == Family::DeviceRgb);
                    if cmyk && !rgb {
                        result.add_error(ConversionError::new(
                            ErrorCode::MissingOutputIntent,
                            "the document is drawn in DeviceCMYK; its output intent needs a \
                             CMYK ICC profile, which is not built in — supply one with \
                             ConversionConfig::icc_profile",
                        ));
                        return Ok(());
                    }
                }
                let icc_bytes: Vec<u8> = self
                    .config
                    .icc_profile
                    .clone()
                    .unwrap_or_else(|| Self::get_srgb_icc_profile().to_vec());

                // Build the ICC profile stream — uncompressed; PDF/A allows but
                // does not require compression here and plaintext is simplest
                // for validation.
                let mut icc_dict = std::collections::HashMap::new();
                icc_dict
                    .insert("N".to_string(), Object::Integer(icc_channel_count(&icc_bytes) as i64));
                icc_dict.insert("Length".to_string(), Object::Integer(icc_bytes.len() as i64));
                let icc_stream = Object::Stream {
                    dict: icc_dict,
                    data: bytes::Bytes::from(icc_bytes),
                };
                let icc_id = editor.alloc_id();
                editor.insert_modified(icc_id, icc_stream);
                (ObjectRef::new(icc_id, 0), "sRGB IEC61966-2.1".to_string())
            },
        };

        // Build the OutputIntent dictionary.
        let mut oi = std::collections::HashMap::new();
        oi.insert("Type".to_string(), Object::Name("OutputIntent".to_string()));
        oi.insert("S".to_string(), Object::Name("GTS_PDFA1".to_string()));
        oi.insert("OutputConditionIdentifier".to_string(), Object::text_string(&condition));
        oi.insert("RegistryName".to_string(), Object::text_string("http://www.color.org"));
        oi.insert("Info".to_string(), Object::text_string(&condition));
        oi.insert("DestOutputProfile".to_string(), Object::Reference(profile_ref));

        existing.push(Object::Dictionary(oi));
        catalog.insert("OutputIntents".to_string(), Object::Array(existing));
        let cat_id = catalog_object_id(editor)?;
        editor.insert_modified(cat_id, Object::Dictionary(catalog));

        result.add_action(
            ConversionAction::new(
                ActionType::AddedOutputIntent,
                format!("Added a GTS_PDFA1 OutputIntent ({condition})"),
            )
            .with_fixed_error(ErrorCode::MissingOutputIntent),
        );
        Ok(())
    }

    /// Write the file as PDF 1.4, as PDF/A-1 requires (ISO 19005-1 §6.1.2):
    /// the header declares 1.4 and the catalog's `/Version` is removed. The
    /// full rewrite already writes a cross-reference table and no object
    /// streams. Content using later features is its own validation error.
    fn write_as_pdf14(
        &self,
        editor: &mut DocumentEditor,
        result: &mut ConversionResult,
    ) -> Result<()> {
        editor.set_output_version((1, 4));
        let mut catalog = load_catalog_for_edit(editor)?;
        if catalog.remove("Version").is_some() {
            let cat_id = catalog_object_id(editor)?;
            editor.insert_modified(cat_id, Object::Dictionary(catalog));
        }
        result.add_action(
            ConversionAction::new(
                ActionType::WroteEarlierPdfVersion,
                "Wrote the file as PDF 1.4 (header, no catalog /Version, a cross-reference \
                 table, no object streams)",
            )
            .with_fixed_error(ErrorCode::FileStructureNotAllowed),
        );
        Ok(())
    }

    /// Remove JavaScript from /Names/JavaScript, /OpenAction (if JS), and /AA entries.
    fn remove_javascript(
        &self,
        editor: &mut DocumentEditor,
        result: &mut ConversionResult,
    ) -> Result<()> {
        let mut touched = false;

        // 1. /Names /JavaScript tree
        if let Some((mut names, names_id)) = load_names_for_edit(editor)? {
            if names.remove("JavaScript").is_some() {
                store_names(editor, names, names_id)?;
                touched = true;
            }
        }

        // 2. Every JavaScript action wherever it is attached — the catalog,
        //    pages, annotations, form fields, outline items — including one a
        //    /Next chain reaches (§12.6). A trigger is removed with its chain.
        let catalog = load_catalog_for_edit(editor)?;
        let page_refs = editor.source().all_page_refs().unwrap_or_default();
        let found: Vec<(OwnerSite, Vec<Trigger>)> = {
            let load = |r: ObjectRef| editor.current_object(r);
            actions::action_owners(&catalog, &page_refs, &load)
                .into_iter()
                .filter_map(|owner| {
                    let triggers = actions::triggers_reaching(&owner.dict, "JavaScript", &load);
                    (!triggers.is_empty()).then_some((owner.site, triggers))
                })
                .collect()
        };
        for (site, triggers) in found {
            // Each edit re-reads its object as staged so far, so two edits of
            // one object — a page's /AA and an annotation written into its
            // /Annots — both land.
            editor.remove_action_triggers(site, &triggers)?;
            touched = true;
        }

        if touched {
            result.add_action(
                ConversionAction::new(
                    ActionType::RemovedJavaScript,
                    "Removed JavaScript actions from /Names and from every action trigger",
                )
                .with_fixed_error(ErrorCode::JavaScriptNotAllowed),
            );
        }
        Ok(())
    }

    /// Strip the /Encrypt marker from the trailer.
    ///
    /// Safe only when content streams are already accessible — the editor's
    /// `write_full_to_writer` never writes /Encrypt unless `SaveOptions::encryption`
    /// is set, so converted output will be unencrypted as long as the source bytes
    /// were readable (i.e. no password required).
    fn remove_encryption(
        &self,
        editor: &mut DocumentEditor,
        result: &mut ConversionResult,
    ) -> Result<()> {
        // Probe: if we can read page content the source was decrypted.
        if editor.source_mut().get_page_content_data(0).is_err() {
            result.add_error(ConversionError::new(
                ErrorCode::EncryptionNotAllowed,
                "Document content is inaccessible; cannot strip encryption safely",
            ));
            return Ok(());
        }
        // The editor's save path already omits /Encrypt from the new trailer
        // (write_full_to_writer only adds /Encrypt when SaveOptions::encryption is set).
        // No additional mutation is required — just record the action.
        result.add_action(
            ConversionAction::new(
                ActionType::RemovedEncryption,
                "Encryption marker will be absent from the saved output",
            )
            .with_fixed_error(ErrorCode::EncryptionNotAllowed),
        );
        Ok(())
    }

    /// Flatten transparency by re-rendering every page to a raster image via tiny-skia.
    #[cfg(feature = "rendering")]
    fn flatten_transparency(
        &self,
        editor: &mut DocumentEditor,
        result: &mut ConversionResult,
    ) -> Result<()> {
        let flat_bytes = crate::rendering::flatten_to_images(editor.source(), 144)?;
        editor.replace_source_bytes(flat_bytes)?;
        result.add_action(
            ConversionAction::new(
                ActionType::FlattenedTransparency,
                "Re-rendered all pages at 144 dpi to eliminate transparency",
            )
            .with_fixed_error(ErrorCode::TransparencyNotAllowed),
        );
        Ok(())
    }

    /// Transparency flattening requires the `rendering` feature.
    #[cfg(not(feature = "rendering"))]
    fn flatten_transparency(
        &self,
        _editor: &mut DocumentEditor,
        result: &mut ConversionResult,
    ) -> Result<()> {
        result.add_error(ConversionError::new(
            ErrorCode::TransparencyNotAllowed,
            "Transparency flattening requires the `rendering` feature; use PDF/A-2b or -3b \
             (which allow transparency) or rebuild with --features rendering",
        ));
        Ok(())
    }

    /// Remove /EmbeddedFiles from the /Names dictionary.
    fn remove_embedded_files(
        &self,
        editor: &mut DocumentEditor,
        result: &mut ConversionResult,
    ) -> Result<()> {
        let removed = if let Some((mut names, names_id)) = load_names_for_edit(editor)? {
            if names.remove("EmbeddedFiles").is_some() {
                store_names(editor, names, names_id)?;
                true
            } else {
                false
            }
        } else {
            false
        };

        if removed {
            result.add_action(
                ConversionAction::new(
                    ActionType::RemovedEmbeddedFiles,
                    "Removed /EmbeddedFiles from /Names",
                )
                .with_fixed_error(ErrorCode::EmbeddedFileNotAllowed),
            );
        }
        Ok(())
    }

    /// Drop /AlternatePresentations from /Names and /PresSteps from every
    /// page (ISO 19005-2 §6.10). Neither changes what a page shows: a
    /// slideshow and presentation steps are alternatives to the page content.
    fn remove_alternate_presentations(
        &self,
        editor: &mut DocumentEditor,
        result: &mut ConversionResult,
    ) -> Result<()> {
        let mut removed = Vec::new();
        if let Some((mut names, names_id)) = load_names_for_edit(editor)? {
            if names.remove("AlternatePresentations").is_some() {
                store_names(editor, names, names_id)?;
                removed.push("/AlternatePresentations from /Names");
            }
        }
        let page_refs = editor.source().all_page_refs()?;
        let mut pages = 0;
        for r in page_refs {
            if let Some(Object::Dictionary(mut page)) = editor.current_object(r) {
                if page.remove("PresSteps").is_some() {
                    editor.insert_modified(r.id, Object::Dictionary(page));
                    pages += 1;
                }
            }
        }
        let steps = format!("/PresSteps from {pages} page(s)");
        if pages > 0 {
            removed.push(&steps);
        }
        if !removed.is_empty() {
            result.add_action(
                ConversionAction::new(
                    ActionType::RemovedAlternatePresentations,
                    format!("Removed {}", removed.join(" and ")),
                )
                .with_fixed_error(ErrorCode::AlternatePresentationNotAllowed),
            );
        }
        Ok(())
    }

    /// Set /Lang on the catalog (default "en").
    fn add_language(
        &self,
        editor: &mut DocumentEditor,
        result: &mut ConversionResult,
    ) -> Result<()> {
        let mut catalog = load_catalog_for_edit(editor)?;
        if !catalog.contains_key("Lang") {
            catalog.insert("Lang".to_string(), Object::text_string("en"));
            let cat_id = catalog_object_id(editor)?;
            editor.insert_modified(cat_id, Object::Dictionary(catalog));
        }
        result.add_action(
            ConversionAction::new(ActionType::AddedLanguage, "Set catalog /Lang to 'en'")
                .with_fixed_error(ErrorCode::MissingLanguage),
        );
        Ok(())
    }

    /// Synthesise a raster /AP N stream for every annotation that lacks one.
    ///
    /// Renders the annotation's bounding rect on its page via the tiny-skia engine,
    /// wraps the PNG pixels as a raw-RGB Image XObject, then embeds it inside a
    /// Form XObject that becomes the /AP /N entry.  All annotations on all pages are
    /// processed in a single call (the `applied` dedup ensures we only reach here once
    /// per `ErrorCode::MissingAppearanceStream`).
    #[cfg(feature = "rendering")]
    fn fix_annotation_appearance(
        &self,
        editor: &mut DocumentEditor,
        _error: &ComplianceError,
        result: &mut ConversionResult,
    ) -> Result<()> {
        use crate::rendering::{render_page_region, RenderOptions};

        let page_count = editor.source_mut().page_count()?;
        let mut fixed = 0usize;

        for page_idx in 0..page_count {
            // Collect annotations that are missing an /AP /N entry.
            let page_ref = match editor.source().get_page_ref(page_idx) {
                Ok(r) => r,
                Err(_) => continue,
            };
            let page_obj = match editor.source().load_object(page_ref) {
                Ok(o) => o,
                Err(_) => continue,
            };
            let annots_arr = match page_obj.as_dict().and_then(|d| d.get("Annots")).cloned() {
                Some(a) => match editor.source().resolve_references(&a, 1) {
                    Ok(o) => o,
                    Err(_) => continue,
                },
                None => continue,
            };
            let annots = match annots_arr.as_array() {
                Some(a) => a.clone(),
                None => continue,
            };

            for annot_ref_obj in annots {
                let annot_ref = match annot_ref_obj.as_reference() {
                    Some(r) => r,
                    None => continue,
                };
                let annot_obj = match editor.source().load_object(annot_ref) {
                    Ok(o) => o,
                    Err(_) => continue,
                };
                let annot_dict = match annot_obj.as_dict() {
                    Some(d) => d.clone(),
                    None => continue,
                };

                // Skip if /AP /N already present.
                if let Some(ap) = annot_dict.get("AP") {
                    if let Ok(ap_resolved) = editor.source().resolve_references(ap, 1) {
                        if ap_resolved.as_dict().and_then(|d| d.get("N")).is_some() {
                            continue;
                        }
                    }
                }

                // Parse /Rect.
                let rect = match annot_dict.get("Rect").and_then(|r| r.as_array()) {
                    Some(arr) if arr.len() == 4 => {
                        let nums: Vec<f32> = arr
                            .iter()
                            .filter_map(|o| {
                                o.as_real()
                                    .map(|r| r as f32)
                                    .or_else(|| o.as_integer().map(|i| i as f32))
                            })
                            .collect();
                        if nums.len() == 4 {
                            // §7.9.5: either diagonal. Unnormalised, the width
                            // or height below comes out negative, the `w <= 0`
                            // guard skips the annotation, and the conversion
                            // reports success without synthesising the /AP it
                            // was invoked to synthesise.
                            let [x0, y0, x1, y1] = crate::geometry::normalized_corners(
                                nums[0], nums[1], nums[2], nums[3],
                            );
                            (x0, y0, x1 - x0, y1 - y0)
                        } else {
                            continue;
                        }
                    },
                    _ => continue,
                };
                let (x, y, w, h) = rect;
                if w <= 0.0 || h <= 0.0 {
                    continue;
                }

                // Render the annotation region.
                let opts = RenderOptions::with_dpi(144);
                let rendered =
                    match render_page_region(editor.source(), page_idx, (x, y, w, h), &opts) {
                        Ok(r) => r,
                        Err(_) => continue,
                    };

                // Decode PNG to raw RGB bytes so we can embed as a /ColorSpace /DeviceRGB image.
                let img = match image::load_from_memory(&rendered.data) {
                    Ok(i) => i,
                    Err(_) => continue,
                };
                // The region comes back as the page is shown, turned by its
                // /Rotate (Table 30); the appearance is drawn in user space,
                // where the viewer turns it again, so it is turned back.
                let img = match editor
                    .source()
                    .get_page_rotation(page_idx)
                    .unwrap_or(0)
                    .rem_euclid(360)
                {
                    90 => img.rotate270(),
                    180 => img.rotate180(),
                    270 => img.rotate90(),
                    _ => img,
                }
                .to_rgb8();
                let img_w = img.width();
                let img_h = img.height();
                let raw_rgb: Vec<u8> = img.into_raw();

                // Image XObject.
                let mut img_dict = std::collections::HashMap::new();
                img_dict.insert("Type".to_string(), Object::Name("XObject".to_string()));
                img_dict.insert("Subtype".to_string(), Object::Name("Image".to_string()));
                img_dict.insert("Width".to_string(), Object::Integer(img_w as i64));
                img_dict.insert("Height".to_string(), Object::Integer(img_h as i64));
                img_dict.insert("ColorSpace".to_string(), Object::Name("DeviceRGB".to_string()));
                img_dict.insert("BitsPerComponent".to_string(), Object::Integer(8));
                img_dict.insert("Length".to_string(), Object::Integer(raw_rgb.len() as i64));
                let img_id = editor.alloc_id();
                editor.insert_modified(
                    img_id,
                    Object::Stream {
                        dict: img_dict,
                        data: bytes::Bytes::from(raw_rgb),
                    },
                );

                // Form XObject: content stream "q W 0 0 H cm /Im Do Q".
                let content = format!("q {} 0 0 {} 0 0 cm /Im Do Q", img_w, img_h);
                let mut res_dict = std::collections::HashMap::new();
                let mut xobj_dict = std::collections::HashMap::new();
                xobj_dict.insert("Im".to_string(), Object::Reference(ObjectRef::new(img_id, 0)));
                res_dict.insert("XObject".to_string(), Object::Dictionary(xobj_dict));
                let mut form_dict = std::collections::HashMap::new();
                form_dict.insert("Type".to_string(), Object::Name("XObject".to_string()));
                form_dict.insert("Subtype".to_string(), Object::Name("Form".to_string()));
                form_dict.insert(
                    "BBox".to_string(),
                    Object::Array(vec![
                        Object::Integer(0),
                        Object::Integer(0),
                        Object::Integer(img_w as i64),
                        Object::Integer(img_h as i64),
                    ]),
                );
                form_dict.insert("Resources".to_string(), Object::Dictionary(res_dict));
                form_dict.insert("Length".to_string(), Object::Integer(content.len() as i64));
                let form_id = editor.alloc_id();
                editor.insert_modified(
                    form_id,
                    Object::Stream {
                        dict: form_dict,
                        data: bytes::Bytes::from(content.into_bytes()),
                    },
                );

                // /AP dict pointing to the Form XObject.
                let mut ap_dict = std::collections::HashMap::new();
                ap_dict.insert("N".to_string(), Object::Reference(ObjectRef::new(form_id, 0)));
                let mut updated_annot = annot_dict;
                updated_annot.insert("AP".to_string(), Object::Dictionary(ap_dict));
                editor.insert_modified(annot_ref.id, Object::Dictionary(updated_annot));
                fixed += 1;
            }
        }

        if fixed > 0 {
            result.add_action(
                ConversionAction::new(
                    ActionType::FixedAnnotation,
                    format!("Generated raster /AP N streams for {} annotation(s)", fixed),
                )
                .with_fixed_error(ErrorCode::MissingAppearanceStream),
            );
        }
        Ok(())
    }

    /// Annotation appearance generation requires the `rendering` feature.
    #[cfg(not(feature = "rendering"))]
    fn fix_annotation_appearance(
        &self,
        _editor: &mut DocumentEditor,
        error: &ComplianceError,
        result: &mut ConversionResult,
    ) -> Result<()> {
        let location = error.location.as_deref().unwrap_or("annotation");
        result.add_error(ConversionError::new(
            ErrorCode::MissingAppearanceStream,
            format!(
                "Cannot generate appearance stream for {} — rebuild with \
                 --features rendering to enable annotation appearance synthesis",
                location
            ),
        ));
        Ok(())
    }

    /// A fresh XMP packet for PDF/A: the identification and `dc:format`, as
    /// [`write_pdfa_xmp`](Self::write_pdfa_xmp) writes it for a document with
    /// none.
    #[cfg(test)]
    fn generate_xmp_metadata(&self) -> String {
        let mut model = crate::extractors::xmp::XmpMetadata::new();
        model
            .custom
            .insert("pdfaid:part".to_string(), self.level.xmp_part().to_string());
        model
            .custom
            .insert("pdfaid:conformance".to_string(), self.level.xmp_conformance().to_string());
        model.dc_format = Some("application/pdf".to_string());
        crate::writer::XmpWriter::new(model).build()
    }

    /// Get the sRGB ICC profile data.
    pub fn get_srgb_icc_profile() -> &'static [u8] {
        // Minimal sRGB ICC profile header (would be replaced with full profile)
        // In a production implementation, this would be the complete sRGB profile
        include_bytes!("srgb_profile_placeholder.bin")
    }
}

/// Resolve the catalog's object ID from the trailer `/Root` entry.
fn catalog_object_id(editor: &DocumentEditor) -> Result<u32> {
    use crate::error::Error;
    editor
        .source()
        .trailer()
        .as_dict()
        .and_then(|d| d.get("Root"))
        .and_then(|r| r.as_reference())
        .map(|r| r.id)
        .ok_or_else(|| Error::InvalidPdf("Trailer missing /Root reference".to_string()))
}

/// Load the catalog dictionary for editing.
///
/// Prefers any already-staged version in `editor.modified_objects` so that
/// multiple fix methods in the same conversion run compose correctly.
fn load_catalog_for_edit(
    editor: &mut DocumentEditor,
) -> Result<std::collections::HashMap<String, Object>> {
    use crate::error::Error;
    let catalog_id = catalog_object_id(editor)?;
    if let Some(staged) = editor.get_modified(catalog_id) {
        if let Some(d) = staged.as_dict() {
            return Ok(d.clone());
        }
    }
    editor
        .source()
        .load_object(ObjectRef::new(catalog_id, 0))?
        .as_dict()
        .cloned()
        .ok_or_else(|| Error::InvalidPdf("Catalog is not a dictionary".to_string()))
}

/// Load the /Names dictionary for editing, returning `(dict, indirect_id)`.
///
/// `indirect_id == 0` signals the Names dict is inline in the catalog; callers
/// must use `store_names` which routes to `load_catalog_for_edit` in that case.
fn load_names_for_edit(
    editor: &mut DocumentEditor,
) -> Result<Option<(std::collections::HashMap<String, Object>, u32)>> {
    let catalog = load_catalog_for_edit(editor)?;
    let names_obj = match catalog.get("Names") {
        Some(o) => o.clone(),
        None => return Ok(None),
    };
    match names_obj {
        Object::Reference(r) => {
            let id = r.id;
            if let Some(staged) = editor.get_modified(id) {
                if let Some(d) = staged.as_dict() {
                    return Ok(Some((d.clone(), id)));
                }
            }
            match editor.source().load_object(r) {
                Ok(Object::Dictionary(d)) => Ok(Some((d, id))),
                _ => Ok(None),
            }
        },
        Object::Dictionary(d) => Ok(Some((d, 0))),
        _ => Ok(None),
    }
}

/// Persist a (possibly modified) Names dict back to the editor.
///
/// When `names_id == 0` the dict was inline; it is re-embedded into the catalog.
/// When the dict is empty after removals the /Names entry is dropped entirely.
fn store_names(
    editor: &mut DocumentEditor,
    names: std::collections::HashMap<String, Object>,
    names_id: u32,
) -> Result<()> {
    if names_id == 0 {
        let mut catalog = load_catalog_for_edit(editor)?;
        if names.is_empty() {
            catalog.remove("Names");
        } else {
            catalog.insert("Names".to_string(), Object::Dictionary(names));
        }
        let cat_id = catalog_object_id(editor)?;
        editor.insert_modified(cat_id, Object::Dictionary(catalog));
    } else if names.is_empty() {
        // Remove the /Names reference from catalog.
        let mut catalog = load_catalog_for_edit(editor)?;
        catalog.remove("Names");
        let cat_id = catalog_object_id(editor)?;
        editor.insert_modified(cat_id, Object::Dictionary(catalog));
    } else {
        editor.insert_modified(names_id, Object::Dictionary(names));
    }
    Ok(())
}

/// Walk every page's /Resources/Font dict and return `(object_id, font_dict)` for
/// each indirect font object whose /BaseFont matches `target`.
///
/// Used by `embed_font()` to locate exactly the objects that need a FontFile2 stream.
#[cfg(feature = "rendering")]
fn collect_font_objects_by_name(
    doc: &mut PdfDocument,
    target: &str,
) -> Result<Vec<(u32, std::collections::HashMap<String, Object>)>> {
    let page_count = doc.page_count()?;
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut found: Vec<(u32, std::collections::HashMap<String, Object>)> = Vec::new();

    for idx in 0..page_count {
        let page_ref = match doc.get_page_ref(idx) {
            Ok(r) => r,
            Err(_) => continue,
        };
        let page_obj = match doc.load_object(page_ref) {
            Ok(o) => o,
            Err(_) => continue,
        };
        let resources = match page_obj.as_dict().and_then(|d| d.get("Resources")).cloned() {
            Some(r) => match doc.resolve_references(&r, 2) {
                Ok(o) => o,
                Err(_) => continue,
            },
            None => continue,
        };
        let font_map = match resources.as_dict().and_then(|d| d.get("Font")).cloned() {
            Some(f) => match doc.resolve_references(&f, 1) {
                Ok(o) => o,
                Err(_) => continue,
            },
            None => continue,
        };
        let fonts = match font_map.as_dict() {
            Some(d) => d.clone(),
            None => continue,
        };
        #[expect(
            clippy::iter_over_hash_type,
            reason = "`found` is sorted by source object id after the loop"
        )]
        for font_obj in fonts.values() {
            let font_ref = match font_obj.as_reference() {
                Some(r) => r,
                None => continue,
            };
            if !seen.insert(font_ref.id) {
                continue;
            }
            let resolved = match doc.load_object(font_ref) {
                Ok(o) => o,
                Err(_) => continue,
            };
            let fd = match resolved.as_dict() {
                Some(d) => d.clone(),
                None => continue,
            };
            let base_font = fd.get("BaseFont").and_then(|o| o.as_name()).unwrap_or("");
            if base_font == target {
                found.push((font_ref.id, fd));
            }
        }
    }
    // §7.3.7 (`docs/spec/pdf.md:1792`): a dictionary's entries "shall be
    // unordered … That ordering shall be ignored". `fonts.values()` above walks
    // a `HashMap`, so without this the order in which matching fonts are found
    // — and therefore the object ids they are given in the written PDF/A —
    // varied between runs of the same binary on the same file. Sorting by the
    // source object id is a total order and is the same repair already applied
    // to the byte-identical loops in two other files.
    found.sort_by_key(|(id, _)| *id);
    Ok(found)
}

/// Map the 14 standard PDF Type1 PostScript names to open-source system font
/// families. The URW Base 35 collection ships by default on most Linux
/// distributions and is metrically equivalent to the Adobe originals.
#[cfg(feature = "rendering")]
fn std14_alias(ps_name: &str) -> Option<(&'static str, fontdb::Weight, fontdb::Style)> {
    match ps_name {
        // Helvetica family → Nimbus Sans / Liberation Sans
        "Helvetica" => Some(("Nimbus Sans", fontdb::Weight::NORMAL, fontdb::Style::Normal)),
        "Helvetica-Bold" => Some(("Nimbus Sans", fontdb::Weight::BOLD, fontdb::Style::Normal)),
        "Helvetica-Oblique" => Some(("Nimbus Sans", fontdb::Weight::NORMAL, fontdb::Style::Italic)),
        "Helvetica-BoldOblique" => {
            Some(("Nimbus Sans", fontdb::Weight::BOLD, fontdb::Style::Italic))
        },
        // Times family → Nimbus Roman / C059
        "Times-Roman" => Some(("Nimbus Roman", fontdb::Weight::NORMAL, fontdb::Style::Normal)),
        "Times-Bold" => Some(("Nimbus Roman", fontdb::Weight::BOLD, fontdb::Style::Normal)),
        "Times-Italic" => Some(("Nimbus Roman", fontdb::Weight::NORMAL, fontdb::Style::Italic)),
        "Times-BoldItalic" => Some(("Nimbus Roman", fontdb::Weight::BOLD, fontdb::Style::Italic)),
        // Courier family → Nimbus Mono PS / Liberation Mono
        "Courier" => Some(("Nimbus Mono PS", fontdb::Weight::NORMAL, fontdb::Style::Normal)),
        "Courier-Bold" => Some(("Nimbus Mono PS", fontdb::Weight::BOLD, fontdb::Style::Normal)),
        "Courier-Oblique" => {
            Some(("Nimbus Mono PS", fontdb::Weight::NORMAL, fontdb::Style::Italic))
        },
        "Courier-BoldOblique" => {
            Some(("Nimbus Mono PS", fontdb::Weight::BOLD, fontdb::Style::Italic))
        },
        _ => None,
    }
}

/// Parse the number of colorant channels from an ICC profile header (bytes 16–19).
/// Falls back to 3 (sRGB) when the profile is too short or the color space is unknown.
fn icc_channel_count(icc: &[u8]) -> i32 {
    // ICC.1 §7.2.6: colour space field is a 4-byte ASCII string at offset 16.
    if icc.len() < 20 {
        return 3;
    }
    match &icc[16..20] {
        b"XYZ " | b"Lab " | b"RGB " | b"Luv " | b"YCbr" | b"Yxy " => 3,
        b"CMYK" => 4,
        b"GRAY" => 1,
        b"HSV " | b"HLS " => 3,
        b"CMY " => 3,
        b"2CLR" => 2,
        b"3CLR" => 3,
        b"4CLR" => 4,
        b"5CLR" => 5,
        b"6CLR" => 6,
        b"7CLR" => 7,
        b"8CLR" => 8,
        _ => 3,
    }
}

#[cfg(feature = "rendering")]
static CONVERTER_FONTDB: std::sync::OnceLock<std::sync::Arc<fontdb::Database>> =
    std::sync::OnceLock::new();

#[cfg(feature = "rendering")]
fn converter_fontdb() -> std::sync::Arc<fontdb::Database> {
    CONVERTER_FONTDB
        .get_or_init(|| {
            let mut db = fontdb::Database::new();
            db.load_system_fonts();
            std::sync::Arc::new(db)
        })
        .clone()
}

#[cfg(feature = "rendering")]
fn load_system_font_bytes(font_name: &str) -> Option<Vec<u8>> {
    let db = converter_fontdb();

    // Strip subset tag prefix "ABCDEF+" if present.
    let clean = {
        let s = font_name.trim_start_matches(|c: char| c.is_ascii_uppercase());
        s.strip_prefix('+').unwrap_or(font_name)
    };

    // Build candidate family names: try exact PS name first, then std14 alias,
    // then the base family split on '-'.
    let weight = if clean.contains("Bold") {
        fontdb::Weight::BOLD
    } else {
        fontdb::Weight::NORMAL
    };
    let style = if clean.contains("Italic") || clean.contains("Oblique") {
        fontdb::Style::Italic
    } else {
        fontdb::Style::Normal
    };

    // Collect candidate (family, weight, style) tuples in priority order.
    let mut candidates: Vec<(&str, fontdb::Weight, fontdb::Style)> = Vec::new();
    if let Some(alias) = std14_alias(clean) {
        candidates.push(alias);
        // Also try Liberation equivalents as fallback.
        let lib_family = match alias.0 {
            "Nimbus Sans" => Some("Liberation Sans"),
            "Nimbus Roman" => Some("Liberation Serif"),
            "Nimbus Mono PS" => Some("Liberation Mono"),
            _ => None,
        };
        if let Some(lf) = lib_family {
            candidates.push((lf, alias.1, alias.2));
        }
    }
    // Also try the name as-is and the base family (split on '-').
    candidates.push((clean, weight, style));
    let base_family = clean.split('-').next().unwrap_or(clean);
    if base_family != clean {
        candidates.push((base_family, weight, style));
    }

    for (family, w, s) in candidates {
        let query = fontdb::Query {
            families: &[fontdb::Family::Name(family)],
            weight: w,
            style: s,
            stretch: fontdb::Stretch::Normal,
        };
        if let Some(id) = db.query(&query) {
            let mut result: Option<Vec<u8>> = None;
            db.with_face_data(id, |data, _index| {
                result = Some(data.to_vec());
            });
            if result.is_some() {
                return result;
            }
        }
    }
    None
}

/// Embed the font program `program` for every simple font in `font_objects`,
/// conformantly or not at all.
///
/// * The program is written as the format it is: a TrueType (`glyf`) program
///   as `/FontFile2` with the `/Length1` Table 127 requires for it, a CFF-based
///   OpenType program as `/FontFile3` — `/OpenType` for PDF/A-2 and -3, and
///   for PDF/A-1 (PDF 1.4, before the OpenType subtype) the bare CFF as
///   `/Type1C` when the font is a Type 1 font.
/// * A new descriptor takes its metrics from the program, not invented ones.
/// * The document's `/Widths` must agree with the program's advances wherever
///   the program has the glyph (PDF/A-2 6.2.11.5); a program that draws other
///   widths is a different font.
///
/// A font collection (one face must be extracted first) and a composite font
/// (a substitute program cannot honour its CIDs) are refused.
#[cfg(feature = "rendering")]
fn embed_font_program(
    editor: &mut DocumentEditor,
    font_objects: Vec<(u32, std::collections::HashMap<String, Object>)>,
    program: Vec<u8>,
    level: PdfALevel,
) -> std::result::Result<(), String> {
    use super::types::PdfAPart;
    if program.starts_with(b"ttcf") {
        return Err("the system font is a font collection".to_string());
    }
    let face = ttf_parser::Face::parse(&program, 0)
        .map_err(|e| format!("the system font cannot be parsed ({e})"))?;
    let tables = face.tables();
    let is_cff = tables.cff.is_some() || tables.cff2.is_some();
    if !is_cff && tables.glyf.is_none() {
        return Err("the system font has neither TrueType outlines nor CFF".to_string());
    }
    let scale = 1000.0 / f64::from(face.units_per_em());
    let units = |v: i16| (f64::from(v) * scale).round() as i64;

    for (_, font_dict) in &font_objects {
        let subtype = font_dict
            .get("Subtype")
            .and_then(Object::as_name)
            .unwrap_or("");
        if subtype == "Type0" {
            return Err("it is a composite font, and a substitute program cannot honour its CIDs"
                .to_string());
        }
        check_widths(editor, font_dict, &face, scale)?;
    }

    // The font file stream, in the program's own format.
    let mut ff_dict = std::collections::HashMap::new();
    let (ff_key, data) = if !is_cff {
        ff_dict.insert("Length1".to_string(), Object::Integer(program.len() as i64));
        ("FontFile2", program.clone())
    } else if level.part() != PdfAPart::Part1 {
        ff_dict.insert("Subtype".to_string(), Object::Name("OpenType".to_string()));
        ("FontFile3", program.clone())
    } else {
        let all_type1 = font_objects
            .iter()
            .all(|(_, d)| d.get("Subtype").and_then(Object::as_name) == Some("Type1"));
        let cff = face
            .raw_face()
            .table(ttf_parser::Tag::from_bytes(b"CFF "))
            .filter(|_| all_type1)
            .ok_or_else(|| {
                "PDF/A-1 cannot hold a CFF-based OpenType program for a TrueType font".to_string()
            })?;
        ff_dict.insert("Subtype".to_string(), Object::Name("Type1C".to_string()));
        ("FontFile3", cff.to_vec())
    };
    ff_dict.insert("Length".to_string(), Object::Integer(data.len() as i64));
    let ff_id = editor.alloc_id();
    editor.insert_modified(
        ff_id,
        Object::Stream {
            dict: ff_dict,
            data: bytes::Bytes::from(data),
        },
    );

    for (font_id, mut font_dict) in font_objects {
        let existing = font_dict
            .get("FontDescriptor")
            .and_then(Object::as_reference)
            .and_then(|r| Some((r, editor.current_object(r)?.as_dict()?.clone())));
        let desc_id = match existing {
            Some((r, mut d)) => {
                for key in ["FontFile", "FontFile2", "FontFile3"] {
                    d.remove(key);
                }
                d.insert(ff_key.to_string(), Object::Reference(ObjectRef::new(ff_id, 0)));
                editor.insert_modified(r.id, Object::Dictionary(d));
                r.id
            },
            None => {
                let base_font = font_dict
                    .get("BaseFont")
                    .and_then(Object::as_name)
                    .unwrap_or("Unknown")
                    .to_string();
                let bbox = face.global_bounding_box();
                // Nonsymbolic (bit 6) for a Latin text encoding, else Symbolic (bit 3);
                // FixedPitch (bit 1) and Italic (bit 7) from the program (Table 123).
                let latin = matches!(
                    font_dict.get("Encoding").and_then(Object::as_name),
                    Some("WinAnsiEncoding" | "MacRomanEncoding" | "StandardEncoding")
                );
                let mut flags = if latin { 32 } else { 4 };
                if face.is_monospaced() {
                    flags |= 1;
                }
                if face.is_italic() {
                    flags |= 64;
                }
                let weight = f64::from(face.weight().to_number());
                let mut d = std::collections::HashMap::new();
                d.insert("Type".to_string(), Object::Name("FontDescriptor".to_string()));
                d.insert("FontName".to_string(), Object::Name(base_font));
                d.insert("Flags".to_string(), Object::Integer(flags));
                d.insert("ItalicAngle".to_string(), Object::Real(f64::from(face.italic_angle())));
                d.insert("Ascent".to_string(), Object::Integer(units(face.ascender())));
                d.insert("Descent".to_string(), Object::Integer(units(face.descender())));
                d.insert(
                    "CapHeight".to_string(),
                    Object::Integer(units(face.capital_height().unwrap_or(face.ascender()))),
                );
                // StemV is not in the program; the usual estimate from its weight.
                d.insert(
                    "StemV".to_string(),
                    Object::Integer((50.0 + (weight / 65.0).powi(2)).round() as i64),
                );
                d.insert(
                    "FontBBox".to_string(),
                    Object::Array(
                        [bbox.x_min, bbox.y_min, bbox.x_max, bbox.y_max]
                            .into_iter()
                            .map(|v| Object::Integer(units(v)))
                            .collect(),
                    ),
                );
                d.insert(ff_key.to_string(), Object::Reference(ObjectRef::new(ff_id, 0)));
                let id = editor.alloc_id();
                editor.insert_modified(id, Object::Dictionary(d));
                id
            },
        };
        font_dict
            .insert("FontDescriptor".to_string(), Object::Reference(ObjectRef::new(desc_id, 0)));
        editor.insert_modified(font_id, Object::Dictionary(font_dict));
    }
    Ok(())
}

/// Refuse a program whose advances disagree with the document's `/Widths`
/// for a code whose glyph the program has (PDF/A-2 6.2.11.5).
#[cfg(feature = "rendering")]
fn check_widths(
    editor: &DocumentEditor,
    font_dict: &std::collections::HashMap<String, Object>,
    face: &ttf_parser::Face<'_>,
    scale: f64,
) -> std::result::Result<(), String> {
    let first = font_dict.get("FirstChar").and_then(Object::as_integer);
    let widths = match font_dict.get("Widths") {
        Some(Object::Array(a)) => Some(a.clone()),
        Some(Object::Reference(r)) => editor
            .current_object(*r)
            .and_then(|o| o.as_array().cloned()),
        _ => None,
    };
    let (Some(first), Some(widths)) = (first, widths) else {
        // No /Widths: a reader takes the widths from the program itself.
        return Ok(());
    };
    let info =
        crate::fonts::FontInfo::from_dict(&Object::Dictionary(font_dict.clone()), editor.source())
            .map_err(|e| format!("the font dictionary cannot be read ({e})"))?;
    let mut mismatches = Vec::new();
    for (i, w) in widths.iter().enumerate() {
        let Some(declared) = w.as_integer().map(|v| v as f64).or_else(|| w.as_real()) else {
            continue;
        };
        let code = first + i as i64;
        let Some(c) = u32::try_from(code)
            .ok()
            .and_then(|code| info.char_to_unicode(code))
            .and_then(|s| s.chars().next())
        else {
            continue;
        };
        let Some(advance) = face.glyph_index(c).and_then(|g| face.glyph_hor_advance(g)) else {
            continue;
        };
        let program = f64::from(advance) * scale;
        if (program - declared).abs() > 1.0 {
            mismatches.push(format!(
                "code {code} ({c:?}) is {declared} wide, the program's {program:.0}"
            ));
        }
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "the system font's widths disagree with the document's /Widths: {}",
            mismatches
                .into_iter()
                .take(3)
                .collect::<Vec<_>>()
                .join("; ")
        ))
    }
}

/// Set the XMP equivalents of the Info entries to the Info values (ISO
/// 19005-1 §6.7.3, Table 1), the dates rewritten in XMP's form. The Info
/// dictionary is carried through conversion unchanged, so it is what the XMP
/// must agree with.
fn mirror_info_into_xmp(
    info: &[(String, String)],
    model: &mut crate::extractors::xmp::XmpMetadata,
) {
    use super::dates::{parse_pdf_date, to_xmp_date};
    for (key, value) in info {
        let value = value.clone();
        match key.as_str() {
            "Title" => model.dc_title = Some(value),
            "Author" => model.dc_creator = vec![value],
            "Subject" => model.dc_description = Some(value),
            "Keywords" => model.pdf_keywords = Some(value),
            "Creator" => model.xmp_creator_tool = Some(value),
            "Producer" => model.pdf_producer = Some(value),
            "CreationDate" => {
                if let Some(d) = parse_pdf_date(&value) {
                    model.xmp_create_date = Some(to_xmp_date(d));
                }
            },
            "ModDate" => {
                if let Some(d) = parse_pdf_date(&value) {
                    model.xmp_modify_date = Some(to_xmp_date(d));
                }
            },
            _ => {},
        }
    }
}

/// Whether the XMP property `key` belongs to a schema PDF/A predefines — the
/// XMP specification's schemas and PDF/A's own identification — and so needs
/// no extension schema (ISO 19005-1 §6.7.8, ISO 19005-2 §6.6.2.3.2).
fn pdfa_predefined_property(key: &str) -> bool {
    matches!(
        key.split_once(':').map(|(prefix, _)| prefix),
        Some(
            "dc" | "xmp"
                | "xmpRights"
                | "xmpMM"
                | "xmpBJ"
                | "xmpTPg"
                | "xmpDM"
                | "pdf"
                | "photoshop"
                | "crs"
                | "tiff"
                | "exif"
                | "aux"
                | "pdfaid"
        )
    )
}

/// Quick conversion function for common use cases.
///
/// # Example
///
/// ```ignore
/// use pdf_oxide::compliance::{convert_to_pdf_a, PdfALevel};
///
/// let result = convert_to_pdf_a(&mut document, PdfALevel::A2b)?;
/// if result.success {
///     println!("Conversion successful");
/// }
/// ```
pub fn convert_to_pdf_a(document: &mut PdfDocument, level: PdfALevel) -> Result<ConversionResult> {
    PdfAConverter::new(level).convert(document)
}

/// Standard-14 PostScript font names that have no open-source equivalent
/// reachable from `SYSTEM_FONTDB` / URW Base35 and therefore cannot be
/// embedded by `embed_font`. An earlier report.
///
/// `Symbol` is the headline case — its glyph repertoire is symbolic
/// (Greek letters, math operators, arrows), not Latin, and URW++'s
/// closest analogue (`StandardSymbolsPS`) doesn't ship in the standard
/// `urw-base35-fonts` distribution. `ZapfDingbats` is the same shape of
/// problem and shows the same symptom on PDFs that use it.
const KNOWN_UNEMBEDDABLE_FONTS: &[&str] = &["Symbol", "ZapfDingbats"];

/// Explain each `FontNotEmbedded` error for a known-unembeddable Standard 14
/// font with a warning saying why conversion could not fix it. The error
/// stays and so does non-compliance: ISO 19005 has no exemption from font
/// embedding, and a validator fails the file whatever the reason the
/// program was unavailable.
fn explain_known_unembeddable_fonts(validation: &mut crate::compliance::types::ValidationResult) {
    use crate::compliance::types::{ComplianceWarning, ErrorCode, WarningCode};

    let explanations: Vec<ComplianceWarning> = validation
        .errors
        .iter()
        .filter(|e| {
            e.code == ErrorCode::FontNotEmbedded
                && e.location
                    .as_deref()
                    .is_some_and(is_known_unembeddable_font)
        })
        .map(|err| {
            let mut warning = ComplianceWarning::new(
                WarningCode::KnownUnembeddableFont,
                format!(
                    "{}: no embeddable program with this font's metrics was found, so \
                     conversion could not embed it",
                    err.message
                ),
            );
            if let Some(loc) = &err.location {
                warning = warning.with_location(loc.clone());
            }
            warning
        })
        .collect();
    validation.warnings.extend(explanations);
}

/// Exact-match (with subset-prefix tolerance) check that a font's
/// PostScript name is one of the known-unembeddable Standard14 fonts.
///
/// PDF subset fonts use the `ABCDEF+FontName` convention (six tag chars,
/// plus sign, base name). We accept either the exact base name or a
/// `+BaseName` suffix; plain substring matching would mis-match
/// arbitrary fonts like `MySymbolFont` or `ZapfDingbatsITC`.
fn is_known_unembeddable_font(name: &str) -> bool {
    KNOWN_UNEMBEDDABLE_FONTS
        .iter()
        .any(|&base| name == base || name.split('+').next_back() == Some(base))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_conversion_config_default() {
        let config = ConversionConfig::default();
        assert!(config.embed_fonts);
        assert!(config.remove_javascript);
        assert!(config.remove_encryption);
        assert!(config.flatten_transparency);
    }

    /// An unembedded Symbol or ZapfDingbats stays a `FontNotEmbedded` error
    /// and the result stays non-compliant: ISO 19005 has no exemption from
    /// embedding (§6.3.5), and a validator such as veraPDF fails the file. A
    /// warning says why the converter could not fix it.
    #[test]
    fn test_a_known_unembeddable_font_stays_an_error() {
        use crate::compliance::types::{ComplianceError, ErrorCode, ValidationResult, WarningCode};

        let mut v = ValidationResult::new(PdfALevel::A2b);
        v.errors.push(
            ComplianceError::new(ErrorCode::FontNotEmbedded, "font 'Symbol' not embedded")
                .with_location("Symbol"),
        );
        v.is_compliant = false;

        explain_known_unembeddable_fonts(&mut v);

        assert_eq!(v.errors.len(), 1, "the error was removed");
        assert_eq!(v.errors[0].code, ErrorCode::FontNotEmbedded);
        assert!(!v.is_compliant, "an unembedded font was called compliant");
        assert!(v
            .warnings
            .iter()
            .any(|w| w.code == WarningCode::KnownUnembeddableFont));
    }

    /// An unembedded font outside the known set gets no explanation.
    #[test]
    fn explanation_is_only_for_known_unembeddable_fonts() {
        use crate::compliance::types::{ComplianceError, ErrorCode, ValidationResult};

        let mut v = ValidationResult::new(PdfALevel::A1b);
        v.errors.push(
            ComplianceError::new(ErrorCode::FontNotEmbedded, "font 'Helvetica' not embedded")
                .with_location("Helvetica"),
        );
        v.is_compliant = false;

        explain_known_unembeddable_fonts(&mut v);

        assert_eq!(v.errors.len(), 1);
        assert!(v.warnings.is_empty(), "no warning should be emitted");
        assert!(!v.is_compliant);
    }

    #[test]
    fn explanation_covers_zapf_dingbats_and_subset_prefixes() {
        // PDF subset fonts use the `ABCDEF+FontName` six-tag-char prefix
        // convention (ISO 32000-1 §9.6.4); they match the underlying font.
        use crate::compliance::types::{ComplianceError, ErrorCode, ValidationResult};

        let mut v = ValidationResult::new(PdfALevel::A1b);
        for name in ["ZapfDingbats", "ABCDEF+Symbol"] {
            v.errors.push(
                ComplianceError::new(
                    ErrorCode::FontNotEmbedded,
                    format!("font '{name}' not embedded"),
                )
                .with_location(name),
            );
        }
        v.is_compliant = false;

        explain_known_unembeddable_fonts(&mut v);
        assert_eq!(v.errors.len(), 2, "the errors stay");
        assert_eq!(v.warnings.len(), 2);
        assert!(!v.is_compliant);
    }

    #[test]
    fn explanation_rejects_substring_match() {
        // Names that merely _contain_ "Symbol" or "ZapfDingbats" as a
        // substring must NOT match — `MySymbolFont`, `ZapfDingbatsITC`,
        // etc. are arbitrary fonts unrelated to the unembeddable
        // Standard14 set.
        use crate::compliance::types::{ComplianceError, ErrorCode, ValidationResult};

        let mut v = ValidationResult::new(PdfALevel::A1b);
        for name in ["MySymbolFont", "ZapfDingbatsITC"] {
            v.errors.push(
                ComplianceError::new(
                    ErrorCode::FontNotEmbedded,
                    format!("font '{name}' not embedded"),
                )
                .with_location(name),
            );
        }
        explain_known_unembeddable_fonts(&mut v);
        assert!(v.warnings.is_empty());
    }

    #[test]
    fn explanation_carries_the_location() {
        use crate::compliance::types::{ComplianceError, ErrorCode, ValidationResult};

        let mut v = ValidationResult::new(PdfALevel::A1b);
        v.errors.push(
            ComplianceError::new(ErrorCode::FontNotEmbedded, "font 'Symbol' not embedded")
                .with_location("ABCDEF+Symbol"),
        );

        explain_known_unembeddable_fonts(&mut v);
        assert_eq!(v.warnings.len(), 1);
        assert_eq!(v.warnings[0].location.as_deref(), Some("ABCDEF+Symbol"));
    }

    #[test]
    fn test_conversion_config_builder() {
        let config = ConversionConfig::new()
            .embed_fonts(false)
            .remove_javascript(false)
            .flatten_transparency(false);

        assert!(!config.embed_fonts);
        assert!(!config.remove_javascript);
        assert!(!config.flatten_transparency);
    }

    #[test]
    fn test_converter_creation() {
        let converter = PdfAConverter::new(PdfALevel::A2b);
        assert_eq!(converter.level(), PdfALevel::A2b);
    }

    #[test]
    fn test_conversion_result() {
        let mut result = ConversionResult::new(PdfALevel::A2b);
        assert!(!result.success);
        assert_eq!(result.level, PdfALevel::A2b);
        assert!(result.actions.is_empty());
        assert!(result.errors.is_empty());

        result.add_action(ConversionAction::new(ActionType::AddedXmpMetadata, "Test action"));
        assert_eq!(result.actions.len(), 1);

        result.add_error(ConversionError::new(ErrorCode::FontNotEmbedded, "Test error"));
        assert_eq!(result.errors.len(), 1);
    }

    #[test]
    fn test_xmp_generation() {
        let converter = PdfAConverter::new(PdfALevel::A2b);
        let xmp = converter.generate_xmp_metadata();

        assert!(xmp.contains("<pdfaid:part>2</pdfaid:part>"));
        assert!(xmp.contains("<pdfaid:conformance>B</pdfaid:conformance>"));
    }

    #[test]
    fn test_action_type() {
        let action = ConversionAction::new(ActionType::AddedXmpMetadata, "Added metadata")
            .with_fixed_error(ErrorCode::MissingXmpMetadata);

        assert_eq!(action.action_type, ActionType::AddedXmpMetadata);
        assert_eq!(action.fixed_error, Some(ErrorCode::MissingXmpMetadata));
    }

    #[test]
    fn test_conversion_config_remove_encryption() {
        let config = ConversionConfig::default();
        assert!(config.remove_encryption);
        assert!(config.remove_embedded_files);
        assert!(!config.add_structure);
        assert!(config.icc_profile.is_none());
    }

    #[test]
    fn test_conversion_config_with_icc_profile() {
        let profile = vec![1, 2, 3, 4];
        let config = ConversionConfig::new().with_icc_profile(profile.clone());
        assert_eq!(config.icc_profile.unwrap(), profile);
    }

    #[test]
    fn test_converter_with_config() {
        let config = ConversionConfig::new().embed_fonts(false);
        let converter = PdfAConverter::new(PdfALevel::A1b).with_config(config);
        assert_eq!(converter.level(), PdfALevel::A1b);
    }

    #[test]
    fn test_converter_levels() {
        for level in [
            PdfALevel::A1a,
            PdfALevel::A1b,
            PdfALevel::A2a,
            PdfALevel::A2b,
            PdfALevel::A2u,
            PdfALevel::A3a,
            PdfALevel::A3b,
            PdfALevel::A3u,
        ] {
            let converter = PdfAConverter::new(level);
            assert_eq!(converter.level(), level);
        }
    }

    #[test]
    fn test_xmp_generation_a1b() {
        let converter = PdfAConverter::new(PdfALevel::A1b);
        let xmp = converter.generate_xmp_metadata();
        assert!(xmp.contains("<pdfaid:part>1</pdfaid:part>"));
        assert!(xmp.contains("<pdfaid:conformance>B</pdfaid:conformance>"));
        assert!(xmp.contains("xmpmeta"));
        assert!(xmp.contains("xpacket"));
    }

    #[test]
    fn test_xmp_generation_a3a() {
        let converter = PdfAConverter::new(PdfALevel::A3a);
        let xmp = converter.generate_xmp_metadata();
        assert!(xmp.contains("<pdfaid:part>3</pdfaid:part>"));
        assert!(xmp.contains("<pdfaid:conformance>A</pdfaid:conformance>"));
    }

    #[test]
    fn test_xmp_generation_a2u() {
        let converter = PdfAConverter::new(PdfALevel::A2u);
        let xmp = converter.generate_xmp_metadata();
        assert!(xmp.contains("<pdfaid:part>2</pdfaid:part>"));
        assert!(xmp.contains("<pdfaid:conformance>U</pdfaid:conformance>"));
    }

    #[test]
    fn test_conversion_result_new() {
        let result = ConversionResult::new(PdfALevel::A2b);
        assert!(!result.success);
        assert_eq!(result.level, PdfALevel::A2b);
        assert!(result.actions.is_empty());
        assert!(result.errors.is_empty());
    }

    #[test]
    fn test_conversion_result_add_action() {
        let mut result = ConversionResult::new(PdfALevel::A1b);
        result.add_action(ConversionAction::new(ActionType::RemovedJavaScript, "Removed JS"));
        result
            .add_action(ConversionAction::new(ActionType::RemovedEncryption, "Removed encryption"));
        assert_eq!(result.actions.len(), 2);
    }

    #[test]
    fn test_conversion_result_add_error() {
        let mut result = ConversionResult::new(PdfALevel::A1b);
        result.add_error(ConversionError::new(ErrorCode::FontNotEmbedded, "Cannot embed font"));
        assert_eq!(result.errors.len(), 1);
        assert_eq!(result.errors[0].error_code, ErrorCode::FontNotEmbedded);
        assert_eq!(result.errors[0].reason, "Cannot embed font");
    }

    #[test]
    fn test_conversion_action_debug_clone() {
        let action = ConversionAction::new(ActionType::AddedLanguage, "Added en");
        let cloned = action.clone();
        assert_eq!(cloned.action_type, ActionType::AddedLanguage);
        let debug = format!("{:?}", action);
        assert!(debug.contains("AddedLanguage"));
    }

    #[test]
    fn test_conversion_error_debug_clone() {
        let error = ConversionError::new(ErrorCode::EncryptionNotAllowed, "Encrypted");
        let cloned = error.clone();
        assert_eq!(cloned.error_code, ErrorCode::EncryptionNotAllowed);
        let debug = format!("{:?}", error);
        assert!(debug.contains("EncryptionNotAllowed"));
    }

    #[test]
    fn test_all_action_types() {
        let types = vec![
            ActionType::AddedXmpMetadata,
            ActionType::AddedPdfaIdentification,
            ActionType::EmbeddedFont,
            ActionType::AddedOutputIntent,
            ActionType::RemovedJavaScript,
            ActionType::RemovedEncryption,
            ActionType::FlattenedTransparency,
            ActionType::RemovedEmbeddedFiles,
            ActionType::AddedStructure,
            ActionType::FixedAnnotation,
            ActionType::AddedLanguage,
        ];
        for t in types {
            let copy = t;
            assert_eq!(t, copy);
            let debug = format!("{:?}", t);
            assert!(!debug.is_empty());
        }
    }

    #[test]
    fn test_converter_debug_clone() {
        let converter = PdfAConverter::new(PdfALevel::A2b);
        let cloned = converter.clone();
        assert_eq!(cloned.level(), PdfALevel::A2b);
        let debug = format!("{:?}", converter);
        assert!(debug.contains("PdfAConverter"));
    }

    #[test]
    fn test_srgb_icc_profile() {
        let profile = PdfAConverter::get_srgb_icc_profile();
        assert!(!profile.is_empty());
    }

    #[test]
    fn test_conversion_config_debug_clone() {
        let config = ConversionConfig::new().embed_fonts(false);
        let cloned = config.clone();
        assert!(!cloned.embed_fonts);
        let debug = format!("{:?}", config);
        assert!(debug.contains("ConversionConfig"));
    }

    #[test]
    fn test_conversion_result_debug_clone() {
        let result = ConversionResult::new(PdfALevel::A1a);
        let cloned = result.clone();
        assert_eq!(cloned.level, PdfALevel::A1a);
        let debug = format!("{:?}", result);
        assert!(debug.contains("ConversionResult"));
    }
}

/// The PDF/A converter embeds a font program conformantly, or refuses.
///
/// A system font embedded for a document font must be written as the format
/// it is — a TrueType program as `/FontFile2` with its `/Length1` ("Required
/// for Type 1 and TrueType fonts", Table 127), a CFF-based OpenType program
/// as `/FontFile3` (Table 126) — described by its own metrics, and its widths
/// must agree with the document's `/Widths` (PDF/A-2 6.2.11.5). The converter
/// wrote every program as `/FontFile2` with only `/Length`, described it with
/// invented metrics (Ascent 800, FontBBox [-100 -200 1000 800]), and never
/// compared widths, then reported the conversion a success.
#[cfg(all(test, feature = "rendering"))]
mod embed_font_program_tests {
    use super::*;

    const DEJAVU: &[u8] = include_bytes!("../../tests/fixtures/fonts/DejaVuSans.ttf");
    const SYMBOLS_CFF: &[u8] = include_bytes!("../../tests/fixtures/fonts/StandardSymbolsPS.otf");

    /// The advance of `c` in `font`, in glyph space (1000 units per em).
    fn advance(font: &[u8], c: char) -> i64 {
        let face = ttf_parser::Face::parse(font, 0).unwrap();
        let gid = face.glyph_index(c).unwrap();
        let adv = f64::from(face.glyph_hor_advance(gid).unwrap());
        (adv * 1000.0 / f64::from(face.units_per_em())).round() as i64
    }

    /// One page using an unembedded simple font `/Test` of `subtype`, drawing
    /// `A` (code 65) with `width`.
    fn editor(subtype: &str, width: i64) -> DocumentEditor {
        let content = "BT /F1 12 Tf 72 720 Td (A) Tj ET";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_string(),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            format!(
                "<< /Type /Font /Subtype /{subtype} /BaseFont /Test /Encoding /WinAnsiEncoding \
                 /FirstChar 65 /LastChar 65 /Widths [{width}] >>"
            ),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).unwrap()
    }

    /// The descriptor and font-file stream the font object `5 0 R` ends with.
    fn embedded(
        editor: &mut DocumentEditor,
    ) -> (HashMap<String, Object>, HashMap<String, Object>, String) {
        let font = editor.current_object(ObjectRef::new(5, 0)).unwrap();
        let desc_ref = font.as_dict().unwrap()["FontDescriptor"]
            .as_reference()
            .unwrap();
        let desc = editor
            .current_object(desc_ref)
            .unwrap()
            .as_dict()
            .unwrap()
            .clone();
        let key = ["FontFile", "FontFile2", "FontFile3"]
            .into_iter()
            .find(|k| desc.contains_key(*k))
            .expect("a font file")
            .to_string();
        let ff = editor
            .current_object(desc[&key].as_reference().unwrap())
            .unwrap();
        let Object::Stream { dict, .. } = ff else {
            panic!("not a stream")
        };
        (desc, dict, key)
    }

    use std::collections::HashMap;

    fn embed(
        editor: &mut DocumentEditor,
        font: &[u8],
        level: PdfALevel,
    ) -> std::result::Result<(), String> {
        let objects = collect_font_objects_by_name(editor.source_mut(), "Test").unwrap();
        embed_font_program(editor, objects, font.to_vec(), level)
    }

    #[test]
    fn test_a_truetype_program_is_fontfile2_with_length1_and_its_own_metrics() {
        let mut ed = editor("TrueType", advance(DEJAVU, 'A'));
        embed(&mut ed, DEJAVU, PdfALevel::A2b).expect("embeds");
        let (desc, ff, key) = embedded(&mut ed);
        assert_eq!(key, "FontFile2");
        assert_eq!(ff.get("Length1"), Some(&Object::Integer(DEJAVU.len() as i64)));
        let face = ttf_parser::Face::parse(DEJAVU, 0).unwrap();
        let ascent = (f64::from(face.ascender()) * 1000.0 / f64::from(face.units_per_em())).round();
        assert_eq!(desc.get("Ascent").and_then(Object::as_integer), Some(ascent as i64));
    }

    #[test]
    fn test_a_cff_program_is_fontfile3_opentype() {
        let mut ed = editor("TrueType", advance(SYMBOLS_CFF, 'A'));
        embed(&mut ed, SYMBOLS_CFF, PdfALevel::A2b).expect("embeds");
        let (_, ff, key) = embedded(&mut ed);
        assert_eq!(key, "FontFile3");
        assert_eq!(ff.get("Subtype"), Some(&Object::Name("OpenType".into())));
    }

    #[test]
    fn test_widths_that_disagree_with_the_program_are_refused() {
        let mut ed = editor("TrueType", advance(DEJAVU, 'A') + 250);
        assert!(embed(&mut ed, DEJAVU, PdfALevel::A2b).is_err());
    }

    #[test]
    fn test_a_font_collection_is_refused() {
        let mut ed = editor("TrueType", 600);
        let mut ttc = b"ttcf".to_vec();
        ttc.extend_from_slice(&[0; 32]);
        assert!(embed(&mut ed, &ttc, PdfALevel::A2b).is_err());
    }
}
