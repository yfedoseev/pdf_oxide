//! Embedded file support for PDF documents.
//!
//! This module provides functionality to embed files in PDF documents,
//! making them available as attachments that can be extracted by PDF readers.
//!
//! ## Overview
//!
//! Embedded files in PDF are stored in the /Names dictionary of the catalog,
//! under the /EmbeddedFiles key. Each embedded file has:
//! - A file specification (Filespec) dictionary
//! - An embedded file stream with the actual file data
//! - Optional parameters like creation date, modification date, size, checksum
//!
//! ## Example
//!
//! ```ignore
//! use pdf_oxide::writer::embedded_files::EmbeddedFile;
//!
//! let file = EmbeddedFile::new("data.csv", csv_bytes)
//!     .with_description("Monthly sales data")
//!     .with_mime_type("text/csv");
//! ```

use crate::object::{Object, ObjectRef};
use std::collections::HashMap;

/// Represents an embedded file to be included in a PDF.
///
/// Build one with [`EmbeddedFile::new`] and the `with_*` methods, or with a struct literal.
#[derive(Debug, Clone)]
pub struct EmbeddedFile {
    /// The file name (used as the key in the EmbeddedFiles name tree)
    pub name: String,
    /// The file data
    pub data: Vec<u8>,
    /// Optional description of the file
    pub description: Option<String>,
    /// MIME type of the file (e.g., "application/pdf", "text/plain")
    pub mime_type: Option<String>,
    /// Creation date (ISO 8601 format)
    pub creation_date: Option<String>,
    /// Modification date (ISO 8601 format)
    pub modification_date: Option<String>,
    /// Associated File Relationship (AFRelationship)
    /// Per PDF 2.0 spec: Source, Data, Alternative, Supplement, etc.
    pub af_relationship: Option<AFRelationship>,
}

/// Associated File Relationship per PDF 2.0 spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AFRelationship {
    /// The file is the original source
    Source,
    /// The file contains data referenced by the document
    Data,
    /// An alternative representation
    Alternative,
    /// Supplementary data
    Supplement,
    /// Encrypted payload (for protected content)
    EncryptedPayload,
    /// A form data file
    FormData,
    /// A schema definition
    Schema,
    /// Unspecified relationship
    Unspecified,
}

impl AFRelationship {
    /// Get the PDF name for this relationship.
    pub fn pdf_name(&self) -> &'static str {
        match self {
            AFRelationship::Source => "Source",
            AFRelationship::Data => "Data",
            AFRelationship::Alternative => "Alternative",
            AFRelationship::Supplement => "Supplement",
            AFRelationship::EncryptedPayload => "EncryptedPayload",
            AFRelationship::FormData => "FormData",
            AFRelationship::Schema => "Schema",
            AFRelationship::Unspecified => "Unspecified",
        }
    }
}

/// An ISO 8601 date (`2024-01-15T10:30:00Z`) as a PDF date string
/// (§7.9.4), keeping its zone (`Z`, `+02'00'`); one in PDF form already stays,
/// with the `D:` it may lack. Anything else, or a date that does not exist, is
/// reported and left out: the entry is optional (Table 46).
fn pdf_date_from_iso(date: &str) -> Option<String> {
    use crate::compliance::dates::{parse_pdf_date, xmp_date_to_pdf};
    let pdf_date = xmp_date_to_pdf(&as_xmp_writes_it(date)).or_else(|| {
        parse_pdf_date(date)?;
        let date = date.trim_matches(|c: char| c.is_whitespace() || c == '\0');
        Some(format!("D:{}", date.strip_prefix("D:").unwrap_or(date)))
    });
    if pdf_date.is_none() {
        log::warn!(
            "The date {date:?} of an embedded file is left out: it is neither an ISO 8601 \
             date (`2024-01-15T10:30:00Z`) nor a PDF date, or does not exist"
        );
    }
    pdf_date
}

/// An ISO 8601 date with a space for its `T`, or a zone without its colon or
/// minutes (`+0200`, `+02`), in the one form XMP has for it.
fn as_xmp_writes_it(date: &str) -> String {
    let mut date = date.trim().to_string();
    if date.as_bytes().get(10) == Some(&b' ') {
        date.replace_range(10..11, "T");
    }
    let sign = date
        .get(11..)
        .and_then(|time| Some(11 + time.rfind(['+', '-'])?));
    match sign.map(|at| (at, date.len() - at)) {
        Some((_, 3)) => date.push_str(":00"),
        Some((at, 5)) if date.is_char_boundary(at + 3) => date.insert(at + 3, ':'),
        _ => {},
    }
    date
}

impl EmbeddedFile {
    /// Create a new embedded file.
    ///
    /// # Arguments
    ///
    /// * `name` - The file name (used as identifier and display name)
    /// * `data` - The file contents
    pub fn new(name: impl Into<String>, data: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            data,
            description: None,
            mime_type: None,
            creation_date: None,
            modification_date: None,
            af_relationship: None,
        }
    }

    /// Set the description.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Set the MIME type.
    pub fn with_mime_type(mut self, mime_type: impl Into<String>) -> Self {
        self.mime_type = Some(mime_type.into());
        self
    }

    /// Set the creation date (ISO 8601 format).
    pub fn with_creation_date(mut self, date: impl Into<String>) -> Self {
        self.creation_date = Some(date.into());
        self
    }

    /// Set the modification date (ISO 8601 format).
    pub fn with_modification_date(mut self, date: impl Into<String>) -> Self {
        self.modification_date = Some(date.into());
        self
    }

    /// Set the AF relationship (PDF 2.0).
    pub fn with_af_relationship(mut self, relationship: AFRelationship) -> Self {
        self.af_relationship = Some(relationship);
        self
    }

    /// Get the size of the embedded file data.
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// Build the embedded file stream dictionary.
    ///
    /// Returns the dictionary entries for the EmbeddedFile stream.
    pub fn build_stream_dict(&self) -> HashMap<String, Object> {
        let mut dict = HashMap::new();

        dict.insert("Type".to_string(), Object::Name("EmbeddedFile".to_string()));

        // Subtype is the MIME type if provided
        if let Some(ref mime) = self.mime_type {
            dict.insert("Subtype".to_string(), Object::Name(mime.replace('/', "#2F")));
        }

        // Build Params dictionary
        let mut params = HashMap::new();
        params.insert("Size".to_string(), Object::Integer(self.data.len() as i64));

        if let Some(creation) = self.creation_date.as_deref().and_then(pdf_date_from_iso) {
            params.insert("CreationDate".to_string(), Object::String(creation.into_bytes()));
        }

        if let Some(modification) = self
            .modification_date
            .as_deref()
            .and_then(pdf_date_from_iso)
        {
            params.insert("ModDate".to_string(), Object::String(modification.into_bytes()));
        }

        // CheckSum: MD5 per PDF spec (ISO 32000-1 §7.11.4). When legacy-crypto
        // is disabled we omit the optional field rather than fail.
        #[cfg(legacy_crypto)]
        params.insert("CheckSum".to_string(), Object::String(md5_hash(&self.data)));

        dict.insert("Params".to_string(), Object::Dictionary(params));

        dict
    }

    /// Build the file specification dictionary.
    ///
    /// Returns the Filespec dictionary that references the embedded file stream.
    pub fn build_filespec(&self, embedded_stream_ref: ObjectRef) -> HashMap<String, Object> {
        let mut dict = HashMap::new();

        dict.insert("Type".to_string(), Object::Name("Filespec".to_string()));

        // File name (F is the generic name, UF is Unicode name)
        dict.insert("F".to_string(), Object::text_string(&self.name));
        dict.insert("UF".to_string(), Object::String(encode_utf16_be(&self.name)));

        // Description
        if let Some(ref desc) = self.description {
            dict.insert("Desc".to_string(), Object::text_string(desc));
        }

        // EF dictionary with the embedded file stream reference
        let mut ef_dict = HashMap::new();
        ef_dict.insert("F".to_string(), Object::Reference(embedded_stream_ref));
        ef_dict.insert("UF".to_string(), Object::Reference(embedded_stream_ref));
        dict.insert("EF".to_string(), Object::Dictionary(ef_dict));

        // AF relationship (PDF 2.0)
        if let Some(relationship) = self.af_relationship {
            dict.insert(
                "AFRelationship".to_string(),
                Object::Name(relationship.pdf_name().to_string()),
            );
        }

        dict
    }
}

/// Builder for creating the EmbeddedFiles name tree.
#[derive(Debug, Default)]
pub struct EmbeddedFilesBuilder {
    files: Vec<EmbeddedFile>,
}

impl EmbeddedFilesBuilder {
    /// Create a new builder.
    pub fn new() -> Self {
        Self { files: Vec::new() }
    }

    /// Add an embedded file.
    pub fn add_file(&mut self, file: EmbeddedFile) -> &mut Self {
        self.files.push(file);
        self
    }

    /// Check if there are any files to embed.
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// Get the number of files.
    pub fn len(&self) -> usize {
        self.files.len()
    }

    /// Get all embedded files.
    pub fn files(&self) -> &[EmbeddedFile] {
        &self.files
    }

    /// Take ownership of the files.
    pub fn into_files(self) -> Vec<EmbeddedFile> {
        self.files
    }

    /// Build the Names array for the EmbeddedFiles name tree.
    ///
    /// The Names array alternates between file names (as strings) and
    /// file specification references.
    ///
    /// Each name is written as a text string (§7.9.2.2): PDFDocEncoding when
    /// it fits, UTF-16BE with a byte order mark otherwise. The keys of a name
    /// tree are "ordered lexically" by those written bytes (ISO 32000-1
    /// §7.9.6: "keys shall be sorted in lexical order"), so the pairs are
    /// sorted after encoding, not by the Rust strings: a non-ASCII name's
    /// UTF-8 order can differ from its UTF-16BE order.
    pub fn build_names_array(&self, filespec_refs: &[(String, ObjectRef)]) -> Object {
        let mut encoded: Vec<(Vec<u8>, ObjectRef)> = filespec_refs
            .iter()
            .map(|(name, ref_)| (crate::object::encode_pdf_text_string(name), *ref_))
            .collect();
        encoded.sort_by(|a, b| a.0.cmp(&b.0));

        let mut names_array = Vec::with_capacity(encoded.len() * 2);
        for (key, ref_) in encoded {
            names_array.push(Object::String(key));
            names_array.push(Object::Reference(ref_));
        }

        Object::Array(names_array)
    }

    /// Build the EmbeddedFiles dictionary for the Names tree.
    pub fn build_embedded_files_dict(
        &self,
        filespec_refs: &[(String, ObjectRef)],
    ) -> HashMap<String, Object> {
        let mut dict = HashMap::new();
        dict.insert("Names".to_string(), self.build_names_array(filespec_refs));
        dict
    }
}

/// MD5 hash function for embedded-file checksum (PDF spec §7.11.4).
///
/// Phase C: intentionally a *direct* MD5 — the `/CheckSum` is a
/// non-security integrity tag fixed by ISO 32000-1 §7.11.4, not a
/// key-derivation, so it is NOT routed through
/// `encryption::md5_kdf_hasher` (gating it would make a strict policy
/// refuse to embed a file even in an AES-256 document).
#[cfg(legacy_crypto)]
fn md5_hash(data: &[u8]) -> Vec<u8> {
    use md5::{Digest, Md5};

    let mut hasher = Md5::new();
    hasher.update(data);
    hasher.finalize().to_vec()
}

/// Encode a string as UTF-16BE with BOM for PDF Unicode strings.
fn encode_utf16_be(s: &str) -> Vec<u8> {
    let mut result = vec![0xFE, 0xFF]; // UTF-16BE BOM
    for c in s.encode_utf16() {
        result.push((c >> 8) as u8);
        result.push((c & 0xFF) as u8);
    }
    result
}

#[cfg(test)]
#[path = "_tests/embedded_files__tests.rs"]
mod tests;
