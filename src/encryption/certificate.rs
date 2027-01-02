//! Certificate-based encryption for PDFs.
//!
//! This module implements public-key encryption using X.509 certificates
//! according to PDF specification Section 7.6.4 (Public-Key Security Handlers).
//!
//! ## Overview
//!
//! Certificate encryption differs from password-based encryption:
//! - Uses `/Filter /Adobe.PubSec` instead of `/Standard`
//! - Uses PKCS#7 enveloped data for key transport
//! - Supports multiple recipients (each can decrypt with their private key)
//! - The encryption key is encrypted with each recipient's public key
//!
//! ## SubFilter Types
//!
//! - `adbe.pkcs7.s4`: PKCS#7 enveloped data with 128-bit key
//! - `adbe.pkcs7.s5`: PKCS#7 enveloped data with 256-bit key
//!
//! ## Usage
//!
//! ```ignore
//! use pdf_oxide::encryption::certificate::{CertificateEncryption, RecipientInfo};
//!
//! // Load recipient certificate
//! let cert_data = std::fs::read("recipient.cer")?;
//! let recipient = RecipientInfo::from_der(&cert_data)?;
//!
//! // Create certificate encryption
//! let encryptor = CertificateEncryption::new()
//!     .add_recipient(recipient)
//!     .build()?;
//!
//! // Get encryption dictionary and handler
//! let encrypt_dict = encryptor.encrypt_dict();
//! let handler = encryptor.write_handler();
//! ```

use super::Algorithm;
use crate::error::{Error, Result};
use crate::object::Object;
use std::collections::HashMap;

/// Sub-filter types for certificate encryption.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CertSubFilter {
    /// PKCS#7 with 128-bit key (adbe.pkcs7.s4)
    Pkcs7S4,
    /// PKCS#7 with 256-bit key (adbe.pkcs7.s5)
    #[default]
    Pkcs7S5,
}

impl CertSubFilter {
    /// Get the PDF name for this sub-filter.
    pub fn as_pdf_name(&self) -> &'static str {
        match self {
            CertSubFilter::Pkcs7S4 => "adbe.pkcs7.s4",
            CertSubFilter::Pkcs7S5 => "adbe.pkcs7.s5",
        }
    }

    /// Parse from PDF name.
    pub fn from_pdf_name(name: &str) -> Option<Self> {
        match name {
            "adbe.pkcs7.s4" => Some(CertSubFilter::Pkcs7S4),
            "adbe.pkcs7.s5" => Some(CertSubFilter::Pkcs7S5),
            _ => None,
        }
    }

    /// Get the encryption algorithm for this sub-filter.
    pub fn algorithm(&self) -> Algorithm {
        match self {
            CertSubFilter::Pkcs7S4 => Algorithm::Aes128,
            CertSubFilter::Pkcs7S5 => Algorithm::Aes256,
        }
    }

    /// Get the key length in bytes.
    pub fn key_length(&self) -> usize {
        match self {
            CertSubFilter::Pkcs7S4 => 16, // 128 bits
            CertSubFilter::Pkcs7S5 => 32, // 256 bits
        }
    }
}

/// Recipient information for certificate encryption.
#[derive(Debug, Clone)]
pub struct RecipientInfo {
    /// DER-encoded X.509 certificate
    pub certificate: Vec<u8>,
    /// Permissions for this recipient
    pub permissions: RecipientPermissions,
    /// Key transport algorithm (for PKCS#7)
    pub key_transport: KeyTransportAlgorithm,
}

impl RecipientInfo {
    /// Create a new recipient from a DER-encoded certificate.
    pub fn from_der(certificate: &[u8]) -> Result<Self> {
        if certificate.is_empty() {
            return Err(Error::InvalidPdf("Empty certificate data".to_string()));
        }

        // Basic validation: X.509 certificates start with SEQUENCE tag
        if certificate[0] != 0x30 {
            return Err(Error::InvalidPdf("Invalid certificate format".to_string()));
        }

        Ok(Self {
            certificate: certificate.to_vec(),
            permissions: RecipientPermissions::default(),
            key_transport: KeyTransportAlgorithm::default(),
        })
    }

    /// Create a recipient with specific permissions.
    pub fn with_permissions(mut self, permissions: RecipientPermissions) -> Self {
        self.permissions = permissions;
        self
    }

    /// Set the key transport algorithm.
    pub fn with_key_transport(mut self, algo: KeyTransportAlgorithm) -> Self {
        self.key_transport = algo;
        self
    }

    /// Get the certificate's public key for encryption.
    ///
    /// Note: This is a placeholder. Full implementation would parse
    /// the X.509 certificate to extract the public key.
    #[cfg(feature = "signatures")]
    pub fn public_key(&self) -> Result<Vec<u8>> {
        // Parse X.509 certificate to extract public key
        // This would use x509-parser crate
        Err(Error::InvalidPdf("X.509 certificate parsing not yet implemented".to_string()))
    }
}

/// Permissions for certificate-encrypted documents.
///
/// Different from password-based permissions, these are per-recipient.
#[derive(Debug, Clone, Copy)]
pub struct RecipientPermissions {
    /// Allow printing
    pub print: bool,
    /// Allow modifying the document
    pub modify: bool,
    /// Allow copying text and graphics
    pub copy: bool,
    /// Allow adding/modifying annotations
    pub annotate: bool,
    /// Allow filling form fields
    pub fill_forms: bool,
    /// Allow content extraction for accessibility
    pub accessibility: bool,
    /// Allow assembling the document
    pub assemble: bool,
    /// Allow high-quality printing
    pub print_high_quality: bool,
}

impl Default for RecipientPermissions {
    fn default() -> Self {
        Self {
            print: true,
            modify: true,
            copy: true,
            annotate: true,
            fill_forms: true,
            accessibility: true,
            assemble: true,
            print_high_quality: true,
        }
    }
}

impl RecipientPermissions {
    /// Create permissions with all access.
    pub fn full_access() -> Self {
        Self::default()
    }

    /// Create read-only permissions.
    pub fn read_only() -> Self {
        Self {
            print: false,
            modify: false,
            copy: false,
            annotate: false,
            fill_forms: false,
            accessibility: true, // Keep accessibility for compliance
            assemble: false,
            print_high_quality: false,
        }
    }

    /// Create print-only permissions.
    pub fn print_only() -> Self {
        Self {
            print: true,
            modify: false,
            copy: false,
            annotate: false,
            fill_forms: false,
            accessibility: true,
            assemble: false,
            print_high_quality: true,
        }
    }

    /// Convert to permission bits (P value).
    pub fn to_bits(&self) -> i32 {
        let mut bits: i32 = 0xFFFFF0C0u32 as i32; // Required bits
        if self.print {
            bits |= 1 << 2;
        }
        if self.modify {
            bits |= 1 << 3;
        }
        if self.copy {
            bits |= 1 << 4;
        }
        if self.annotate {
            bits |= 1 << 5;
        }
        if self.fill_forms {
            bits |= 1 << 8;
        }
        if self.accessibility {
            bits |= 1 << 9;
        }
        if self.assemble {
            bits |= 1 << 10;
        }
        if self.print_high_quality {
            bits |= 1 << 11;
        }
        bits
    }

    /// Parse from permission bits.
    pub fn from_bits(bits: i32) -> Self {
        Self {
            print: (bits & (1 << 2)) != 0,
            modify: (bits & (1 << 3)) != 0,
            copy: (bits & (1 << 4)) != 0,
            annotate: (bits & (1 << 5)) != 0,
            fill_forms: (bits & (1 << 8)) != 0,
            accessibility: (bits & (1 << 9)) != 0,
            assemble: (bits & (1 << 10)) != 0,
            print_high_quality: (bits & (1 << 11)) != 0,
        }
    }
}

/// Key transport algorithm for encrypting the file key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeyTransportAlgorithm {
    /// RSA-OAEP (recommended)
    #[default]
    RsaOaep,
    /// RSA PKCS#1 v1.5 (legacy)
    RsaPkcs1v15,
}

/// Certificate-based encryption builder and handler.
#[derive(Debug)]
pub struct CertificateEncryption {
    /// Recipients who can decrypt the document
    recipients: Vec<RecipientInfo>,
    /// Sub-filter (determines key length)
    sub_filter: CertSubFilter,
    /// Whether to encrypt metadata
    encrypt_metadata: bool,
    /// The file encryption key (randomly generated)
    file_key: Vec<u8>,
}

impl CertificateEncryption {
    /// Create a new certificate encryption builder.
    pub fn new() -> Self {
        Self {
            recipients: Vec::new(),
            sub_filter: CertSubFilter::default(),
            encrypt_metadata: true,
            file_key: Vec::new(),
        }
    }

    /// Add a recipient who can decrypt the document.
    pub fn add_recipient(mut self, recipient: RecipientInfo) -> Self {
        self.recipients.push(recipient);
        self
    }

    /// Add multiple recipients.
    pub fn add_recipients(mut self, recipients: impl IntoIterator<Item = RecipientInfo>) -> Self {
        self.recipients.extend(recipients);
        self
    }

    /// Set the sub-filter (determines encryption strength).
    pub fn sub_filter(mut self, sub_filter: CertSubFilter) -> Self {
        self.sub_filter = sub_filter;
        self
    }

    /// Set whether to encrypt metadata.
    pub fn encrypt_metadata(mut self, encrypt: bool) -> Self {
        self.encrypt_metadata = encrypt;
        self
    }

    /// Build the certificate encryption, generating keys.
    ///
    /// This generates a random file encryption key and creates the
    /// PKCS#7 enveloped data for each recipient.
    pub fn build(mut self) -> Result<CertificateEncryptionHandler> {
        if self.recipients.is_empty() {
            return Err(Error::InvalidPdf(
                "At least one recipient is required for certificate encryption".to_string(),
            ));
        }

        // §7.6.4.3.2: a 20-byte seed shared by every recipient, each
        // recipient's envelope holding it with that recipient's
        // permissions, and the file key digested from the seed and every
        // envelope.
        let seed = generate_random_key(20)?;
        let recipient_entries = self.create_recipient_entries(&seed)?;
        self.file_key = derive_file_key(
            &seed,
            &recipient_entries,
            self.encrypt_metadata,
            self.sub_filter.key_length(),
        )?;

        Ok(CertificateEncryptionHandler {
            sub_filter: self.sub_filter,
            encrypt_metadata: self.encrypt_metadata,
            file_key: self.file_key,
            recipient_entries,
            algorithm: self.sub_filter.algorithm(),
        })
    }

    /// Create PKCS#7 enveloped data for each recipient.
    fn create_recipient_entries(&self, seed: &[u8]) -> Result<Vec<Vec<u8>>> {
        self.recipients
            .iter()
            .map(|recipient| create_recipient_entry(recipient, seed))
            .collect()
    }
}

impl Default for CertificateEncryption {
    fn default() -> Self {
        Self::new()
    }
}

/// Handler for certificate-encrypted PDFs.
#[derive(Debug)]
pub struct CertificateEncryptionHandler {
    /// Sub-filter type
    sub_filter: CertSubFilter,
    /// Whether to encrypt metadata
    encrypt_metadata: bool,
    /// The file encryption key
    file_key: Vec<u8>,
    /// PKCS#7 EnvelopedData for each recipient
    recipient_entries: Vec<Vec<u8>>,
    /// Encryption algorithm
    algorithm: Algorithm,
}

impl CertificateEncryptionHandler {
    /// Get the encryption dictionary for the PDF.
    pub fn encrypt_dict(&self) -> CertEncryptDict {
        CertEncryptDict {
            filter: "Adobe.PubSec".to_string(),
            sub_filter: self.sub_filter,
            version: match self.sub_filter {
                CertSubFilter::Pkcs7S4 => 4,
                CertSubFilter::Pkcs7S5 => 5,
            },
            revision: match self.sub_filter {
                CertSubFilter::Pkcs7S4 => 4,
                CertSubFilter::Pkcs7S5 => 6,
            },
            encrypt_metadata: self.encrypt_metadata,
            recipients: self.recipient_entries.clone(),
        }
    }

    /// Get the file encryption key for encrypting content.
    pub fn encryption_key(&self) -> &[u8] {
        &self.file_key
    }

    /// Get the encryption algorithm.
    pub fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    /// Check if metadata should be encrypted.
    pub fn should_encrypt_metadata(&self) -> bool {
        self.encrypt_metadata
    }

    fn write_handler(&self) -> crate::Result<super::write_handler::EncryptionWriteHandler> {
        self.algorithm
            .ensure_allowed(crate::crypto::AlgorithmUse::Write)?;
        Ok(super::write_handler::EncryptionWriteHandler::from_key(
            self.file_key.clone(),
            self.algorithm,
            self.encrypt_metadata,
        ))
    }

    /// Encrypt a string with object-specific key derivation.
    ///
    /// Uses the same mechanism as password-based encryption.
    pub fn encrypt_string(
        &self,
        data: &[u8],
        obj_num: u32,
        gen_num: u16,
    ) -> crate::Result<Vec<u8>> {
        self.write_handler()?.encrypt_string(data, obj_num, gen_num)
    }

    /// Encrypt a stream with object-specific key derivation.
    pub fn encrypt_stream(
        &self,
        data: &[u8],
        obj_num: u32,
        gen_num: u16,
    ) -> crate::Result<Vec<u8>> {
        self.write_handler()?.encrypt_stream(data, obj_num, gen_num)
    }
}

/// Certificate encryption dictionary.
#[derive(Debug, Clone)]
pub struct CertEncryptDict {
    /// Filter name (should be "Adobe.PubSec")
    pub filter: String,
    /// Sub-filter type
    pub sub_filter: CertSubFilter,
    /// Algorithm version (V)
    pub version: u32,
    /// Revision number (R)
    pub revision: u32,
    /// Whether to encrypt metadata
    pub encrypt_metadata: bool,
    /// PKCS#7 EnvelopedData for each recipient
    pub recipients: Vec<Vec<u8>>,
}

impl CertEncryptDict {
    /// Convert to a PDF Object.
    pub fn to_object(&self) -> Object {
        let mut dict: HashMap<String, Object> = HashMap::new();

        // Required entries
        dict.insert("Filter".to_string(), Object::Name(self.filter.clone()));
        dict.insert(
            "SubFilter".to_string(),
            Object::Name(self.sub_filter.as_pdf_name().to_string()),
        );
        dict.insert("V".to_string(), Object::Integer(self.version as i64));
        dict.insert("R".to_string(), Object::Integer(self.revision as i64));

        // Optional entries
        if !self.encrypt_metadata {
            dict.insert("EncryptMetadata".to_string(), Object::Boolean(false));
        }

        // Recipients array (PKCS#7 EnvelopedData for each): the
        // dictionary's own for V < 4 (Table 23), the crypt filter's for
        // V 4 and 5 (Table 27).
        let recipients_array: Vec<Object> = self
            .recipients
            .iter()
            .map(|r| Object::String(r.clone()))
            .collect();
        if self.version < 4 {
            dict.insert("Recipients".to_string(), Object::Array(recipients_array.clone()));
        }

        // Add crypt filter for V=4/5
        if self.version >= 4 {
            let cfm = match self.sub_filter {
                CertSubFilter::Pkcs7S4 => "AESV2",
                CertSubFilter::Pkcs7S5 => "AESV3",
            };
            let key_length = match self.sub_filter {
                CertSubFilter::Pkcs7S4 => 16,
                CertSubFilter::Pkcs7S5 => 32,
            };

            let mut cf_dict: HashMap<String, Object> = HashMap::new();
            let mut std_cf: HashMap<String, Object> = HashMap::new();
            std_cf.insert("CFM".to_string(), Object::Name(cfm.to_string()));
            std_cf.insert("AuthEvent".to_string(), Object::Name("DocOpen".to_string()));
            std_cf.insert("Length".to_string(), Object::Integer(key_length));
            std_cf.insert("Recipients".to_string(), Object::Array(recipients_array));
            if !self.encrypt_metadata {
                std_cf.insert("EncryptMetadata".to_string(), Object::Boolean(false));
            }
            cf_dict.insert("DefaultCryptFilter".to_string(), Object::Dictionary(std_cf));
            dict.insert("CF".to_string(), Object::Dictionary(cf_dict));
            dict.insert("StmF".to_string(), Object::Name("DefaultCryptFilter".to_string()));
            dict.insert("StrF".to_string(), Object::Name("DefaultCryptFilter".to_string()));
        }

        Object::Dictionary(dict)
    }
}

/// Generate a cryptographically secure random key.
/// One recipient's envelope: the seed and the recipient's permissions (four
/// bytes, most significant first), enveloped for its certificate.
#[cfg(feature = "signatures")]
fn create_recipient_entry(recipient: &RecipientInfo, seed: &[u8]) -> Result<Vec<u8>> {
    let mut content = seed.to_vec();
    content.extend_from_slice(&recipient.permissions.to_bits().to_be_bytes());
    super::pubsec::envelope_for(&recipient.certificate, &content)
}

#[cfg(not(feature = "signatures"))]
fn create_recipient_entry(_recipient: &RecipientInfo, _seed: &[u8]) -> Result<Vec<u8>> {
    Err(Error::Unsupported(
        "certificate encryption needs the `signatures` feature (CMS and RSA)".to_string(),
    ))
}

#[cfg(feature = "signatures")]
fn derive_file_key(
    seed: &[u8],
    recipients: &[Vec<u8>],
    encrypt_metadata: bool,
    key_len: usize,
) -> Result<Vec<u8>> {
    super::pubsec::file_key(
        seed,
        recipients,
        encrypt_metadata,
        key_len,
        crate::crypto::AlgorithmUse::Write,
    )
}

#[cfg(not(feature = "signatures"))]
fn derive_file_key(_: &[u8], _: &[Vec<u8>], _: bool, _: usize) -> Result<Vec<u8>> {
    Err(Error::Unsupported(
        "certificate encryption needs the `signatures` feature (CMS and RSA)".to_string(),
    ))
}

fn generate_random_key(length: usize) -> Result<Vec<u8>> {
    let mut key = vec![0u8; length];
    crate::crypto::active()
        .random_bytes(&mut key)
        .map_err(|e| crate::Error::InvalidPdf(format!("failed to generate random key: {e}")))?;
    Ok(key)
}

#[cfg(test)]
#[path = "_tests/certificate__tests.rs"]
mod tests;
