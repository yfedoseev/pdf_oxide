//! Encryption handler for PDF documents.
//!
//! This module provides the main interface for handling encrypted PDFs,
//! including password authentication and stream/string decryption.

use super::algorithms;
use super::{Algorithm, EncryptDict, Permissions};
use crate::error::{Error, Result};
use crate::object::Object;
use std::collections::HashMap;

/// Main encryption handler for PDF documents.
///
/// This struct manages the encryption state and provides methods for
/// authenticating passwords and decrypting content.
#[derive(Debug, Clone)]
pub struct EncryptionHandler {
    /// Encryption dictionary
    dict: EncryptDict,
    /// Derived encryption key (set after successful authentication)
    encryption_key: Option<Vec<u8>>,
    /// File identifier (first element of /ID array)
    file_id: Vec<u8>,
    /// Encryption algorithm
    algorithm: Algorithm,
    /// The algorithm for strings — `/StrF`'s method, which may differ from
    /// the streams' (§7.6.5).
    string_algorithm: Algorithm,
    /// The algorithm for embedded file streams — `/EFF`'s method (§7.6.5).
    embedded_file_algorithm: Algorithm,
    /// Public-key crypt filters that carry their own recipient envelope
    /// (Table 27), by name: the key opened from it, or `None` when no
    /// envelope is addressed to this recipient.
    filter_keys: HashMap<String, Option<Vec<u8>>>,
}

/// Fails where a file of `scheme`, whose keys are made with MD5 (§7.6.2, Algorithm 1, and
/// §7.6.3.3, Algorithm 2), is not to be read: by this build, by the active provider of
/// algorithms, or by the active policy. Said when the file is opened, and not by each
/// object of it.
fn ensure_keys_with_md5_may_be_read(scheme: &str) -> Result<()> {
    #[cfg(not(legacy_crypto))]
    return Err(Error::InvalidPdf(format!(
        "pdf_oxide compiled without the legacy algorithms (`legacy-crypto` off or `fips` on): \
         PDF {scheme} (its keys are made with MD5) is not supported. A build without `fips` \
         and with `legacy-crypto` (the default) reads it."
    )));
    #[cfg(legacy_crypto)]
    {
        use crate::crypto;
        let provider = crypto::active();
        if !provider.is_legacy_allowed() {
            return Err(Error::InvalidPdf(format!(
                "active CryptoProvider '{}' rejects PDF {scheme} (its keys are made with MD5; \
                 FIPS 140-3 forbids MD5). Re-encrypt the document at R=6 (AES-256) or build \
                 pdf_oxide without the 'fips' feature so the default 'rust-crypto' provider \
                 stays active.",
                provider.name()
            )));
        }
        crypto::record_algorithm_use(crypto::AlgorithmId::HashMd5);
        let policy = crypto::active_policy();
        if !policy.allows(crypto::AlgorithmId::HashMd5, crypto::AlgorithmUse::Read) {
            return Err(Error::InvalidPdf(format!(
                "active crypto SecurityPolicy (mode={}) forbids opening PDF {scheme} (its keys \
                 are made with MD5, denied for read). Set a 'compat' crypto policy to read \
                 legacy-encrypted documents.",
                policy.mode().token()
            )));
        }
        Ok(())
    }
}

impl EncryptionHandler {
    /// Create a new encryption handler from an encryption dictionary.
    ///
    /// # Arguments
    ///
    /// * `encrypt_obj` - The /Encrypt dictionary object from the PDF trailer
    /// * `file_id` - The first element of the /ID array from the PDF trailer
    ///
    /// # Returns
    ///
    /// An encryption handler ready for password authentication
    pub fn new(encrypt_obj: &Object, file_id: Vec<u8>) -> Result<Self> {
        let dict = EncryptDict::from_object(encrypt_obj)?;
        let algorithm = dict.algorithm()?;
        let string_algorithm = dict.string_algorithm().unwrap_or(algorithm);
        let embedded_file_algorithm = dict.embedded_file_algorithm().unwrap_or(algorithm);

        log::info!(
            "PDF is encrypted with {:?} (V={}, R={})",
            algorithm,
            dict.version,
            dict.revision
        );

        // The version and the revision are two entries of the file, and it may pair a
        // revision that checks passwords without MD5 with a version whose keys need it.
        let ciphers = [algorithm, string_algorithm, embedded_file_algorithm];
        if dict.revision <= 4 || ciphers.iter().any(|cipher| cipher.makes_keys_with_md5()) {
            let scheme = format!("Standard Security V={} R={}", dict.version, dict.revision);
            ensure_keys_with_md5_may_be_read(&scheme)?;
        }
        super::ensure_key_hashes_allowed(dict.revision, crate::crypto::AlgorithmUse::Read)?;
        for cipher in ciphers {
            cipher.ensure_allowed(crate::crypto::AlgorithmUse::Read)?;
        }

        Ok(Self {
            dict,
            encryption_key: None,
            file_id,
            algorithm,
            string_algorithm,
            embedded_file_algorithm,
            filter_keys: HashMap::new(),
        })
    }

    /// Authenticate with a password.
    ///
    /// This attempts to authenticate with the given password as either
    /// a user password or owner password. If successful, the encryption
    /// key is derived and stored for future decryption operations.
    ///
    /// # Arguments
    ///
    /// * `password` - The password to authenticate (empty string for no password)
    ///
    /// # Returns
    ///
    /// `Ok(true)` if authentication succeeded, `Ok(false)` if it failed,
    /// or an error if the encryption is unsupported.
    pub fn authenticate(&mut self, password: &[u8]) -> Result<bool> {
        // Try authenticating as user password
        if let Some(key) = algorithms::authenticate_user_password(
            password,
            &self.dict.user_password,
            &self.dict.owner_password,
            self.dict.permissions,
            &self.file_id,
            self.dict.revision,
            self.dict.key_length_bytes(),
            self.dict.encrypt_metadata,
            self.dict.user_encryption.as_deref(),
        ) {
            self.encryption_key = Some(key);
            log::info!("Successfully authenticated with user password");
            return Ok(true);
        }

        // Try authenticating as owner password (Algorithm 7 for R≤4, Algorithm 12 for R≥5)
        if let Some(key) = algorithms::authenticate_owner_password(
            password,
            &self.dict.user_password,
            &self.dict.owner_password,
            self.dict.permissions,
            &self.file_id,
            self.dict.revision,
            self.dict.key_length_bytes(),
            self.dict.encrypt_metadata,
            self.dict.owner_encryption.as_deref(),
        )? {
            self.encryption_key = Some(key);
            log::info!("Successfully authenticated with owner password");
            return Ok(true);
        }

        log::warn!("Password authentication failed");
        Ok(false)
    }

    /// Whether an authenticated R6 document's `/Perms` disagrees with its
    /// `/P` (ISO 32000-2 Algorithm 13): the permissions were changed after
    /// the file was encrypted, or the entry is damaged. `/P` is what
    /// governs either way.
    pub(crate) fn perms_disagree_with_p(&self) -> bool {
        let (Some(key), Some(perms)) = (self.encryption_key.as_deref(), self.dict.perms.as_deref())
        else {
            return false;
        };
        self.dict.revision >= 6
            && algorithms::perms_are_consistent(
                key,
                perms,
                self.dict.permissions,
                self.dict.encrypt_metadata,
            ) == Some(false)
    }

    /// A handler for a public-key (`/Adobe.PubSec`) document opened with a
    /// recipient's certificate and RSA private key (PKCS#8 DER), §7.6.4.3:
    /// the envelope addressed to the certificate gives the seed and the
    /// recipient's permissions, and the file key is derived from the seed
    /// and every envelope. `None` when no envelope is addressed to the
    /// certificate.
    #[cfg(feature = "signatures")]
    pub fn from_public_key(
        encrypt_obj: &Object,
        file_id: Vec<u8>,
        certificate_der: &[u8],
        private_key_der: &[u8],
    ) -> Result<Option<Self>> {
        let (mut dict, recipients, stream_filters) =
            EncryptDict::from_public_key_object(encrypt_obj)?;
        let mut opened = None;
        for envelope in &recipients {
            if let Some(plain) =
                super::pubsec::open_envelope(envelope, certificate_der, private_key_der)?
            {
                opened = Some(plain);
                break;
            }
        }
        let Some(plain) = opened else {
            return Ok(None);
        };
        if plain.len() < 24 {
            return Err(Error::InvalidPdf(format!(
                "the document's PubSec envelope holds {} bytes, not the 20-byte seed and \
                 4 permission bytes (§7.6.4.3)",
                plain.len()
            )));
        }
        dict.permissions = i32::from_be_bytes([plain[20], plain[21], plain[22], plain[23]]);
        let algorithm = dict.algorithm()?;
        let key_len = if algorithm == Algorithm::Aes256 {
            32
        } else {
            dict.key_length_bytes()
        };
        let read = crate::crypto::AlgorithmUse::Read;
        let key = super::pubsec::file_key(
            &plain[..20],
            &recipients,
            dict.encrypt_metadata,
            key_len,
            read,
        )?;
        // §7.6.4.3, Table 27: a filter a stream names in its /Crypt decode
        // parameters has one envelope of its own holding that stream's seed.
        // Its key is the digest of that seed and that envelope — no 0xFF
        // bytes, which are for document-level keys — used as is.
        let mut filter_keys = HashMap::new();
        for (name, envelope) in &stream_filters {
            let len = match dict.crypt_filter_methods.get(name).map(String::as_str) {
                Some("AESV3") => 32,
                _ => key_len.min(16),
            };
            let opened = super::pubsec::open_envelope(envelope, certificate_der, private_key_der)?;
            let filter_key = opened.map(|plain| {
                let envelope = std::slice::from_ref(envelope);
                super::pubsec::file_key(&plain[..20], envelope, true, len, read)
            });
            filter_keys.insert(name.clone(), filter_key.transpose()?);
        }
        let string_algorithm = dict.string_algorithm().unwrap_or(algorithm);
        let embedded_file_algorithm = dict.embedded_file_algorithm().unwrap_or(algorithm);
        let ciphers = [algorithm, string_algorithm, embedded_file_algorithm];
        if ciphers.iter().any(|cipher| cipher.makes_keys_with_md5()) {
            let scheme = format!("public-key security V={}", dict.version);
            ensure_keys_with_md5_may_be_read(&scheme)?;
        }
        for cipher in ciphers {
            cipher.ensure_allowed(crate::crypto::AlgorithmUse::Read)?;
        }
        Ok(Some(Self {
            dict,
            encryption_key: Some(key),
            file_id,
            algorithm,
            string_algorithm,
            embedded_file_algorithm,
            filter_keys,
        }))
    }

    /// Check if the handler has been authenticated.
    pub fn is_authenticated(&self) -> bool {
        self.encryption_key.is_some()
    }

    /// Whether the document's streams and strings are readable without a
    /// key: both `/StmF` and `/StrF` are `/Identity` (§7.6.5), so only the
    /// data other filters name — embedded files under `/EFF` — is encrypted.
    /// Such a document is read without authenticating.
    pub fn content_is_plain(&self) -> bool {
        self.dict.streams_identity && self.dict.strings_identity
    }

    /// Whether the document's strings are readable without a key: `/StrF`
    /// is `/Identity` (§7.6.5), whatever the streams use.
    pub fn strings_are_plain(&self) -> bool {
        self.dict.strings_identity
    }

    /// Whether `/StmF` and `/StrF` encrypt alike, as [`Self::write_handler`] does.
    pub(crate) fn encrypts_strings_as_streams(&self) -> bool {
        self.algorithm == self.string_algorithm
            && self.dict.streams_identity == self.dict.strings_identity
    }

    /// Whether metadata streams are encrypted (`/EncryptMetadata`, Table
    /// 20; default true). When false, a `/Type /Metadata` stream is in the
    /// clear while the rest of the document is encrypted.
    pub fn metadata_is_encrypted(&self) -> bool {
        self.dict.encrypt_metadata
    }

    /// Get the encryption key (if authenticated).
    pub fn encryption_key(&self) -> Option<&[u8]> {
        self.encryption_key.as_deref()
    }

    /// A writer that encrypts new objects the way this document's own are:
    /// under its file key, per object (§7.6.2 Algorithm 1), with its
    /// algorithm and its `/EncryptMetadata`. `None` until authenticated.
    ///
    /// An incremental update appends objects to a file whose trailer keeps
    /// `/Encrypt` and `/ID`, so a reader decrypts them with this key; a key
    /// derived afresh would not match it.
    pub(crate) fn write_handler(&self) -> Option<super::EncryptionWriteHandler> {
        self.encryption_key.as_ref().map(|key| {
            super::EncryptionWriteHandler::with_file_key(
                key.clone(),
                self.algorithm,
                self.dict.encrypt_metadata,
            )
        })
    }

    /// Get the permissions.
    pub fn permissions(&self) -> Permissions {
        Permissions::from_bits(self.dict.permissions)
    }

    /// Get the raw `/P` permission flag integer per PDF spec §7.6.3.2
    /// Table 22. Used by [`crate::document::PdfDocument::permissions`]
    /// to construct the [`crate::encryption::permissions::PdfPermissions`]
    /// struct.
    ///
    /// PDF spec uses two's-complement int32 with bits 13-32 reserved.
    pub fn raw_permissions(&self) -> i32 {
        self.dict.permissions
    }

    /// The standard security handler's revision `/R` (Table 21), which
    /// decides how `/P` is read.
    pub fn revision(&self) -> u32 {
        self.dict.revision
    }

    /// Get the encryption algorithm.
    pub fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    /// Decrypt a stream using the encryption key.
    ///
    /// PDF Spec: Section 7.6.2 - General Encryption Algorithm
    ///
    /// # Arguments
    ///
    /// * `data` - The encrypted stream data
    /// * `obj_num` - Object number
    /// * `gen_num` - Generation number
    ///
    /// # Returns
    ///
    /// The decrypted stream data, or an error if decryption fails
    pub fn decrypt_stream(&self, data: &[u8], obj_num: u32, gen_num: u32) -> Result<Vec<u8>> {
        // §7.6.5 Table 26, the Identity crypt filter: "the application shall
        // not decrypt data". Checked before the key, since such a stream
        // needs none.
        if self.dict.streams_identity {
            return Ok(data.to_vec());
        }
        self.decrypt_with_key(data, obj_num, gen_num, self.algorithm)
    }

    /// Decrypt a stream that names a crypt filter with its `/Crypt` filter
    /// (§7.4.10): `Identity` leaves it as it is, and any other filter
    /// decrypts it with that filter's method and the file key **as is**,
    /// without Algorithm 1's per-object key.
    pub fn decrypt_with_crypt_filter(&self, name: &str, data: &[u8]) -> Result<Vec<u8>> {
        if name == "Identity" {
            return Ok(data.to_vec());
        }
        let method = self.dict.crypt_filter_methods.get(name).ok_or_else(|| {
            Error::InvalidPdf(format!("the crypt filter /{name} is not in /CF (§7.6.5)"))
        })?;
        let algorithm = match method.as_str() {
            "None" => return Ok(data.to_vec()),
            "V2" => Algorithm::Rc4_128,
            "AESV2" => Algorithm::Aes128,
            "AESV3" => Algorithm::Aes256,
            other => {
                return Err(Error::Unsupported(format!("crypt filter method /{other} of /{name}")))
            },
        };
        let key = match self.filter_keys.get(name) {
            // The filter's own envelope gave its key.
            Some(Some(key)) => key,
            // It has recipients of its own and this recipient is not one:
            // the document key is not this stream's key.
            Some(None) => {
                return Err(Error::InvalidPdf(format!(
                    "the crypt filter /{name} has its own recipients and this certificate \
                     is not among them (§7.6.4.3)"
                )))
            },
            None => self.encryption_key.as_ref().ok_or(Error::EncryptedPdf)?,
        };
        // Asked here: the filters of single streams are not asked about when the file opens.
        algorithm.ensure_cipher_allowed(crate::crypto::AlgorithmUse::Read)?;
        if algorithm == Algorithm::Rc4_128 {
            return super::rc4::rc4_crypt(key, data);
        }
        if data.len() < 16 {
            return Err(Error::InvalidPdf("AES encrypted data too short".to_string()));
        }
        let (iv, ciphertext) = data.split_at(16);
        let result = if algorithm == Algorithm::Aes256 {
            super::aes::aes256_decrypt(&key[..key.len().min(32)], iv, ciphertext)
        } else {
            super::aes::aes128_decrypt(&key[..key.len().min(16)], iv, ciphertext)
        };
        result.map_err(|e| Error::InvalidPdf(format!("crypt filter /{name}: {e}")))
    }

    /// Decrypt an embedded file stream with the crypt filter `/EFF` names,
    /// which may differ from `/StmF`'s (§7.6.5 Table 20). Its `/AuthEvent
    /// /EFOpen` means the key may be needed only now: a document whose
    /// other content is under `/Identity` reads without one, and an
    /// unauthenticated handler fails here rather than return ciphertext.
    pub fn decrypt_embedded_file(
        &self,
        data: &[u8],
        obj_num: u32,
        gen_num: u32,
    ) -> Result<Vec<u8>> {
        if self.dict.embedded_files_identity {
            return Ok(data.to_vec());
        }
        self.decrypt_with_key(data, obj_num, gen_num, self.embedded_file_algorithm)
    }

    /// Decrypt `data` with the document key under `algorithm`.
    fn decrypt_with_key(
        &self,
        data: &[u8],
        obj_num: u32,
        gen_num: u32,
        algorithm: Algorithm,
    ) -> Result<Vec<u8>> {
        let key = self.encryption_key.as_ref().ok_or(Error::EncryptedPdf)?;

        // Decrypt based on algorithm
        match algorithm {
            Algorithm::None => return Ok(data.to_vec()),
            Algorithm::Aes256 => {
                // AES-256 uses the file encryption key directly (no per-object key derivation)
                // per ISO 32000-2:2020 Section 7.6.3.3
                if key.len() < 32 {
                    return Err(Error::InvalidPdf(format!(
                        "AES-256 file key too short: {} bytes (need 32)",
                        key.len()
                    )));
                }
                if data.len() < 16 {
                    return Err(Error::InvalidPdf("AES encrypted data too short".to_string()));
                }
                let (iv, ciphertext) = data.split_at(16);
                return super::aes::aes256_decrypt(&key[..32], iv, ciphertext)
                    .map_err(|e| Error::InvalidPdf(format!("AES-256 decryption failed: {}", e)));
            },
            _ => {},
        }

        // Per-object key derivation via MD5 — required for RC4 and AES-128 (R≤4).
        let obj_key = self.compute_object_key(key, obj_num, gen_num, algorithm)?;

        // Decrypt based on algorithm (AES-256 and None already handled above)
        match algorithm {
            Algorithm::RC4_40 | Algorithm::Rc4_128 => super::rc4::rc4_crypt(&obj_key, data),
            Algorithm::Aes128 => {
                if obj_key.len() < 16 {
                    return Err(Error::InvalidPdf(format!(
                        "AES-128 object key too short: {} bytes (need 16)",
                        obj_key.len()
                    )));
                }
                if data.len() < 16 {
                    return Err(Error::InvalidPdf("AES encrypted data too short".to_string()));
                }
                let (iv, ciphertext) = data.split_at(16);
                super::aes::aes128_decrypt(&obj_key[..16], iv, ciphertext)
                    .map_err(|e| Error::InvalidPdf(format!("AES-128 decryption failed: {}", e)))
            },
            Algorithm::None | Algorithm::Aes256 => unreachable!("handled above"),
        }
    }

    /// Decrypt a string using the encryption key.
    ///
    /// # Arguments
    ///
    /// * `data` - The encrypted string data
    /// * `obj_num` - Object number
    /// * `gen_num` - Generation number
    ///
    /// # Returns
    ///
    /// The decrypted string data
    pub fn decrypt_string(&self, data: &[u8], obj_num: u32, gen_num: u32) -> Result<Vec<u8>> {
        if self.dict.strings_identity {
            return Ok(data.to_vec());
        }
        if self.dict.streams_identity {
            // The stream path would return the data untouched; strings under
            // a named filter still need the key and the algorithm.
            return self.decrypt_with_key(data, obj_num, gen_num, self.string_algorithm);
        }
        // Strings are decrypted by their own filter's method (§7.6.5).
        self.decrypt_with_key(data, obj_num, gen_num, self.string_algorithm)
    }

    /// Compute the object-specific encryption key.
    ///
    /// PDF Spec: Algorithm 1 - Encryption key algorithm
    ///
    /// # Arguments
    ///
    /// * `base_key` - The base encryption key
    /// * `obj_num` - Object number
    /// * `gen_num` - Generation number
    ///
    /// # Returns
    ///
    /// The object-specific key
    #[cfg_attr(not(legacy_crypto), allow(unused_variables))]
    fn compute_object_key(
        &self,
        base_key: &[u8],
        obj_num: u32,
        gen_num: u32,
        algorithm: Algorithm,
    ) -> Result<Vec<u8>> {
        // Unreachable when legacy-crypto is off: handler::new() rejects R≤4.
        #[cfg(not(legacy_crypto))]
        return Err(Error::InvalidPdf(
            "compute_object_key requires the legacy algorithms (MD5)".to_string(),
        ));

        #[cfg(legacy_crypto)]
        {
            // Phase C: route the Algorithm-1 per-object-key MD5
            // through the governed provider (byte-identical under the
            // default `compat` policy; a strict/FIPS policy denies it
            // at the primitive, not just the operation gate).
            let mut hasher = super::md5_kdf_hasher()?;

            // Step a: Extend key with object/generation number
            hasher.update(base_key);
            hasher.update(&obj_num.to_le_bytes()[..3]); // Low 3 bytes
            hasher.update(&gen_num.to_le_bytes()[..2]); // Low 2 bytes

            // Step b: For AES, add "sAlT" string
            if algorithm.is_aes() {
                hasher.update(b"sAlT");
            }

            // Step c: MD5 hash
            let hash = hasher.finalize();

            // Step d: Key is first (n + 5) bytes, max 16
            let key_len = (base_key.len() + 5).min(16);
            Ok(hash[..key_len].to_vec())
        }
    }
}

#[cfg(test)]
#[path = "_tests/handler__tests.rs"]
pub(crate) mod tests;
