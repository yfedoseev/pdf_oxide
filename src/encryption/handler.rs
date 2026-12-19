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

        // Compile-time gate: without the legacy algorithms (`legacy-crypto` off
        // or `fips` on), R≤4 is unsupported since MD5 key derivation is not
        // compiled in.
        #[cfg(not(legacy_crypto))]
        if dict.revision <= 4 {
            return Err(Error::InvalidPdf(format!(
                "pdf_oxide compiled without the legacy algorithms (`legacy-crypto` off \
                 or `fips` on): PDF Standard Security R={} (R≤4 requires MD5 key \
                 derivation) is not supported. A build without `fips` and with \
                 `legacy-crypto` (the default) reads it.",
                dict.revision
            )));
        }

        // FIPS / sovereign-compliance gate. PDF Standard Security
        // R≤4 (ISO 32000-1 §7.6.3) hard-requires MD5 + RC4 (R=2/3)
        // or MD5 + AES-128 (R=4) — MD5 is forbidden under FIPS
        // 140-3 regardless of which symmetric cipher follows. We
        // reject early so callers get a clear error rather than a
        // panic deep inside the cipher path. An earlier report.
        if !crate::crypto::active().is_legacy_allowed() && dict.revision <= 4 {
            return Err(Error::InvalidPdf(format!(
                "active CryptoProvider '{}' rejects PDF Standard Security R={} \
                 (R≤4 requires MD5; FIPS 140-3 forbids MD5). \
                 Re-encrypt the document at R=6 (AES-256) or build pdf_oxide \
                 without the 'fips' feature so the default \
                 'rust-crypto' provider stays active.",
                crate::crypto::active().name(),
                dict.revision
            )));
        }

        // Runtime crypto-governance policy. Orthogonal to the
        // provider: under the default `compat` policy this is a no-op
        // (byte-stable); a `strict`/`fips-strict` policy can forbid
        // reading legacy R≤4 (which fundamentally needs the MD5 KDF,
        // ISO 32000-1 §7.6.3 Algorithm 2).
        if dict.revision <= 4 {
            crate::crypto::record_algorithm_use(crate::crypto::AlgorithmId::HashMd5);
        }
        if dict.revision <= 4
            && !crate::crypto::active_policy()
                .allows(crate::crypto::AlgorithmId::HashMd5, crate::crypto::AlgorithmUse::Read)
        {
            return Err(Error::InvalidPdf(format!(
                "active crypto SecurityPolicy (mode={}) forbids opening PDF \
                 Standard Security R={} (R≤4 requires MD5 key derivation, \
                 denied for read). Set a 'compat' crypto policy to read \
                 legacy-encrypted documents.",
                crate::crypto::active_policy().mode().token(),
                dict.revision
            )));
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
        let key =
            super::pubsec::file_key(&plain[..20], &recipients, dict.encrypt_metadata, key_len);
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
                super::pubsec::file_key(&plain[..20], std::slice::from_ref(envelope), true, len)
            });
            filter_keys.insert(name.clone(), filter_key);
        }
        let string_algorithm = dict.string_algorithm().unwrap_or(algorithm);
        let embedded_file_algorithm = dict.embedded_file_algorithm().unwrap_or(algorithm);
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
pub(crate) mod tests {
    use super::*;
    use std::collections::HashMap;

    // Note: Full integration tests would require creating encrypted PDFs
    // or using real encrypted PDF samples. These are basic unit tests.

    #[cfg(legacy_crypto)]
    #[test]
    fn test_compute_object_key_rc4() {
        let base_key = &[0x01, 0x23, 0x45, 0x67, 0x89];
        let handler = create_test_handler(Algorithm::RC4_40);

        let obj_key = handler
            .compute_object_key(base_key, 1, 0, handler.algorithm)
            .unwrap();

        // Key should be (5 + 5).min(16) = 10 bytes
        assert_eq!(obj_key.len(), 10);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_compute_object_key_aes() {
        let base_key = &[0x01; 16];
        let handler = create_test_handler(Algorithm::Aes128);

        let obj_key = handler
            .compute_object_key(base_key, 1, 0, handler.algorithm)
            .unwrap();

        // Key should be (16 + 5).min(16) = 16 bytes
        assert_eq!(obj_key.len(), 16);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_decrypt_stream_aes128_with_short_key() {
        // RC4-40 produces a 10-byte key; AES needs 16. Should error, not panic.
        let mut handler = create_test_handler(Algorithm::Aes128);
        handler.encryption_key = Some(vec![0x01; 5]);
        let data = vec![0u8; 32];
        let result = handler.decrypt_stream(&data, 1, 0);
        assert!(result.is_err());
        let err_msg = format!("{}", result.unwrap_err());
        assert!(err_msg.contains("AES-128 object key too short"), "got: {}", err_msg);
    }

    #[test]
    fn test_decrypt_stream_aes256_with_short_key() {
        let mut handler = create_test_handler(Algorithm::Aes256);
        handler.encryption_key = Some(vec![0x01; 16]); // 16 bytes, need 32
        let data = vec![0u8; 32];
        let result = handler.decrypt_stream(&data, 1, 0);
        assert!(result.is_err());
        let err_msg = format!("{}", result.unwrap_err());
        assert!(err_msg.contains("AES-256 file key too short"), "got: {}", err_msg);
    }

    #[test]
    fn test_decrypt_stream_aes256_uses_key_directly() {
        // Verify AES-256 uses the file encryption key directly, not per-object key
        use crate::encryption::aes;

        let mut handler = create_test_handler(Algorithm::Aes256);
        let file_key = vec![0x42u8; 32];
        handler.encryption_key = Some(file_key.clone());

        // Create test data: encrypt with the file key directly
        let iv = [0u8; 16];
        let plaintext = b"Hello, AES-256!!"; // 16 bytes
        let encrypted = aes::aes256_encrypt(&file_key, &iv, plaintext).unwrap();

        // Prepend IV to ciphertext (as PDF spec requires)
        let mut data = iv.to_vec();
        data.extend_from_slice(&encrypted);

        // Decrypt through the handler — should use file key directly
        let result = handler.decrypt_stream(&data, 1, 0).unwrap();
        assert_eq!(&result, plaintext);
    }

    /// §7.6.5 Table 20: strings and streams name their own crypt filters.
    /// A document with RC4 strings (/StrF → V2) and AES streams (/StmF →
    /// AESV2) had its strings decrypted with AES, the streams' method.
    #[cfg(legacy_crypto)]
    #[test]
    fn test_strings_use_their_own_crypt_filter() {
        let mut handler = create_test_handler(Algorithm::Aes128);
        handler.dict.stream_crypt_method = Some("AESV2".to_string());
        handler.dict.string_crypt_method = Some("V2".to_string());
        handler.string_algorithm = handler.dict.string_algorithm().unwrap();
        let key = handler.encryption_key.clone().unwrap();
        let rc4_key = handler
            .compute_object_key(&key, 7, 0, Algorithm::Rc4_128)
            .unwrap();
        let ciphertext = super::super::rc4::rc4_crypt(&rc4_key, b"Plain string").unwrap();
        assert_eq!(handler.decrypt_string(&ciphertext, 7, 0).unwrap(), b"Plain string");
    }

    /// §7.6.5 Table 20: embedded file streams are decrypted with the crypt
    /// filter `/EFF` names. A document that encrypts only its attachments
    /// (`/StmF /Identity /EFF /StdCF`) had them returned as ciphertext,
    /// since every stream went through `/StmF`'s Identity filter.
    #[cfg(legacy_crypto)]
    #[test]
    fn test_embedded_files_use_the_eff_crypt_filter() {
        let mut encrypt = HashMap::new();
        encrypt.insert("Filter".to_string(), Object::Name("Standard".to_string()));
        encrypt.insert("V".to_string(), Object::Integer(4));
        encrypt.insert("R".to_string(), Object::Integer(4));
        encrypt.insert("Length".to_string(), Object::Integer(128));
        encrypt.insert("P".to_string(), Object::Integer(-1028));
        encrypt.insert("O".to_string(), Object::String(vec![0; 32]));
        encrypt.insert("U".to_string(), Object::String(vec![0; 32]));
        let mut std_cf = HashMap::new();
        std_cf.insert("CFM".to_string(), Object::Name("V2".to_string()));
        std_cf.insert("AuthEvent".to_string(), Object::Name("EFOpen".to_string()));
        let mut cf = HashMap::new();
        cf.insert("StdCF".to_string(), Object::Dictionary(std_cf));
        encrypt.insert("CF".to_string(), Object::Dictionary(cf));
        encrypt.insert("StmF".to_string(), Object::Name("Identity".to_string()));
        encrypt.insert("StrF".to_string(), Object::Name("Identity".to_string()));
        encrypt.insert("EFF".to_string(), Object::Name("StdCF".to_string()));

        let mut handler =
            EncryptionHandler::new(&Object::Dictionary(encrypt.clone()), b"id".to_vec()).unwrap();
        assert!(handler.content_is_plain());
        // Without a key, the attachment is refused rather than returned as
        // ciphertext.
        assert!(handler.decrypt_embedded_file(b"secret", 9, 0).is_err());

        handler.encryption_key = Some(vec![0x01; 16]);
        let key = handler.encryption_key.clone().unwrap();
        let rc4_key = handler
            .compute_object_key(&key, 9, 0, Algorithm::Rc4_128)
            .unwrap();
        let ciphertext = super::super::rc4::rc4_crypt(&rc4_key, b"attachment").unwrap();
        assert_eq!(handler.decrypt_embedded_file(&ciphertext, 9, 0).unwrap(), b"attachment");
        // **The control.** Other streams stay under /StmF's Identity filter.
        assert_eq!(handler.decrypt_stream(&ciphertext, 9, 0).unwrap(), ciphertext);

        // Table 20: an absent /EFF is the filter /StmF names.
        encrypt.remove("EFF");
        let dict = EncryptDict::from_object(&Object::Dictionary(encrypt.clone())).unwrap();
        assert!(dict.embedded_files_identity);
        encrypt.insert("StmF".to_string(), Object::Name("StdCF".to_string()));
        let dict = EncryptDict::from_object(&Object::Dictionary(encrypt)).unwrap();
        assert!(!dict.embedded_files_identity);
        assert_eq!(dict.embedded_file_crypt_method.as_deref(), Some("V2"));
    }

    /// A crypt filter with recipients of its own decrypts with the key its
    /// envelope gave, used as is; one whose envelope this recipient could
    /// not open is an error, never the document key.
    #[test]
    fn test_a_filter_with_its_own_recipients_uses_its_own_key() {
        let mut handler = create_test_handler(Algorithm::Aes128);
        handler
            .dict
            .crypt_filter_methods
            .insert("PageCF".to_string(), "AESV2".to_string());
        let key = vec![0x42; 16];
        let iv = [9u8; 16];
        let mut data = iv.to_vec();
        data.extend(super::super::aes::aes128_encrypt(&key, &iv, b"Hello").unwrap());
        handler.filter_keys.insert("PageCF".to_string(), Some(key));
        assert_eq!(handler.decrypt_with_crypt_filter("PageCF", &data).unwrap(), b"Hello");

        handler.filter_keys.insert("PageCF".to_string(), None);
        assert!(handler.decrypt_with_crypt_filter("PageCF", &data).is_err());
    }

    fn create_test_handler(algorithm: Algorithm) -> EncryptionHandler {
        EncryptionHandler {
            dict: EncryptDict {
                filter: "Standard".to_string(),
                sub_filter: None,
                version: match algorithm {
                    Algorithm::RC4_40 => 1,
                    Algorithm::Rc4_128 => 2,
                    Algorithm::Aes128 => 4,
                    Algorithm::Aes256 => 5,
                    Algorithm::None => 0,
                },
                length: Some(match algorithm {
                    Algorithm::RC4_40 => 40,
                    Algorithm::Rc4_128 => 128,
                    Algorithm::Aes128 => 128,
                    Algorithm::Aes256 => 256,
                    Algorithm::None => 0,
                }),
                revision: match algorithm {
                    Algorithm::RC4_40 => 2,
                    Algorithm::Rc4_128 => 3,
                    Algorithm::Aes128 => 4,
                    Algorithm::Aes256 => 5,
                    Algorithm::None => 0,
                },
                owner_password: vec![0; 32],
                user_password: vec![0; 32],
                permissions: -1,
                encrypt_metadata: true,
                owner_encryption: None,
                user_encryption: None,
                perms: None,
                stream_crypt_method: None,
                string_crypt_method: None,
                streams_identity: false,
                strings_identity: false,
                embedded_file_crypt_method: None,
                embedded_files_identity: false,
                crypt_filter_methods: HashMap::new(),
            },
            encryption_key: Some(vec![0x01; 16]),
            file_id: b"test_id".to_vec(),
            algorithm,
            string_algorithm: algorithm,
            embedded_file_algorithm: algorithm,
            filter_keys: HashMap::new(),
        }
    }

    /// An authenticated AES-256 handler holding `key`, for tests outside
    /// this module that need strings decrypted (or refused) without building
    /// an encrypted file. AES-256 derives no per-object key, so no MD5 is
    /// needed and the handler works in every feature set.
    pub(crate) fn aes256_handler_for_tests(key: [u8; 32]) -> EncryptionHandler {
        let mut handler = create_test_handler(Algorithm::Aes256);
        handler.encryption_key = Some(key.to_vec());
        handler
    }
}
