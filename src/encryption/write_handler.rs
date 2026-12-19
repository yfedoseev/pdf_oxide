//! Encryption handler for writing encrypted PDFs.
//!
//! This module provides the EncryptionWriteHandler which encrypts PDF objects
//! (strings and streams) when saving an encrypted PDF.

use super::aes;
use super::algorithms;
use super::rc4;
use super::Algorithm;

/// Handler for encrypting PDF objects during write operations.
///
/// This struct manages the encryption state and provides methods for
/// encrypting strings and streams according to the PDF encryption specification.
pub struct EncryptionWriteHandler {
    /// The base encryption key (derived from password)
    encryption_key: Vec<u8>,
    /// The encryption algorithm in use
    algorithm: Algorithm,
    /// Whether to encrypt metadata streams
    encrypt_metadata: bool,
}

impl EncryptionWriteHandler {
    /// Create a handler that encrypts with an **explicit** file encryption key.
    ///
    /// ISO 32000-2 Algorithm 8 (AES-256, R6) generates one random file
    /// encryption key, wraps it into `/UE` and `/OE`, and requires every string
    /// and stream to use that same key. There is nothing to re-derive from the
    /// password, so the key must be carried from
    /// [`crate::encryption::EncryptDictBuilder::build_with_key`] to here —
    /// deriving one
    /// independently produces a file whose `/UE` wraps one key while its
    /// streams are encrypted under another, which authenticates and then
    /// decrypts to noise.
    pub fn with_file_key(
        encryption_key: Vec<u8>,
        algorithm: Algorithm,
        encrypt_metadata: bool,
    ) -> Self {
        Self {
            encryption_key,
            algorithm,
            encrypt_metadata,
        }
    }

    /// Create a new encryption write handler.
    ///
    /// # Arguments
    /// * `user_password` - The user password for the document
    /// * `owner_hash` - The computed owner password hash (O value)
    /// * `permissions` - The permission bits (P value)
    /// * `file_id` - The first element of the file ID array
    /// * `algorithm` - The encryption algorithm to use
    /// * `encrypt_metadata` - Whether to encrypt metadata
    pub fn new(
        user_password: &[u8],
        owner_hash: &[u8],
        permissions: i32,
        file_id: &[u8],
        algorithm: Algorithm,
        encrypt_metadata: bool,
    ) -> crate::Result<Self> {
        let (_, revision) = super::version_and_revision(algorithm, permissions);
        let key_length = algorithm.key_length();

        let encryption_key = algorithms::compute_encryption_key(
            user_password,
            owner_hash,
            permissions,
            file_id,
            revision,
            key_length,
            encrypt_metadata,
        )?;

        Ok(Self {
            encryption_key,
            algorithm,
            encrypt_metadata,
        })
    }

    /// Create a handler from an already computed encryption key.
    ///
    /// This is useful when the key has already been derived during
    /// EncryptDict construction.
    ///
    /// Without the legacy algorithms (`legacy-crypto` off or `fips` on), a
    /// handler for an R≤4 algorithm is built but refuses to encrypt: its
    /// per-object key needs MD5.
    pub fn from_key(encryption_key: Vec<u8>, algorithm: Algorithm, encrypt_metadata: bool) -> Self {
        Self {
            encryption_key,
            algorithm,
            encrypt_metadata,
        }
    }

    /// Get the (V, R) version/revision tuple for an algorithm, with every
    /// permission granted. Only the R<5 / R>=5 split is read from it; a key
    /// derivation takes its revision from [`super::version_and_revision`] with
    /// the permissions of the dictionary.
    fn get_version_revision(algorithm: Algorithm) -> (u32, u32) {
        super::version_and_revision(algorithm, -1)
    }

    /// Derive the object-specific encryption key.
    ///
    /// PDF Spec: Algorithm 1 - Encryption key derivation for individual objects
    ///
    /// For R=2-4, the object key is derived by appending the object number
    /// and generation number to the base key, then hashing.
    #[cfg_attr(not(legacy_crypto), allow(unused_variables))]
    fn derive_object_key(&self, obj_num: u32, gen_num: u16) -> crate::Result<Vec<u8>> {
        let (_, revision) = Self::get_version_revision(self.algorithm);

        // For AES-256 (R=5/6), use the encryption key directly
        if revision >= 5 {
            return Ok(self.encryption_key.clone());
        }

        // R<=4 (RC4 or AES-128): derive per-object key via MD5 (Algorithm 1).
        // Without the legacy algorithms a handler from `from_key` gets here.
        #[cfg(not(legacy_crypto))]
        {
            Err(crate::Error::InvalidPdf(format!(
                "encrypting with {:?} needs MD5 key derivation (PDF Standard Security \
                 R≤4), which this build does not have (`legacy-crypto` off or `fips` \
                 on); use Algorithm::Aes256",
                self.algorithm
            )))
        }

        #[cfg(legacy_crypto)]
        {
            use md5::{Digest, Md5};

            // Phase C note: this per-object key (Algorithm 1) is
            // *intentionally* not re-routed through the governed
            // provider. It is always downstream of the document
            // encryption key, which is derived by the now-governed
            // `algorithms::compute_encryption_key`
            // (`EncryptionWriteHandler::new`) / `compute_owner_password_hash`
            // (EncryptDict build) — both call `md5_kdf_hasher()?`, so a
            // `strict`/`fips-strict` policy already fail-closes R≤4
            // *before* this code is reachable. Re-gating here would add
            // no governance (set-once policy, already permitted upstream)
            // while forcing a fallible-Result cascade through the PDF
            // object serializer (KISS / byte-stability — feature-230
            // §4.2's stated deferral reason).

            // Algorithm 1: Derive object-specific key
            let mut hasher = Md5::new();

            // Start with the encryption key
            hasher.update(&self.encryption_key);

            // Append object number (3 bytes, little-endian)
            hasher.update(&obj_num.to_le_bytes()[..3]);

            // Append generation number (2 bytes, little-endian)
            hasher.update(gen_num.to_le_bytes());

            // For AES, append the "sAlT" salt bytes
            if self.algorithm.is_aes() {
                hasher.update(b"sAlT");
            }

            let hash = hasher.finalize();

            // Key length is min(n + 5, 16) for RC4, min(n + 5, 16) for AES-128
            let key_length = (self.encryption_key.len() + 5).min(16);
            Ok(hash[..key_length].to_vec())
        }
    }

    /// Encrypt a string for a specific object.
    ///
    /// # Arguments
    /// * `data` - The plaintext string data
    /// * `obj_num` - The object number containing this string
    /// * `gen_num` - The generation number
    ///
    /// # Returns
    /// The encrypted data, or an error when it cannot be encrypted. A save
    /// asked to encrypt never writes plaintext under an `/Encrypt` dictionary.
    pub fn encrypt_string(
        &self,
        data: &[u8],
        obj_num: u32,
        gen_num: u16,
    ) -> crate::Result<Vec<u8>> {
        if self.algorithm == Algorithm::None {
            return Ok(data.to_vec());
        }

        let key = self.derive_object_key(obj_num, gen_num)?;
        self.encrypt_with_key(&key, data)
    }

    /// Encrypt a stream for a specific object.
    ///
    /// For AES encryption, a random 16-byte IV is prepended to the ciphertext.
    ///
    /// # Arguments
    /// * `data` - The plaintext stream data
    /// * `obj_num` - The object number containing this stream
    /// * `gen_num` - The generation number
    ///
    /// # Returns
    /// The encrypted data (with IV prepended for AES), or an error when it
    /// cannot be encrypted.
    pub fn encrypt_stream(
        &self,
        data: &[u8],
        obj_num: u32,
        gen_num: u16,
    ) -> crate::Result<Vec<u8>> {
        if self.algorithm == Algorithm::None {
            return Ok(data.to_vec());
        }

        let key = self.derive_object_key(obj_num, gen_num)?;
        self.encrypt_with_key(&key, data)
    }

    /// Encrypt data using the specified key.
    ///
    /// Every failure is an error. This used to log a failed IV draw, an AES
    /// error or an RC4 rejection and return the plaintext, and returned bytes,
    /// not a result, so the save above it wrote plaintext strings and streams
    /// under an `/Encrypt` dictionary claiming them encrypted, and succeeded.
    fn encrypt_with_key(&self, key: &[u8], data: &[u8]) -> crate::Result<Vec<u8>> {
        match self.algorithm {
            Algorithm::None => Ok(data.to_vec()),
            // `new` rejects RC4 up front under a non-legacy provider, so a
            // rejection here is unexpected; it is still an error, not plaintext.
            Algorithm::RC4_40 | Algorithm::Rc4_128 => rc4::rc4_crypt(key, data)
                .map_err(|e| crate::Error::Encode(format!("RC4 encryption failed: {e}"))),
            Algorithm::Aes128 => {
                let iv = Self::generate_iv()?;
                let ciphertext = aes::aes128_encrypt(key, &iv, data)
                    .map_err(|e| crate::Error::Encode(format!("AES-128 encryption failed: {e}")))?;
                let mut result = iv.to_vec();
                result.extend(ciphertext);
                Ok(result)
            },
            Algorithm::Aes256 => {
                let iv = Self::generate_iv()?;
                let ciphertext = aes::aes256_encrypt(key, &iv, data)
                    .map_err(|e| crate::Error::Encode(format!("AES-256 encryption failed: {e}")))?;
                let mut result = iv.to_vec();
                result.extend(ciphertext);
                Ok(result)
            },
        }
    }

    fn generate_iv() -> crate::Result<[u8; 16]> {
        let mut iv = [0u8; 16];
        crate::crypto::active()
            .random_bytes(&mut iv)
            .map_err(|e| crate::Error::InvalidPdf(format!("AES IV generation failed: {e}")))?;
        Ok(iv)
    }

    /// Get the encryption algorithm.
    pub fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    /// Check if metadata should be encrypted.
    pub fn encrypt_metadata(&self) -> bool {
        self.encrypt_metadata
    }

    /// Get the encryption key (for testing purposes).
    #[cfg(test)]
    pub fn encryption_key(&self) -> &[u8] {
        &self.encryption_key
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(legacy_crypto)]
    #[test]
    fn test_object_key_derivation_rc4() {
        let key = vec![0x01, 0x02, 0x03, 0x04, 0x05]; // 40-bit key
        let handler = EncryptionWriteHandler::from_key(key, Algorithm::RC4_40, true);

        let obj_key1 = handler.derive_object_key(1, 0).unwrap();
        let obj_key2 = handler.derive_object_key(2, 0).unwrap();
        let obj_key3 = handler.derive_object_key(1, 1).unwrap();

        // Different objects should have different keys
        assert_ne!(obj_key1, obj_key2);
        assert_ne!(obj_key1, obj_key3);

        // Key should be derived to correct length (n+5, max 16)
        assert_eq!(obj_key1.len(), 10); // 5 + 5 = 10
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_object_key_derivation_aes128() {
        let key = vec![0u8; 16]; // 128-bit key
        let handler = EncryptionWriteHandler::from_key(key, Algorithm::Aes128, true);

        let obj_key1 = handler.derive_object_key(1, 0).unwrap();
        let obj_key2 = handler.derive_object_key(2, 0).unwrap();

        // Different objects should have different keys
        assert_ne!(obj_key1, obj_key2);

        // Key should be 16 bytes (min(16+5, 16))
        assert_eq!(obj_key1.len(), 16);
    }

    #[test]
    fn test_object_key_derivation_aes256() {
        let key = vec![0u8; 32]; // 256-bit key
        let handler = EncryptionWriteHandler::from_key(key.clone(), Algorithm::Aes256, true);

        let obj_key = handler.derive_object_key(1, 0).unwrap();

        // For AES-256 (R>=5), the key should be unchanged
        assert_eq!(obj_key, key);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_rc4_encryption_roundtrip() {
        let key = vec![0x01, 0x02, 0x03, 0x04, 0x05];
        let handler = EncryptionWriteHandler::from_key(key, Algorithm::RC4_40, true);

        let plaintext = b"Hello, encrypted world!";
        let ciphertext = handler.encrypt_string(plaintext, 1, 0).unwrap();

        // RC4 is symmetric - encrypt again to decrypt
        let obj_key = handler.derive_object_key(1, 0).unwrap();
        let decrypted = rc4::rc4_crypt(&obj_key, &ciphertext).unwrap();

        assert_eq!(&decrypted, plaintext);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_aes_encryption() {
        let key = vec![0u8; 16];
        let handler = EncryptionWriteHandler::from_key(key, Algorithm::Aes128, true);

        let plaintext = b"Hello, AES encrypted world!";
        let ciphertext = handler.encrypt_stream(plaintext, 1, 0).unwrap();

        // Ciphertext should have IV prepended (16 bytes) + encrypted data
        assert!(ciphertext.len() >= 16);

        // First 16 bytes are the IV
        let iv = &ciphertext[..16];
        let encrypted = &ciphertext[16..];

        // Decrypt to verify
        let obj_key = handler.derive_object_key(1, 0).unwrap();
        let decrypted = aes::aes128_decrypt(&obj_key, iv, encrypted).unwrap();

        assert_eq!(&decrypted, plaintext);
    }
}
