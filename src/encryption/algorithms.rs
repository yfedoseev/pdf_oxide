//! PDF encryption algorithms.
//!
//! This module implements the cryptographic algorithms specified in the PDF specification
//! for key derivation and password validation.
//!
//! PDF Spec: Section 7.6.3 - Standard Security Handler
//! PDF 2.0 Spec (ISO 32000-2:2020): Section 7.6.4.3.3 - Algorithm 8-11 for R>=5

use sha2::{Digest, Sha256, Sha384, Sha512};

/// Padding string used in PDF encryption (32 bytes).
///
/// PDF Spec: Algorithm 2, step 1
const PADDING: &[u8; 32] = b"\x28\xBF\x4E\x5E\x4E\x75\x8A\x41\
                              \x64\x00\x4E\x56\xFF\xFA\x01\x08\
                              \x2E\x2E\x00\xB6\xD0\x68\x3E\x80\
                              \x2F\x0C\xA9\xFE\x64\x53\x69\x7A";

/// Compute the encryption key from a password (Algorithm 2).
///
/// PDF Spec: Section 7.6.3.3 - Algorithm 2: Computing an encryption key
///
/// # Arguments
///
/// * `password` - User or owner password (up to 32 bytes)
/// * `owner_key` - 32-byte owner password hash from encryption dictionary
/// * `permissions` - User access permissions (P field)
/// * `file_id` - First element of file identifier array
/// * `revision` - Encryption revision number (R field)
/// * `key_length` - Key length in bytes
/// * `encrypt_metadata` - Whether to encrypt metadata
///
/// # Returns
///
/// The derived encryption key
#[cfg_attr(not(legacy_crypto), allow(unused_variables))]
pub fn compute_encryption_key(
    password: &[u8],
    owner_key: &[u8],
    permissions: i32,
    file_id: &[u8],
    revision: u32,
    key_length: usize,
    encrypt_metadata: bool,
) -> crate::Result<Vec<u8>> {
    // For R>=5, the encryption key is randomly generated, not derived from password
    // PDF 2.0 Spec: Algorithm 8 generates a random 32-byte file encryption key
    if revision >= 5 {
        return generate_random_encryption_key(key_length);
    }

    // R<=4 requires MD5 key derivation; needs the legacy-crypto feature.
    #[cfg(not(legacy_crypto))]
    return Err(crate::Error::InvalidPdf(
        "pdf_oxide built without the legacy algorithms (`legacy-crypto` off or `fips` on): PDF Standard Security R≤4 (MD5 key derivation) is not supported".to_string()
    ));

    #[cfg(legacy_crypto)]
    {
        // Phase C: route the primitive through the governed
        // provider (byte-identical under the default `compat` policy).
        let mut hasher = super::md5_kdf_hasher()?;

        // Step a: Pad or truncate password to 32 bytes
        let mut padded_password = [0u8; 32];
        let pass_len = password.len().min(32);
        padded_password[..pass_len].copy_from_slice(&password[..pass_len]);
        if pass_len < 32 {
            padded_password[pass_len..].copy_from_slice(&PADDING[..(32 - pass_len)]);
        }

        // Step b: Pass the password to MD5
        hasher.update(&padded_password);

        // Step c: Pass the owner password hash
        hasher.update(owner_key);

        // Step d: Pass permissions as 32-bit little-endian
        hasher.update(&permissions.to_le_bytes());

        // Step e: Pass the file identifier
        hasher.update(file_id);

        // Step f: For R >= 4, if EncryptMetadata is false, pass 0xFFFFFFFF
        if revision >= 4 && !encrypt_metadata {
            hasher.update(&[0xFF, 0xFF, 0xFF, 0xFF]);
        }

        // Step g: Finish MD5 hash
        let mut hash = hasher.finalize();

        // Step h: For R >= 3, do 50 additional MD5 iterations on first key_length bytes
        if revision >= 3 {
            for _ in 0..50 {
                let mut h = super::md5_kdf_hasher()?;
                h.update(&hash[..key_length.min(16)]);
                hash = h.finalize();
            }
        }

        // Step i: Return first key_length bytes (max 16 for MD5)
        Ok(hash[..key_length.min(16)].to_vec())
    }
}

/// Generate a random encryption key for R>=5.
///
/// PDF 2.0 Spec: For AES-256, the file encryption key is randomly
/// generated (ISO 32000-2 §7.6.4.4). Routes through the active
/// [`crate::crypto::CryptoProvider`]'s `random_bytes` so the FIPS
/// provider can supply OS RNG via `aws_lc_rs::rand::SystemRandom`
/// instead of the previous `SHA-256(uuid_v4 || uuid_v4 ||
/// timestamp_ns)` cascade — the latter is not cryptographically
/// suitable as a key generator and is rejected by FIPS auditors.
/// An earlier report.
fn generate_random_encryption_key(key_length: usize) -> crate::Result<Vec<u8>> {
    generate_random_bytes(key_length)
}

/// Pad or truncate a password to 32 bytes using the standard padding.
///
/// PDF Spec: Algorithm 2, step 1
#[allow(dead_code)]
pub fn pad_password(password: &[u8]) -> Vec<u8> {
    let mut padded = Vec::with_capacity(32);
    let pass_len = password.len().min(32);
    padded.extend_from_slice(&password[..pass_len]);
    if pass_len < 32 {
        padded.extend_from_slice(&PADDING[..(32 - pass_len)]);
    }
    padded
}

/// Authenticate the user password (Algorithm 4/5 for R<=4, Algorithm 11 for R>=5).
///
/// PDF Spec: Section 7.6.3.4 - Algorithm 4/5: User password authentication
/// PDF 2.0 Spec: Algorithm 11 - Authenticating user password for R>=5
///
/// Returns the encryption key if authentication succeeds.
#[cfg_attr(not(legacy_crypto), allow(unused_variables))]
pub fn authenticate_user_password(
    password: &[u8],
    user_key: &[u8],
    owner_key: &[u8],
    permissions: i32,
    file_id: &[u8],
    revision: u32,
    key_length: usize,
    encrypt_metadata: bool,
    user_encryption: Option<&[u8]>,
) -> Option<Vec<u8>> {
    // R>=5 uses SHA-256 based verification (Algorithm 11 for R5, Algorithm 2.A for R6)
    if revision >= 5 {
        return authenticate_user_password_r5_r6(password, user_key, revision, user_encryption);
    }

    #[cfg(not(legacy_crypto))]
    {
        None
    }

    #[cfg(legacy_crypto)]
    {
        // Compute encryption key from password
        let key = compute_encryption_key(
            password,
            owner_key,
            permissions,
            file_id,
            revision,
            key_length,
            encrypt_metadata,
        )
        .ok()?;

        // Compute expected user key
        let expected_user_key = if revision >= 3 {
            compute_user_key_r3(&key, file_id).ok()?
        } else {
            compute_user_key_r2(&key).ok()?
        };

        // Compare first 16 bytes (constant-time comparison)
        if user_key.len() < 16 || expected_user_key.len() < 16 {
            return None;
        }
        let matches = constant_time_compare(&user_key[..16], &expected_user_key[..16]);

        if matches {
            Some(key)
        } else {
            None
        }
    }
}

/// Verify a user password for R>=5 and return the **file encryption key**.
///
/// Two independent computations, and conflating them was an earlier report:
///
/// 1. **Verification** hashes the password with `validation_salt` and compares
///    against `U[0..32]`. R5 uses SHA-256 directly; R6 uses Algorithm 2.B.
/// 2. **Key recovery** hashes the password with `key_salt` to get an
///    *intermediate* key — again SHA-256 for R5, Algorithm 2.B for R6 — and
///    then AES-256-CBC-decrypts `/UE` with it (no padding, zero IV) to recover
///    the file encryption key.
///
/// Step 2's unwrap is common to both revisions. The R5 arm used to skip it and
/// return the intermediate, which is why an R5 file authenticated and then
/// decrypted every stream to noise while its R6 twin was fine.
///
/// **Citation.** `docs/spec/pdf.md` is ISO 32000-1:2008, whose Table 21
/// (`pdf.md:4810`) defines `/R` 2, 3 and 4 only. Revisions 5 and 6 and the
/// `/UE` / `/OE` key-wrapping entries come from Adobe Extension Level 3 /
/// ISO 32000-2:2020 §7.6.4.3, which is **not vendored in this repository**, so
/// no sentence is quoted here — per CONTRIBUTING §7, a clause this repo cannot
/// read is not quoted. What justifies the change without it is the code's own
/// asymmetry: the R6 arm already contains every line of the unwrap, the two
/// revisions differ only in the intermediate-key derivation, and R5's
/// verification half is performed correctly and separately.
fn authenticate_user_password_r5_r6(
    password: &[u8],
    user_key: &[u8],
    revision: u32,
    user_encryption: Option<&[u8]>,
) -> Option<Vec<u8>> {
    if user_key.len() < 48 {
        return None;
    }

    let password = saslprep_password(password);
    let password = truncate_password_utf8(&password);

    let validation_salt = &user_key[32..40];
    let key_salt = &user_key[40..48];

    // Compute verification hash
    let hash = if revision >= 6 {
        // R6: Algorithm 2.B (ISO 32000-2:2020 S7.6.4.3.4)
        algorithm_2b(&password, validation_salt, &[])
    } else {
        // R5: Simple SHA-256(password || validation_salt)
        let mut hasher = Sha256::new();
        hasher.update(&password);
        hasher.update(validation_salt);
        hasher.finalize().to_vec()
    };

    if !constant_time_compare(&hash[..32], &user_key[..32]) {
        return None;
    }

    // The revision decides how the **intermediate** key is derived. It does
    // not decide whether the key is unwrapped — both revisions unwrap.
    //
    // The R5 arm used to return the intermediate hash as if it were the file
    // encryption key, so `authenticate()` succeeded (verification uses
    // `validation_salt` against `U[0..32]`, a separate computation this
    // function still performs correctly above) and then every stream was
    // decrypted with the wrong key. The failure was silent: `extract_text`
    // returned "" and looked to a caller like a document with no text layer.
    //
    // The old shape is what let the omission read as deliberate — the revision
    // test also decided whether to unwrap at all. Sharing the unwrap makes the
    // difference between the revisions exactly one call, which is what it is.
    let intermediate_key = if revision >= 6 {
        // R6: Algorithm 2.B.
        algorithm_2b(&password, key_salt, &[])
    } else {
        // R5: SHA-256(password || key_salt).
        let mut hasher = Sha256::new();
        hasher.update(&password);
        hasher.update(key_salt);
        hasher.finalize().to_vec()
    };

    // Unwrap /UE to recover the file encryption key: AES-256-CBC, no padding,
    // zero IV.
    //
    // A file with no `/UE` now fails authentication instead of yielding the
    // intermediate key. That entry is required for R5 and R6, so such a file is
    // malformed; refusing it is strictly more honest than handing a caller a
    // key that decrypts every stream to noise.
    let ue = user_encryption?;
    if ue.len() < 32 {
        return None;
    }
    let iv = [0u8; 16];
    super::aes::aes256_decrypt_no_padding(&intermediate_key[..32], &iv, &ue[..32]).ok()
}

/// Apply SASLprep (RFC 4013) normalization to a password.
///
/// PDF 2.0 Spec requires SASLprep for Unicode passwords in R>=5.
/// Falls back to raw bytes if the input is not valid UTF-8 or normalization fails.
fn saslprep_password(password: &[u8]) -> Vec<u8> {
    let Ok(password_str) = std::str::from_utf8(password) else {
        return password.to_vec();
    };
    match super::saslprep::saslprep(password_str) {
        Some(normalized) => normalized.into_bytes(),
        None => password.to_vec(),
    }
}

/// ISO 32000-2:2020 Algorithm 2.B — Computing a hash (revision 6).
///
/// This iterative hash algorithm uses SHA-256, SHA-384, and SHA-512 combined
/// with AES-128-CBC encryption. It replaces simple SHA-256 hashing used in R5.
///
/// # Arguments
/// * `password` - The preprocessed password (SASLprep'd and truncated)
/// * `salt` - 8-byte salt (validation_salt or key_salt)
/// * `user_key` - Additional data: empty for user auth, U[0..48] for owner auth
fn algorithm_2b(password: &[u8], salt: &[u8], user_key: &[u8]) -> Vec<u8> {
    // Step 1: Initial hash = SHA-256(password || salt || user_key)
    let mut hasher = Sha256::new();
    hasher.update(password);
    hasher.update(salt);
    hasher.update(user_key);
    let mut k = hasher.finalize().to_vec(); // 32 bytes

    let mut round: usize = 0;
    loop {
        // Step a: Build K1 = (password || K || user_key) repeated 64 times
        let k1_unit_len = password.len() + k.len() + user_key.len();
        let mut k1 = Vec::with_capacity(k1_unit_len * 64);
        for _ in 0..64 {
            k1.extend_from_slice(password);
            k1.extend_from_slice(&k);
            k1.extend_from_slice(user_key);
        }

        // Pad K1 to multiple of 16 for AES-CBC
        let remainder = k1.len() % 16;
        if remainder != 0 {
            k1.extend(std::iter::repeat_n(0u8, 16 - remainder));
        }

        // Step b: E = AES-128-CBC-encrypt(key=K[0..16], iv=K[16..32], data=K1)
        let aes_key = &k[..16];
        let aes_iv = &k[16..32];
        let e = match super::aes::aes128_encrypt_no_padding(aes_key, aes_iv, &k1) {
            Ok(encrypted) => encrypted,
            Err(_) => return k, // Fallback on error
        };

        // Step c: Determine next hash algorithm.
        // Sum of first 16 bytes of E, mod 3
        let sum: u32 = e.iter().take(16).map(|&b| b as u32).sum();
        let remainder = sum % 3;

        // Step d: Hash E with selected algorithm
        k = match remainder {
            0 => {
                let mut h = Sha256::new();
                h.update(&e);
                h.finalize().to_vec()
            },
            1 => {
                let mut h = Sha384::new();
                h.update(&e);
                h.finalize().to_vec()
            },
            _ => {
                let mut h = Sha512::new();
                h.update(&e);
                h.finalize().to_vec()
            },
        };

        // Step e: per ISO 32000-2:2020 Algorithm 2.B step f, the round
        // counter increments before the termination check. Stop once at
        // least 64 rounds have run AND the last byte of E is ≤ round - 32.
        round += 1;
        let last_byte = *e.last().unwrap_or(&0) as usize;
        if round >= 64 && last_byte <= round.saturating_sub(32) {
            break;
        }
    }

    // Return first 32 bytes
    k.truncate(32);
    k
}

/// Compute the user password hash for R=2 (Algorithm 4).
///
/// PDF Spec: Section 7.6.3.4 - Algorithm 4
#[cfg(legacy_crypto)]
fn compute_user_key_r2(key: &[u8]) -> crate::Result<Vec<u8>> {
    // Encrypt padding string with key
    super::rc4::rc4_crypt(key, PADDING)
}

/// Compute the user password hash for R>=3 (Algorithm 5).
///
/// PDF Spec: Section 7.6.3.4 - Algorithm 5
#[cfg(legacy_crypto)]
fn compute_user_key_r3(key: &[u8], file_id: &[u8]) -> crate::Result<Vec<u8>> {
    // Step a: Create MD5 hash of padding + file ID (Phase C:
    // governed provider; byte-identical under the default policy).
    let mut hasher = super::md5_kdf_hasher()?;
    hasher.update(PADDING);
    hasher.update(file_id);
    let mut hash = hasher.finalize();

    // Step b: Encrypt the hash 20 times with modified keys
    for i in 0..20 {
        let mut modified_key = key.to_vec();
        for byte in &mut modified_key {
            *byte ^= i as u8;
        }
        hash = super::rc4::rc4_crypt(&modified_key, &hash)?;
    }

    // Step c: Append 16 arbitrary bytes (we use zeros)
    hash.extend_from_slice(&[0u8; 16]);
    Ok(hash)
}

/// Compute the owner password hash (Algorithm 3, R<=4).
///
/// PDF Spec: Section 7.6.3.3 - Algorithm 3: Computing the O value (R<=4)
///
/// This generates the /O value for the encryption dictionary.
///
/// # Arguments
///
/// * `owner_password` - Owner password (if empty, uses user_password)
/// * `user_password` - User password
/// * `revision` - Encryption revision (R value: 2, 3, 4, 5, or 6)
/// * `key_length` - Key length in bytes (5 for 40-bit, 16 for 128-bit, 32 for 256-bit)
///
/// # Returns
///
/// 32-byte owner password hash for /O entry. An error for R>=5, whose /O is
/// made by `compute_o_and_oe`.
#[cfg_attr(not(legacy_crypto), allow(unused_variables))]
pub fn compute_owner_password_hash(
    owner_password: &[u8],
    user_password: &[u8],
    revision: u32,
    key_length: usize,
) -> crate::Result<Vec<u8>> {
    // R>=5 has no stand-alone /O: it is 48 bytes bound to the 48-byte /U and
    // wraps the file key into /OE, so it cannot be computed from these inputs.
    if revision >= 5 {
        return Err(crate::Error::InvalidPdf(format!(
            "R={revision} has no stand-alone /O value: use compute_u_and_ue then \
             compute_o_and_oe, which bind /O to /U and wrap the file key into /OE"
        )));
    }

    #[cfg(not(legacy_crypto))]
    return Err(crate::Error::InvalidPdf(
        "pdf_oxide built without the legacy algorithms (`legacy-crypto` off or `fips` on): PDF Standard Security R≤4 (MD5+RC4) is not supported".to_string()
    ));

    // Algorithm 3 for R<=4
    #[cfg(legacy_crypto)]
    {
        // Step a: Use owner password, or user password if owner is empty
        let password = if owner_password.is_empty() {
            user_password
        } else {
            owner_password
        };

        // Step b: Pad the password to 32 bytes
        let padded_password = pad_password(password);

        // Step c: Initialize MD5 and pass the padded password (an earlier report
        // Phase C: governed provider; byte-identical default policy).
        let mut hasher = super::md5_kdf_hasher()?;
        hasher.update(&padded_password);
        let mut hash = hasher.finalize();

        // The 50 extra rounds hash the first `key_length` bytes of the previous
        // output, as Algorithm 2 words it. Algorithm 3's text passes the whole
        // output, and the two differ for keys shorter than 16 bytes. An
        // independent producer (R3 with 40-, 80- and 96-bit keys) writes /O with the truncating reading, so this is the
        // one that interoperates; a regression test pins its values.
        // Step d: For R >= 3, do 50 additional MD5 iterations
        if revision >= 3 {
            for _ in 0..50 {
                let mut h = super::md5_kdf_hasher()?;
                h.update(&hash[..key_length.min(16)]);
                hash = h.finalize();
            }
        }

        // Step e: Use first key_length bytes as RC4 key (max 16)
        let rc4_key_len = key_length.min(16);
        let rc4_key = &hash[..rc4_key_len];

        // Step f: Pad the user password
        let padded_user = pad_password(user_password);

        // Step g: RC4 encrypt the padded user password
        let mut result = super::rc4::rc4_crypt(rc4_key, &padded_user)?;

        // Step h: For R >= 3, do 19 more RC4 encryptions with XOR'd keys
        if revision >= 3 {
            for i in 1..=19 {
                let mut modified_key = rc4_key.to_vec();
                for byte in &mut modified_key {
                    *byte ^= i as u8;
                }
                result = super::rc4::rc4_crypt(&modified_key, &result)?;
            }
        }

        Ok(result)
    }
}

/// Compute the user password hash for the encryption dictionary (Algorithm 4/5).
///
/// PDF Spec: Section 7.6.3.4 - Algorithm 4 (R=2) and Algorithm 5 (R>=3)
///
/// This generates the /U value for the encryption dictionary.
///
/// # Arguments
///
/// * `encryption_key` - The computed encryption key from Algorithm 2
/// * `file_id` - First element of file identifier array (only used for R>=3)
/// * `revision` - Encryption revision (R value)
///
/// # Returns
///
/// 32-byte user password hash for /U entry. An error for R>=5, whose /U is
/// made by `compute_u_and_ue`.
#[cfg_attr(not(legacy_crypto), allow(unused_variables))]
pub fn compute_user_password_hash(
    encryption_key: &[u8],
    file_id: &[u8],
    revision: u32,
) -> crate::Result<Vec<u8>> {
    // R>=5 /U is a hash of the password and two random salts, and /UE wraps
    // the file key: it cannot be computed from an encryption key.
    if revision >= 5 {
        return Err(crate::Error::InvalidPdf(format!(
            "R={revision} has no stand-alone /U value: use compute_u_and_ue, which hashes \
             the password with its salts and wraps the file key into /UE"
        )));
    }
    #[cfg(not(legacy_crypto))]
    return Err(crate::Error::InvalidPdf(
        "pdf_oxide built without the legacy algorithms (`legacy-crypto` off or `fips` on): PDF Standard Security R≤4 (MD5+RC4) is not supported".to_string()
    ));
    #[cfg(legacy_crypto)]
    if revision >= 3 {
        compute_user_key_r3(encryption_key, file_id)
    } else {
        compute_user_key_r2(encryption_key)
    }
}

/// PDF 2.0 Algorithm 8: compute U, UE, and the random file encryption key for R>=5.
///
/// Returns `(U, UE, file_encryption_key)` where:
/// - `U` is 48 bytes: hash(password, validation_salt) || validation_salt || key_salt
/// - `UE` is 32 bytes: AES256-CBC(key=hash(password, key_salt), IV=0, data=file_key)
/// - `file_encryption_key` is the 32-byte random key used to encrypt streams
pub fn compute_u_and_ue(
    user_password: &[u8],
    key_length: usize,
    revision: u32,
) -> crate::Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let file_key = generate_random_encryption_key(key_length)?;
    let validation_salt = generate_random_bytes(8)?;
    let key_salt = generate_random_bytes(8)?;

    let password = saslprep_password(user_password);
    let password = truncate_password_utf8(&password);

    let hash = if revision >= 6 {
        algorithm_2b(&password, &validation_salt, &[])
    } else {
        let mut h = Sha256::new();
        h.update(&password);
        h.update(&validation_salt);
        h.finalize().to_vec()
    };

    let mut u = hash;
    u.extend_from_slice(&validation_salt);
    u.extend_from_slice(&key_salt);

    let intermediate_key = if revision >= 6 {
        algorithm_2b(&password, &key_salt, &[])
    } else {
        let mut h = Sha256::new();
        h.update(&password);
        h.update(&key_salt);
        h.finalize().to_vec()
    };

    // PDF 2.0 spec (ISO 32000-2 Algorithm 8) mandates a zero IV for AES-256-CBC key wrapping.
    // Security comes from the random file_key and key_salt, not the IV.
    let iv: [u8; 16] = std::array::from_fn(|_| 0);
    let ue = super::aes::aes256_encrypt_no_padding(&intermediate_key[..32], &iv, &file_key)
        .map_err(|e| crate::Error::InvalidPdf(format!("cannot wrap the file key into /UE: {e}")))?;

    Ok((u, ue, file_key))
}

/// PDF 2.0 Algorithm 9: compute O and OE for R>=5.
///
/// Returns `(O, OE)` where:
/// - `O` is 48 bytes: hash(owner_password, validation_salt, U) || validation_salt || key_salt
/// - `OE` is 32 bytes: AES256-CBC(key=hash(owner_password, key_salt, U), IV=0, data=file_key)
pub fn compute_o_and_oe(
    owner_password: &[u8],
    _user_password: &[u8],
    file_key: &[u8],
    u: &[u8],
    revision: u32,
) -> crate::Result<(Vec<u8>, Vec<u8>)> {
    let validation_salt = generate_random_bytes(8)?;
    let key_salt = generate_random_bytes(8)?;

    let password = saslprep_password(owner_password);
    let password = truncate_password_utf8(&password);
    let u48 = &u[..u.len().min(48)];

    let hash = if revision >= 6 {
        algorithm_2b(&password, &validation_salt, u48)
    } else {
        let mut h = Sha256::new();
        h.update(&password);
        h.update(&validation_salt);
        h.update(u48);
        h.finalize().to_vec()
    };

    let mut o = hash;
    o.extend_from_slice(&validation_salt);
    o.extend_from_slice(&key_salt);

    let intermediate_key = if revision >= 6 {
        algorithm_2b(&password, &key_salt, u48)
    } else {
        let mut h = Sha256::new();
        h.update(&password);
        h.update(&key_salt);
        h.update(u48);
        h.finalize().to_vec()
    };

    // PDF 2.0 spec (ISO 32000-2 Algorithm 9) mandates a zero IV for AES-256-CBC key wrapping.
    // Security comes from the random file_key and key_salt, not the IV.
    let iv: [u8; 16] = std::array::from_fn(|_| 0);
    let oe = super::aes::aes256_encrypt_no_padding(&intermediate_key[..32], &iv, file_key)
        .map_err(|e| crate::Error::InvalidPdf(format!("cannot wrap the file key into /OE: {e}")))?;

    Ok((o, oe))
}

/// Generate cryptographically strong random bytes from the active
/// [`crypto::CryptoProvider`]. Both shipped providers source this
/// from the OS entropy pool — `getrandom::fill()` for the default
/// `RustCryptoProvider` and `aws_lc_rs::rand::SystemRandom` for the
/// FIPS provider. An earlier report.
///
/// Returns [`crate::Error::InvalidPdf`] if the OS RNG fails. Modern
/// Linux (`getrandom(2)` since 3.17) and BSDs / macOS / Windows all
/// guarantee `getrandom`-equivalent never blocks once the entropy
/// pool is initialized, so this should be unreachable in practice —
/// but propagating the error keeps `pdf_oxide` from crashing the
/// host process if it ever fires.
///
/// [`crypto::CryptoProvider`]: crate::crypto::CryptoProvider
fn generate_random_bytes(len: usize) -> crate::Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    crate::crypto::active()
        .random_bytes(&mut buf)
        .map_err(|e| {
            crate::Error::InvalidPdf(format!(
                "OS RNG failure from CryptoProvider '{}': {}",
                crate::crypto::active().name(),
                e
            ))
        })?;
    Ok(buf)
}

/// Truncate password to 127 bytes for UTF-8 (R>=5 requirement).
///
/// PDF 2.0 Spec: For R>=5, passwords are UTF-8 encoded and
/// limited to 127 bytes.
fn truncate_password_utf8(password: &[u8]) -> Vec<u8> {
    let mut result = password.to_vec();
    if result.len() > 127 {
        // Find UTF-8 boundary for truncation
        let mut end = 127;
        while end > 0 && (result[end] & 0xC0) == 0x80 {
            end -= 1;
        }
        result.truncate(end);
    }
    result
}

/// Authenticate the owner password (Algorithm 7 for R≤4, Algorithm 12 for R≥5).
///
/// PDF Spec: Section 7.6.3.4 - Algorithm 7: Owner password authentication
/// PDF 2.0 Spec: Algorithm 12 - Authenticating owner password for R>=5
///
/// Returns the encryption key if authentication succeeds.
#[cfg_attr(not(legacy_crypto), allow(unused_variables))]
pub fn authenticate_owner_password(
    owner_password: &[u8],
    user_key: &[u8],
    owner_key: &[u8],
    permissions: i32,
    file_id: &[u8],
    revision: u32,
    key_length: usize,
    encrypt_metadata: bool,
    owner_encryption: Option<&[u8]>,
) -> crate::Result<Option<Vec<u8>>> {
    if revision >= 5 {
        return Ok(authenticate_owner_password_r5_r6(
            owner_password,
            owner_key,
            user_key,
            revision,
            owner_encryption,
        ));
    }

    #[cfg(not(legacy_crypto))]
    return Ok(None);

    // Algorithm 7: Authenticate owner password for R≤4
    #[cfg(legacy_crypto)]
    {
        // Steps a-d: Compute RC4 key from owner password (same as Algorithm 3 steps a-d)
        if owner_password.is_empty() {
            return Ok(None);
        }
        let padded_password = pad_password(owner_password);

        // Phase C: governed provider; byte-identical default policy.
        let mut hasher = super::md5_kdf_hasher()?;
        hasher.update(&padded_password);
        let mut hash = hasher.finalize();

        // The 50 extra rounds hash the first `key_length` bytes of the previous
        // output, as Algorithm 2 words it. Algorithm 3's text passes the whole
        // output, and the two differ for keys shorter than 16 bytes. An
        // independent producer (R3 with 40-, 80- and 96-bit keys) writes /O with the truncating reading, so this is the
        // one that interoperates; a regression test pins its values.
        if revision >= 3 {
            for _ in 0..50 {
                let mut h = super::md5_kdf_hasher()?;
                h.update(&hash[..key_length.min(16)]);
                hash = h.finalize();
            }
        }

        let rc4_key_len = key_length.min(16);
        let rc4_key = &hash[..rc4_key_len];

        // Step e: Decrypt the /O value to recover the padded user password
        let user_password_padded = if revision == 2 {
            // R=2: Single RC4 decryption
            super::rc4::rc4_crypt(rc4_key, owner_key)?
        } else {
            // R≥3: 20 RC4 decryptions with XOR'd keys (19 down to 0)
            let mut result = owner_key.to_vec();
            for i in (0..=19).rev() {
                let mut modified_key = rc4_key.to_vec();
                for byte in &mut modified_key {
                    *byte ^= i as u8;
                }
                result = super::rc4::rc4_crypt(&modified_key, &result)?;
            }
            result
        };

        // Step f: Use recovered user password to authenticate via Algorithm 6
        return Ok(authenticate_user_password(
            &user_password_padded,
            user_key,
            owner_key,
            permissions,
            file_id,
            revision,
            key_length,
            encrypt_metadata,
            None, // R<=4 path, no UE needed
        ));
    }
}

/// Verify owner password for R>=5 (PDF 2.0 Algorithm 12 for R5, Algorithm 2.A for R6).
///
/// R5: Simple SHA-256 hash comparison.
/// R6: Uses Algorithm 2.B (iterative hash with SHA-256/384/512 and AES-CBC).
fn authenticate_owner_password_r5_r6(
    password: &[u8],
    owner_key: &[u8],
    user_key: &[u8],
    revision: u32,
    owner_encryption: Option<&[u8]>,
) -> Option<Vec<u8>> {
    if owner_key.len() < 48 || user_key.len() < 48 {
        return None;
    }

    let password = saslprep_password(password);
    let password = truncate_password_utf8(&password);

    let owner_validation_salt = &owner_key[32..40];
    let owner_key_salt = &owner_key[40..48];
    let u_value = &user_key[..48];

    // Compute verification hash
    let hash = if revision >= 6 {
        // R6: Algorithm 2.B with U[0..48] as additional data
        algorithm_2b(&password, owner_validation_salt, u_value)
    } else {
        // R5: SHA-256(password || owner_validation_salt || U[0..48])
        let mut hasher = Sha256::new();
        hasher.update(&password);
        hasher.update(owner_validation_salt);
        hasher.update(u_value);
        hasher.finalize().to_vec()
    };

    if !constant_time_compare(&hash[..32], &owner_key[..32]) {
        return None;
    }

    // The owner arm had the identical shape and the identical defect.
    // See the user routine above for why the unwrap is shared rather than
    // sitting inside the revision test.
    let intermediate_key = if revision >= 6 {
        // R6: Algorithm 2.B with U[0..48] as additional data.
        algorithm_2b(&password, owner_key_salt, u_value)
    } else {
        // R5: SHA-256(password || owner_key_salt || U[0..48]).
        let mut hasher = Sha256::new();
        hasher.update(&password);
        hasher.update(owner_key_salt);
        hasher.update(u_value);
        hasher.finalize().to_vec()
    };

    let oe = owner_encryption?;
    if oe.len() < 32 {
        return None;
    }
    let iv = [0u8; 16];
    super::aes::aes256_decrypt_no_padding(&intermediate_key[..32], &iv, &oe[..32]).ok()
}

/// Constant-time comparison to prevent timing attacks.
///
/// Returns true if the slices are equal.
fn constant_time_compare(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }

    let mut result = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        result |= x ^ y;
    }

    result == 0
}

/// Does an R6 document's `/Perms` agree with its `/P`?
///
/// ISO 32000-2 §7.6.4.4.12, Algorithm 13: `/Perms` is 16 bytes encrypted with
/// AES-256 in ECB mode under the file key. Decrypted, bytes 0–3 are `/P` in
/// little-endian order, byte 8 is `T` or `F` for `/EncryptMetadata`, and bytes
/// 9–11 are `adb`. A single block in CBC with a zero IV is ECB. `None` when
/// the entry or key is not the shape the algorithm reads.
pub(crate) fn perms_are_consistent(
    file_key: &[u8],
    perms: &[u8],
    p: i32,
    encrypt_metadata: bool,
) -> Option<bool> {
    if file_key.len() != 32 || perms.len() < 16 {
        return None;
    }
    let block =
        crate::encryption::aes::aes256_decrypt_no_padding(file_key, &[0u8; 16], &perms[..16])
            .ok()?;
    let flag = if encrypt_metadata { b'T' } else { b'F' };
    Some(&block[9..12] == b"adb" && block[..4] == p.to_le_bytes() && block[8] == flag)
}

/// The `/Perms` entry of an R>=5 encryption dictionary (ISO 32000-2
/// Algorithm 10): one 16-byte block holding `/P` as four little-endian bytes,
/// `FF FF FF FF`, `T` or `F` for `/EncryptMetadata`, the marker `adb` and four
/// random bytes, encrypted with AES-256 in ECB mode (no padding) under the
/// file encryption key. A single block in CBC with a zero IV is ECB. This is
/// the inverse of [`perms_are_consistent`].
pub(crate) fn compute_perms(
    file_key: &[u8],
    p: i32,
    encrypt_metadata: bool,
) -> crate::Result<Vec<u8>> {
    if file_key.len() != 32 {
        return Err(crate::Error::InvalidPdf(format!(
            "/Perms needs a 32-byte file encryption key, got {} bytes",
            file_key.len()
        )));
    }
    let mut block = [0u8; 16];
    block[..4].copy_from_slice(&p.to_le_bytes());
    block[4..8].copy_from_slice(&[0xFF; 4]);
    block[8] = if encrypt_metadata { b'T' } else { b'F' };
    block[9..12].copy_from_slice(b"adb");
    block[12..].copy_from_slice(&generate_random_bytes(4)?);
    super::aes::aes256_encrypt_no_padding(file_key, &[0u8; 16], &block)
        .map_err(|e| crate::Error::InvalidPdf(format!("cannot encrypt /Perms: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A computed `/Perms` is one block that the reader's check accepts for
    /// the `/P` and `/EncryptMetadata` it was made from, and rejects for any
    /// other.
    #[test]
    fn test_computed_perms_is_accepted_for_its_own_p_and_metadata_flag() {
        let key = [9u8; 32];
        let p: i32 = -3904;
        for encrypt_metadata in [true, false] {
            let perms = compute_perms(&key, p, encrypt_metadata).expect("perms");
            assert_eq!(perms.len(), 16);
            assert_eq!(perms_are_consistent(&key, &perms, p, encrypt_metadata), Some(true));
            assert_eq!(perms_are_consistent(&key, &perms, p ^ 0x10, encrypt_metadata), Some(false));
            assert_eq!(perms_are_consistent(&key, &perms, p, !encrypt_metadata), Some(false));
            assert_eq!(perms_are_consistent(&[8u8; 32], &perms, p, encrypt_metadata), Some(false));
        }
        assert!(compute_perms(&[0u8; 16], p, true).is_err(), "a short key is refused");
    }

    /// ISO 32000-2 Algorithm 13: /Perms decrypted under the file key holds
    /// /P little-endian, the EncryptMetadata flag and the marker `adb`; a
    /// /Perms that disagrees with /P is reported, not trusted either way.
    #[test]
    fn test_perms_are_checked_against_p() {
        let key = [7u8; 32];
        let p: i32 = -3904;
        let mut block = [0u8; 16];
        block[..4].copy_from_slice(&p.to_le_bytes());
        block[4..8].copy_from_slice(&[0xFF; 4]);
        block[8] = b'T';
        block[9..12].copy_from_slice(b"adb");
        let perms = crate::encryption::aes::aes256_encrypt_no_padding(&key, &[0u8; 16], &block)
            .expect("encrypt");
        assert_eq!(perms_are_consistent(&key, &perms, p, true), Some(true));
        assert_eq!(perms_are_consistent(&key, &perms, p ^ 0x10, true), Some(false), "/P changed");
        assert_eq!(perms_are_consistent(&key, &perms, p, false), Some(false), "metadata flag");
        let mut garbled = block;
        garbled[9] = b'x';
        let garbled = crate::encryption::aes::aes256_encrypt_no_padding(&key, &[0u8; 16], &garbled)
            .expect("encrypt");
        assert_eq!(perms_are_consistent(&key, &garbled, p, true), Some(false), "no marker");
        assert_eq!(perms_are_consistent(&key, &perms[..8], p, true), None, "short");
    }

    /// R>=5 values are made by `compute_u_and_ue` / `compute_o_and_oe`; the
    /// R<=4 entry points refuse them instead of returning a value no reader
    /// would accept.
    #[test]
    fn test_stand_alone_hashes_refuse_revisions_five_and_six() {
        for revision in [5, 6] {
            assert!(compute_owner_password_hash(b"o", b"u", revision, 32).is_err());
            assert!(compute_user_password_hash(&[0u8; 32], b"id", revision).is_err());
        }
    }

    /// The values the library's own R6 functions make are accepted by the
    /// authenticators, which is the check a stand-alone value must also pass.
    #[test]
    fn test_r6_user_and_owner_entries_authenticate() {
        let (u, ue, key) = compute_u_and_ue(b"user", 32, 6).expect("u");
        let (o, oe) = compute_o_and_oe(b"owner", b"user", &key, &u, 6).expect("o");
        let from_user =
            authenticate_user_password(b"user", &u, &o, -4, b"id", 6, 32, true, Some(&ue));
        assert_eq!(from_user.as_deref(), Some(key.as_slice()));
        let from_owner =
            authenticate_owner_password(b"owner", &u, &o, -4, b"id", 6, 32, true, Some(&oe))
                .expect("auth");
        assert_eq!(from_owner.as_deref(), Some(key.as_slice()));
        assert!(authenticate_user_password(b"owner", &u, &o, -4, b"id", 6, 32, true, Some(&ue))
            .is_none());
    }

    /// A key the AES wrap cannot encrypt is an error, not an empty /UE or /OE
    /// in a dictionary that then authenticates nothing.
    #[test]
    fn test_a_failed_key_wrap_is_an_error_not_an_empty_entry() {
        // A 5-byte file key is not a whole number of AES blocks.
        assert!(compute_u_and_ue(b"user", 5, 6).is_err());
        let (u, _, _) = compute_u_and_ue(b"user", 32, 6).expect("u");
        assert!(compute_o_and_oe(b"owner", b"user", &[1u8; 5], &u, 6).is_err());
    }

    #[test]
    fn test_pad_password() {
        let password = b"test";
        let padded = pad_password(password);
        assert_eq!(padded.len(), 32);
        assert_eq!(&padded[..4], b"test");
        assert_eq!(&padded[4..], &PADDING[..28]);
    }

    #[test]
    fn test_pad_password_long() {
        let password = b"this is a very long password that exceeds 32 bytes";
        let padded = pad_password(password);
        assert_eq!(padded.len(), 32);
        assert_eq!(&padded[..], &password[..32]);
    }

    #[test]
    fn test_pad_password_exact() {
        let password = &[0u8; 32];
        let padded = pad_password(password);
        assert_eq!(padded.len(), 32);
        assert_eq!(&padded[..], password);
    }

    #[test]
    fn test_constant_time_compare_equal() {
        let a = b"test1234test1234";
        let b = b"test1234test1234";
        assert!(constant_time_compare(a, b));
    }

    #[test]
    fn test_constant_time_compare_not_equal() {
        let a = b"test1234test1234";
        let b = b"test1234test1235";
        assert!(!constant_time_compare(a, b));
    }

    #[test]
    fn test_constant_time_compare_different_length() {
        let a = b"test";
        let b = b"testing";
        assert!(!constant_time_compare(a, b));
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_compute_encryption_key() {
        let password = b"user";
        let owner_key = &[0u8; 32];
        let permissions = -1;
        let file_id = b"test_file_id";
        let revision = 2;
        let key_length = 5;

        let key = compute_encryption_key(
            password,
            owner_key,
            permissions,
            file_id,
            revision,
            key_length,
            true,
        )
        .unwrap();

        assert_eq!(key.len(), key_length);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_owner_password_hash_r2() {
        let owner = b"owner";
        let user = b"user";
        let revision = 2;
        let key_length = 5; // 40-bit

        let owner_hash = compute_owner_password_hash(owner, user, revision, key_length).unwrap();

        // Should produce 32-byte hash
        assert_eq!(owner_hash.len(), 32);

        // Verify the hash can decrypt back to the user password
        // For R=2, decrypt with same RC4 key should give padded user password
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_owner_password_hash_r3() {
        let owner = b"owner";
        let user = b"user";
        let revision = 3;
        let key_length = 16; // 128-bit

        let owner_hash = compute_owner_password_hash(owner, user, revision, key_length).unwrap();

        // Should produce 32-byte hash
        assert_eq!(owner_hash.len(), 32);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_owner_password_hash_empty_owner() {
        // When owner password is empty, user password should be used
        let user = b"user";
        let revision = 3;
        let key_length = 16;

        let hash1 = compute_owner_password_hash(b"", user, revision, key_length).unwrap();
        let hash2 = compute_owner_password_hash(user, user, revision, key_length).unwrap();

        // Both should produce the same result since empty owner uses user password
        assert_eq!(hash1, hash2);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_user_password_hash_r2() {
        let key = [0u8; 5]; // 40-bit key
        let file_id = b"test_file_id";
        let revision = 2;

        let user_hash = compute_user_password_hash(&key, file_id, revision).unwrap();

        // R=2 always produces 32-byte result
        assert_eq!(user_hash.len(), 32);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_user_password_hash_r3() {
        let key = [0u8; 16]; // 128-bit key
        let file_id = b"test_file_id";
        let revision = 3;

        let user_hash = compute_user_password_hash(&key, file_id, revision).unwrap();

        // R>=3 produces 32-byte result (16 hash + 16 arbitrary)
        assert_eq!(user_hash.len(), 32);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_encryption_roundtrip_r2() {
        // Test that we can create owner/user hashes and authenticate
        let owner_pass = b"owner123";
        let user_pass = b"user123";
        let file_id = b"test_file_id_123";
        let permissions = -1i32;
        let revision = 2;
        let key_length = 5;

        // Step 1: Compute owner hash (O value)
        let owner_hash =
            compute_owner_password_hash(owner_pass, user_pass, revision, key_length).unwrap();

        // Step 2: Compute encryption key from user password
        let encryption_key = compute_encryption_key(
            user_pass,
            &owner_hash,
            permissions,
            file_id,
            revision,
            key_length,
            true,
        )
        .unwrap();

        // Step 3: Compute user hash (U value)
        let user_hash = compute_user_password_hash(&encryption_key, file_id, revision).unwrap();

        // Step 4: Verify authentication works
        let auth_result = authenticate_user_password(
            user_pass,
            &user_hash,
            &owner_hash,
            permissions,
            file_id,
            revision,
            key_length,
            true,
            None,
        );

        assert!(auth_result.is_some());
        assert_eq!(auth_result.unwrap(), encryption_key);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_encryption_roundtrip_r3() {
        // Test with R=3 (128-bit encryption)
        let owner_pass = b"owner456";
        let user_pass = b"user456";
        let file_id = b"test_file_id_456";
        let permissions = -1i32;
        let revision = 3;
        let key_length = 16;

        let owner_hash =
            compute_owner_password_hash(owner_pass, user_pass, revision, key_length).unwrap();
        let encryption_key = compute_encryption_key(
            user_pass,
            &owner_hash,
            permissions,
            file_id,
            revision,
            key_length,
            true,
        )
        .unwrap();
        let user_hash = compute_user_password_hash(&encryption_key, file_id, revision).unwrap();

        let auth_result = authenticate_user_password(
            user_pass,
            &user_hash,
            &owner_hash,
            permissions,
            file_id,
            revision,
            key_length,
            true,
            None,
        );

        assert!(auth_result.is_some());
        assert_eq!(auth_result.unwrap(), encryption_key);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_authenticate_user_password_short_user_key() {
        // /U value shorter than 16 bytes should return None, not panic
        let short_user_key = vec![0u8; 10];
        let owner_key = vec![0u8; 32];
        let result = authenticate_user_password(
            b"",
            &short_user_key,
            &owner_key,
            -1,
            b"file_id",
            2,
            5,
            true,
            None,
        );
        assert!(result.is_none());
    }

    #[test]
    fn test_saslprep_ascii_passthrough() {
        // Plain ASCII should pass through unchanged
        let password = b"hello123";
        let result = saslprep_password(password);
        assert_eq!(result, b"hello123");
    }

    #[test]
    fn test_saslprep_unicode_normalization() {
        // NFKC normalization: fullwidth 'A' (U+FF21) should map to 'A' (U+0041)
        let password = "\u{FF21}".as_bytes();
        let result = saslprep_password(password);
        assert_eq!(result, b"A");
    }

    #[test]
    fn test_authenticate_user_r5_correct_password() {
        // Manually build a 48-byte U value for password "test", plus the /UE
        // that wraps the file encryption key under it.
        //
        // **This test asserted the defect.** It passed `None` for `/UE` and
        // then checked that the returned key was `SHA-256("test" || key_salt)`
        // — in its own words, "Verify the returned key is SHA-256(...)". That
        // is the *intermediate* key, which is what an earlier report is about: the R5 arm
        // returned it instead of unwrapping `/UE`, so authentication succeeded
        // and every stream then decrypted to noise.
        let password = b"test";
        let validation_salt = [0x01u8; 8];
        let key_salt = [0x02u8; 8];
        let file_key = [0x9Cu8; 32];

        // Compute expected hash: SHA-256("test" || validation_salt)
        let mut hasher = Sha256::new();
        hasher.update(password);
        hasher.update(validation_salt);
        let hash = hasher.finalize();

        // Build U = hash[0..32] || validation_salt || key_salt
        let mut user_key = hash.to_vec();
        user_key.extend_from_slice(&validation_salt);
        user_key.extend_from_slice(&key_salt);
        assert_eq!(user_key.len(), 48);

        // Build UE: the file key wrapped under SHA-256("test" || key_salt).
        let mut hasher = Sha256::new();
        hasher.update(password);
        hasher.update(key_salt);
        let intermediate = hasher.finalize().to_vec();
        let ue = super::super::aes::aes256_encrypt_no_padding(&intermediate, &[0u8; 16], &file_key)
            .expect("wrap the file key");

        let result = authenticate_user_password(
            password,
            &user_key,
            &[0u8; 48], // owner_key unused for R>=5
            -1,
            b"",
            5,
            32,
            true,
            Some(&ue),
        );
        assert!(result.is_some());

        // The returned key is the FILE key recovered from /UE — not the
        // intermediate hash used to unwrap it.
        assert_eq!(result.unwrap(), file_key.to_vec());
    }

    #[test]
    fn test_authenticate_user_r5_wrong_password() {
        let password = b"test";
        let validation_salt = [0x01u8; 8];
        let key_salt = [0x02u8; 8];

        let mut hasher = Sha256::new();
        hasher.update(password);
        hasher.update(validation_salt);
        let hash = hasher.finalize();

        let mut user_key = hash.to_vec();
        user_key.extend_from_slice(&validation_salt);
        user_key.extend_from_slice(&key_salt);

        let result =
            authenticate_user_password(b"wrong", &user_key, &[0u8; 48], -1, b"", 5, 32, true, None);
        assert!(result.is_none());
    }

    #[test]
    fn test_authenticate_user_r5_short_u_value() {
        // U value shorter than 48 bytes should return None
        let result = authenticate_user_password(
            b"test", &[0u8; 40], // too short
            &[0u8; 48], -1, b"", 5, 32, true, None,
        );
        assert!(result.is_none());
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_authenticate_owner_password_r2_roundtrip() {
        let owner_pass = b"owner123";
        let user_pass = b"user123";
        let file_id = b"test_file_id_123";
        let permissions = -1i32;
        let revision = 2;
        let key_length = 5;

        // Create encryption dict values
        let owner_hash =
            compute_owner_password_hash(owner_pass, user_pass, revision, key_length).unwrap();
        let encryption_key = compute_encryption_key(
            user_pass,
            &owner_hash,
            permissions,
            file_id,
            revision,
            key_length,
            true,
        )
        .unwrap();
        let user_hash = compute_user_password_hash(&encryption_key, file_id, revision).unwrap();

        // Owner password should authenticate
        let result = authenticate_owner_password(
            owner_pass,
            &user_hash,
            &owner_hash,
            permissions,
            file_id,
            revision,
            key_length,
            true,
            None,
        )
        .unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap(), encryption_key);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_authenticate_owner_password_r3_roundtrip() {
        let owner_pass = b"owner456";
        let user_pass = b"user456";
        let file_id = b"test_file_id_456";
        let permissions = -1i32;
        let revision = 3;
        let key_length = 16;

        let owner_hash =
            compute_owner_password_hash(owner_pass, user_pass, revision, key_length).unwrap();
        let encryption_key = compute_encryption_key(
            user_pass,
            &owner_hash,
            permissions,
            file_id,
            revision,
            key_length,
            true,
        )
        .unwrap();
        let user_hash = compute_user_password_hash(&encryption_key, file_id, revision).unwrap();

        let result = authenticate_owner_password(
            owner_pass,
            &user_hash,
            &owner_hash,
            permissions,
            file_id,
            revision,
            key_length,
            true,
            None,
        )
        .unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap(), encryption_key);
    }

    #[cfg(legacy_crypto)]
    #[test]
    fn test_authenticate_owner_password_wrong_password() {
        let owner_pass = b"owner123";
        let user_pass = b"user123";
        let file_id = b"test_file_id_123";
        let permissions = -1i32;
        let revision = 3;
        let key_length = 16;

        let owner_hash =
            compute_owner_password_hash(owner_pass, user_pass, revision, key_length).unwrap();
        let encryption_key = compute_encryption_key(
            user_pass,
            &owner_hash,
            permissions,
            file_id,
            revision,
            key_length,
            true,
        )
        .unwrap();
        let user_hash = compute_user_password_hash(&encryption_key, file_id, revision).unwrap();

        let result = authenticate_owner_password(
            b"wrong",
            &user_hash,
            &owner_hash,
            permissions,
            file_id,
            revision,
            key_length,
            true,
            None,
        )
        .unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_authenticate_owner_password_r5_roundtrip() {
        let password = b"ownerpass";
        let owner_validation_salt = [0x11u8; 8];
        let owner_key_salt = [0x22u8; 8];

        // Build a fake U value (48 bytes)
        let user_key = [0xAAu8; 48];

        // Compute expected O hash: SHA-256(password || owner_validation_salt || U[0..48])
        let mut hasher = Sha256::new();
        hasher.update(password.as_slice());
        hasher.update(owner_validation_salt);
        hasher.update(&user_key[..48]);
        let hash = hasher.finalize();

        // Build O = hash[0..32] || owner_validation_salt || owner_key_salt
        let mut owner_key = hash.to_vec();
        owner_key.extend_from_slice(&owner_validation_salt);
        owner_key.extend_from_slice(&owner_key_salt);

        // Build OE: the file key wrapped under
        // SHA-256(password || owner_key_salt || U[0..48]).
        //
        // **This test asserted the defect too**, in the same words as its user
        // twin: it passed `None` for `/OE` and checked the returned key was
        // that intermediate hash.
        let file_key = [0x9Cu8; 32];
        let mut hasher = Sha256::new();
        hasher.update(password.as_slice());
        hasher.update(owner_key_salt);
        hasher.update(&user_key[..48]);
        let intermediate = hasher.finalize().to_vec();
        let oe = super::super::aes::aes256_encrypt_no_padding(&intermediate, &[0u8; 16], &file_key)
            .expect("wrap the file key");

        let result = authenticate_owner_password(
            password,
            &user_key,
            &owner_key,
            -1,
            b"",
            5,
            32,
            true,
            Some(&oe),
        )
        .unwrap();
        assert!(result.is_some());

        // The returned key is the FILE key recovered from /OE.
        assert_eq!(result.unwrap(), file_key.to_vec());
    }

    #[test]
    fn test_authenticate_owner_password_r5_wrong_password() {
        let password = b"ownerpass";
        let owner_validation_salt = [0x11u8; 8];
        let owner_key_salt = [0x22u8; 8];
        let user_key = [0xAAu8; 48];

        let mut hasher = Sha256::new();
        hasher.update(password.as_slice());
        hasher.update(owner_validation_salt);
        hasher.update(&user_key[..48]);
        let hash = hasher.finalize();

        let mut owner_key = hash.to_vec();
        owner_key.extend_from_slice(&owner_validation_salt);
        owner_key.extend_from_slice(&owner_key_salt);

        let result = authenticate_owner_password(
            b"wrong", &user_key, &owner_key, -1, b"", 5, 32, true, None,
        )
        .unwrap();
        assert!(result.is_none());
    }

    // ====================================================================
    // AES-256 R5 authenticates, then decrypts every stream to noise
    // ====================================================================
    //
    // The R5 arms of both R>=5 password routines returned the *intermediate*
    // key — SHA-256(password || key_salt) — as if it were the file encryption
    // key, skipping the AES unwrap of `/UE` / `/OE` that the R6 arms perform.
    //
    // Verification is a separate computation against `validation_salt` and
    // `U[0..32]`, and R5 performed it correctly, so `authenticate()` returned
    // true and the wrong key was then handed to every stream. Silent: the page
    // came back empty rather than erroring, which looks to a caller like a
    // document with no text layer.
    //
    // **These are unit tests, not integration tests, and that is forced.** The
    // writer emits only R6 for AES-256 (`get_version_revision` maps
    // `Algorithm::Aes256` to `(5, 6)`), so the crate cannot produce an R5 file
    // to open; and `sha2` / `aes` are `[dependencies]`, not
    // `[dev-dependencies]`, so an integration test cannot build the key
    // material either. In-module is the only place where the fixture can be
    // constructed at all.

    /// The `/U` value and `/UE` for an R5 file with `password`, wrapping
    /// `file_key`.
    ///
    /// `/U` is `SHA-256(password || validation_salt) || validation_salt ||
    /// key_salt` (48 bytes), and `/UE` is `file_key` encrypted under
    /// `SHA-256(password || key_salt)` with AES-256-CBC, no padding, zero IV.
    /// Both are built here with the same primitives the reader uses, so a test
    /// failure is about the routine under test rather than about the fixture.
    fn r5_user_material(password: &[u8], file_key: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
        let validation_salt = [0x11u8; 8];
        let key_salt = [0x22u8; 8];

        let mut h = Sha256::new();
        h.update(password);
        h.update(validation_salt);
        let mut u = h.finalize().to_vec();
        u.extend_from_slice(&validation_salt);
        u.extend_from_slice(&key_salt);

        let mut h = Sha256::new();
        h.update(password);
        h.update(key_salt);
        let intermediate = h.finalize().to_vec();

        let iv = [0u8; 16];
        let ue = super::super::aes::aes256_encrypt_no_padding(&intermediate, &iv, file_key)
            .expect("wrap the file key");
        (u, ue)
    }

    /// The `/O` value and `/OE` for an R5 file, given the file's `/U`.
    fn r5_owner_material(
        password: &[u8],
        u_value: &[u8],
        file_key: &[u8; 32],
    ) -> (Vec<u8>, Vec<u8>) {
        let validation_salt = [0x33u8; 8];
        let key_salt = [0x44u8; 8];

        let mut h = Sha256::new();
        h.update(password);
        h.update(validation_salt);
        h.update(&u_value[..48]);
        let mut o = h.finalize().to_vec();
        o.extend_from_slice(&validation_salt);
        o.extend_from_slice(&key_salt);

        let mut h = Sha256::new();
        h.update(password);
        h.update(key_salt);
        h.update(&u_value[..48]);
        let intermediate = h.finalize().to_vec();

        let iv = [0u8; 16];
        let oe = super::super::aes::aes256_encrypt_no_padding(&intermediate, &iv, file_key)
            .expect("wrap the file key");
        (o, oe)
    }

    #[test]
    fn test_r5_user_password_unwraps_ue_to_the_file_key() {
        let file_key = [0x5Au8; 32];
        let (u, ue) = r5_user_material(b"", &file_key);

        let got = authenticate_user_password_r5_r6(b"", &u, 5, Some(&ue))
            .expect("an empty user password must authenticate");
        assert_eq!(
            &got[..32],
            &file_key[..],
            "R5 returned SHA-256(password || key_salt) — the *intermediate* key \
             — instead of unwrapping /UE, so every stream decrypted to noise \
             while authentication succeeded"
        );
    }

    #[test]
    fn test_r5_owner_password_unwraps_oe_to_the_file_key() {
        // The twin defect in the owner routine, which had the identical shape.
        let file_key = [0x5Au8; 32];
        let (u, _ue) = r5_user_material(b"", &file_key);
        let (o, oe) = r5_owner_material(b"ownerpw", &u, &file_key);

        let got = authenticate_owner_password_r5_r6(b"ownerpw", &o, &u, 5, Some(&oe))
            .expect("the owner password must authenticate");
        assert_eq!(&got[..32], &file_key[..], "");
    }

    #[test]
    fn test_r5_and_r6_recover_the_same_file_key() {
        // The differential, and the reporter's comparison in the form this
        // level can state it: the two revisions wrap the same file key by
        // different derivations, and both must give it back. It encodes no
        // expected key bytes — only that the two agree.
        let file_key = [0x77u8; 32];

        let (u5, ue5) = r5_user_material(b"", &file_key);
        let from_r5 =
            authenticate_user_password_r5_r6(b"", &u5, 5, Some(&ue5)).expect("R5 authenticates");

        // R6 material, same file key, Algorithm 2.B derivations.
        let validation_salt = [0x11u8; 8];
        let key_salt = [0x22u8; 8];
        let mut u6 = algorithm_2b(b"", &validation_salt, &[])[..32].to_vec();
        u6.extend_from_slice(&validation_salt);
        u6.extend_from_slice(&key_salt);
        let intermediate6 = algorithm_2b(b"", &key_salt, &[]);
        let iv = [0u8; 16];
        let ue6 =
            super::super::aes::aes256_encrypt_no_padding(&intermediate6[..32], &iv, &file_key)
                .expect("wrap");
        let from_r6 =
            authenticate_user_password_r5_r6(b"", &u6, 6, Some(&ue6)).expect("R6 authenticates");

        assert_eq!(
            from_r5, from_r6,
            "R5 and R6 wrap the same file key and must recover it identically; \
             R5 was returning its intermediate hash"
        );
    }

    #[test]
    fn test_r5_rejects_a_wrong_user_password() {
        // **The control that matters most.** Sharing the unwrap must not
        // weaken verification — a fix that unwrapped before checking the hash
        // would hand out a key for any password.
        let file_key = [0x5Au8; 32];
        let (u, ue) = r5_user_material(b"correct horse", &file_key);
        assert!(
            authenticate_user_password_r5_r6(b"wrong password", &u, 5, Some(&ue)).is_none(),
            "a wrong password must not authenticate"
        );
    }

    #[test]
    fn test_r5_rejects_a_wrong_owner_password() {
        let file_key = [0x5Au8; 32];
        let (u, _ue) = r5_user_material(b"", &file_key);
        let (o, oe) = r5_owner_material(b"ownerpw", &u, &file_key);
        assert!(
            authenticate_owner_password_r5_r6(b"notit", &o, &u, 5, Some(&oe)).is_none(),
            "a wrong owner password must not authenticate"
        );
    }

    #[test]
    fn test_r5_without_ue_does_not_authenticate() {
        // A behaviour change worth pinning. `/UE` is required for R5 and R6, so
        // a file without it is malformed. It used to yield the intermediate
        // key — a key that decrypts every stream to noise — and now fails.
        // Refusing to open is strictly more honest than opening wrongly.
        let file_key = [0x5Au8; 32];
        let (u, _ue) = r5_user_material(b"", &file_key);
        assert!(
            authenticate_user_password_r5_r6(b"", &u, 5, None).is_none(),
            "an R5 file with no /UE has no wrapped key to recover"
        );
    }
}
