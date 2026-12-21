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
    let from_user = authenticate_user_password(b"user", &u, &o, -4, b"id", 6, 32, true, Some(&ue));
    assert_eq!(from_user.as_deref(), Some(key.as_slice()));
    let from_owner =
        authenticate_owner_password(b"owner", &u, &o, -4, b"id", 6, 32, true, Some(&oe))
            .expect("auth");
    assert_eq!(from_owner.as_deref(), Some(key.as_slice()));
    assert!(
        authenticate_user_password(b"owner", &u, &o, -4, b"id", 6, 32, true, Some(&ue)).is_none()
    );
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

    let result =
        authenticate_owner_password(b"wrong", &user_key, &owner_key, -1, b"", 5, 32, true, None)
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
fn r5_owner_material(password: &[u8], u_value: &[u8], file_key: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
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
    let ue6 = super::super::aes::aes256_encrypt_no_padding(&intermediate6[..32], &iv, &file_key)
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
