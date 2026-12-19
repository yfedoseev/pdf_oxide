//! RSA-PSS with SHA-1 is not verified by the active crypto provider, and the
//! refusal is not a failed verification: a signer using it is reported unknown
//! (the CMS verifier maps every error but a failed check to unknown), never
//! tampered.

use pdf_oxide::crypto::{active, Error, HashAlgorithm, RsaPublicKey};

#[test]
fn test_sha1_rsa_pss_is_refused_not_failed() {
    let pubkey = RsaPublicKey {
        modulus_be: &[0xFF; 256],
        exponent_be: &[0x01, 0x00, 0x01],
    };
    let result =
        active()
            .verifier()
            .verify_rsa_pss(&pubkey, HashAlgorithm::Sha1, b"message", &[0u8; 256]);
    match result {
        Err(Error::Verification(_)) => panic!("SHA-1 RSA-PSS must be refused, not judged"),
        Err(_) => {},
        Ok(()) => panic!("SHA-1 RSA-PSS must not verify"),
    }
}
