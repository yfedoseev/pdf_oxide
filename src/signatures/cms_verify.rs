//! CMS signer verification (RFC 5652) — cryptographic path behind
//! `Signature.verify()` / `Signature.verifyDetached()` on every
//! binding.
//!
//! Two entry points, layered:
//!
//! - [`verify_signer`] runs the **signer-attributes crypto check**
//!   (RFC 5652 §5.4): it confirms that the signer held the private key
//!   matching the certificate embedded in the blob and signed the
//!   `signed_attrs` bundle. This proves authenticity of the attributes
//!   but *does not* prove that those attributes describe the document
//!   the caller has in hand.
//!
//! - [`verify_signer_detached`] layers the content-integrity check on
//!   top: it hashes the caller's detached content with the digest OID
//!   named in the CMS, then confirms that hash matches the signed
//!   `messageDigest` attribute (RFC 5652 §11.2). A detached PDF
//!   signature is only fully valid when both checks succeed; callers
//!   should prefer this entry point whenever they have the raw PDF
//!   byte-range available.
//!
//! Supported: RSA-PKCS#1 v1.5 and RSA-PSS (SHA-256 / SHA-384 / SHA-512); ECDSA with
//! P-256 and P-384 with SHA-256, SHA-384 or SHA-512. Other ECDSA curves
//! return `VerificationStatus::Unknown`.

use super::crypto::{
    hash_with_oid, is_rsa_pkcs1v15_sig_oid, OID_ECDSA_SHA256, OID_ECDSA_SHA384, OID_ECDSA_SHA512,
    OID_EC_PUBLIC_KEY, OID_P256, OID_P384, OID_RSASSA_PSS, OID_RSA_ENCRYPTION,
};
use crate::crypto::{self, EcCurve, HashAlgorithm};
use crate::error::{Error, Result};
use cms::cert::x509::Certificate;
use cms::cert::CertificateChoices;
use cms::content_info::ContentInfo;
use cms::signed_data::{SignedData, SignerIdentifier, SignerInfo};
use der::asn1::OctetString;
use der::oid::db::rfc5912::{ID_SHA_1, ID_SHA_256, ID_SHA_384, ID_SHA_512};
use der::oid::ObjectIdentifier;
use der::{Any, Decode, Encode};
use rsa::pkcs8::DecodePublicKey;
use rsa::traits::PublicKeyParts;
use rsa::PublicKey as RsaPublicKey;

/// Map a digest OID to the [`HashAlgorithm`] enum used by the
/// [`crypto::CryptoProvider`] trait. Returns `None` for OIDs the
/// trait doesn't model (RIPEMD-160 etc.).
fn digest_oid_to_hash(oid: ObjectIdentifier) -> Option<HashAlgorithm> {
    if oid == ID_SHA_256 {
        Some(HashAlgorithm::Sha256)
    } else if oid == ID_SHA_384 {
        Some(HashAlgorithm::Sha384)
    } else if oid == ID_SHA_512 {
        Some(HashAlgorithm::Sha512)
    } else if oid == ID_SHA_1 {
        Some(HashAlgorithm::Sha1)
    } else {
        None
    }
}

/// Project a parsed `rsa::PublicKey` into the
/// [`crypto::RsaPublicKey`] wire shape (modulus + exponent BE bytes)
/// the trait expects. Lets the trait stay independent of any single
/// crypto crate's key type.
fn project_rsa_public_key(key: &RsaPublicKey) -> (Vec<u8>, Vec<u8>) {
    // rsa 0.10 carries the modulus/exponent as crypto-bigint `BoxedUint`
    // rather than num-bigint. `to_be_bytes` pads out to the type's full
    // precision; the trimmed form is the minimal big-endian encoding the
    // old `to_bytes_be` produced and the wire shape expects.
    (
        key.n().to_be_bytes_trimmed_vartime().into_vec(),
        key.e().to_be_bytes_trimmed_vartime().into_vec(),
    )
}

/// Outcome of a `verify_signer*` call.
///
/// Marked `#[must_use]` because silently dropping the verdict would
/// hide both `Invalid` (tampering / wrong key) and `Unknown` (algo
/// not supported yet) — either of which callers need to react to.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignerVerify {
    /// Every check we ran succeeded:
    /// - The signature over `signed_attrs` (RSA PKCS#1 v1.5, RSA-PSS or
    ///   ECDSA) matches the signer cert's public key.
    /// - For [`verify_signer_detached`], additionally the `messageDigest`
    ///   signed attribute equals the hash of the caller's content.
    ///
    /// For the plain [`verify_signer`] entry point this means only the
    /// attribute bundle is authentic; callers relying on this must
    /// still compare `messageDigest` against their document byte-range
    /// hash themselves.
    Valid,
    /// CMS parsed, but a crypto check failed — tampering, wrong key,
    /// or wrong content. For [`verify_signer_detached`] this includes
    /// the "signer crypto is fine but messageDigest doesn't match the
    /// caller's content" case, which is the interesting one for PDFs
    /// (document bytes were altered after signing).
    Invalid,
    /// CMS parses and is structurally plausible but we cannot run the
    /// crypto check: an unrecognised digest OID, SHA-1 with RSA-PSS, RSA-PSS with a
    /// salt length other than the digest's or a different mask hash, an
    /// ECDSA curve other than P-256 or P-384, a key that does not belong
    /// to the signature algorithm, no signer certificate, missing
    /// `signed_attrs`, or a missing `messageDigest` attribute when one was
    /// required. Callers should treat this as "unverified".
    Unknown,
}

// id-messageDigest (RFC 5652 §11.2) — the signed attribute that
// carries hash(content). Local to this module because no other
// consumer looks at signed attributes by OID.
const OID_MESSAGE_DIGEST: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.4");

/// The certificate the SignerInfo's `sid` names (RFC 5652 §5.3).
///
/// `certificates` is a SET — DER encodes it sorted, not signer-first — so the
/// first entry is whatever encodes smallest: an intermediate, a TSA
/// certificate, anything. The `sid` is the only thing that names the signer,
/// by issuer and serial number or by the subject key identifier extension
/// (RFC 5280 §4.2.1.2). Where nothing matches, a set of exactly one
/// certificate is taken, since it cannot be mistaken for another; otherwise
/// there is no answer.
pub(crate) fn find_signer_certificate<'a>(
    sd: &'a SignedData,
    signer: &SignerInfo,
) -> Option<&'a Certificate> {
    use cms::cert::x509::ext::pkix::SubjectKeyIdentifier;
    let certs: Vec<&Certificate> = sd
        .certificates
        .as_ref()?
        .0
        .iter()
        .filter_map(|choice| match choice {
            CertificateChoices::Certificate(cert) => Some(cert),
            _ => None,
        })
        .collect();
    let named = certs.iter().copied().find(|cert| match &signer.sid {
        SignerIdentifier::IssuerAndSerialNumber(isn) => {
            *cert.tbs_certificate().issuer() == isn.issuer
                && *cert.tbs_certificate().serial_number() == isn.serial_number
        },
        SignerIdentifier::SubjectKeyIdentifier(ski) => cert
            .tbs_certificate()
            .get_extension::<SubjectKeyIdentifier>()
            .ok()
            .flatten()
            .is_some_and(|(_, own)| own == *ski),
    });
    match (named, certs.as_slice()) {
        (Some(cert), _) => Some(cert),
        (None, [only]) => Some(only),
        (None, _) => None,
    }
}

fn parse_signed_data(contents: &[u8]) -> Result<SignedData> {
    // The slot's zero fill and any BER forms go first.
    let contents = super::ber::normalize_contents(contents)?;
    let ci = ContentInfo::from_der(&contents).map_err(|e| {
        Error::InvalidPdf(format!("signature /Contents is not valid CMS ContentInfo: {e}"))
    })?;
    let sd_bytes = ci
        .content
        .to_der()
        .map_err(|e| Error::InvalidPdf(format!("failed to re-encode ContentInfo content: {e}")))?;
    SignedData::from_der(&sd_bytes)
        .map_err(|e| Error::InvalidPdf(format!("CMS content is not valid SignedData: {e}")))
}

/// `id-mgf1` (RFC 4055 §2.1.1): the mask generation function of RSASSA-PSS.
const OID_MGF1: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.8");

/// Split one DER element off the front of `bytes`: its tag, its content and
/// what follows it.
fn der_element(bytes: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let (&tag, rest) = bytes.split_first()?;
    let (&first, rest) = rest.split_first()?;
    let (len, rest) = if first < 0x80 {
        (usize::from(first), rest)
    } else {
        let count = usize::from(first & 0x7f);
        if count == 0 || count > 4 || rest.len() < count {
            return None;
        }
        let len = rest[..count]
            .iter()
            .fold(0usize, |acc, &b| (acc << 8) | usize::from(b));
        (len, &rest[count..])
    };
    (rest.len() >= len).then(|| (tag, &rest[..len], &rest[len..]))
}

/// The object identifier at the start of the content of an
/// `AlgorithmIdentifier`, and the content after it.
fn algorithm_identifier(content: &[u8]) -> Option<(ObjectIdentifier, &[u8])> {
    let (tag, oid, rest) = der_element(content)?;
    (tag == 0x06).then_some(())?;
    Some((ObjectIdentifier::from_bytes(oid).ok()?, rest))
}

/// The parameters of an RSASSA-PSS signature algorithm (RFC 4055 §3.1): the
/// signature's hash, the hash the MGF1 mask generator uses, and the salt
/// length in bytes. An absent field takes the RFC's default (SHA-1, MGF1 with
/// SHA-1, 20 bytes).
struct PssParams {
    hash: ObjectIdentifier,
    mgf_hash: ObjectIdentifier,
    salt_len: usize,
}

fn parse_pss_params(params: &Any) -> Option<PssParams> {
    let mut out = PssParams {
        hash: ID_SHA_1,
        mgf_hash: ID_SHA_1,
        salt_len: 20,
    };
    let mut rest = params.value();
    while !rest.is_empty() {
        let (tag, content, after) = der_element(rest)?;
        rest = after;
        match tag {
            // [0] hashAlgorithm: an AlgorithmIdentifier.
            0xA0 => {
                let (seq, inner, _) = der_element(content)?;
                (seq == 0x30).then_some(())?;
                out.hash = algorithm_identifier(inner)?.0;
            },
            // [1] maskGenAlgorithm: id-mgf1 with the hash's AlgorithmIdentifier.
            0xA1 => {
                let (seq, inner, _) = der_element(content)?;
                (seq == 0x30).then_some(())?;
                let (mgf, hash_param) = algorithm_identifier(inner)?;
                (mgf == OID_MGF1).then_some(())?;
                let (seq, hash_alg, _) = der_element(hash_param)?;
                (seq == 0x30).then_some(())?;
                out.mgf_hash = algorithm_identifier(hash_alg)?.0;
            },
            // [2] saltLength: an INTEGER.
            0xA2 => {
                let (int, bytes, _) = der_element(content)?;
                (int == 0x02 && bytes.len() <= 4).then_some(())?;
                out.salt_len = bytes
                    .iter()
                    .fold(0usize, |acc, &b| (acc << 8) | usize::from(b));
            },
            // [3] trailerField: always 1 (0xBC) in practice; not read.
            _ => {},
        }
    }
    Some(out)
}

/// The length in bytes of `hash`'s output.
fn digest_len(hash: HashAlgorithm) -> Option<usize> {
    match hash {
        HashAlgorithm::Sha1 => Some(20),
        HashAlgorithm::Sha256 => Some(32),
        HashAlgorithm::Sha384 => Some(48),
        HashAlgorithm::Sha512 => Some(64),
        _ => None,
    }
}

/// Whether the RSASSA-PSS parameters of a signature algorithm are the ones the
/// providers check: the signature's hash is the SignerInfo's digest, the MGF1
/// mask uses the same hash, and the salt is as long as the digest. Absent or
/// unparseable parameters are not (absent ones mean SHA-1, RFC 4055 §3.1).
fn pss_parameters_are_the_checked_ones(
    params: Option<&Any>,
    digest_oid: ObjectIdentifier,
    hash: HashAlgorithm,
) -> bool {
    params.and_then(parse_pss_params).is_some_and(|p| {
        p.hash == digest_oid && p.mgf_hash == digest_oid && digest_len(hash) == Some(p.salt_len)
    })
}

/// RSA-PSS verification — routes through the active
/// [`crypto::CryptoProvider`] so a FIPS-validated provider can take
/// over without touching this code path. Hash dispatch comes from
/// the digest OID embedded in the CMS SignerInfo. Unsupported
/// algorithms (e.g. SHA-1 RSA-PSS — see digest 0.10/0.11 trait-bound
/// note) return [`SignerVerify::Unknown`].
fn verify_rsa_pss(
    pub_key: RsaPublicKey,
    digest_oid: ObjectIdentifier,
    signed_attrs: &[u8],
    sig_bytes: &[u8],
) -> SignerVerify {
    let Some(hash) = digest_oid_to_hash(digest_oid) else {
        return SignerVerify::Unknown;
    };
    let (n, e) = project_rsa_public_key(&pub_key);
    let pubkey = crypto::RsaPublicKey {
        modulus_be: &n,
        exponent_be: &e,
    };
    match crypto::active()
        .verifier()
        .verify_rsa_pss(&pubkey, hash, signed_attrs, sig_bytes)
    {
        Ok(()) => SignerVerify::Valid,
        Err(crypto::Error::Verification(_)) => SignerVerify::Invalid,
        Err(_) => SignerVerify::Unknown,
    }
}

/// ECDSA over `curve`, hashing the signed attributes with `hash` (the digest
/// the signature algorithm names; the key's curve does not fix it). Routes
/// through the active provider. A pairing the provider cannot do is
/// [`SignerVerify::Unknown`], never a pass.
fn verify_ecdsa_pairing(
    curve: EcCurve,
    hash: HashAlgorithm,
    pub_key_bits: &[u8],
    signed_attrs: &[u8],
    sig_bytes: &[u8],
) -> SignerVerify {
    match crypto::active().verifier().verify_ecdsa_with_hash(
        curve,
        hash,
        pub_key_bits,
        signed_attrs,
        sig_bytes,
    ) {
        Ok(()) => SignerVerify::Valid,
        Err(crypto::Error::Verification(_)) => SignerVerify::Invalid,
        Err(_) => SignerVerify::Unknown,
    }
}

/// Run the signer-attributes crypto check (RSA PKCS#1 v1.5, RSA-PSS or
/// ECDSA, as the signature algorithm names). Returns
/// the outcome plus the `SignerInfo`'s digest OID if the call reached
/// the attribute-hashing stage — callers that layer a `messageDigest`
/// check on top need the same digest OID to hash their content.
fn run_signer_crypto(sd: &SignedData) -> Result<(SignerVerify, Option<ObjectIdentifier>)> {
    let signer = sd
        .signer_infos
        .0
        .iter()
        .next()
        .ok_or_else(|| Error::InvalidPdf("SignedData has no SignerInfo".into()))?;

    // signed_attrs must be present — PDF /Contents blobs are detached
    // signatures and signing the detached content directly is disallowed
    // by RFC 5652 when attributes are absent for non-Data content types.
    let Some(signed_attrs) = signer.signed_attrs.as_ref() else {
        return Ok((SignerVerify::Unknown, None));
    };

    let digest_oid = signer.digest_alg.oid;
    // Guard: reject digest OIDs we cannot map to a HashAlgorithm so
    // callers get Unknown instead of a provider-level error for unknown
    // algorithms (same behaviour as before the refactor).
    let Some(hash_algo) = digest_oid_to_hash(digest_oid) else {
        return Ok((SignerVerify::Unknown, Some(digest_oid)));
    };

    // Encode the signed attributes once; every verifier receives the raw
    // message bytes (not a pre-computed digest) so providers that hash
    // internally (aws-lc-rs 1.x) can use their message-level APIs.
    let signed_attrs_bytes = signed_attrs
        .to_der()
        .map_err(|e| Error::InvalidPdf(format!("failed to re-encode signed_attrs: {e}")))?;

    let sig_alg_oid = signer.signature_algorithm.oid;
    let sig_bytes = signer.signature.as_bytes();

    // ── ECDSA (P-256 / P-384) ───────────────────────────────────────────────
    if sig_alg_oid == OID_ECDSA_SHA256
        || sig_alg_oid == OID_ECDSA_SHA384
        || sig_alg_oid == OID_ECDSA_SHA512
    {
        let Some(cert) = find_signer_certificate(sd, signer) else {
            return Ok((SignerVerify::Unknown, Some(digest_oid)));
        };
        let spki = &cert.tbs_certificate().subject_public_key_info();
        if spki.algorithm.oid != OID_EC_PUBLIC_KEY {
            return Ok((SignerVerify::Unknown, Some(digest_oid)));
        }
        // Determine named curve from SPKI parameters (an OID encoded as der::Any).
        let curve_oid: ObjectIdentifier = match spki
            .algorithm
            .parameters
            .as_ref()
            .and_then(|p| p.to_der().ok())
            .and_then(|b| ObjectIdentifier::from_der(&b).ok())
        {
            Some(oid) => oid,
            None => return Ok((SignerVerify::Unknown, Some(digest_oid))),
        };
        // EC public key bits are SEC1-encoded (uncompressed or compressed point).
        let pub_key_bits = spki.subject_public_key.raw_bytes();
        // The digest is named by the signature algorithm, the curve by the key:
        // any of P-256 / P-384 with SHA-256 / SHA-384 / SHA-512. Other curves
        // (P-521) stay Unknown.
        let hash = if sig_alg_oid == OID_ECDSA_SHA256 {
            HashAlgorithm::Sha256
        } else if sig_alg_oid == OID_ECDSA_SHA384 {
            HashAlgorithm::Sha384
        } else {
            HashAlgorithm::Sha512
        };
        let curve = if curve_oid == OID_P256 {
            Some(EcCurve::P256)
        } else if curve_oid == OID_P384 {
            Some(EcCurve::P384)
        } else {
            None
        };
        let outcome = match curve {
            Some(curve) => {
                verify_ecdsa_pairing(curve, hash, pub_key_bits, &signed_attrs_bytes, sig_bytes)
            },
            None => SignerVerify::Unknown,
        };
        return Ok((outcome, Some(digest_oid)));
    }

    // ── RSA-PSS ─────────────────────────────────────────────────────────────
    if sig_alg_oid == OID_RSASSA_PSS {
        // The verifier checks PSS as the SignerInfo's digest with MGF1 over the
        // same digest and a salt as long as the digest. A signer that names
        // other parameters (a different mask hash, another salt length) made a
        // signature that check would call tampered; it is not judged at all.
        let standard = pss_parameters_are_the_checked_ones(
            signer.signature_algorithm.parameters.as_ref(),
            digest_oid,
            hash_algo,
        );
        if !standard {
            return Ok((SignerVerify::Unknown, Some(digest_oid)));
        }
        let Some(cert) = find_signer_certificate(sd, signer) else {
            return Ok((SignerVerify::Unknown, Some(digest_oid)));
        };
        let key_alg_oid = cert
            .tbs_certificate()
            .subject_public_key_info()
            .algorithm
            .oid;
        if key_alg_oid != OID_RSA_ENCRYPTION && key_alg_oid != OID_RSASSA_PSS {
            return Ok((SignerVerify::Unknown, Some(digest_oid)));
        }
        let spki_der = cert
            .tbs_certificate()
            .subject_public_key_info()
            .to_der()
            .map_err(|e| Error::InvalidPdf(format!("failed to re-encode signer SPKI: {e}")))?;
        let pub_key = match RsaPublicKey::from_public_key_der(&spki_der) {
            Ok(k) => k,
            Err(_) => return Ok((SignerVerify::Unknown, Some(digest_oid))),
        };
        let outcome = verify_rsa_pss(pub_key, digest_oid, &signed_attrs_bytes, sig_bytes);
        return Ok((outcome, Some(digest_oid)));
    }

    // ── RSA-PKCS#1 v1.5 ─────────────────────────────────────────────────────
    if !is_rsa_pkcs1v15_sig_oid(sig_alg_oid) {
        return Ok((SignerVerify::Unknown, Some(digest_oid)));
    }

    // `hash_algo` was mapped from `digest_oid` at the top of this
    // function; if we reach here it is valid.
    let Some(cert) = find_signer_certificate(sd, signer) else {
        return Ok((SignerVerify::Unknown, Some(digest_oid)));
    };

    // Only RSA keys can verify PKCS#1 v1.5 signatures.
    if cert
        .tbs_certificate()
        .subject_public_key_info()
        .algorithm
        .oid
        != OID_RSA_ENCRYPTION
    {
        return Ok((SignerVerify::Unknown, Some(digest_oid)));
    }

    let spki_der = cert
        .tbs_certificate()
        .subject_public_key_info()
        .to_der()
        .map_err(|e| Error::InvalidPdf(format!("failed to re-encode signer SPKI: {e}")))?;
    let pub_key = match RsaPublicKey::from_public_key_der(&spki_der) {
        Ok(k) => k,
        Err(_) => return Ok((SignerVerify::Unknown, Some(digest_oid))),
    };

    let (n, e) = project_rsa_public_key(&pub_key);
    let pubkey = crypto::RsaPublicKey {
        modulus_be: &n,
        exponent_be: &e,
    };
    // Pass the full message (signed_attrs bytes) — the provider hashes
    // internally, consistent with verify_rsa_pss and verify_ecdsa.
    let outcome = match crypto::active().verifier().verify_rsa_pkcs1v15(
        &pubkey,
        hash_algo,
        &signed_attrs_bytes,
        sig_bytes,
    ) {
        Ok(()) => SignerVerify::Valid,
        Err(crypto::Error::Verification(_)) => SignerVerify::Invalid,
        Err(_) => SignerVerify::Unknown,
    };
    Ok((outcome, Some(digest_oid)))
}

/// Extract the single-value `messageDigest` signed attribute from the
/// first `SignerInfo`. Returns `None` if the attribute is absent or
/// its value does not parse as an `OCTET STRING` — both cases are
/// disqualifying for a detached-content check.
fn extract_message_digest(sd: &SignedData) -> Option<Vec<u8>> {
    let signer = sd.signer_infos.0.iter().next()?;
    let signed_attrs = signer.signed_attrs.as_ref()?;
    for attr in signed_attrs.iter() {
        if attr.oid != OID_MESSAGE_DIGEST {
            continue;
        }
        let value = attr.values.iter().next()?;
        let value_der = value.to_der().ok()?;
        let octet = OctetString::from_der(&value_der).ok()?;
        return Some(octet.as_bytes().to_vec());
    }
    None
}

/// Verify only the signer-attribute signature (RSA PKCS#1 v1.5, RSA-PSS or
/// ECDSA) of a CMS blob. Use [`verify_signer_detached`] when you also have the
/// document bytes — a `Valid` result from this function only proves
/// the attributes are authentic, not that they describe your document.
pub fn verify_signer(contents: &[u8]) -> Result<SignerVerify> {
    let sd = parse_signed_data(contents)?;
    Ok(run_signer_crypto(&sd)?.0)
}

/// Verify a detached-content PDF signature end-to-end: the
/// signer-attribute crypto check **and** the `messageDigest` signed
/// attribute against `hash(content)` using the digest OID named in
/// the CMS blob.
///
/// `content` should be the exact bytes that were signed — for a PDF
/// this is the concatenation of the two byte-range segments around
/// `/Contents`, which [`crate::signatures::ByteRangeCalculator::extract_signed_bytes`]
/// will assemble for you.
///
/// Returns:
/// - [`SignerVerify::Valid`] — both the signature check and the
///   messageDigest check pass.
/// - [`SignerVerify::Invalid`] — one of the two crypto checks failed.
///   Callers can't distinguish "wrong signer" from "tampered
///   content" from this enum alone; surface both possibilities to
///   the user.
/// - [`SignerVerify::Unknown`] — the signer crypto path could not run
///   (unknown digest OID, SHA-1 with RSA-PSS, RSA-PSS with a salt length
///   other than the digest's or a different mask hash, an ECDSA curve
///   other than P-256 or P-384, no signer certificate) or the CMS blob
///   lacks a `messageDigest` attribute in the first place.
pub fn verify_signer_detached(contents: &[u8], content: &[u8]) -> Result<SignerVerify> {
    let sd = parse_signed_data(contents)?;
    let (crypto_outcome, digest_oid) = run_signer_crypto(&sd)?;

    // If the signer-attr crypto failed or was skipped, the
    // detached-content check can't lift the verdict to Valid.
    match crypto_outcome {
        SignerVerify::Valid => {},
        other => return Ok(other),
    }

    let digest_oid = digest_oid_of_valid_outcome(digest_oid)?;

    let Some(expected) = extract_message_digest(&sd) else {
        // Signer-attributes are authentic but the blob doesn't bind
        // them to any content hash — we can't call the signature
        // fully valid against the caller's document.
        return Ok(SignerVerify::Unknown);
    };
    let Some(actual) = hash_with_oid(digest_oid, content) else {
        return Ok(SignerVerify::Unknown);
    };

    // Constant-time equality isn't strictly necessary for a non-secret
    // hash comparison, but it costs nothing to use it.
    if actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected.iter())
            .fold(0u8, |acc, (a, b)| acc | (a ^ b))
            == 0
    {
        Ok(SignerVerify::Valid)
    } else {
        Ok(SignerVerify::Invalid)
    }
}

/// The digest OID that accompanies a `Valid` signer outcome. A `Valid` outcome
/// without one is an internal inconsistency; it is reported as an error, never
/// a panic, because the blob being verified is untrusted input.
fn digest_oid_of_valid_outcome(digest_oid: Option<ObjectIdentifier>) -> Result<ObjectIdentifier> {
    digest_oid.ok_or_else(|| {
        Error::InvalidPdf("signer verified but its digest algorithm is unknown".into())
    })
}

/// Constant-time byte-string equality.
fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Verify an `adbe.pkcs7.sha1` signature (ISO 32000-1:2008 §12.8.3.3.1):
/// the SignedData *encapsulates* its content, which is the SHA-1 digest of
/// the signed bytes, and its signed `messageDigest` is the digest of that
/// content.
///
/// A blob labelled `adbe.pkcs7.sha1` that carries no encapsulated content
/// is checked as a detached signature over `signed`, which is what it is.
pub fn verify_signer_encapsulated_sha1(contents: &[u8], signed: &[u8]) -> Result<SignerVerify> {
    let sd = parse_signed_data(contents)?;
    let Some(econtent) = sd.encap_content_info.econtent.as_ref() else {
        return verify_signer_detached(contents, signed);
    };
    let content = econtent
        .to_der()
        .ok()
        .and_then(|der| OctetString::from_der(&der).ok())
        .map(|o| o.as_bytes().to_vec())
        .ok_or_else(|| Error::InvalidPdf("encapsulated content is not an OCTET STRING".into()))?;

    let (crypto_outcome, digest_oid) = run_signer_crypto(&sd)?;
    match crypto_outcome {
        SignerVerify::Valid => {},
        other => return Ok(other),
    }
    let digest_oid = digest_oid_of_valid_outcome(digest_oid)?;
    let (Some(expected), Some(actual)) =
        (extract_message_digest(&sd), hash_with_oid(digest_oid, &content))
    else {
        return Ok(SignerVerify::Unknown);
    };
    let Some(range_digest) = hash_with_oid(ID_SHA_1, signed) else {
        return Ok(SignerVerify::Unknown);
    };
    Ok(if same_bytes(&actual, &expected) && same_bytes(&content, &range_digest) {
        SignerVerify::Valid
    } else {
        SignerVerify::Invalid
    })
}

/// The value of the DER OCTET STRING at the start of `bytes`, ignoring what
/// follows it (a `/Contents` placeholder is zero-padded).
fn leading_octet_string(bytes: &[u8]) -> Option<&[u8]> {
    if *bytes.first()? != 0x04 {
        return None;
    }
    let first = *bytes.get(1)?;
    let (len, header): (usize, usize) = match first {
        n if n < 0x80 => (usize::from(n), 2),
        0x81 => (usize::from(*bytes.get(2)?), 3),
        0x82 => (usize::from(u16::from_be_bytes([*bytes.get(2)?, *bytes.get(3)?])), 4),
        _ => return None,
    };
    bytes.get(header..header.checked_add(len)?)
}

/// Verify an `adbe.x509.rsa_sha1` signature (ISO 32000-1:2008 Table 252):
/// `/Contents` is a DER OCTET STRING holding the PKCS#1 v1.5 RSA signature of
/// the SHA-1 digest of the signed bytes, and `cert_der` the signer's
/// certificate from `/Cert`.
pub fn verify_x509_rsa_sha1(
    contents: &[u8],
    cert_der: &[u8],
    signed: &[u8],
) -> Result<SignerVerify> {
    let Some(signature) = leading_octet_string(contents) else {
        return Ok(SignerVerify::Invalid);
    };
    let cert = Certificate::from_der(cert_der)
        .map_err(|e| Error::InvalidPdf(format!("/Cert is not an X.509 certificate: {e}")))?;
    let spki = cert.tbs_certificate().subject_public_key_info();
    if spki.algorithm.oid != OID_RSA_ENCRYPTION {
        return Ok(SignerVerify::Unknown);
    }
    let spki_der = spki
        .to_der()
        .map_err(|e| Error::InvalidPdf(format!("failed to re-encode signer SPKI: {e}")))?;
    let Ok(pub_key) = RsaPublicKey::from_public_key_der(&spki_der) else {
        return Ok(SignerVerify::Unknown);
    };
    let (n, e) = project_rsa_public_key(&pub_key);
    let pubkey = crypto::RsaPublicKey {
        modulus_be: &n,
        exponent_be: &e,
    };
    Ok(
        match crypto::active().verifier().verify_rsa_pkcs1v15(
            &pubkey,
            HashAlgorithm::Sha1,
            signed,
            signature,
        ) {
            Ok(()) => SignerVerify::Valid,
            Err(crypto::Error::Verification(_)) => SignerVerify::Invalid,
            Err(_) => SignerVerify::Unknown,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_a_valid_outcome_without_a_digest_oid_is_an_error_not_a_panic() {
        assert!(digest_oid_of_valid_outcome(None).is_err());
        let sha256 = ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.1");
        assert_eq!(digest_oid_of_valid_outcome(Some(sha256)).unwrap(), sha256);
    }

    #[test]
    fn leading_octet_string_ignores_padding() {
        assert_eq!(leading_octet_string(&[0x04, 0x02, 0xAA, 0xBB, 0, 0]), Some(&[0xAA, 0xBB][..]));
        let long = [&[0x04, 0x81, 0x80][..], &[7u8; 128], &[0; 4]].concat();
        assert_eq!(leading_octet_string(&long).map(<[u8]>::len), Some(128));
        assert_eq!(leading_octet_string(&[0x30, 0x02, 1, 2]), None);
        assert_eq!(leading_octet_string(&[0x04, 0x05, 1]), None, "shorter than declared");
    }

    #[test]
    fn rejects_non_cms_bytes() {
        let err = verify_signer(b"not a CMS blob").unwrap_err();
        assert!(matches!(err, Error::InvalidPdf(_)));
    }

    #[test]
    fn rejects_empty_bytes() {
        let err = verify_signer(&[]).unwrap_err();
        assert!(matches!(err, Error::InvalidPdf(_)));
    }

    #[test]
    fn detached_rejects_non_cms_bytes() {
        let err = verify_signer_detached(b"not a CMS blob", b"content").unwrap_err();
        assert!(matches!(err, Error::InvalidPdf(_)));
    }

    #[test]
    fn ecdsa_p256_invalid_key_returns_unknown() {
        assert_eq!(
            verify_ecdsa_pairing(
                EcCurve::P256,
                HashAlgorithm::Sha256,
                b"not-a-sec1-point",
                b"hello",
                b"not-a-sig"
            ),
            SignerVerify::Unknown,
        );
    }

    #[test]
    fn ecdsa_p256_round_trip() {
        use p256::ecdsa::{signature::Signer, Signature, SigningKey};
        let sk = SigningKey::from_slice(&[1u8; 32]).expect("valid test key");
        let vk = *sk.verifying_key();
        let pub_key_bytes = vk.to_sec1_point(false).as_bytes().to_vec();
        let msg = b"round-trip test";
        let sig: Signature = sk.sign(msg);
        let sig_der = sig.to_der();
        assert_eq!(
            verify_ecdsa_pairing(
                EcCurve::P256,
                HashAlgorithm::Sha256,
                &pub_key_bytes,
                msg,
                sig_der.as_bytes()
            ),
            SignerVerify::Valid,
        );
        assert_eq!(
            verify_ecdsa_pairing(
                EcCurve::P256,
                HashAlgorithm::Sha256,
                &pub_key_bytes,
                b"wrong message",
                sig_der.as_bytes()
            ),
            SignerVerify::Invalid,
        );
    }

    #[test]
    fn ecdsa_p384_invalid_key_returns_unknown() {
        assert_eq!(
            verify_ecdsa_pairing(
                EcCurve::P384,
                HashAlgorithm::Sha384,
                b"not-a-sec1-point",
                b"hello",
                b"not-a-sig"
            ),
            SignerVerify::Unknown,
        );
    }

    #[test]
    fn ecdsa_p384_round_trip() {
        use p384::ecdsa::{signature::Signer, Signature, SigningKey};
        let sk = SigningKey::from_slice(&[2u8; 48]).expect("valid test key");
        let vk = *sk.verifying_key();
        let pub_key_bytes = vk.to_sec1_point(false).as_bytes().to_vec();
        let msg = b"round-trip test";
        let sig: Signature = sk.sign(msg);
        let sig_der = sig.to_der();
        assert_eq!(
            verify_ecdsa_pairing(
                EcCurve::P384,
                HashAlgorithm::Sha384,
                &pub_key_bytes,
                msg,
                sig_der.as_bytes()
            ),
            SignerVerify::Valid,
        );
        assert_eq!(
            verify_ecdsa_pairing(
                EcCurve::P384,
                HashAlgorithm::Sha384,
                &pub_key_bytes,
                b"wrong message",
                sig_der.as_bytes()
            ),
            SignerVerify::Invalid,
        );
    }
    #[test]
    fn ecdsa_p256_with_sha384_and_sha512_round_trip() {
        use p256::ecdsa::{signature::hazmat::PrehashSigner, Signature, SigningKey};
        use sha2::Digest;
        let sk = SigningKey::from_slice(&[3u8; 32]).expect("valid test key");
        let pub_key_bytes = sk.verifying_key().to_sec1_point(false).as_bytes().to_vec();
        let msg = b"mixed pairing";
        for (hash, digest) in [
            (HashAlgorithm::Sha384, sha2::Sha384::digest(msg).to_vec()),
            (HashAlgorithm::Sha512, sha2::Sha512::digest(msg).to_vec()),
        ] {
            let sig: Signature = sk.sign_prehash(&digest).expect("signs the prehash");
            let der = sig.to_der();
            assert_eq!(
                verify_ecdsa_pairing(EcCurve::P256, hash, &pub_key_bytes, msg, der.as_bytes()),
                SignerVerify::Valid,
                "{hash:?}",
            );
            assert_eq!(
                verify_ecdsa_pairing(
                    EcCurve::P256,
                    hash,
                    &pub_key_bytes,
                    b"other message",
                    der.as_bytes()
                ),
                SignerVerify::Invalid,
                "{hash:?}",
            );
        }
    }

    #[test]
    fn ecdsa_with_an_unsupported_digest_is_unknown_not_a_pass() {
        use p256::ecdsa::{signature::Signer, Signature, SigningKey};
        let sk = SigningKey::from_slice(&[4u8; 32]).expect("valid test key");
        let pub_key_bytes = sk.verifying_key().to_sec1_point(false).as_bytes().to_vec();
        let msg = b"sha-1 is not offered";
        let sig: Signature = sk.sign(msg);
        let der = sig.to_der();
        assert_eq!(
            verify_ecdsa_pairing(
                EcCurve::P256,
                HashAlgorithm::Sha1,
                &pub_key_bytes,
                msg,
                der.as_bytes()
            ),
            SignerVerify::Unknown,
        );
    }

    // ── RSASSA-PSS parameters ───────────────────────────────────────────

    fn tlv(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut out = vec![tag, content.len() as u8];
        out.extend_from_slice(content);
        out
    }

    const SHA1_OID: &[u8] = &[0x06, 0x05, 0x2B, 0x0E, 0x03, 0x02, 0x1A];
    const SHA256_OID: &[u8] = &[
        0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01,
    ];
    const MGF1_OID: &[u8] = &[
        0x06, 0x09, 0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x08,
    ];

    /// `hash` as an AlgorithmIdentifier SEQUENCE (with its NULL parameters).
    fn alg(oid: &[u8]) -> Vec<u8> {
        tlv(0x30, &[oid, &[0x05, 0x00]].concat())
    }

    fn pss_params(hash: &[u8], mgf_hash: &[u8], salt: Option<&[u8]>) -> Vec<u8> {
        let mut body = tlv(0xA0, &alg(hash));
        body.extend(tlv(0xA1, &tlv(0x30, &[MGF1_OID, &alg(mgf_hash)].concat())));
        if let Some(salt) = salt {
            body.extend(tlv(0xA2, &tlv(0x02, salt)));
        }
        body
    }

    fn parsed(body: &[u8]) -> Option<PssParams> {
        parse_pss_params(&Any::new(der::Tag::Sequence, body).expect("a sequence"))
    }

    #[test]
    fn test_the_standard_pss_parameters_are_read() {
        let p = parsed(&pss_params(SHA256_OID, SHA256_OID, Some(&[0x20]))).expect("parses");
        assert_eq!((p.hash, p.mgf_hash, p.salt_len), (ID_SHA_256, ID_SHA_256, 32));
    }

    #[test]
    fn test_a_different_mask_hash_is_read_as_different() {
        let p = parsed(&pss_params(SHA256_OID, SHA1_OID, Some(&[0x20]))).expect("parses");
        assert_eq!((p.hash, p.mgf_hash), (ID_SHA_256, ID_SHA_1));
    }

    #[test]
    fn test_absent_pss_fields_take_the_rfc_defaults() {
        let p = parsed(&[]).expect("an empty parameter sequence parses");
        assert_eq!((p.hash, p.mgf_hash, p.salt_len), (ID_SHA_1, ID_SHA_1, 20));
        // Only the hash given: the mask hash and the salt keep their defaults.
        let p = parsed(&tlv(0xA0, &alg(SHA256_OID))).expect("parses");
        assert_eq!((p.hash, p.mgf_hash, p.salt_len), (ID_SHA_256, ID_SHA_1, 20));
    }

    #[test]
    fn test_hostile_pss_parameters_are_refused_without_panicking() {
        let good = pss_params(SHA256_OID, SHA256_OID, Some(&[0x20]));
        // Every truncation of a good parameter block parses or is refused; none panics.
        for cut in 0..good.len() {
            let _ = parsed(&good[..cut]);
        }
        // Indefinite length, a length of length past four bytes, a length past the data.
        assert!(parsed(&[0xA0, 0x80, 0x00, 0x00]).is_none());
        assert!(parsed(&[0xA0, 0x85, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]).is_none());
        assert!(parsed(&[0xA0, 0x7F, 0x30]).is_none());
        // A salt that does not fit four bytes; a hash that is not an OID.
        assert!(parsed(&tlv(0xA2, &tlv(0x02, &[1, 2, 3, 4, 5]))).is_none());
        assert!(parsed(&tlv(0xA0, &tlv(0x30, &[0x04, 0x01, 0x00]))).is_none());
        // A mask generator that is not MGF1.
        assert!(parsed(&tlv(0xA1, &tlv(0x30, &[SHA256_OID, &alg(SHA256_OID)].concat()))).is_none());
    }

    fn checked(body: &[u8], digest: ObjectIdentifier, hash: HashAlgorithm) -> bool {
        let any = Any::new(der::Tag::Sequence, body).expect("a sequence");
        pss_parameters_are_the_checked_ones(Some(&any), digest, hash)
    }

    #[test]
    fn test_only_the_digest_hash_mask_and_digest_length_salt_are_the_checked_pss_parameters() {
        let sha256 = HashAlgorithm::Sha256;
        // Same hash, same mask hash, a 32-byte salt: the checked parameters.
        assert!(checked(&pss_params(SHA256_OID, SHA256_OID, Some(&[0x20])), ID_SHA_256, sha256));
        // A different mask hash, a different salt length, a PSS hash that is not
        // the SignerInfo's digest: not checked.
        assert!(!checked(&pss_params(SHA256_OID, SHA1_OID, Some(&[0x20])), ID_SHA_256, sha256));
        assert!(!checked(&pss_params(SHA256_OID, SHA256_OID, Some(&[0x14])), ID_SHA_256, sha256));
        assert!(!checked(&pss_params(SHA1_OID, SHA1_OID, Some(&[0x14])), ID_SHA_256, sha256));
        // The salt left out means 20 bytes, which is not SHA-256's length.
        assert!(!checked(&pss_params(SHA256_OID, SHA256_OID, None), ID_SHA_256, sha256));
    }

    #[test]
    fn test_absent_or_unparseable_pss_parameters_are_not_the_checked_ones() {
        assert!(!pss_parameters_are_the_checked_ones(None, ID_SHA_256, HashAlgorithm::Sha256));
        assert!(!checked(&[0xA0, 0x80], ID_SHA_256, HashAlgorithm::Sha256));
    }
}
