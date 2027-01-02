//! The public-key security handler's key transport (ISO 32000-1 §7.6.4).
//!
//! Each recipient of an `/Adobe.PubSec` document holds a PKCS#7 (CMS)
//! EnvelopedData whose content is 24 bytes: a 20-byte seed shared by all
//! recipients and that recipient's 4-byte permissions. The file key is a
//! digest of the seed and every recipient envelope (§7.6.4.3.2). This module
//! builds an envelope for a certificate, opens one with the matching private
//! key, and derives the file key.
//!
//! The envelope's content is encrypted with AES-256-CBC and its key with
//! RSA PKCS#1 v1.5; opening accepts AES-128 and AES-256 content (RC2 and
//! Triple DES envelopes from older producers are refused by name).

use crate::crypto::{AlgorithmId, AlgorithmUse};
use crate::error::{Error, Result};
use cms::cert::x509::Certificate;
use cms::content_info::ContentInfo;
use cms::enveloped_data::{
    EncryptedContentInfo, EnvelopedData, KeyTransRecipientInfo, RecipientIdentifier, RecipientInfo,
    RecipientInfos,
};
use der::asn1::{OctetString, SetOfVec};
use der::oid::ObjectIdentifier;
use der::{Any, Decode, Encode};
use spki::AlgorithmIdentifierOwned;

const ID_ENVELOPED_DATA: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.7.3");
const ID_DATA: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.7.1");
const RSA_ENCRYPTION: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.1");
const AES_128_CBC: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.1.2");
const AES_256_CBC: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.1.42");

/// Random bytes for RSA padding, drawn up front from the crate's random
/// source so the `rand_core` interface `rsa` asks for cannot fail midway.
struct PrefilledRng {
    bytes: Vec<u8>,
    at: usize,
}

impl PrefilledRng {
    fn new(len: usize) -> Result<Self> {
        let mut bytes = vec![0u8; len];
        crate::crypto::active()
            .random_bytes(&mut bytes)
            .map_err(|e| Error::InvalidPdf(format!("no random bytes for the envelope: {e}")))?;
        Ok(Self { bytes, at: 0 })
    }
}

impl rsa::rand_core::TryRng for PrefilledRng {
    type Error = core::convert::Infallible;

    fn try_next_u32(&mut self) -> core::result::Result<u32, Self::Error> {
        let mut b = [0u8; 4];
        self.try_fill_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn try_next_u64(&mut self) -> core::result::Result<u64, Self::Error> {
        let mut b = [0u8; 8];
        self.try_fill_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> core::result::Result<(), Self::Error> {
        for byte in dst {
            // PKCS#1 v1.5 padding redraws zero bytes, so the supply is sized
            // with ample margin; running out would be a sizing defect.
            *byte = *self
                .bytes
                .get(self.at)
                .expect("the prefilled envelope randomness is sized with margin");
            self.at += 1;
        }
        Ok(())
    }
}

impl rsa::rand_core::TryCryptoRng for PrefilledRng {}

fn der_error(what: &str) -> impl Fn(der::Error) -> Error + '_ {
    move |e| Error::InvalidPdf(format!("{what}: {e}"))
}

/// Build the envelope that gives `certificate_der`'s holder the 24-byte
/// `seed_and_permissions` (§7.6.4.3.2): a DER ContentInfo of EnvelopedData.
pub(crate) fn envelope_for(certificate_der: &[u8], seed_and_permissions: &[u8]) -> Result<Vec<u8>> {
    use rsa::pkcs8::DecodePublicKey;
    super::Algorithm::Aes256.ensure_allowed(AlgorithmUse::Write)?;
    let cert =
        Certificate::from_der(certificate_der).map_err(der_error("recipient certificate"))?;
    let spki = cert
        .tbs_certificate()
        .subject_public_key_info()
        .to_der()
        .map_err(der_error("recipient public key"))?;
    let public_key = rsa::PublicKey::from_public_key_der(&spki)
        .map_err(|e| Error::InvalidPdf(format!("the recipient key is not RSA: {e}")))?;

    let mut secrets = vec![0u8; 48];
    crate::crypto::active()
        .random_bytes(&mut secrets)
        .map_err(|e| Error::InvalidPdf(format!("no random bytes for the envelope: {e}")))?;
    let (content_key, iv) = secrets.split_at(32);
    let encrypted_content = super::aes::aes256_encrypt(content_key, iv, seed_and_permissions)
        .map_err(|e| Error::InvalidPdf(format!("envelope encryption: {e}")))?;
    // aes256_encrypt prepends nothing: the IV travels in the parameters.
    let mut rng = PrefilledRng::new(4096)?;
    let encrypted_key = public_key
        .encrypt(&mut rng, rsa::Pkcs1v15Encrypt, content_key)
        .map_err(|e| Error::InvalidPdf(format!("envelope key encryption: {e}")))?;

    let recipient = RecipientInfo::Ktri(KeyTransRecipientInfo {
        version: cms::content_info::CmsVersion::V0,
        rid: RecipientIdentifier::IssuerAndSerialNumber(cms::cert::IssuerAndSerialNumber {
            issuer: cert.tbs_certificate().issuer().clone(),
            serial_number: cert.tbs_certificate().serial_number().clone(),
        }),
        key_enc_alg: AlgorithmIdentifierOwned {
            oid: RSA_ENCRYPTION,
            parameters: Some(Any::null()),
        },
        enc_key: OctetString::new(encrypted_key).map_err(der_error("encrypted key"))?,
    });
    let mut recipients = SetOfVec::new();
    recipients
        .insert(recipient)
        .map_err(der_error("recipient infos"))?;
    let enveloped = EnvelopedData {
        version: cms::content_info::CmsVersion::V0,
        originator_info: None,
        recip_infos: RecipientInfos(recipients),
        encrypted_content: EncryptedContentInfo {
            content_type: ID_DATA,
            content_enc_alg: AlgorithmIdentifierOwned {
                oid: AES_256_CBC,
                parameters: Some(
                    Any::encode_from(&OctetString::new(iv.to_vec()).map_err(der_error("IV"))?)
                        .map_err(der_error("IV"))?,
                ),
            },
            encrypted_content: Some(
                OctetString::new(encrypted_content).map_err(der_error("encrypted content"))?,
            ),
        },
        unprotected_attrs: None,
    };
    ContentInfo {
        content_type: ID_ENVELOPED_DATA,
        content: Any::encode_from(&enveloped).map_err(der_error("enveloped data"))?,
    }
    .to_der()
    .map_err(der_error("content info"))
}

/// Open an envelope with the recipient's certificate and RSA private key
/// (PKCS#8 DER): the 24 bytes it holds, or `None` when the envelope is not
/// addressed to that certificate.
pub(crate) fn open_envelope(
    envelope_der: &[u8],
    certificate_der: &[u8],
    private_key_der: &[u8],
) -> Result<Option<Vec<u8>>> {
    use rsa::pkcs8::DecodePrivateKey;
    let cert =
        Certificate::from_der(certificate_der).map_err(der_error("recipient certificate"))?;
    let info = ContentInfo::from_der(envelope_der).map_err(der_error("PubSec recipient"))?;
    if info.content_type != ID_ENVELOPED_DATA {
        return Err(Error::InvalidPdf(format!(
            "a PubSec recipient is {} content, not enveloped data (§7.6.4.3)",
            info.content_type
        )));
    }
    let enveloped: EnvelopedData = info
        .content
        .decode_as()
        .map_err(der_error("PubSec enveloped data"))?;
    let tbs = cert.tbs_certificate();
    let Some(encrypted_key) = enveloped.recip_infos.0.iter().find_map(|r| match r {
        RecipientInfo::Ktri(ktri) => match &ktri.rid {
            RecipientIdentifier::IssuerAndSerialNumber(isn)
                if isn.issuer == *tbs.issuer() && isn.serial_number == *tbs.serial_number() =>
            {
                Some(ktri)
            },
            _ => None,
        },
        _ => None,
    }) else {
        return Ok(None);
    };
    if encrypted_key.key_enc_alg.oid != RSA_ENCRYPTION {
        return Err(Error::Unsupported(format!(
            "PubSec key transport {} (only RSA PKCS#1 v1.5 is read)",
            encrypted_key.key_enc_alg.oid
        )));
    }
    let private_key = rsa::PrivateKey::from_pkcs8_der(private_key_der)
        .map_err(|e| Error::InvalidPdf(format!("the private key is not PKCS#8 RSA: {e}")))?;
    let content_key = private_key
        .decrypt(rsa::Pkcs1v15Encrypt, encrypted_key.enc_key.as_bytes())
        .map_err(|e| {
            Error::InvalidPdf(format!("the private key does not open the envelope: {e}"))
        })?;

    let content = &enveloped.encrypted_content;
    let ciphertext = content
        .encrypted_content
        .as_ref()
        .ok_or_else(|| Error::InvalidPdf("a PubSec envelope has no content".to_string()))?;
    let iv: OctetString = content
        .content_enc_alg
        .parameters
        .as_ref()
        .ok_or_else(|| Error::InvalidPdf("a PubSec envelope has no IV".to_string()))?
        .decode_as()
        .map_err(der_error("PubSec envelope IV"))?;
    let plain = match content.content_enc_alg.oid {
        AES_256_CBC => {
            super::Algorithm::Aes256.ensure_allowed(AlgorithmUse::Read)?;
            super::aes::aes256_decrypt(&content_key, iv.as_bytes(), ciphertext.as_bytes())
        },
        AES_128_CBC => {
            // The cipher alone: this key is not made with MD5.
            super::Algorithm::Aes128.ensure_cipher_allowed(AlgorithmUse::Read)?;
            super::aes::aes128_decrypt(&content_key, iv.as_bytes(), ciphertext.as_bytes())
        },
        other => {
            return Err(Error::Unsupported(format!(
                "PubSec envelope content cipher {other} (AES-128 and AES-256 CBC are read)"
            )))
        },
    }
    .map_err(|e| Error::InvalidPdf(format!("PubSec envelope content: {e}")))?;
    // A stream crypt filter's envelope holds the seed alone; the document's
    // holds the seed and four permission bytes (§7.6.4.3). The caller checks
    // the length its use needs.
    if plain.len() < 20 {
        return Err(Error::InvalidPdf(format!(
            "a PubSec envelope holds {} bytes, not a 20-byte seed",
            plain.len()
        )));
    }
    Ok(Some(plain))
}

/// The file key of §7.6.4.3.2: a digest of the 20-byte seed, every
/// recipient envelope's bytes in order, and four 0xFF bytes when metadata
/// is not encrypted. SHA-1 truncated to `key_len` bytes, or SHA-256 for a
/// 256-bit (AESV3) key.
pub(crate) fn file_key(
    seed: &[u8],
    recipients: &[Vec<u8>],
    encrypt_metadata: bool,
    key_len: usize,
    use_: AlgorithmUse,
) -> Result<Vec<u8>> {
    let hash = if key_len == 32 {
        AlgorithmId::HashSha256
    } else {
        AlgorithmId::HashSha1
    };
    crate::crypto::ensure_allowed(hash, use_)?;
    let mut input = seed[..20].to_vec();
    for r in recipients {
        input.extend_from_slice(r);
    }
    if !encrypt_metadata {
        input.extend_from_slice(&[0xFF; 4]);
    }
    Ok(if key_len == 32 {
        use sha2::Digest;
        sha2::Sha256::digest(&input).to_vec()
    } else {
        use sha1::Digest;
        sha1::Sha1::digest(&input)[..key_len.min(20)].to_vec()
    })
}
