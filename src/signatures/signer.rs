//! PDF signing implementation.
//!
//! This module handles the creation of digital signatures for PDF documents.

use super::byterange::ByteRangeCalculator;
use super::types::{DigestAlgorithm, SignOptions, SignatureSubFilter, SigningCredentials};
use crate::error::{Error, Result};

#[cfg(feature = "signatures")]
use sha2::{Digest, Sha256, Sha384, Sha512};

#[cfg(feature = "signatures")]
use sha1::Sha1;

/// PDF signer that creates digital signatures.
pub struct PdfSigner {
    credentials: SigningCredentials,
    options: SignOptions,
    byte_range_calc: ByteRangeCalculator,
}

impl PdfSigner {
    /// Create a new PDF signer with the given credentials and options.
    pub fn new(credentials: SigningCredentials, options: SignOptions) -> Self {
        let byte_range_calc = ByteRangeCalculator::new(options.estimated_size);
        Self {
            credentials,
            options,
            byte_range_calc,
        }
    }

    /// Get the placeholder size for the signature.
    pub fn placeholder_size(&self) -> usize {
        self.byte_range_calc.placeholder_size()
    }

    /// Generate the placeholder for the /Contents value.
    pub fn generate_contents_placeholder(&self) -> String {
        self.byte_range_calc.generate_placeholder()
    }

    /// Build the signature dictionary content (without /Contents value).
    ///
    /// This returns the dictionary entries that should appear in the signature
    /// dictionary. The actual /Contents value should be set to the placeholder.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidPdf`] when `signing_time` is before 1970 or past the
    /// year 9999.
    pub fn build_signature_dictionary(&self) -> Result<String> {
        let mut dict = String::new();

        // Required fields
        dict.push_str("/Type /Sig\n");
        dict.push_str("/Filter /Adobe.PPKLite\n");
        dict.push_str(&format!("/SubFilter /{}\n", self.options.sub_filter.as_pdf_name()));

        // ByteRange placeholder - will be filled in after file is assembled
        dict.push_str("/ByteRange [0 0 0 0]\n");

        // Table 252: `adbe.x509.rsa_sha1` carries the certificate in /Cert.
        if self.options.sub_filter == SignatureSubFilter::X509RsaSha1 {
            dict.push_str(&format!("/Cert <{}>\n", bytes_to_hex(&self.credentials.certificate)));
        }

        // Optional fields
        if let Some(ref name) = self.options.name {
            dict.push_str(&format!("/Name {}\n", pdf_text_hex(name)));
        }

        if let Some(ref reason) = self.options.reason {
            dict.push_str(&format!("/Reason {}\n", pdf_text_hex(reason)));
        }

        if let Some(ref location) = self.options.location {
            dict.push_str(&format!("/Location {}\n", pdf_text_hex(location)));
        }

        if let Some(ref contact) = self.options.contact_info {
            dict.push_str(&format!("/ContactInfo {}\n", pdf_text_hex(contact)));
        }

        // Signing time (M field)
        let signing_time = crate::pdf_date::format_pdf_date_at(self.options.signing_time)?;
        dict.push_str(&format!("/M ({})\n", signing_time));

        Ok(dict)
    }

    /// Compute the digest of the signed bytes.
    #[cfg(feature = "signatures")]
    pub fn compute_digest(&self, signed_bytes: &[u8]) -> Vec<u8> {
        match self.options.digest_algorithm {
            DigestAlgorithm::Sha1 => {
                let mut hasher = Sha1::new();
                hasher.update(signed_bytes);
                hasher.finalize().to_vec()
            },
            DigestAlgorithm::Sha256 => {
                let mut hasher = Sha256::new();
                hasher.update(signed_bytes);
                hasher.finalize().to_vec()
            },
            DigestAlgorithm::Sha384 => {
                let mut hasher = Sha384::new();
                hasher.update(signed_bytes);
                hasher.finalize().to_vec()
            },
            DigestAlgorithm::Sha512 => {
                let mut hasher = Sha512::new();
                hasher.update(signed_bytes);
                hasher.finalize().to_vec()
            },
        }
    }

    /// Sign the document and return a DER-encoded CMS/PKCS#7 SignedData blob.
    ///
    /// The returned bytes should be hex-encoded and written to the PDF
    /// `/Contents` placeholder using [`PdfSigner::insert_signature`].
    #[cfg(feature = "signatures")]
    pub fn sign(&self, signed_bytes: &[u8]) -> Result<Vec<u8>> {
        self.options.ensure_supported()?;
        // Table 252: `adbe.x509.rsa_sha1` puts a PKCS#1 signature in
        // /Contents, not CMS.
        if self.options.sub_filter == SignatureSubFilter::X509RsaSha1 {
            return self.sign_x509_rsa_sha1(signed_bytes);
        }
        // Legacy / adbe.pkcs7.detached path — no ESS attr, byte-identical
        // to prior releases: the ESS attribute is PAdES-only.
        self.create_pkcs7_signature_inner(signed_bytes, None, None)
    }

    /// An `adbe.x509.rsa_sha1` signature (ISO 32000-1:2008 Table 252): the
    /// PKCS#1 v1.5 RSA signature of the SHA-1 digest of `signed_bytes`, as
    /// a DER OCTET STRING. The certificate goes in the dictionary's /Cert.
    #[cfg(feature = "signatures")]
    fn sign_x509_rsa_sha1(&self, signed_bytes: &[u8]) -> Result<Vec<u8>> {
        use der::oid::db::rfc5912::ID_SHA_1;
        use rsa::Pkcs1v15Sign;
        use sha1::{Digest, Sha1};
        Self::ensure_may_sign_with(DigestAlgorithm::Sha1)?;
        let key = self.rsa_signing_key()?;
        let prefix = super::crypto::digest_info_prefix(ID_SHA_1)
            .ok_or_else(|| Error::InvalidPdf("no DigestInfo prefix for SHA-1".into()))?;
        let mut digest_info = prefix.to_vec();
        digest_info.extend_from_slice(&Sha1::digest(signed_bytes));
        let signature = key
            .sign(Pkcs1v15Sign::new_unprefixed(), &digest_info)
            .map_err(|e| Error::InvalidPdf(format!("RSA signing failed: {e}")))?;
        Ok(der_octet_string(&signature))
    }

    /// Fails when the active crypto policy denies a new PKCS#1 v1.5 signature
    /// over `digest`.
    #[cfg(feature = "signatures")]
    fn ensure_may_sign_with(digest: DigestAlgorithm) -> Result<()> {
        use crate::crypto::{ensure_allowed, AlgorithmId, AlgorithmUse};
        let (hash, scheme) = match digest {
            DigestAlgorithm::Sha1 => (AlgorithmId::HashSha1, AlgorithmId::SigRsaPkcs1v15Sha1),
            DigestAlgorithm::Sha256 => (AlgorithmId::HashSha256, AlgorithmId::SigRsaPkcs1v15Sha256),
            DigestAlgorithm::Sha384 => (AlgorithmId::HashSha384, AlgorithmId::SigRsaPkcs1v15Sha384),
            DigestAlgorithm::Sha512 => (AlgorithmId::HashSha512, AlgorithmId::SigRsaPkcs1v15Sha512),
        };
        ensure_allowed(hash, AlgorithmUse::Write)?;
        ensure_allowed(scheme, AlgorithmUse::Write)
    }

    /// The signer's RSA private key (PKCS#8, else PKCS#1), refused when the
    /// active crypto policy forbids its modulus size.
    #[cfg(feature = "signatures")]
    fn rsa_signing_key(&self) -> Result<rsa::PrivateKey> {
        use rsa::pkcs8::DecodePrivateKey;
        use rsa::PrivateKey as RsaPrivateKey;
        // A credential loaded from a bare certificate carries no key at all
        // (`SigningCredentials::from_der`). That is the caller's mistake and
        // is reported as one, not as a parse failure of zero bytes.
        if self.credentials.private_key.is_empty() {
            return Err(Error::InvalidOperation(
                "signing credentials carry no private key; load a PKCS#12 container or a \
                 PEM key to sign"
                    .into(),
            ));
        }
        let rsa_key = RsaPrivateKey::from_pkcs8_der(&self.credentials.private_key)
            .or_else(|_| {
                use pkcs1::DecodeRsaPrivateKey;
                RsaPrivateKey::from_pkcs1_der(&self.credentials.private_key)
            })
            .map_err(|_| {
                Error::InvalidPdf("private key is not valid PKCS#8 or PKCS#1 RSA DER".into())
            })?;
        // ── Phase D: governed RSA modulus-size floor ─────────────
        // A `strict`/`fips-strict`/`cnsa2` policy refuses to *sign* with
        // a weak RSA key (NIST SP 800-131A ≥2048; CNSA 2.0 ≥3072) — the
        // strength gate that `min_security_bits` (algorithm-level)
        // cannot see, since key size is a property of the key, not the
        // algorithm id. Default `compat` keeps the floor at 0 (no
        // behaviour change).
        let modulus_bits = {
            use rsa::traits::PublicKeyParts;
            rsa_key.n().bit_width()
        };
        if crate::crypto::active_policy().rsa_modulus_allowed(modulus_bits)
            == crate::crypto::Decision::Deny
        {
            return Err(Error::Unsupported(format!(
                "RSA signing key modulus is {modulus_bits} bits; the active crypto \
                 SecurityPolicy requires at least {} (Phase D)",
                crate::crypto::active_policy().min_rsa_modulus_bits()
            )));
        }
        Ok(rsa_key)
    }

    /// The signer's DER certificate, for a /Cert entry.
    pub(crate) fn certificate_der(&self) -> &[u8] {
        &self.credentials.certificate
    }

    /// Sign producing a CAdES/PAdES-B-B-conformant CMS: adds the RFC 5035
    /// ESS `signing-certificate-v2` signed attribute.
    ///
    /// The ESS attribute is *signed* (it changes the hashed
    /// `signedAttrs`), so it is built and inserted **before** the RSA
    /// sign step, in canonical SET-OF order. End-to-end CMS conformance
    /// is gated by the EU-DSS validator; this path
    /// is self-checked by sign→`verify_signer_detached` round-trip and
    /// the attribute's presence in the parsed CMS.
    #[cfg(feature = "signatures")]
    pub fn sign_pades(&self, signed_bytes: &[u8]) -> Result<Vec<u8>> {
        self.options.ensure_supported()?;
        let ess = crate::signatures::pades::build_signing_certificate_v2(
            &self.credentials.certificate,
            self.options.digest_algorithm,
        )?;
        self.create_pkcs7_signature_inner(signed_bytes, Some(&ess), None)
    }

    /// Sign producing PAdES-**B-T**: B-B (with ESS) + an RFC 3161
    /// `signature-time-stamp` *unsigned* attribute over the signature
    /// value. `timestamper` receives the raw signature
    /// value (`SignerInfo.signature` content) and returns the DER
    /// `TimeStampToken` — in production this calls a TSA over the
    /// imprint; offline callers pass a pre-fetched token. Because the
    /// attribute is *unsigned*, the signed bytes are byte-identical to
    /// the B-B form ([`Self::sign_pades`]) — invariant I7.
    #[cfg(feature = "signatures")]
    pub fn sign_pades_t(
        &self,
        signed_bytes: &[u8],
        timestamper: &dyn Fn(&[u8]) -> Result<Vec<u8>>,
    ) -> Result<Vec<u8>> {
        self.options.ensure_supported()?;
        let ess = crate::signatures::pades::build_signing_certificate_v2(
            &self.credentials.certificate,
            self.options.digest_algorithm,
        )?;
        self.create_pkcs7_signature_inner(signed_bytes, Some(&ess), Some(timestamper))
    }

    /// Build a detached CMS SignedData (RFC 5652) over `signed_bytes`:
    /// SHA-256 (or `options.digest_algorithm`), RSA-PKCS#1 v1.5, signed
    /// attrs (content-type + message-digest [+ ESS when `ess_attr`]),
    /// optional B-T `signature-time-stamp` unsigned attr via
    /// `timestamper`. Compatible with `verify_signer_detached`.
    #[cfg(feature = "signatures")]
    fn create_pkcs7_signature_inner(
        &self,
        signed_bytes: &[u8],
        ess_attr: Option<&[u8]>,
        timestamper: Option<&dyn Fn(&[u8]) -> Result<Vec<u8>>>,
    ) -> Result<Vec<u8>> {
        use super::crypto::digest_info_prefix;
        use cms::cert::x509::Certificate as X509Certificate;
        use der::oid::db::rfc5912::{ID_SHA_1, ID_SHA_256, ID_SHA_384, ID_SHA_512};
        use der::{Decode, Encode};
        use rsa::Pkcs1v15Sign;
        use sha1::Sha1;
        use sha2::{Digest, Sha256, Sha384, Sha512};

        // ── OID byte arrays (pre-encoded, without tag/length) ──────────
        const OID_SIGNED_DATA: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x07, 0x02];
        const OID_DATA: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x07, 0x01];
        const OID_SHA1: &[u8] = &[0x2B, 0x0E, 0x03, 0x02, 0x1A];
        const OID_SHA256: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01];
        const OID_SHA384: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x02];
        const OID_SHA512: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x03];
        const OID_RSA_ENC: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x01, 0x01];
        const OID_CONTENT_TYPE: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x09, 0x03];
        const OID_MSG_DIGEST: &[u8] = &[0x2A, 0x86, 0x48, 0x86, 0xF7, 0x0D, 0x01, 0x09, 0x04];

        // ── Pick digest algorithm ───────────────────────────────────────
        // §12.8.3.3.1: `adbe.pkcs7.sha1` signs with SHA-1 and encapsulates
        // the SHA-1 digest of the signed bytes as the SignedData's content;
        // the messageDigest attribute is then the digest of that content.
        let encapsulated = (self.options.sub_filter == SignatureSubFilter::Pkcs7Sha1)
            .then(|| Sha1::digest(signed_bytes).to_vec());
        let algorithm = if encapsulated.is_some() {
            DigestAlgorithm::Sha1
        } else {
            self.options.digest_algorithm
        };
        Self::ensure_may_sign_with(algorithm)?;
        let content: &[u8] = encapsulated.as_deref().unwrap_or(signed_bytes);
        let (digest_oid_bytes, digest_oid, message_digest): (&[u8], _, Vec<u8>) = match algorithm {
            DigestAlgorithm::Sha1 => (OID_SHA1, ID_SHA_1, Sha1::digest(content).to_vec()),
            DigestAlgorithm::Sha256 => (OID_SHA256, ID_SHA_256, Sha256::digest(content).to_vec()),
            DigestAlgorithm::Sha384 => (OID_SHA384, ID_SHA_384, Sha384::digest(content).to_vec()),
            DigestAlgorithm::Sha512 => (OID_SHA512, ID_SHA_512, Sha512::digest(content).to_vec()),
        };

        // ── Parse signer certificate (need issuer + serial for SignerInfo) ──
        let cert = X509Certificate::from_der(&self.credentials.certificate)
            .map_err(|e| Error::InvalidPdf(format!("cannot parse signer certificate: {e}")))?;
        let issuer_der = cert
            .tbs_certificate()
            .issuer()
            .to_der()
            .map_err(|e| Error::InvalidPdf(format!("cannot DER-encode issuer: {e}")))?;
        let serial_der = cert
            .tbs_certificate()
            .serial_number()
            .to_der()
            .map_err(|e| Error::InvalidPdf(format!("cannot DER-encode serial: {e}")))?;

        let rsa_key = self.rsa_signing_key()?;

        // ── Signed attributes ──────────────────────────────────────────
        // Attribute 1: id-contentType = id-data
        let attr_ct = {
            let mut c = Vec::new();
            c.extend(der_oid(OID_CONTENT_TYPE));
            c.extend(der_set(&der_oid(OID_DATA)));
            der_sequence(&c)
        };
        // Attribute 2: id-messageDigest = hash of signed_bytes
        let attr_md = {
            let mut c = Vec::new();
            c.extend(der_oid(OID_MSG_DIGEST));
            c.extend(der_set(&der_octet_string(&message_digest)));
            der_sequence(&c)
        };
        // Canonical SET-OF order (X.690 §11.6 / RFC 5652 §5.4): compare
        // element encodings as octet strings. All three are `30 LL 06
        // <oidlen> …`; content-type/message-digest OIDs are 9 bytes
        // (`06 09 … 09 03` / `… 09 04`) so ct < md; the ESS
        // signing-certificate-v2 OID is 11 bytes (`06 0B …`) and `0B`
        // > `09`, so ESS sorts strictly LAST. Appending it (only on the
        // PAdES path) therefore keeps the legacy ct‖md bytes
        // byte-identical while being canonically correct.
        let mut attrs_content = Vec::new();
        attrs_content.extend(&attr_ct);
        attrs_content.extend(&attr_md);
        if let Some(ess) = ess_attr {
            attrs_content.extend_from_slice(ess);
        }

        // For hashing: SET tag (RFC 5652 §5.4)
        let attrs_for_hashing = der_set(&attrs_content);
        // For SignerInfo storage: [0] IMPLICIT replaces the SET tag
        let attrs_for_storage = der_tag(0xA0, &attrs_content);

        // ── Sign: hash(signed_attrs SET) → DigestInfo → RSA sign ───────
        let attrs_hash: Vec<u8> = match algorithm {
            DigestAlgorithm::Sha1 => Sha1::digest(&attrs_for_hashing).to_vec(),
            DigestAlgorithm::Sha256 => Sha256::digest(&attrs_for_hashing).to_vec(),
            DigestAlgorithm::Sha384 => Sha384::digest(&attrs_for_hashing).to_vec(),
            DigestAlgorithm::Sha512 => Sha512::digest(&attrs_for_hashing).to_vec(),
        };
        let di_prefix = digest_info_prefix(digest_oid)
            .ok_or_else(|| Error::InvalidPdf("no DigestInfo prefix for digest OID".into()))?;
        let mut digest_info_bytes = Vec::with_capacity(di_prefix.len() + attrs_hash.len());
        digest_info_bytes.extend_from_slice(di_prefix);
        digest_info_bytes.extend_from_slice(&attrs_hash);
        let sig_bytes = rsa_key
            .sign(Pkcs1v15Sign::new_unprefixed(), &digest_info_bytes)
            .map_err(|e| Error::InvalidPdf(format!("RSA signing failed: {e}")))?;

        // ── B-T: unsigned signature-time-stamp attribute ────────────────
        // RFC 3161 token over the signature value (SignerInfo.signature
        // content). UNSIGNED — does not change the hashed signedAttrs,
        // so the signature stays valid and the signed bytes are
        // byte-identical to the B-B form.
        // SignerInfo.unsignedAttrs ::= [1] IMPLICIT SET OF Attribute, so
        // the [1] (0xA1) tag wraps the (single) attribute directly.
        let unsigned_attrs: Option<Vec<u8>> = match timestamper {
            Some(ts) => {
                let token = ts(&sig_bytes)?;
                let attr = crate::signatures::pades::build_signature_timestamp_attr(&token)?;
                Some(der_tag(0xA1, &attr))
            },
            None => None,
        };

        // ── Build SignerInfo ────────────────────────────────────────────
        let signer_info = {
            // IssuerAndSerialNumber SEQUENCE
            let mut isn = Vec::new();
            isn.extend(&issuer_der);
            isn.extend(&serial_der);
            let isn = der_sequence(&isn);

            // digestAlgorithm (no parameters for SHA-*)
            let digest_alg = der_sequence(&der_oid(digest_oid_bytes));

            // signatureAlgorithm: rsaEncryption with NULL params
            let sig_alg = {
                let mut c = Vec::new();
                c.extend(der_oid(OID_RSA_ENC));
                c.extend_from_slice(&[0x05, 0x00]); // NULL
                der_sequence(&c)
            };

            let mut si = Vec::new();
            si.extend(der_integer(1));
            si.extend(isn);
            si.extend(digest_alg);
            si.extend(attrs_for_storage);
            si.extend(sig_alg);
            si.extend(der_octet_string(&sig_bytes));
            if let Some(ref ua) = unsigned_attrs {
                si.extend_from_slice(ua);
            }
            der_sequence(&si)
        };

        // ── Build SignedData SEQUENCE ───────────────────────────────────
        let signed_data = {
            // digestAlgorithms SET { SHA-* }
            let digest_algs = der_set(&der_sequence(&der_oid(digest_oid_bytes)));

            // encapContentInfo: id-data, with the content for
            // `adbe.pkcs7.sha1`, without it (detached) otherwise.
            let encap_ci = match &encapsulated {
                Some(digest) => {
                    let mut c = der_oid(OID_DATA);
                    c.extend(der_tag(0xA0, &der_octet_string(digest)));
                    der_sequence(&c)
                },
                None => der_sequence(&der_oid(OID_DATA)),
            };

            // certificates [0] IMPLICIT: the signer cert DER
            let certs = der_tag(0xA0, &self.credentials.certificate);

            // signerInfos SET { signer_info }
            let signer_infos = der_set(&signer_info);

            let mut sd = Vec::new();
            sd.extend(der_integer(1)); // version
            sd.extend(digest_algs);
            sd.extend(encap_ci);
            sd.extend(certs);
            sd.extend(signer_infos);
            der_sequence(&sd)
        };

        // ── Build ContentInfo ───────────────────────────────────────────
        let mut ci = Vec::new();
        ci.extend(der_oid(OID_SIGNED_DATA));
        ci.extend(der_tag(0xA0, &signed_data)); // [0] EXPLICIT wraps SignedData
        Ok(der_sequence(&ci))
    }

    /// Calculate the ByteRange for a prepared PDF.
    pub fn calculate_byte_range(&self, file_size: usize, contents_offset: usize) -> [i64; 4] {
        self.byte_range_calc
            .calculate_byte_range(file_size, contents_offset)
    }

    /// Extract the bytes to be signed from the PDF.
    pub fn extract_signed_bytes(pdf_data: &[u8], byte_range: &[i64; 4]) -> Result<Vec<u8>> {
        ByteRangeCalculator::extract_signed_bytes(pdf_data, byte_range)
    }

    /// Insert the signature into the prepared PDF.
    pub fn insert_signature(
        &self,
        pdf_data: &mut [u8],
        contents_offset: usize,
        signature: &[u8],
    ) -> Result<()> {
        // Convert signature to hex
        let signature_hex = bytes_to_hex(signature);
        self.byte_range_calc
            .insert_signature(pdf_data, contents_offset, &signature_hex)
    }

    /// Get the signing options.
    pub fn options(&self) -> &SignOptions {
        &self.options
    }

    /// Get the signing credentials (certificate info only).
    pub fn credentials(&self) -> &SigningCredentials {
        &self.credentials
    }
}

// Minimal DER/ASN.1 encoders for RFC 5652 SignedData construction now
// live in `super::der_util` (a single source of truth,
// shared with the PAdES ESS/ts-attr/DSS writers).
#[cfg(feature = "signatures")]
use super::der_util::{der_integer, der_octet_string, der_oid, der_sequence, der_set, der_tag};

// ────────────────────────────────────────────────────────────────────────────

/// Convert bytes to uppercase hex string.
fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX_CHARS: &[u8] = b"0123456789ABCDEF";
    let mut hex = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        hex.push(HEX_CHARS[(byte >> 4) as usize] as char);
        hex.push(HEX_CHARS[(byte & 0x0F) as usize] as char);
    }
    hex
}

/// Encode `s` as a PDF hex string `<AABB...>` holding a text string
/// (ISO 32000-1 §7.9.2.2): PDFDocEncoding, or UTF-16BE behind the byte-order
/// mark when the text needs it. Hex syntax needs no escaping. The signature
/// dictionary's `/Name`, `/Reason`, `/Location` and `/ContactInfo` are text
/// strings (Table 252), and every writer of them goes through here.
pub(super) fn pdf_text_hex(s: &str) -> String {
    format!("<{}>", bytes_to_hex(&crate::object::encode_pdf_text_string(s)))
}

// SignOptions is re-exported from super::types

#[cfg(test)]
#[path = "_tests/signer__tests.rs"]
mod tests;
