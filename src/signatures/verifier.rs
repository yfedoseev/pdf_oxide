//! PDF signature verification.
//!
//! This module handles verification of existing digital signatures in PDF documents.

use super::byterange::ByteRangeCalculator;
use super::types::{SignatureInfo, SignatureSubFilter, VerificationResult, VerificationStatus};
use crate::error::{Error, Result};
use crate::object::Object;

/// Verifier for PDF digital signatures.
pub struct SignatureVerifier {
    /// Trusted root certificates (DER-encoded)
    trusted_roots: Vec<Vec<u8>>,
}

impl SignatureVerifier {
    /// Create a new signature verifier.
    pub fn new() -> Self {
        Self {
            trusted_roots: Vec::new(),
        }
    }

    /// Add a trusted root certificate.
    pub fn add_trusted_root(&mut self, cert_der: Vec<u8>) {
        self.trusted_roots.push(cert_der);
    }

    /// Add multiple trusted root certificates.
    pub fn add_trusted_roots(&mut self, certs: Vec<Vec<u8>>) {
        self.trusted_roots.extend(certs);
    }

    /// Load system root certificates.
    ///
    /// **Not implemented**: always returns [`Error::Unsupported`]. Add the
    /// roots you trust with [`Self::add_trusted_root`].
    #[cfg(feature = "signatures")]
    #[deprecated(note = "not implemented; always fails. Use add_trusted_root(s)")]
    pub fn load_system_roots(&mut self) -> Result<usize> {
        Err(Error::Unsupported(
            "loading system root certificates is not implemented".to_string(),
        ))
    }

    /// Extract signature information from a signature dictionary.
    ///
    /// [`SignatureInfo::covers_whole_document`] is **always `false`** from this
    /// entry point, because deciding it requires the file length and this
    /// signature does not take one. Use
    /// [`Self::extract_signature_info_with_file_size`] for a real answer.
    ///
    /// Failing closed is the deliberate choice: an integrity assertion that
    /// cannot be evaluated must not report the reassuring value.
    pub fn extract_signature_info(&self, sig_dict: &Object) -> Result<SignatureInfo> {
        self.extract_signature_info_inner(sig_dict, None)
    }

    /// [`Self::extract_signature_info`], with the file length needed to decide
    /// whether the `/ByteRange` actually covers the document.
    pub fn extract_signature_info_with_file_size(
        &self,
        sig_dict: &Object,
        file_size: usize,
    ) -> Result<SignatureInfo> {
        self.extract_signature_info_inner(sig_dict, Some(file_size))
    }

    fn extract_signature_info_inner(
        &self,
        sig_dict: &Object,
        file_size: Option<usize>,
    ) -> Result<SignatureInfo> {
        let dict = match sig_dict {
            Object::Dictionary(d) => d,
            _ => return Err(Error::InvalidPdf("Signature must be a dictionary".to_string())),
        };

        let mut info = SignatureInfo::default();

        // /Name, /Reason, /Location and /ContactInfo are text strings
        // (Table 252, §7.9.2.2): PDFDocEncoding or UTF-16BE behind a mark.
        // Extract /Name
        if let Some(Object::String(name)) = dict.get("Name") {
            info.signer_name = Some(crate::text_string::decode_text_string(name));
        }

        // Extract /M (signing time)
        if let Some(Object::String(time)) = dict.get("M") {
            info.signing_time = Some(String::from_utf8_lossy(time).to_string());
        }

        // Extract /Reason
        if let Some(Object::String(reason)) = dict.get("Reason") {
            info.reason = Some(crate::text_string::decode_text_string(reason));
        }

        // Extract /Location
        if let Some(Object::String(location)) = dict.get("Location") {
            info.location = Some(crate::text_string::decode_text_string(location));
        }

        // Extract /ContactInfo
        if let Some(Object::String(contact)) = dict.get("ContactInfo") {
            info.contact_info = Some(crate::text_string::decode_text_string(contact));
        }

        // Extract /SubFilter
        if let Some(Object::Name(sub_filter)) = dict.get("SubFilter") {
            info.sub_filter = SignatureSubFilter::from_pdf_name(sub_filter);
        }

        // Table 252: /Cert is one certificate or an array of them.
        info.certificates = match dict.get("Cert") {
            Some(Object::String(cert)) => vec![cert.clone()],
            Some(Object::Array(certs)) => certs
                .iter()
                .filter_map(|c| c.as_string().map(<[u8]>::to_vec))
                .collect(),
            _ => Vec::new(),
        };
        if let Some(Object::Array(changes)) = dict.get("Changes") {
            if let [Some(pages), Some(altered), Some(filled)] =
                [0, 1, 2].map(|i| changes.get(i).and_then(Object::as_integer))
            {
                info.changes = Some([pages, altered, filled]);
            }
        }
        if let Some(Object::Dictionary(build)) = dict.get("Prop_Build") {
            let text = |o: Option<&Object>| match o {
                Some(Object::String(s)) => Some(crate::text_string::decode_text_string(s)),
                Some(Object::Name(n)) => Some(n.clone()),
                _ => None,
            };
            for component in ["Filter", "SubFilter", "PubSec", "App"] {
                if let Some(Object::Dictionary(c)) = build.get(component) {
                    info.build
                        .push(crate::signatures::types::SignatureBuildComponent {
                            component: component.to_string(),
                            name: text(c.get("Name")),
                            date: text(c.get("Date")),
                            revision: c.get("R").and_then(Object::as_integer),
                            revision_text: text(c.get("REx")),
                        });
                }
            }
        }
        info.auth_time = dict.get("Prop_AuthTime").and_then(Object::as_integer);
        info.auth_type = dict
            .get("Prop_AuthType")
            .and_then(Object::as_name)
            .map(str::to_string);

        // Extract /ByteRange
        if let Some(Object::Array(byte_range)) = dict.get("ByteRange") {
            info.byte_range = byte_range
                .iter()
                .filter_map(|obj| match obj {
                    Object::Integer(i) => Some(*i),
                    _ => None,
                })
                .collect();
        }

        // Does the /ByteRange actually cover the document?
        //
        // This used to read `info.byte_range.len() == 4`, which is the array's
        // *arity* — and Table 252 (`pdf.md:30623`) fixes that at "pairs of
        // integers" for every conforming signature. So it was true of every
        // well-formed /ByteRange regardless of what it covered, `[0 0 0 0]`
        // included.
        //
        // §12.8.1 says the range *should* be the entire file and that "other
        // ranges may be used" — partial coverage is **legal**. That is exactly
        // why this flag has to be right: its only job is to tell a caller which
        // of the two permitted shapes they are holding, and a predicate that
        // cannot distinguish them has no purpose.
        //
        // `ByteRange::validate_byte_range` already decides precisely this
        // property — starts at 0, ends at the file size, first range does not
        // overrun the second — and was simply never called from here.
        info.covers_whole_document = match (file_size, info.byte_range.as_slice()) {
            (Some(size), [a, b, c, d]) => {
                let range = [*a, *b, *c, *d];
                crate::signatures::ByteRangeCalculator::validate_byte_range(&range, size).is_ok()
            },
            // No file length, or not a four-element range: fail closed.
            _ => false,
        };

        // Retain /Contents (the PKCS#7/CMS SignedData blob) so higher
        // layers can parse the signer certificate / verify the
        // signature without needing a second pass through the dict.
        if let Some(Object::String(bytes)) = dict.get("Contents") {
            info.contents = Some(bytes.clone());
        }

        Ok(info)
    }

    /// Verify a signature end-to-end.
    ///
    /// Runs the RSA-PKCS#1 v1.5 signer-attributes check and the
    /// `messageDigest` content-integrity check (via
    /// [`crate::signatures::verify_signer_detached`]), then enriches
    /// the result with certificate trust, expiration, and DN metadata
    /// extracted from the embedded signer certificate.
    ///
    /// Digest algorithm is driven by the CMS blob's `signer.digest_alg`
    /// (SHA-1 / SHA-256 / SHA-384 / SHA-512), so PDFs that don't use
    /// SHA-256 — still common with PAdES — are covered.
    #[cfg(feature = "signatures")]
    pub fn verify(
        &self,
        pdf_data: &[u8],
        sig_dict: &Object,
        contents: &[u8],
    ) -> Result<VerificationResult> {
        let mut result = VerificationResult {
            signature_info: self.extract_signature_info_with_file_size(sig_dict, pdf_data.len())?,
            ..VerificationResult::default()
        };

        if result.signature_info.byte_range.len() != 4 {
            result.status = VerificationStatus::Invalid;
            result
                .messages
                .push("Invalid ByteRange: expected 4 elements".to_string());
            return Ok(result);
        }

        let byte_range: [i64; 4] = [
            result.signature_info.byte_range[0],
            result.signature_info.byte_range[1],
            result.signature_info.byte_range[2],
            result.signature_info.byte_range[3],
        ];

        // §12.8.1: the range starts the file and leaves out only the
        // /Contents value. It need not reach the end of the file: a signature
        // followed by incremental updates (a second signature, say) covers
        // the revision it signed, and is verified over that.
        if byte_range[0] != 0
            || byte_range[1] > byte_range[2]
            || !gap_is_the_contents_string(pdf_data, &byte_range)
            || !gap_holds_these_contents(pdf_data, &byte_range, contents)
        {
            result.status = VerificationStatus::Invalid;
            result.document_modified = true;
            result.messages.push(format!(
                "ByteRange validation failed: {byte_range:?} does not start at 0 and leave \
                 out exactly the /Contents string"
            ));
            return Ok(result);
        }
        if !result.signature_info.covers_whole_document {
            result.document_modified = true;
            result.messages.push(format!(
                "The signature covers the revision ending at byte {}; the file has been \
                 updated since",
                byte_range[2].saturating_add(byte_range[3])
            ));
        }

        let signed_bytes = ByteRangeCalculator::extract_signed_bytes(pdf_data, &byte_range)?;

        let (verdict, note) =
            verify_signer_by_sub_filter(&result.signature_info, contents, &signed_bytes);
        if let Some(note) = note {
            result.messages.push(note.to_string());
        }
        match verdict {
            Ok(super::cms_verify::SignerVerify::Valid) => {
                result.status = VerificationStatus::Valid;
                self.enrich_with_cert_metadata(contents, &mut result);
                // A signature over an earlier revision is valid for what it
                // signed, not for the file as it now stands.
                if result.status == VerificationStatus::Valid
                    && !result.signature_info.covers_whole_document
                {
                    result.status = VerificationStatus::ValidWithWarnings;
                }
            },
            Ok(super::cms_verify::SignerVerify::Invalid) => {
                result.status = VerificationStatus::Invalid;
                result.messages.push(
                    "Signature verification failed: signer crypto or messageDigest did not \
                     match (wrong key or tampered content)"
                        .to_string(),
                );
            },
            Ok(super::cms_verify::SignerVerify::Unknown) => {
                result.status = VerificationStatus::Unknown;
                result.messages.push(
                    "Signature could not be verified: signer uses an unsupported algorithm or \
                     the CMS blob lacks signed attributes"
                        .to_string(),
                );
            },
            Err(e) => {
                result.status = VerificationStatus::Invalid;
                result
                    .messages
                    .push(format!("Signature verification failed: {e}"));
            },
        }

        Ok(result)
    }

    /// Extract signer-cert metadata (CN, issuer, trust flag, expiry) from
    /// the CMS blob and stamp it into the result. Non-fatal: a cert that
    /// can't be parsed just leaves the fields at default and does not
    /// demote a `Valid` verdict.
    #[cfg(feature = "signatures")]
    fn enrich_with_cert_metadata(&self, contents: &[u8], result: &mut VerificationResult) {
        // `adbe.x509.rsa_sha1` carries its certificate in /Cert, every other
        // SubFilter in the CMS blob.
        let cert_der = match result.signature_info.sub_filter {
            Some(SignatureSubFilter::X509RsaSha1) => {
                result.signature_info.certificates.first().cloned()
            },
            _ => super::cms::extract_signer_certificate_der(contents).ok(),
        };
        // A signature whose certificate cannot be read has no signer to
        // trust: the crypto passed, but the verdict cannot be Valid.
        let untrusted = |result: &mut VerificationResult| {
            result.status = VerificationStatus::Unknown;
            result
                .messages
                .push("The signer's certificate could not be read".to_string());
        };
        let Some(cert_der) = cert_der else {
            untrusted(result);
            return;
        };
        use x509_parser::prelude::*;
        let Ok((_, cert)) = X509Certificate::from_der(&cert_der) else {
            untrusted(result);
            return;
        };

        result.signature_info.certificate_cn = Some(cert.subject().to_string());
        result.signature_info.certificate_issuer = Some(cert.issuer().to_string());

        // Only the signer certificate is matched against the trusted roots;
        // the path to a root is not built or checked, so `chain_valid` stays
        // "not evaluated" and the result says so.
        result.messages.push(
            "The certificate chain was not validated; only the signer certificate was \
             compared with the trusted roots"
                .to_string(),
        );
        result.certificate_trusted = self.is_certificate_trusted(&cert_der);
        if !result.certificate_trusted {
            result.status = VerificationStatus::Unknown;
            result
                .messages
                .push("Certificate is not trusted".to_string());
        }

        let now = crate::pdf_date::now_unix_secs();
        let na = cert.validity().not_after.timestamp();
        let nb = cert.validity().not_before.timestamp();
        result.certificate_expired = now > na || now < nb;
        if result.certificate_expired && result.status == VerificationStatus::Valid {
            result.status = VerificationStatus::ValidWithWarnings;
            result.messages.push("Certificate has expired".to_string());
        }
    }

    /// Check if a certificate is in the trusted roots.
    fn is_certificate_trusted(&self, cert_der: &[u8]) -> bool {
        // Simple check: is the certificate in our trusted roots?
        // A full implementation would verify the chain
        self.trusted_roots.iter().any(|root| root == cert_der)
    }

    /// Quick check if a signature appears valid (without full cryptographic verification).
    pub fn quick_check(&self, sig_dict: &Object) -> Result<bool> {
        let info = self.extract_signature_info(sig_dict)?;

        // Basic sanity checks
        let has_valid_byte_range = info.byte_range.len() == 4;
        let has_sub_filter = info.sub_filter.is_some();

        Ok(has_valid_byte_range && has_sub_filter)
    }
}

/// The signer's signature over `signed_bytes`, checked by the rules of the
/// signature's SubFilter (Table 252: each puts a different object in
/// `/Contents`), with a note when the signature lacks what its SubFilter
/// needs.
#[cfg(feature = "signatures")]
fn verify_signer_by_sub_filter(
    info: &super::SignatureInfo,
    contents: &[u8],
    signed_bytes: &[u8],
) -> (Result<super::cms_verify::SignerVerify>, Option<&'static str>) {
    match info.sub_filter {
        Some(SignatureSubFilter::Pkcs7Sha1) => {
            (super::cms_verify::verify_signer_encapsulated_sha1(contents, signed_bytes), None)
        },
        Some(SignatureSubFilter::X509RsaSha1) => match info.certificates.first() {
            Some(cert) => {
                (super::cms_verify::verify_x509_rsa_sha1(contents, cert, signed_bytes), None)
            },
            None => (
                Ok(super::cms_verify::SignerVerify::Unknown),
                Some("adbe.x509.rsa_sha1 signature without /Cert"),
            ),
        },
        Some(SignatureSubFilter::Rfc3161) => {
            (verify_document_timestamp(contents, signed_bytes), None)
        },
        _ => (super::cms_verify::verify_signer_detached(contents, signed_bytes), None),
    }
}

/// A document timestamp (`/SubFilter /ETSI.RFC3161`, ISO 32000-2 §12.8.5):
/// `/Contents` is a TimeStampToken, not a signature over the byte range.
/// The TSA's signature holds over its TSTInfo, and the TSTInfo's message
/// imprint is the hash of the bytes the `/ByteRange` names; either failing
/// makes the timestamp say nothing about this file. A token this reader
/// cannot check (a bare TSTInfo, an unsupported TSA algorithm or imprint
/// hash) is unknown, not valid.
#[cfg(feature = "signatures")]
fn verify_document_timestamp(
    contents: &[u8],
    signed_bytes: &[u8],
) -> Result<super::cms_verify::SignerVerify> {
    use super::cms_verify::SignerVerify;
    let Ok(token) = super::Timestamp::from_der(contents) else {
        return Ok(SignerVerify::Invalid);
    };
    match token.imprint_matches(signed_bytes) {
        Some(true) => {},
        Some(false) => return Ok(SignerVerify::Invalid),
        None => return Ok(SignerVerify::Unknown),
    }
    Ok(match token.verify() {
        Ok(true) => SignerVerify::Valid,
        Ok(false) => SignerVerify::Invalid,
        Err(_) => SignerVerify::Unknown,
    })
}

/// What the checks that need no trust store say of one signature over the
/// file `pdf_data` (see [`verify_detached`]).
#[cfg(feature = "signatures")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetachedVerdict {
    /// The ByteRange starts the file, leaves out exactly the `/Contents`
    /// string and reaches its end, and the signer's signature holds.
    Intact,
    /// The ByteRange or the signature does not hold.
    Invalid,
    /// The signature holds for the revision it covers, and the file has been
    /// updated since (§12.8.1): not the file as it now stands.
    Modified,
    /// The signature uses an algorithm, or lacks a part, this reader cannot
    /// check.
    Unknown,
}

/// Verify one signature over `pdf_data` without a trust store: the same
/// ByteRange rules and SubFilter routing [`SignatureVerifier::verify`]
/// applies, and the signature must cover the whole file. Every binding's
/// detached check goes through here, so none can skip a rule the verifier
/// keeps.
#[cfg(feature = "signatures")]
pub fn verify_detached(pdf_data: &[u8], info: &super::SignatureInfo) -> Result<DetachedVerdict> {
    let Some(contents) = info.contents() else {
        return Ok(DetachedVerdict::Unknown);
    };
    let br = info.byte_range();
    if br.len() != 4 {
        return Ok(DetachedVerdict::Invalid);
    }
    let byte_range: [i64; 4] = [br[0], br[1], br[2], br[3]];
    if byte_range[0] != 0
        || byte_range[1] > byte_range[2]
        || !gap_is_the_contents_string(pdf_data, &byte_range)
        || !gap_holds_these_contents(pdf_data, &byte_range, contents)
    {
        return Ok(DetachedVerdict::Invalid);
    }
    let end = byte_range[2].saturating_add(byte_range[3]);
    let whole = usize::try_from(end).is_ok_and(|e| e == pdf_data.len());
    let signed_bytes = ByteRangeCalculator::extract_signed_bytes(pdf_data, &byte_range)?;
    Ok(match verify_signer_by_sub_filter(info, contents, &signed_bytes).0? {
        super::cms_verify::SignerVerify::Valid if whole => DetachedVerdict::Intact,
        super::cms_verify::SignerVerify::Valid => DetachedVerdict::Modified,
        super::cms_verify::SignerVerify::Invalid => DetachedVerdict::Invalid,
        super::cms_verify::SignerVerify::Unknown => DetachedVerdict::Unknown,
    })
}

/// What the checks that need no trust store say of every signature in a file
/// taken together (see [`verify_all_signatures`]).
#[cfg(feature = "signatures")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DocumentSignatureVerdict {
    /// The file carries no signature: there is nothing to verify, and a
    /// reader must not take that for a verified file.
    NoSignatures,
    /// Every signature is self-consistent and the latest one covers the whole
    /// file. This is not trust: no certificate chain is validated (there is no
    /// trust store), so it says the file is as the signers left it, not who
    /// they are. What an earlier signer signed is guaranteed unchanged only
    /// where the DocMDP and FieldMDP checks pass.
    ///
    /// Limit: signatures are found from the file's current form tree. An
    /// update that removes the certification's field and `/Perms` leaves the
    /// first remaining signature as the one the checks start from, so the
    /// certification is not held against that file; earlier revisions are not
    /// searched for a signature that is no longer reachable.
    Intact,
    /// Every signature holds for the revision it covers, and the file has
    /// been updated after the latest one (§12.8.1).
    Modified,
    /// At least one signature does not hold.
    Invalid,
    /// The signatures hold, and the file was changed after its certification
    /// signature in a way the certification's permission does not allow
    /// (§12.8.2.2.2), or a field a signature's FieldMDP transform locks was
    /// changed after that signature (§12.8.2.4).
    CertificationBroken,
    /// No signature failed, but at least one could not be checked, the
    /// changes after a certification signature, or the fields a FieldMDP
    /// transform locks, could not be compared within this reader's bounds.
    Unknown,
}

/// Verify every signature of `doc` over its bytes with [`verify_detached`]
/// and combine the verdicts. A failure outranks an unknown: one signature
/// that does not hold means the file as a whole is not verified, whatever the
/// others say. A signature whose `/ByteRange` cannot be read at all is
/// invalid. The latest signature, the one whose range reaches furthest,
/// decides between [`Intact`](DocumentSignatureVerdict::Intact) and
/// [`Modified`](DocumentSignatureVerdict::Modified): every earlier signature
/// of a file signed more than once is a revision behind the file (§7.5.6).
///
/// When the document's first signature is a certification signature, the
/// changes made after it must stay within its DocMDP permission
/// (§12.8.2.2.2); see [`certification_permission`](super::certification_permission).
/// The certification and its permission are read from the revision that
/// signature covers, which later revisions cannot alter, and each later change
/// is judged by what that revision refers to, never by the keys an object
/// declares of itself. A field a signature's FieldMDP transform locks
/// (§12.8.2.4) must be as that signature's revision has it: its entries, the
/// ones it inherits, its widgets and their appearances.
///
/// UR3 usage-rights signatures are not part of the verdict: Table 258 makes
/// them grants of viewer features, not attestations of the document, and a
/// reader treats a broken one as the features withdrawn.
///
/// A verdict of `Intact` is not trust: no certificate chain is validated.
///
/// # Errors
/// An error when the document's signatures cannot be listed, or its
/// certification entry is unreadable.
#[cfg(feature = "signatures")]
pub fn verify_all_signatures(
    doc: &crate::document::PdfDocument,
) -> Result<DocumentSignatureVerdict> {
    let sigs = super::enumerate_signatures(doc)?;
    if sigs.is_empty() {
        return Ok(DocumentSignatureVerdict::NoSignatures);
    }
    // The digests are over the file's bytes as signed (§12.8.1); a file the
    // document reads is checked unchanged since it was opened as they are
    // read.
    let source = doc.source_bytes()?;
    let pdf_data: &[u8] = &source;
    let mut unknown = false;
    let mut latest: Option<(i64, DetachedVerdict)> = None;
    for info in &sigs {
        let verdict = verify_detached(pdf_data, info).unwrap_or(DetachedVerdict::Invalid);
        match verdict {
            DetachedVerdict::Invalid => return Ok(DocumentSignatureVerdict::Invalid),
            DetachedVerdict::Unknown => unknown = true,
            DetachedVerdict::Intact | DetachedVerdict::Modified => {
                let br = info.byte_range();
                let end = br
                    .get(2)
                    .zip(br.get(3))
                    .map_or(0, |(start, len)| start.saturating_add(*len));
                if latest.is_none_or(|(best, _)| end > best) {
                    latest = Some((end, verdict));
                }
            },
        }
    }

    // §12.8.2.2.2: after the digests hold, the changes made since the
    // certification signature must be ones its permission allows. Which
    // signature certifies, and with what permission, is read from the
    // revision that signature covers, which later revisions cannot alter; a
    // certification the current revision names but the signed one does not
    // hold is not one. The DocMDP signature is the document's first.
    let mut changes_unchecked = false;
    let ends: Vec<(usize, &super::SignatureInfo)> = sigs
        .iter()
        .filter_map(|info| {
            let br = info.byte_range();
            let end = br.get(2)?.checked_add(*br.get(3)?)?;
            Some((usize::try_from(end).ok()?, info))
        })
        .collect();
    if ends.len() != sigs.len() {
        return Ok(DocumentSignatureVerdict::Invalid);
    }
    if let Some(&(first_end, first)) = ends.iter().min_by_key(|(end, _)| *end) {
        if first_end > pdf_data.len() {
            return Ok(DocumentSignatureVerdict::Invalid);
        }
        // The signed revision is read from the bytes the digests were
        // checked over, not a copy of them nor a second read of the file.
        match crate::document::PdfDocument::from_shared_prefix(
            std::sync::Arc::clone(&source),
            first_end as u64,
        ) {
            Ok(signed_revision) => match super::doc_mdp::certification(&signed_revision) {
                Ok(Some(cert)) if cert.byte_range == first.byte_range() => {
                    if first_end < pdf_data.len() {
                        match super::doc_mdp::changes_after(doc, &signed_revision, cert.permission)
                        {
                            super::doc_mdp::Changes::Permitted => {},
                            super::doc_mdp::Changes::NotPermitted => {
                                return Ok(DocumentSignatureVerdict::CertificationBroken)
                            },
                            super::doc_mdp::Changes::Unchecked => changes_unchecked = true,
                        }
                    }
                },
                // A DocMDP entry naming a signature that is not the first
                // one, or one that cannot be read: not a certification this
                // reader can hold the file to.
                Ok(Some(_)) | Err(_) => changes_unchecked = true,
                Ok(None) => {},
            },
            Err(_) => changes_unchecked = true,
        }
    }
    // §12.8.2.4: a FieldMDP transform locks fields against later changes. The
    // lock is read from the revision its signature signed (an update can
    // redefine the signature's dictionary without it), and each locked field
    // is compared with that revision's.
    const MAX_SIGNED_REVISIONS: usize = 32;
    if ends.len() > MAX_SIGNED_REVISIONS {
        changes_unchecked = true;
    } else {
        for (end, info) in &ends {
            if *end >= pdf_data.len() {
                continue;
            }
            let changes = match crate::document::PdfDocument::from_shared_prefix(
                std::sync::Arc::clone(&source),
                *end as u64,
            ) {
                Ok(signed) => super::doc_mdp::field_lock_changes(doc, &signed, info.byte_range()),
                Err(_) => super::doc_mdp::Changes::Unchecked,
            };
            match changes {
                super::doc_mdp::Changes::Permitted => {},
                super::doc_mdp::Changes::NotPermitted => {
                    return Ok(DocumentSignatureVerdict::CertificationBroken)
                },
                super::doc_mdp::Changes::Unchecked => changes_unchecked = true,
            }
        }
    }
    // The checks after the digests read the document itself; a file found
    // changed meanwhile is an error, not a check left undone.
    doc.check_source_not_found_changed()?;
    if unknown || changes_unchecked {
        return Ok(DocumentSignatureVerdict::Unknown);
    }
    Ok(match latest {
        Some((_, DetachedVerdict::Modified)) => DocumentSignatureVerdict::Modified,
        _ => DocumentSignatureVerdict::Intact,
    })
}

/// Whether the bytes a /ByteRange leaves out are exactly the /Contents hex
/// string, delimiters included (§12.8.1): a range that skips anything more
/// leaves content inside the signed revision unsigned.
fn gap_is_the_contents_string(pdf_data: &[u8], byte_range: &[i64; 4]) -> bool {
    let (Ok(start), Ok(end)) = (usize::try_from(byte_range[1]), usize::try_from(byte_range[2]))
    else {
        return false;
    };
    let Some(gap) = pdf_data.get(start..end) else {
        return false;
    };
    match gap {
        [b'<', hex @ .., b'>'] => hex.iter().all(u8::is_ascii_hexdigit),
        _ => false,
    }
}

/// Whether the `/ByteRange` gap, a hex string, decodes to `contents`, the
/// signature's own `/Contents` (§7.3.4.3: an odd final digit is followed by
/// an implied 0). Trailing zero bytes, the padding a signer reserves, are
/// not significant on either side.
fn gap_holds_these_contents(pdf_data: &[u8], byte_range: &[i64; 4], contents: &[u8]) -> bool {
    let (Ok(start), Ok(end)) = (usize::try_from(byte_range[1]), usize::try_from(byte_range[2]))
    else {
        return false;
    };
    let Some([b'<', hex @ .., b'>']) = pdf_data.get(start..end) else {
        return false;
    };
    let digit = |c: u8| (c as char).to_digit(16).unwrap_or(0) as u8;
    let decoded: Vec<u8> = hex
        .chunks(2)
        .map(|pair| digit(pair[0]) << 4 | pair.get(1).map_or(0, |&c| digit(c)))
        .collect();
    let trim = |b: &[u8]| -> usize { b.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1) };
    decoded[..trim(&decoded)] == contents[..trim(contents)]
}

impl Default for SignatureVerifier {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A document timestamp proves the bytes its imprint hashes: a token for
    /// other bytes is invalid, and a token this reader cannot check (a bare
    /// TSTInfo has no TSA signature) is unknown, never valid.
    #[cfg(feature = "signatures")]
    #[test]
    fn test_a_document_timestamp_must_stamp_the_bytes_it_is_checked_against() {
        use super::super::cms_verify::SignerVerify;
        // The fixture's imprint is the SHA-256 of "abc".
        let token = super::super::timestamp::tests::BARE_TST_INFO;
        assert_eq!(verify_document_timestamp(token, b"abd").unwrap(), SignerVerify::Invalid);
        assert_eq!(verify_document_timestamp(token, b"abc").unwrap(), SignerVerify::Unknown);
        assert_eq!(
            verify_document_timestamp(b"not a token", b"abc").unwrap(),
            SignerVerify::Invalid
        );
    }

    /// Certificate chains are not validated: no trust roots can be loaded,
    /// as the module documentation says.
    #[cfg(feature = "signatures")]
    #[test]
    #[allow(deprecated)]
    fn test_no_trust_roots_are_loaded_so_chains_are_not_validated() {
        assert!(matches!(
            SignatureVerifier::new().load_system_roots(),
            Err(Error::Unsupported(_))
        ));
    }

    /// §12.8.1: the bytes a /ByteRange leaves out are the /Contents hex
    /// string and nothing else.
    #[test]
    fn test_gap_must_be_exactly_the_contents_string() {
        let data = b"0123<ABCD>5678";
        assert!(gap_is_the_contents_string(data, &[0, 4, 10, 4]));
        assert!(!gap_is_the_contents_string(data, &[0, 3, 10, 4]), "one byte more");
        assert!(!gap_is_the_contents_string(data, &[0, 4, 11, 3]), "one byte more");
        assert!(!gap_is_the_contents_string(b"0123<AB) >5678", &[0, 4, 10, 4]), "not hex");
        assert!(!gap_is_the_contents_string(data, &[0, 4, 99, 4]), "past the end");
        assert!(!gap_is_the_contents_string(data, &[0, -1, 10, 4]));
    }
    use std::collections::HashMap;

    fn make_sig_dict() -> Object {
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("Sig".to_string()));
        dict.insert("Filter".to_string(), Object::Name("Adobe.PPKLite".to_string()));
        dict.insert("SubFilter".to_string(), Object::Name("adbe.pkcs7.detached".to_string()));
        dict.insert("Name".to_string(), Object::String(b"Test Signer".to_vec()));
        dict.insert("Reason".to_string(), Object::String(b"Testing".to_vec()));
        dict.insert("Location".to_string(), Object::String(b"Test City".to_vec()));
        dict.insert("M".to_string(), Object::String(b"D:20240101120000Z".to_vec()));
        dict.insert(
            "ByteRange".to_string(),
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(100),
                Object::Integer(200),
                Object::Integer(50),
            ]),
        );
        Object::Dictionary(dict)
    }

    #[test]
    fn test_extract_signature_info() {
        let verifier = SignatureVerifier::new();
        let sig_dict = make_sig_dict();

        let info = verifier.extract_signature_info(&sig_dict).unwrap();

        assert_eq!(info.signer_name, Some("Test Signer".to_string()));
        assert_eq!(info.reason, Some("Testing".to_string()));
        assert_eq!(info.location, Some("Test City".to_string()));
        assert_eq!(info.sub_filter, Some(SignatureSubFilter::Pkcs7Detached));
        assert_eq!(info.byte_range, vec![0, 100, 200, 50]);

        // This assertion used to read `assert!(info.covers_whole_document)`,
        // and it was pinning the defect: `[0 100 200 50]` covers bytes
        // 0..100 and 200..250, and the flag was true only because the array has
        // four elements. `extract_signature_info` takes no file length, so it
        // now fails closed.
        assert!(
            !info.covers_whole_document,
            "the length-less entry point cannot decide coverage and must not \
             claim it"
        );

        // Given the length, the same range is decided rather than assumed: it
        // covers a 250-byte file exactly, and nothing longer.
        let sized = verifier
            .extract_signature_info_with_file_size(&sig_dict, 250)
            .unwrap();
        assert!(sized.covers_whole_document, "0..100 + 200..250 spans 250 bytes");
        let longer = verifier
            .extract_signature_info_with_file_size(&sig_dict, 981)
            .unwrap();
        assert!(!longer.covers_whole_document, "the same range leaves bytes 250..981 unsigned");
    }

    #[test]
    fn test_quick_check_valid() {
        let verifier = SignatureVerifier::new();
        let sig_dict = make_sig_dict();

        let result = verifier.quick_check(&sig_dict).unwrap();
        assert!(result);
    }

    #[test]
    fn test_quick_check_missing_byte_range() {
        let verifier = SignatureVerifier::new();
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("Sig".to_string()));
        dict.insert("SubFilter".to_string(), Object::Name("adbe.pkcs7.detached".to_string()));
        let sig_dict = Object::Dictionary(dict);

        let result = verifier.quick_check(&sig_dict).unwrap();
        assert!(!result);
    }

    /// A one-page file, signed with the test certificate.
    fn signed_page() -> Vec<u8> {
        let content = "BT /F1 12 Tf 72 700 Td (Signed) Tj ET";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_string(),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let p12 =
            std::fs::read("tests/fixtures/test_signing.p12").expect("test fixture must exist");
        let credentials =
            super::super::SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
        super::super::sign_pdf_bytes(&pdf, &credentials, super::super::SignOptions::default())
            .expect("signing")
    }

    fn first_signature(pdf: &[u8]) -> SignatureInfo {
        let doc = crate::PdfDocument::from_bytes(pdf.to_vec()).expect("the file opens");
        super::super::enumerate_signatures(&doc)
            .expect("signatures")
            .remove(0)
    }

    /// §12.8.1: a signature vouches for the revision its /ByteRange covers.
    /// The file as signed is intact; bytes after that revision make it
    /// modified; a changed signed byte makes it invalid.
    #[test]
    fn test_the_detached_verdict_tells_intact_modified_and_invalid_apart() {
        let signed = signed_page();
        let info = first_signature(&signed);
        assert_eq!(verify_detached(&signed, &info).unwrap(), DetachedVerdict::Intact);

        let mut appended = signed.clone();
        appended.extend_from_slice(b"% a later revision\n");
        assert_eq!(verify_detached(&appended, &info).unwrap(), DetachedVerdict::Modified);

        let mut altered = signed.clone();
        let at = altered
            .windows(6)
            .position(|w| w == b"Signed")
            .expect("page text");
        altered[at] = b'X';
        assert_eq!(verify_detached(&altered, &info).unwrap(), DetachedVerdict::Invalid);
    }

    /// The bytes a /ByteRange leaves out must be the /Contents string: a
    /// range that starts after the first byte of the file is refused.
    #[test]
    fn test_the_detached_verdict_refuses_a_range_that_skips_the_file_start() {
        let signed = signed_page();
        let mut info = first_signature(&signed);
        let br = info.byte_range.clone();
        info.byte_range = vec![1, br[1] - 1, br[2], br[3]];
        assert_eq!(verify_detached(&signed, &info).unwrap(), DetachedVerdict::Invalid);
    }

    /// The gap must be this signature's own `/Contents`, not some other hex
    /// string of the same length.
    #[test]
    fn test_the_gap_must_hold_the_signatures_own_contents() {
        let data = b"0123<ABCD00>5678";
        assert!(gap_holds_these_contents(data, &[0, 4, 12, 4], &[0xAB, 0xCD]));
        assert!(gap_holds_these_contents(data, &[0, 4, 12, 4], &[0xAB, 0xCD, 0, 0]));
        assert!(!gap_holds_these_contents(data, &[0, 4, 12, 4], &[0xAB, 0xCE]));
        assert!(gap_holds_these_contents(b"<ABC>", &[0, 0, 5, 0], &[0xAB, 0xC0]), "odd digit");
    }

    /// §12.8.1: the full verifier, like the detached verdict, refuses a file
    /// whose `/ByteRange` gap holds some other hex string than the
    /// `/Contents` it is asked to verify.
    #[test]
    fn test_verify_refuses_a_gap_that_is_not_the_signatures_own_contents() {
        let signed = signed_page();
        let info = first_signature(&signed);
        let contents = info.contents().expect("/Contents").to_vec();
        let br = info.byte_range().to_vec();
        let mut d = std::collections::HashMap::new();
        d.insert("Type".to_string(), Object::Name("Sig".to_string()));
        d.insert("Filter".to_string(), Object::Name("Adobe.PPKLite".to_string()));
        d.insert("SubFilter".to_string(), Object::Name("adbe.pkcs7.detached".to_string()));
        d.insert(
            "ByteRange".to_string(),
            Object::Array(br.iter().map(|i| Object::Integer(*i)).collect()),
        );
        d.insert("Contents".to_string(), Object::String(contents.clone()));
        let dict = Object::Dictionary(d);
        // Trust the test certificate, so the verdict is the signature's.
        let p12 =
            std::fs::read("tests/fixtures/test_signing.p12").expect("test fixture must exist");
        let credentials =
            super::super::SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
        let mut verifier = SignatureVerifier::new();
        verifier.add_trusted_root(credentials.certificate.clone());
        let intact = verifier.verify(&signed, &dict, &contents).unwrap();
        assert_ne!(intact.status, VerificationStatus::Invalid, "{intact:?}");

        let mut altered = signed.clone();
        let (start, end) = (br[1] as usize + 1, br[2] as usize - 1);
        altered[start..end].fill(b'0');
        let r = verifier.verify(&altered, &dict, &contents).unwrap();
        assert_eq!(r.status, VerificationStatus::Invalid, "{r:?}");
    }

    #[test]
    fn test_trusted_roots() {
        let mut verifier = SignatureVerifier::new();
        let test_cert = vec![1, 2, 3, 4];

        assert!(!verifier.is_certificate_trusted(&test_cert));

        verifier.add_trusted_root(test_cert.clone());
        assert!(verifier.is_certificate_trusted(&test_cert));
    }
}
