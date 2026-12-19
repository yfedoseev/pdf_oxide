//! Where a signature goes and what the document asks of it.
//!
//! A document prepared for signing holds an empty signature field (ISO
//! 32000-1:2008 §12.7.4.5) whose seed value dictionary `/SV` (Table 234)
//! constrains how it is signed and whose lock dictionary `/Lock` (Table 233)
//! names the fields that stay as they are once it is signed. A signature may
//! also certify the document (§12.8.2.2): its `/Reference` array then holds a
//! `DocMDP` transform that says what may change afterwards.
//!
//! [`SignTarget`] says which of these the caller wants; [`SignPlan`] is what
//! the document and the options allow, resolved before a byte is written, so
//! that a constraint the signature cannot meet ends the signing with an error
//! instead of a signature the field's author forbade.

use super::doc_mdp::DocMdpPermission;
use super::types::SignOptions;
use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::object::{Object, ObjectRef};
use std::collections::{HashMap, HashSet};

/// Where a signature goes, and whether it certifies the document.
///
/// The default is the plain signature [`sign_pdf_bytes`](super::sign_pdf_bytes)
/// writes: a new invisible field on the first page, no certification.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct SignTarget {
    field: Option<String>,
    certification: Option<DocMdpPermission>,
}

impl SignTarget {
    /// A new, invisible signature field.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sign into the existing, empty signature field with this fully
    /// qualified name (§12.7.3.2: the names of its ancestors and its own,
    /// joined by periods). The field's seed values and lock are honoured.
    #[must_use]
    pub fn into_field(mut self, name: impl Into<String>) -> Self {
        self.field = Some(name.into());
        self
    }

    /// Certify the document: the signature is the author's, and `permission`
    /// says what may change after it (§12.8.2.2). A document can carry one
    /// certification signature, and it must be the first signature.
    #[must_use]
    pub fn certified(mut self, permission: DocMdpPermission) -> Self {
        self.certification = Some(permission);
        self
    }
}

/// An existing signature field to sign into.
pub(crate) struct ExistingField {
    pub reference: ObjectRef,
    pub dict: HashMap<String, Object>,
}

/// The fields a signature locks (Table 233, copied into its FieldMDP
/// transform parameters, §12.8.2.4).
pub(crate) struct FieldLock {
    pub action: String,
    pub fields: Vec<Vec<u8>>,
}

/// What the signing will do, resolved against the document.
pub(crate) struct SignPlan {
    pub root: ObjectRef,
    pub field: Option<ExistingField>,
    pub certification: Option<DocMdpPermission>,
    pub lock: Option<FieldLock>,
}

impl SignPlan {
    /// The plain signature: no field of the document's, no certification.
    pub fn plain(doc: &PdfDocument) -> Result<Self> {
        Ok(Self {
            root: root_of(doc)?,
            field: None,
            certification: None,
            lock: None,
        })
    }

    /// Resolve `target` against `doc` and check `opts` against the field's
    /// seed values. Every constraint a signature cannot meet is an error.
    pub fn resolve(doc: &PdfDocument, opts: &SignOptions, target: &SignTarget) -> Result<Self> {
        let mut plan = Self::plain(doc)?;
        let mut seed_certification = None;
        if let Some(name) = &target.field {
            let field = find_signature_field(doc, name)?;
            if field
                .dict
                .get("V")
                .is_some_and(|v| !matches!(v, Object::Null))
            {
                return Err(Error::InvalidOperation(format!(
                    "the signature field {name:?} is already signed"
                )));
            }
            if let Some(sv) = field.dict.get("SV") {
                let sv = doc.resolve_object(sv)?;
                let sv = sv.as_dict().ok_or_else(|| {
                    Error::InvalidPdf(format!(
                        "the seed value of field {name:?} is not a dictionary"
                    ))
                })?;
                seed_certification = check_seed_values(doc, sv, opts, name)?;
            }
            if let Some(lock) = field.dict.get("Lock") {
                let lock = doc.resolve_object(lock)?;
                let lock = lock.as_dict().ok_or_else(|| {
                    Error::InvalidPdf(format!("the lock of field {name:?} is not a dictionary"))
                })?;
                // The lock's own `/P` (ISO 32000-2) is the permission of the
                // fields it locks, not a DocMDP certification of the document;
                // it is not read.
                plan.lock = Some(parse_lock(doc, lock, name)?);
            }
            plan.field = Some(field);
        }

        plan.certification = match (target.certification, seed_certification) {
            (Some(asked), Some(seeded)) if asked != seeded => {
                return Err(Error::InvalidOperation(format!(
                    "the field's seed values certify with /P {}, not the requested /P {}",
                    seeded.p(),
                    asked.p()
                )))
            },
            (asked, seeded) => asked.or(seeded),
        };
        if plan.certification.is_some() {
            // §12.8.2.2.1: one DocMDP signature, and the first signed field.
            if super::doc_mdp::certification(doc)?.is_some()
                || !super::enumerate_signatures(doc)?.is_empty()
            {
                return Err(Error::InvalidOperation(
                    "a certification signature must be the first signature of the document".into(),
                ));
            }
        }
        Ok(plan)
    }
}

fn root_of(doc: &PdfDocument) -> Result<ObjectRef> {
    doc.trailer()
        .as_dict()
        .and_then(|t| t.get("Root"))
        .and_then(Object::as_reference)
        .ok_or_else(|| Error::InvalidPdf("trailer /Root is not a reference".into()))
}

/// The empty signature field named `name`, found through the interactive
/// form's `/Fields` (§12.7.3.2). The field must be an indirect object, since
/// the signature is an incremental update of it.
fn find_signature_field(doc: &PdfDocument, name: &str) -> Result<ExistingField> {
    const MAX_DEPTH: usize = 64;
    let catalog = doc.catalog()?;
    let form = catalog
        .as_dict()
        .and_then(|c| c.get("AcroForm"))
        .map(|f| doc.resolve_object(f))
        .transpose()?;
    let fields = form
        .as_ref()
        .and_then(Object::as_dict)
        .and_then(|f| f.get("Fields"))
        .map(|f| doc.resolve_object(f))
        .transpose()?;
    let Some(Object::Array(fields)) = fields else {
        return Err(Error::InvalidOperation(
            "the document has no interactive form fields to sign into".into(),
        ));
    };

    // (entry, qualified name of its parent, field type in force above it, depth)
    let mut pending: Vec<(Object, String, Option<String>, usize)> = fields
        .into_iter()
        .rev()
        .map(|f| (f, String::new(), None, 0))
        .collect();
    let mut entered: HashSet<ObjectRef> = HashSet::new();
    while let Some((entry, prefix, inherited_type, depth)) = pending.pop() {
        if depth > MAX_DEPTH {
            return Err(Error::InvalidPdf(format!(
                "AcroForm field tree deeper than {MAX_DEPTH} levels"
            )));
        }
        let reference = entry.as_reference();
        if let Some(r) = reference {
            if !entered.insert(r) {
                continue;
            }
        }
        let resolved = doc.resolve_object(&entry)?;
        let Some(dict) = resolved.as_dict() else {
            continue;
        };
        let own = dict
            .get("T")
            .and_then(|t| doc.resolve_object(t).ok())
            .and_then(|t| t.as_string().map(crate::text_string::decode_text_string));
        let qualified = match &own {
            Some(t) if prefix.is_empty() => t.clone(),
            Some(t) => format!("{prefix}.{t}"),
            None => prefix.clone(),
        };
        let field_type = match dict.get("FT").and_then(Object::as_name) {
            Some(t) => Some(t.to_string()),
            None => inherited_type.clone(),
        };
        if own.is_some() && qualified == name {
            if field_type.as_deref() != Some("Sig") {
                return Err(Error::InvalidOperation(format!(
                    "the field {name:?} is not a signature field"
                )));
            }
            let Some(reference) = reference else {
                return Err(Error::InvalidOperation(format!(
                    "the signature field {name:?} is not an indirect object, so an incremental \
                     update cannot fill it"
                )));
            };
            return Ok(ExistingField {
                reference,
                dict: dict.clone(),
            });
        }
        if let Some(kids) = dict.get("Kids") {
            if let Object::Array(kids) = doc.resolve_object(kids)? {
                pending.extend(
                    kids.into_iter()
                        .rev()
                        .map(|k| (k, qualified.clone(), field_type.clone(), depth + 1)),
                );
            }
        }
    }
    Err(Error::InvalidOperation(format!(
        "the document has no signature field named {name:?}"
    )))
}

/// A seed value dictionary's flag for entry `bit` (Table 234, bit positions
/// 1 to 7): whether that entry is a required constraint.
fn required(ff: i64, bit: u32) -> bool {
    ff & (1 << (bit - 1)) != 0
}

/// The names an array lists.
fn names_of(doc: &PdfDocument, entry: Option<&Object>) -> Result<Option<Vec<String>>> {
    let Some(entry) = entry else {
        return Ok(None);
    };
    let entry = doc.resolve_object(entry)?;
    Ok(entry.as_array().map(|items| {
        items
            .iter()
            .filter_map(|o| doc.resolve_object(o).ok())
            .filter_map(|o| o.as_name().map(str::to_string))
            .collect()
    }))
}

/// The PDF name Table 234 gives a digest method.
fn digest_method_name(digest: super::types::DigestAlgorithm) -> &'static str {
    use super::types::DigestAlgorithm::*;
    match digest {
        Sha1 => "SHA1",
        Sha256 => "SHA256",
        Sha384 => "SHA384",
        Sha512 => "SHA512",
    }
}

/// Check `opts` against the seed value dictionary `sv` of field `field`
/// (Table 234). An entry the `/Ff` flags make a required constraint must be
/// met, and one this signer cannot honour is an error; an optional entry is a
/// recommendation. Returns the certification the seed asks for, `/MDP /P` of
/// 1 to 3.
fn check_seed_values(
    doc: &PdfDocument,
    sv: &HashMap<String, Object>,
    opts: &SignOptions,
    field: &str,
) -> Result<Option<DocMdpPermission>> {
    let fail = |what: String| {
        Err(Error::InvalidOperation(format!(
            "the signature field {field:?} requires {what}"
        )))
    };
    let ff = match sv.get("Ff") {
        Some(f) => doc.resolve_object(f)?.as_integer().unwrap_or(0),
        None => 0,
    };

    if let Some(Object::Name(filter)) = sv.get("Filter") {
        if required(ff, 1) && filter != "Adobe.PPKLite" {
            return fail(format!("the signature handler {filter}, which this signer is not"));
        }
    }
    if let Some(allowed) = names_of(doc, sv.get("SubFilter"))? {
        let ours = opts.sub_filter.as_pdf_name();
        if required(ff, 2) && !allowed.iter().any(|n| n == ours) {
            return fail(format!("one of the encodings {allowed:?}, not {ours}"));
        }
    }
    if let Some(minimum) = sv.get("V") {
        let minimum = doc.resolve_object(minimum)?;
        let minimum = minimum
            .as_real()
            .or_else(|| minimum.as_integer().map(|i| i as f64));
        // Both versions the table defines are recognised here.
        if required(ff, 3) && minimum.is_some_and(|m| m > 2.0) {
            return fail(format!("a seed value parser of version {minimum:?}"));
        }
    }
    if let Some(reasons) = sv.get("Reasons") {
        let reasons = doc.resolve_object(reasons)?;
        let reasons: Vec<String> = reasons
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|o| doc.resolve_object(o).ok())
            .filter_map(|o| o.as_string().map(crate::text_string::decode_text_string))
            .collect();
        if required(ff, 4) {
            // A single period, or none, means the reason is left out.
            if reasons.is_empty() || reasons == ["."] {
                if opts.reason.is_some() {
                    return fail("no reason".to_string());
                }
            } else if !opts.reason.as_ref().is_some_and(|r| reasons.contains(r)) {
                return fail(format!("one of the reasons {reasons:?}"));
            }
        }
    }
    if required(ff, 5)
        && sv
            .get("LegalAttestation")
            .and_then(|a| doc.resolve_object(a).ok())
            .and_then(|a| a.as_array().map(|a| !a.is_empty()))
            .unwrap_or(false)
    {
        return fail("a legal attestation, which this signer does not write".to_string());
    }
    if required(ff, 6)
        && matches!(
            sv.get("AddRevInfo").map(|a| doc.resolve_object(a)),
            Some(Ok(Object::Boolean(true)))
        )
    {
        return fail("revocation information, which this signer does not add".to_string());
    }
    if let Some(allowed) = names_of(doc, sv.get("DigestMethod"))? {
        let ours = digest_method_name(opts.digest_algorithm);
        if required(ff, 7) && !allowed.iter().any(|n| n == ours) {
            return fail(format!("one of the digest methods {allowed:?}, not {ours}"));
        }
    }
    // The certificate seed (Table 235) is not checked against the signing
    // certificate; one that makes any entry required cannot be honoured.
    if let Some(seed) = sv.get("Cert") {
        let seed = doc.resolve_object(seed)?;
        let seed_ff = seed
            .as_dict()
            .and_then(|c| c.get("Ff"))
            .and_then(Object::as_integer)
            .unwrap_or(0);
        if seed_ff != 0 {
            return fail("constraints on the signing certificate, which are not checked".into());
        }
    }
    // A time stamp the signature shall have: this path embeds none.
    if let Some(stamp) = sv.get("TimeStamp") {
        let stamp = doc.resolve_object(stamp)?;
        let stamp_ff = stamp
            .as_dict()
            .and_then(|s| s.get("Ff"))
            .and_then(Object::as_integer)
            .unwrap_or(0);
        if stamp_ff == 1 {
            return fail("a time stamp, which this signer does not embed".to_string());
        }
    }

    let mdp = match sv.get("MDP") {
        Some(mdp) => {
            let mdp = doc.resolve_object(mdp)?;
            match mdp.as_dict().and_then(|d| d.get("P")) {
                Some(p) => doc.resolve_object(p)?.as_integer(),
                None => None,
            }
        },
        None => None,
    };
    match mdp {
        None | Some(0) => Ok(None),
        Some(p) => DocMdpPermission::from_p(p).map(Some).ok_or_else(|| {
            Error::InvalidPdf(format!(
                "the seed value /MDP /P {p} of field {field:?} is not 0 to 3"
            ))
        }),
    }
}

/// A lock dictionary's action and field names (Table 233).
fn parse_lock(doc: &PdfDocument, lock: &HashMap<String, Object>, field: &str) -> Result<FieldLock> {
    let action = match lock.get("Action").map(|a| doc.resolve_object(a)) {
        Some(Ok(Object::Name(a))) if matches!(a.as_str(), "All" | "Include" | "Exclude") => a,
        _ => {
            return Err(Error::InvalidPdf(format!(
                "the lock of field {field:?} has no /Action of All, Include or Exclude"
            )))
        },
    };
    let fields: Vec<Vec<u8>> = match lock.get("Fields") {
        Some(f) => doc
            .resolve_object(f)?
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|o| doc.resolve_object(o).ok())
            .filter_map(|o| o.as_string().map(<[u8]>::to_vec))
            .collect(),
        None => Vec::new(),
    };
    if action != "All" && lock.get("Fields").is_none() {
        return Err(Error::InvalidPdf(format!(
            "the lock of field {field:?} has /Action {action} and no /Fields"
        )));
    }
    Ok(FieldLock { action, fields })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_a_required_flag_is_read_from_its_bit_position() {
        // Table 234: bit 1 is Filter ... bit 7 is DigestMethod.
        assert!(required(0b1, 1));
        assert!(!required(0b1, 2));
        assert!(required(0b100_0000, 7));
        assert!(!required(0, 4));
    }

    #[test]
    fn test_digest_methods_are_named_as_the_seed_dictionary_names_them() {
        use super::super::types::DigestAlgorithm::*;
        assert_eq!(digest_method_name(Sha1), "SHA1");
        assert_eq!(digest_method_name(Sha256), "SHA256");
        assert_eq!(digest_method_name(Sha384), "SHA384");
        assert_eq!(digest_method_name(Sha512), "SHA512");
    }
}
