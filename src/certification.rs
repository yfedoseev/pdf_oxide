//! The changes a certified or field-locked document permits (ISO 32000-1:2008
//! §12.8.2.2–§12.8.2.4).
//!
//! A certification signature's DocMDP transform (`/Perms /DocMDP`, Table 254)
//! states a permission level `/P`: 1 permits no change, 2 filling in forms and
//! signing, 3 those and annotations. A FieldMDP transform (Table 256) on a
//! signed signature field — in the signature's `/Reference` or the field's
//! `/Lock` — locks the fields its `/Action` and `/Fields` name.

use std::collections::HashSet;

use crate::document::{PdfDocument, Resolved};
use crate::object::Object;

/// Which fields a FieldMDP lock covers (Table 256 `/Action`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LockedFields {
    /// Every field in the document.
    All,
    /// Only the named fields (fully qualified names).
    Include(Vec<String>),
    /// Every field except the named ones.
    Exclude(Vec<String>),
}

/// Whether `name` is `field` or one of its descendants. §12.7.3.2: a
/// field's fully qualified name is its ancestors' partial names and its own,
/// joined by periods, so a name names that field and every field below it.
fn is_within(name: &str, field: &str) -> bool {
    name == field
        || name
            .strip_prefix(field)
            .is_some_and(|rest| rest.starts_with('.'))
}

impl LockedFields {
    /// Whether a change to the field `name` (fully qualified) changes a
    /// locked field.
    ///
    /// A name in `/Fields` locks that field and its descendants (§12.7.3.2:
    /// a partial name names the field and the fields below it), so
    /// `grp` locks `grp.child`; and a change to an ancestor of a locked
    /// field (`grp` when `grp.child` is locked) reaches the locked field
    /// through its kids. Under `/Exclude`, a field is free only when it is an
    /// excluded field or below one.
    pub fn covers(&self, name: &str) -> bool {
        match self {
            LockedFields::All => true,
            LockedFields::Include(names) => names
                .iter()
                .any(|n| is_within(name, n) || is_within(n, name)),
            LockedFields::Exclude(names) => !names.iter().any(|n| is_within(name, n)),
        }
    }
}

impl LockedFields {
    /// Whether the field `name` (fully qualified) is itself one of the locked
    /// fields: a named field and its descendants under `/Include`, every field
    /// but those under `/Exclude` (Table 256). Unlike [`Self::covers`], an
    /// ancestor of a locked field is not locked by it.
    #[cfg(feature = "signatures")]
    pub(crate) fn locks_field(&self, name: &str) -> bool {
        match self {
            LockedFields::All => true,
            LockedFields::Include(names) => names.iter().any(|n| is_within(name, n)),
            LockedFields::Exclude(names) => !names.iter().any(|n| is_within(name, n)),
        }
    }
}

/// The FieldMDP locks of a signature dictionary for verification: `None`
/// when a FieldMDP reference cannot be read (no `/TransformParams`, no or an
/// unknown `/Action`, Include or Exclude without a `/Fields` array), so the
/// check gives no verdict rather than letting every change through.
#[cfg(feature = "signatures")]
pub(crate) fn field_mdp_locks_checked(
    sig: &Object,
    resolve: &dyn Fn(&Object) -> Object,
) -> Option<Vec<LockedFields>> {
    let Some(refs) = sig.as_dict().and_then(|d| d.get("Reference")).map(resolve) else {
        return Some(Vec::new());
    };
    let mut locks = Vec::new();
    for r in refs.as_array().map(Vec::as_slice).unwrap_or_default() {
        let r = resolve(r);
        let Some(d) = r.as_dict() else { continue };
        if d.get("TransformMethod").and_then(Object::as_name) != Some("FieldMDP") {
            continue;
        }
        let params = resolve(d.get("TransformParams")?);
        let action = params.as_dict()?.get("Action").and_then(Object::as_name)?;
        if matches!(action, "Include" | "Exclude")
            && params
                .as_dict()?
                .get("Fields")
                .map(resolve)
                .and_then(|f| f.as_array().cloned())
                .is_none()
        {
            return None;
        }
        locks.push(lock_of(&params, resolve)?);
    }
    Some(locks)
}

/// The changes a document's signatures permit.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Certification {
    /// The DocMDP permission level `/P` (1, 2 or 3) of a certified document,
    /// `None` when it is not certified.
    pub doc_mdp: Option<u8>,
    /// The FieldMDP locks of its signed signature fields.
    pub locks: Vec<LockedFields>,
}

impl Certification {
    /// Whether a signed field's FieldMDP lock covers the field `name`.
    pub fn locks(&self, name: &str) -> bool {
        self.locks.iter().any(|l| l.covers(name))
    }
}

impl PdfDocument {
    /// The DocMDP permission level and FieldMDP field locks this document's
    /// signatures declare (§12.8.2.2–§12.8.2.4). Read only: the signatures'
    /// cryptographic validity is not checked here.
    pub fn certification(&self) -> Certification {
        let resolve = |o: &Object| self.resolve_object(o).unwrap_or_else(|_| o.clone());
        let catalog = match self.catalog() {
            Ok(c) => c,
            Err(_) => return Certification::default(),
        };
        let Some(catalog) = catalog.as_dict() else {
            return Certification::default();
        };
        let doc_mdp = catalog
            .get("Perms")
            .map(resolve)
            .and_then(|p| p.as_dict().and_then(|p| p.get("DocMDP")).cloned())
            .map(|s| resolve(&s))
            .and_then(|sig| {
                transforms(&sig, &resolve)
                    .into_iter()
                    .find(|(method, _)| method == "DocMDP")
                    .map(|(_, params)| {
                        // Table 254: /P defaults to 2.
                        params
                            .as_dict()
                            .and_then(|d| d.get("P"))
                            .map(resolve)
                            .and_then(|p| p.as_integer())
                            .filter(|p| (1..=3).contains(p))
                            .unwrap_or(2) as u8
                    })
            });
        let mut locks = Vec::new();
        let fields = catalog
            .get("AcroForm")
            .map(resolve)
            .and_then(|a| a.as_dict().and_then(|a| a.get("Fields")).cloned())
            .map(|f| resolve(&f));
        let mut seen = HashSet::new();
        if let Some(fields) = fields.as_ref().and_then(Object::as_array) {
            for field in fields {
                collect_locks(self, field, None, &resolve, &mut seen, &mut locks, 0);
            }
        }
        Certification { doc_mdp, locks }
    }
}

impl PdfDocument {
    /// `object` with a reference resolved, without a copy; the reference
    /// itself when it does not load.
    fn resolved_or_itself<'a>(&self, object: &'a Object) -> Resolved<'a> {
        self.resolve_shared(object)
            .unwrap_or(Resolved::Borrowed(object))
    }

    /// The usage-rights signatures of the catalog's `/Perms` (`/UR3`, and the
    /// older `/UR`; ISO 32000-1 §12.8.2.3, Table 258) that carry a
    /// `/ByteRange`: signatures that enable features of a viewer rather than
    /// attest the document, which a reader treats as void (not as tampering)
    /// once the document is changed.
    pub(crate) fn usage_rights_signature_count(&self) -> usize {
        let resolve = |o: &Object| self.resolve_object(o).unwrap_or_else(|_| o.clone());
        let Ok(catalog) = self.catalog() else {
            return 0;
        };
        let Some(perms) = catalog
            .as_dict()
            .and_then(|c| c.get("Perms"))
            .map(resolve)
            .and_then(|p| p.as_dict().cloned())
        else {
            return 0;
        };
        ["UR3", "UR"]
            .iter()
            .filter_map(|k| perms.get(*k))
            .filter(|sig| {
                resolve(sig)
                    .as_dict()
                    .is_some_and(|d| d.contains_key("ByteRange"))
            })
            .count()
    }

    /// The signatures a rewrite must not invalidate silently: approval
    /// signatures of `/Sig` fields and the certification (`/DocMDP`), that is
    /// [`Self::signed_signature_count`] without the usage-rights signatures.
    pub(crate) fn attesting_signature_count(&self) -> usize {
        self.count_signatures(false)
    }

    /// The number of signatures in the document: the signature dictionaries
    /// with a `/ByteRange` that a field of type `/Sig` (inherited `/FT`
    /// included) holds as its `/V`, or that the catalog's `/Perms` names
    /// (`/DocMDP`, `/UR3`), each counted once. ISO 32000-1 §12.8.1: the signature covers "the
    /// byte range of the file" that `/ByteRange` names, so any change to
    /// those bytes invalidates it.
    #[cfg(test)]
    pub(crate) fn signed_signature_count(&self) -> usize {
        self.count_signatures(true)
    }

    /// [`Self::signed_signature_count`], the usage-rights signatures counted or
    /// not. Each signature dictionary is counted once, by object: one that
    /// `/Perms` names as usage rights is a usage-rights signature wherever else
    /// it is referenced.
    fn count_signatures(&self, with_usage_rights: bool) -> usize {
        let resolve = |o: &Object| self.resolve_object(o).unwrap_or_else(|_| o.clone());
        let Ok(catalog) = self.catalog() else {
            return 0;
        };
        let fields = catalog
            .as_dict()
            .and_then(|c| c.get("AcroForm"))
            .map(resolve)
            .and_then(|a| a.as_dict().and_then(|a| a.get("Fields")).cloned())
            .map(|f| resolve(&f));
        let mut seen = HashSet::new();
        // Signature dictionaries counted, by object: a certification's is
        // both a field's /V and the catalog's /Perms /DocMDP.
        let mut signatures: HashSet<(u32, u16)> = HashSet::new();
        let mut count = 0;
        let count_signature =
            |v: &Object, signatures: &mut HashSet<(u32, u16)>, count: &mut usize| {
                if let Some(r) = v.as_reference() {
                    if !signatures.insert((r.id, r.gen)) {
                        return;
                    }
                }
                if self
                    .resolved_or_itself(v)
                    .as_dict()
                    .is_some_and(|v| v.contains_key("ByteRange"))
                {
                    *count += 1;
                }
            };
        // Table 258: the catalog's /Perms names the certification (/DocMDP)
        // and usage-rights (/UR3) signatures, which need no form field.
        if let Some(perms) = catalog
            .as_dict()
            .and_then(|c| c.get("Perms"))
            .map(resolve)
            .and_then(|p| p.as_dict().cloned())
        {
            for key in ["DocMDP", "UR3", "UR"] {
                if let Some(sig) = perms.get(key) {
                    if key == "DocMDP" || with_usage_rights {
                        count_signature(sig, &mut signatures, &mut count);
                    } else if let Some(r) = sig.as_reference() {
                        // Not counted, here or as a field's value.
                        signatures.insert((r.id, r.gen));
                    }
                }
            }
        }
        let mut pending: Vec<(Object, Option<String>, u32)> = fields
            .as_ref()
            .and_then(Object::as_array)
            .map(|f| f.iter().map(|o| (o.clone(), None, 0)).collect())
            .unwrap_or_default();
        while let Some((field, inherited_ft, depth)) = pending.pop() {
            if depth > 32 || seen.len() > 100_000 {
                continue;
            }
            if let Some(r) = field.as_reference() {
                if !seen.insert((r.id, r.gen)) {
                    continue;
                }
            }
            let field = self.resolved_or_itself(&field);
            let Some(d) = field.as_dict() else {
                continue;
            };
            let ft = d
                .get("FT")
                .and_then(Object::as_name)
                .map(str::to_string)
                .or(inherited_ft);
            if ft.as_deref() == Some("Sig") {
                if let Some(v) = d.get("V") {
                    count_signature(v, &mut signatures, &mut count);
                }
            }
            if let Some(kids) = d.get("Kids").map(|kids| self.resolved_or_itself(kids)) {
                for kid in kids.as_array().map(Vec::as_slice).unwrap_or_default() {
                    pending.push((kid.clone(), ft.clone(), depth + 1));
                }
            }
        }
        count
    }
}

/// A signature dictionary's `/Reference` transforms as (method, params).
fn transforms(sig: &Object, resolve: &dyn Fn(&Object) -> Object) -> Vec<(String, Object)> {
    let Some(refs) = sig.as_dict().and_then(|d| d.get("Reference")).map(resolve) else {
        return Vec::new();
    };
    refs.as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .filter_map(|r| {
            let r = resolve(r);
            let d = r.as_dict()?;
            let method = d.get("TransformMethod")?.as_name()?.to_string();
            let params = d.get("TransformParams").map(resolve)?;
            Some((method, params))
        })
        .collect()
}

/// A FieldMDP parameter or `/Lock` dictionary's lock, when it names one.
fn lock_of(params: &Object, resolve: &dyn Fn(&Object) -> Object) -> Option<LockedFields> {
    let d = params.as_dict()?;
    let names = || -> Vec<String> {
        d.get("Fields")
            .map(resolve)
            .and_then(|f| f.as_array().cloned())
            .unwrap_or_default()
            .iter()
            .filter_map(|n| {
                resolve(n)
                    .as_string()
                    .map(crate::optional_content::decode_pdf_text_string)
            })
            .collect()
    };
    match d.get("Action")?.as_name()? {
        "All" => Some(LockedFields::All),
        "Include" => Some(LockedFields::Include(names())),
        "Exclude" => Some(LockedFields::Exclude(names())),
        _ => None,
    }
}

/// Walk a field and its kids for signed signature fields' locks.
fn collect_locks(
    doc: &PdfDocument,
    field: &Object,
    inherited_ft: Option<String>,
    resolve: &dyn Fn(&Object) -> Object,
    seen: &mut HashSet<(u32, u16)>,
    locks: &mut Vec<LockedFields>,
    depth: u32,
) {
    if depth > 32 {
        return;
    }
    if let Some(r) = field.as_reference() {
        if !seen.insert((r.id, r.gen)) {
            return;
        }
    }
    let field = doc.resolved_or_itself(field);
    let Some(d) = field.as_dict() else {
        return;
    };
    let ft = d
        .get("FT")
        .and_then(Object::as_name)
        .map(str::to_string)
        .or(inherited_ft);
    if ft.as_deref() == Some("Sig") {
        if let Some(sig) = d.get("V").map(resolve).filter(|v| v.as_dict().is_some()) {
            locks.extend(
                transforms(&sig, resolve)
                    .into_iter()
                    .filter(|(method, _)| method == "FieldMDP")
                    .filter_map(|(_, params)| lock_of(&params, resolve)),
            );
            // Table 233 /Lock: the fields to lock once the field is signed.
            if let Some(lock) = d
                .get("Lock")
                .map(resolve)
                .and_then(|l| lock_of(&l, resolve))
            {
                if !locks.contains(&lock) {
                    locks.push(lock);
                }
            }
        }
    }
    if let Some(kids) = d.get("Kids").map(|kids| doc.resolved_or_itself(kids)) {
        for kid in kids.as_array().map(Vec::as_slice).unwrap_or_default() {
            collect_locks(doc, kid, ft.clone(), resolve, seen, locks, depth + 1);
        }
    }
}

#[cfg(test)]
#[path = "_tests/certification__tests.rs"]
mod tests;
