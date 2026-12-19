//! The changes a certified or field-locked document permits (ISO 32000-1:2008
//! §12.8.2.2–§12.8.2.4).
//!
//! A certification signature's DocMDP transform (`/Perms /DocMDP`, Table 254)
//! states a permission level `/P`: 1 permits no change, 2 filling in forms and
//! signing, 3 those and annotations. A FieldMDP transform (Table 256) on a
//! signed signature field — in the signature's `/Reference` or the field's
//! `/Lock` — locks the fields its `/Action` and `/Fields` name.

use std::collections::HashSet;

use crate::document::PdfDocument;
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
                collect_locks(field, None, &resolve, &mut seen, &mut locks, 0);
            }
        }
        Certification { doc_mdp, locks }
    }
}

impl PdfDocument {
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
                if resolve(v)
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
            let field = resolve(&field);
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
            if let Some(kids) = d.get("Kids").map(resolve) {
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
    let field = resolve(field);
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
    if let Some(kids) = d.get("Kids").map(resolve) {
        for kid in kids.as_array().map(Vec::as_slice).unwrap_or_default() {
            collect_locks(kid, ft.clone(), resolve, seen, locks, depth + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "signatures")]
    fn test_a_lock_locks_its_fields_and_their_kids_not_their_parents() {
        let include = LockedFields::Include(vec!["grp.child".into()]);
        assert!(include.locks_field("grp.child"));
        assert!(include.locks_field("grp.child.leaf"));
        assert!(!include.locks_field("grp"), "a parent is not itself locked");
        assert!(!include.locks_field("grp.childish"));
        let exclude = LockedFields::Exclude(vec!["free".into()]);
        assert!(!exclude.locks_field("free.kid"));
        assert!(exclude.locks_field("other"));
        assert!(LockedFields::All.locks_field("anything"));
    }

    #[test]
    fn test_locked_fields_cover_by_action() {
        assert!(LockedFields::All.covers("a"));
        let include = LockedFields::Include(vec!["a".into()]);
        assert!(include.covers("a") && !include.covers("b"));
        let exclude = LockedFields::Exclude(vec!["a".into()]);
        assert!(!exclude.covers("a") && exclude.covers("b"));
    }

    /// A file whose catalog has `perms` and, when `field_sig`, a signature
    /// field whose `/V` is object 3 — the signature dictionary with a
    /// `/ByteRange`.
    fn signed(perms: &str, field_sig: bool) -> PdfDocument {
        let field = if field_sig {
            "/AcroForm << /Fields [<< /FT /Sig /T (s) /V 3 0 R >>] >>"
        } else {
            ""
        };
        let objects = [
            format!("<< /Type /Catalog /Pages 2 0 R {perms} {field} >>"),
            "<< /Type /Pages /Kids [] /Count 0 >>".to_string(),
            "<< /Type /Sig /ByteRange [0 10 20 10] /Contents <00> >>".to_string(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        PdfDocument::from_bytes(pdf).unwrap()
    }

    /// Table 258: a usage-rights signature is named by /Perms /UR3 and needs
    /// no field; a certification named by a field and /Perms is one
    /// signature.
    #[test]
    fn test_signatures_named_by_perms_are_counted_once() {
        assert_eq!(signed("/Perms << /UR3 3 0 R >>", false).signed_signature_count(), 1);
        assert_eq!(signed("/Perms << /DocMDP 3 0 R >>", true).signed_signature_count(), 1);
        assert_eq!(signed("", true).signed_signature_count(), 1);
        assert_eq!(signed("", false).signed_signature_count(), 0);
    }

    /// §12.8.2.3: a usage-rights signature enables viewer features and is not
    /// one a rewrite must keep; approval and certification signatures are.
    #[test]
    fn test_usage_rights_are_told_apart_from_attesting_signatures() {
        let ur = signed("/Perms << /UR3 3 0 R >>", false);
        assert_eq!((ur.usage_rights_signature_count(), ur.attesting_signature_count()), (1, 0));
        let cert = signed("/Perms << /DocMDP 3 0 R >>", true);
        assert_eq!((cert.usage_rights_signature_count(), cert.attesting_signature_count()), (0, 1));
        let approval = signed("", true);
        assert_eq!(approval.attesting_signature_count(), 1);
    }

    /// §12.7.3.2: a partial name names the field and its descendants, and a
    /// change to a parent reaches its locked kids.
    #[test]
    fn test_lock_on_a_parent_name_covers_its_kids() {
        let include = LockedFields::Include(vec!["grp".into()]);
        assert!(include.covers("grp.child"));
        assert!(include.covers("grp"));
        assert!(!include.covers("grpx"), "a longer partial name is another field");
        assert!(!include.covers("other.grp"));
        let kid = LockedFields::Include(vec!["grp.child".into()]);
        assert!(kid.covers("grp"), "a change to the parent reaches the locked kid");
        assert!(!kid.covers("grp.other"));
        let exclude = LockedFields::Exclude(vec!["grp".into()]);
        assert!(!exclude.covers("grp.child"));
        assert!(exclude.covers("grpx"));
    }

    /// A one-page document whose catalog carries `perms`, and whose form
    /// has a signed signature field with signature `sig_reference`.
    fn doc(perms: &str, sig_reference: &str) -> PdfDocument {
        let objects = [
            format!("<< /Type /Catalog /Pages 2 0 R {perms} /AcroForm << /Fields [4 0 R] >> >>"),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".to_string(),
            "<< /FT /Sig /T (s) /V 5 0 R >>".to_string(),
            format!("<< /Type /Sig {sig_reference} >>"),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        PdfDocument::from_bytes(pdf).unwrap()
    }

    /// Table 254: the DocMDP level is the signature's /P, 2 when absent;
    /// Table 256: a FieldMDP reference locks the fields it names.
    #[test]
    fn test_certification_reads_the_level_and_the_locks() {
        let docmdp = |p: &str| {
            format!("/Reference [<< /TransformMethod /DocMDP /TransformParams << {p} >> >>]")
        };
        let cert = doc("/Perms << /DocMDP 5 0 R >>", &docmdp("/P 1")).certification();
        assert_eq!(cert.doc_mdp, Some(1));
        let cert = doc("/Perms << /DocMDP 5 0 R >>", &docmdp("")).certification();
        assert_eq!(cert.doc_mdp, Some(2));
        let cert = doc(
            "",
            "/Reference [<< /TransformMethod /FieldMDP /TransformParams \
             << /Action /Exclude /Fields [(free)] >> >>]",
        )
        .certification();
        assert_eq!(cert.doc_mdp, None);
        assert!(cert.locks("other") && !cert.locks("free"));
        assert_eq!(doc("", "").certification(), Certification::default());
    }
}
