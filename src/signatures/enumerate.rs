//! Document-level signature enumeration.
//!
//! Walks the AcroForm /Fields array, picks out fields with /FT == /Sig,
//! resolves each /V (signature dictionary) and turns it into a
//! [`SignatureInfo`] via [`SignatureVerifier::extract_signature_info`].
//!
//! This is the precursor to full verification — it surfaces "how many
//! signatures does this document have and what do they claim" without
//! touching the embedded CMS blob. Every binding's `Signature` type
//! sits on top of this.

use super::types::SignatureInfo;
use super::verifier::SignatureVerifier;
use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::limits::Allowance;
use crate::object::Object;

/// The most bytes the signature dictionaries of a document come to together. Any
/// number of fields may name one of them, and each signature listed has its own
/// copy of its `/Contents` and its strings.
const MAX_SIGNATURE_BYTES: usize = if cfg!(test) {
    1024 * 1024
} else {
    512 * 1024 * 1024
};

/// Enumerate every signature dictionary reachable from the document's
/// AcroForm. Returns an empty vec if the PDF has no AcroForm or no
/// signature fields — not an error.
///
/// Signature fields may nest inside /Kids arrays (hierarchical
/// fields), so this walks recursively.
pub fn enumerate_signatures(doc: &PdfDocument) -> Result<Vec<SignatureInfo>> {
    // A signature's name, reason and location are encrypted strings (its
    // /Contents is not, §7.6.2): a locked document refuses.
    doc.require_strings_readable()?;
    let catalog = doc.catalog_shared()?;
    let catalog_dict = catalog
        .as_dict()
        .ok_or_else(|| Error::InvalidPdf("Catalog is not a dictionary".to_string()))?;

    let Some(acroform_ref) = catalog_dict.get("AcroForm") else {
        return Ok(Vec::new());
    };

    let acroform = doc.resolve_shared(acroform_ref)?;
    let Some(acroform_dict) = acroform.as_dict() else {
        return Ok(Vec::new());
    };

    let Some(fields_ref) = acroform_dict.get("Fields") else {
        return Ok(Vec::new());
    };
    let fields_obj = doc.resolve_shared(fields_ref)?;
    let Some(fields_array) = fields_obj.as_array() else {
        return Ok(Vec::new());
    };

    let verifier = SignatureVerifier::new();
    // Read the length once, before `doc` is borrowed mutably below.
    let file_size = usize::try_from(doc.source_len()).unwrap_or(usize::MAX);
    let mut out = Vec::new();
    let mut entered = std::collections::HashSet::new();
    let allowance = Allowance::of(MAX_SIGNATURE_BYTES);
    for field_ref in fields_array {
        walk_field(
            doc,
            field_ref,
            &verifier,
            &mut out,
            file_size,
            &mut entered,
            &allowance,
            None,
            0,
        )?;
    }
    Ok(out)
}

/// Count signatures without building the full [`SignatureInfo`] vector.
pub fn count_signatures(doc: &PdfDocument) -> Result<usize> {
    Ok(enumerate_signatures(doc)?.len())
}

/// Whether the bytes `byte_range` skips are one hex string, the form
/// `/Contents` is written in: any more would be content nobody signed.
fn leaves_out_only_a_hex_string(doc: &PdfDocument, byte_range: &[i64]) -> Result<bool> {
    let &[_, start, end, _] = byte_range else {
        return Ok(false);
    };
    let (Ok(start), Ok(length)) =
        (u64::try_from(start), usize::try_from(end.saturating_sub(start)))
    else {
        return Ok(false);
    };
    let gap = doc.read_source_range(start, length)?;
    Ok(gap.len() == length && super::verifier::is_hex_string(&gap))
}

fn walk_field(
    doc: &PdfDocument,
    field_ref: &Object,
    verifier: &SignatureVerifier,
    out: &mut Vec<SignatureInfo>,
    // The document's byte length, needed to decide whether a /ByteRange covers
    // it. Threaded through rather than recomputed, because `doc` is borrowed
    // mutably by `resolve` below.
    file_size: usize,
    // The field hierarchy is a tree (ISO 32000-1:2008 §12.7.3.1), but a
    // file can list a field among its own descendants; a field already
    // entered is not entered again, and the depth is capped, so neither a
    // cycle nor a pathological chain exhausts the stack.
    entered: &mut std::collections::HashSet<crate::object::ObjectRef>,
    allowance: &Allowance,
    // The field type in force at the parent (ISO 32000-1:2008 Table 220: /FT is
    // inheritable), for a kid that does not give its own.
    inherited_type: Option<&str>,
    depth: usize,
) -> Result<()> {
    const MAX_FIELD_DEPTH: usize = 64;
    if depth > MAX_FIELD_DEPTH {
        return Err(Error::InvalidPdf(format!(
            "AcroForm field tree deeper than {MAX_FIELD_DEPTH} levels"
        )));
    }
    if let Object::Reference(r) = field_ref {
        if !entered.insert(*r) {
            return Ok(());
        }
    }
    let field = doc.resolve_shared(field_ref)?;
    let Some(field_dict) = field.as_dict() else {
        return Ok(());
    };

    // Is this field a signature field?
    // The field's own /FT, else the one in force above it.
    let field_type: Option<String> = match field_dict.get("FT") {
        Some(Object::Name(n)) => Some(n.clone()),
        _ => inherited_type.map(str::to_string),
    };
    let is_sig = field_type.as_deref() == Some("Sig");

    if is_sig {
        if let Some(v_obj) = field_dict.get("V") {
            let sig_dict = doc.resolve_shared(v_obj)?;
            // A signature field's /V may be absent or null on a blank
            // (unsigned) signature field — skip silently in that case.
            if sig_dict.is_null() {
                return Ok(());
            }
            if !allowance.take_object(&sig_dict) {
                return Err(Error::InvalidPdf(format!(
                    "the document's signatures take more than {MAX_SIGNATURE_BYTES} bytes"
                )));
            }
            let mut info = verifier.extract_signature_info_with_file_size(&sig_dict, file_size)?;
            // The range runs from the first byte to the last; what it leaves
            // out between them has to be the signature itself (§12.8.1).
            if info.covers_whole_document {
                info.covers_whole_document = leaves_out_only_a_hex_string(doc, &info.byte_range)?;
            }
            out.push(info);
        }
    }

    // Recurse into /Kids regardless — a non-terminal field can contain
    // signature-field descendants.
    if let Some(kids_obj) = field_dict.get("Kids") {
        let kids = doc.resolve_shared(kids_obj)?;
        if let Some(kids_arr) = kids.as_array() {
            for kid in kids_arr {
                walk_field(
                    doc,
                    kid,
                    verifier,
                    out,
                    file_size,
                    entered,
                    allowance,
                    field_type.as_deref(),
                    depth + 1,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "_tests/enumerate__tests.rs"]
mod tests;
