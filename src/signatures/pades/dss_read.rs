//! Document Security Store reader.
//!
//! Parses the Catalog `/DSS` dictionary (ISO 32000-2:2020 §12.8.4.3 /
//! ETSI EN 319 142-1): `/Certs`, `/CRLs`, `/OCSPs` are arrays of
//! indirect references to stream objects whose decoded bytes are the
//! raw DER cert / CRL / OCSP response; `/VRI` maps each signature's
//! uppercase-hex SHA-1(`/Contents`) to a per-signature validation dict.
//!
//! Read-side only — touches no signed bytes; the pure dictionary→model
//! step is split out so it is fully unit-testable against synthetic
//! objects without a real PDF (the EU DSS validator is the *writer*'s
//! conformance oracle; the reader is proven here + by a checked-in
//! reference sample).

use super::{DocumentSecurityStore, VriEntry};
use crate::document::PdfDocument;
use crate::error::Result;
use crate::object::{Object, ObjectRef};

/// Resolves an indirect reference to its target object (returns `None`
/// for a dangling reference). A direct (non-reference) object passes
/// through unchanged at the call sites.
type Resolver<'a> = dyn Fn(ObjectRef) -> Option<Object> + 'a;

/// Follow one level of indirection if `o` is a reference, else clone.
fn deref(o: &Object, resolve: &Resolver) -> Option<Object> {
    match o.as_reference() {
        Some(r) => resolve(r),
        None => Some(o.clone()),
    }
}

/// Decode an array of (usually indirect) stream objects to their raw
/// DER bodies. Unreadable / non-stream entries are skipped (a partial
/// DSS is still useful; never panic on a malformed store).
fn stream_array(arr_owner: Option<&Object>, resolve: &Resolver) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let Some(arr) = arr_owner.and_then(|o| o.as_array()) else {
        return out;
    };
    for item in arr {
        if let Some(obj) = deref(item, resolve) {
            if let Ok(bytes) = obj.decode_stream_data() {
                if !bytes.is_empty() {
                    out.push(bytes);
                }
            }
        }
    }
    out
}

/// Parse a resolved `/DSS` dictionary object into a
/// [`DocumentSecurityStore`]. `resolve` follows indirect references to
/// stream / sub-dictionary objects.
pub fn parse_dss(dss: &Object, resolve: &Resolver) -> DocumentSecurityStore {
    let mut store = DocumentSecurityStore::default();
    let Some(d) = dss.as_dict() else {
        return store;
    };

    store.certificates = stream_array(d.get("Certs"), resolve);
    store.crls = stream_array(d.get("CRLs"), resolve);
    store.ocsp_responses = stream_array(d.get("OCSPs"), resolve);

    if let Some(vri_obj) = d.get("VRI").and_then(|o| deref(o, resolve)) {
        if let Some(vri_dict) = vri_obj.as_dict() {
            // By digest: a dictionary's entries carry no order (§7.3.7), and
            // iterating the HashMap listed the same DSS differently per parse.
            let mut entries: Vec<(&String, &Object)> = vri_dict.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            for (key, val) in entries {
                // The /Type key (if present) is not a VRI entry.
                if key == "Type" {
                    continue;
                }
                let Some(entry_obj) = deref(val, resolve) else {
                    continue;
                };
                let Some(ed) = entry_obj.as_dict() else {
                    continue;
                };
                store.vri.push(VriEntry {
                    signature_digest: key.clone(),
                    certificates: stream_array(ed.get("Cert"), resolve),
                    crls: stream_array(ed.get("CRL"), resolve),
                    ocsp_responses: stream_array(ed.get("OCSP"), resolve),
                    timestamp: ed
                        .get("TU")
                        .and_then(|o| o.as_string())
                        .map(|b| String::from_utf8_lossy(b).into_owned()),
                });
            }
        }
    }
    store
}

/// Read the Document Security Store from a parsed PDF, if present.
///
/// `Ok(None)` when the Catalog has no `/DSS` (the common, non-LTV case).
///
/// # Errors
/// [`crate::error::Error`] if the Catalog cannot be loaded.
pub fn read_dss(doc: &PdfDocument) -> Result<Option<DocumentSecurityStore>> {
    let catalog = doc.catalog()?;
    let Some(cat) = catalog.as_dict() else {
        return Ok(None);
    };
    let Some(dss_ref) = cat.get("DSS") else {
        return Ok(None);
    };
    let resolve = |r: ObjectRef| doc.load_object(r).ok();
    let Some(dss) = deref(dss_ref, &resolve) else {
        return Ok(None);
    };
    let store = parse_dss(&dss, &resolve);
    if store.is_empty() {
        Ok(None)
    } else {
        Ok(Some(store))
    }
}

#[cfg(test)]
#[path = "_tests/dss_read__tests.rs"]
mod tests;
