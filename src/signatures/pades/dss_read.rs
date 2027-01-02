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
use crate::document::{PdfDocument, Resolved};
use crate::error::{Error, Result};
use crate::limits::Allowance;
use crate::object::{Object, ObjectRef};
use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::Arc;

/// Resolves an indirect reference to its target object (returns `None`
/// for a dangling reference). A direct (non-reference) object passes
/// through unchanged at the call sites.
type Resolver<'a> = dyn Fn(ObjectRef) -> Option<Object> + 'a;

/// The most bytes the validation data of one store comes to. Any number of `/VRI`
/// entries may name one array of certificates, and each has its own copy.
const MAX_STORE_BYTES: usize = if cfg!(test) {
    1024 * 1024
} else {
    512 * 1024 * 1024
};

/// Parse a resolved `/DSS` dictionary object into a
/// [`DocumentSecurityStore`]. `resolve` follows indirect references to
/// stream / sub-dictionary objects.
///
/// A store of more than 512 MiB of validation data reads as empty;
/// [`read_dss`] refuses it with an error.
pub fn parse_dss(dss: &Object, resolve: &Resolver) -> DocumentSecurityStore {
    let load = |r: ObjectRef| resolve(r).map(Arc::new);
    StoreReader::of(&load).store(dss).unwrap_or_else(|| {
        log::warn!("the /DSS holds more than {MAX_STORE_BYTES} bytes; it is not read");
        DocumentSecurityStore::default()
    })
}

/// Reads a store; every reading is `None` once it took [`MAX_STORE_BYTES`].
struct StoreReader<'a> {
    load: &'a dyn Fn(ObjectRef) -> Option<Arc<Object>>,
    allowance: Allowance,
    /// The streams that could not be decoded: one is tried once.
    unreadable: RefCell<HashSet<ObjectRef>>,
}

impl<'a> StoreReader<'a> {
    fn of(load: &'a dyn Fn(ObjectRef) -> Option<Arc<Object>>) -> Self {
        Self {
            load,
            allowance: Allowance::of(MAX_STORE_BYTES),
            unreadable: RefCell::default(),
        }
    }

    /// Follow one level of indirection if `o` is a reference.
    fn deref<'o>(&self, o: &'o Object) -> Option<Resolved<'o>> {
        match o.as_reference() {
            Some(r) => (self.load)(r).map(Resolved::Shared),
            None => Some(Resolved::Borrowed(o)),
        }
    }

    /// Decode an array of (usually indirect) stream objects to their raw
    /// DER bodies. Unreadable / non-stream entries are skipped (a partial
    /// DSS is still useful; never panic on a malformed store).
    fn streams(&self, array: Option<&Object>) -> Option<Vec<Vec<u8>>> {
        let mut out = Vec::new();
        let array = array.and_then(|array| self.deref(array));
        let array = array.as_deref().and_then(Object::as_array);
        for item in array.map(Vec::as_slice).unwrap_or_default() {
            if !self.allowance.take(std::mem::size_of::<Vec<u8>>()) {
                return None;
            }
            let named = item.as_reference();
            if named.is_some_and(|r| self.unreadable.borrow().contains(&r)) {
                continue;
            }
            let stream = self.deref(item);
            // Each read of it may decrypt all of it, whatever it decodes to.
            let stored = match stream.as_deref() {
                Some(Object::Stream { data, .. }) => data.len(),
                _ => 0,
            };
            let bytes = stream.and_then(|o| o.decode_stream_data().ok());
            if let (None, Some(named)) = (&bytes, named) {
                self.unreadable.borrow_mut().insert(named);
            }
            if let Some(bytes) = bytes.filter(|bytes| !bytes.is_empty()) {
                if !self.allowance.take(bytes.len().max(stored)) {
                    return None;
                }
                out.push(bytes);
            }
        }
        Some(out)
    }

    fn store(&self, dss: &Object) -> Option<DocumentSecurityStore> {
        let Some(d) = dss.as_dict() else {
            return Some(DocumentSecurityStore::default());
        };
        let mut store = DocumentSecurityStore {
            certificates: self.streams(d.get("Certs"))?,
            crls: self.streams(d.get("CRLs"))?,
            ocsp_responses: self.streams(d.get("OCSPs"))?,
            vri: Vec::new(),
        };
        let vri = d.get("VRI").and_then(|o| self.deref(o));
        let Some(vri) = vri.as_deref().and_then(Object::as_dict) else {
            return Some(store);
        };
        // By digest: a dictionary's entries carry no order (§7.3.7), and
        // iterating the HashMap listed the same DSS differently per parse.
        let mut entries: Vec<(&String, &Object)> = vri.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        for (key, entry) in entries {
            // The /Type key (if present) is not a VRI entry.
            if key == "Type" {
                continue;
            }
            let entry = self.deref(entry);
            let Some(entry) = entry.as_deref().and_then(Object::as_dict) else {
                continue;
            };
            let time = entry.get("TU").and_then(Object::as_string);
            if !self.allowance.take(time.map_or(0, <[u8]>::len)) {
                return None;
            }
            store.vri.push(VriEntry {
                signature_digest: key.clone(),
                certificates: self.streams(entry.get("Cert"))?,
                crls: self.streams(entry.get("CRL"))?,
                ocsp_responses: self.streams(entry.get("OCSP"))?,
                timestamp: time.map(|b| String::from_utf8_lossy(b).into_owned()),
            });
        }
        Some(store)
    }
}

/// Read the Document Security Store from a parsed PDF, if present.
///
/// `Ok(None)` when the Catalog has no `/DSS` (the common, non-LTV case).
///
/// # Errors
/// [`crate::error::Error`] if the Catalog cannot be loaded, or the store holds
/// more than 512 MiB of validation data.
pub fn read_dss(doc: &PdfDocument) -> Result<Option<DocumentSecurityStore>> {
    let catalog = doc.catalog_shared()?;
    let Some(cat) = catalog.as_dict() else {
        return Ok(None);
    };
    let Some(dss_ref) = cat.get("DSS") else {
        return Ok(None);
    };
    let load = |r: ObjectRef| {
        let named = Object::Reference(r);
        Some(doc.resolve_in_the_clear(&named).ok()?.into_shared())
    };
    let reader = StoreReader::of(&load);
    let Some(dss) = reader.deref(dss_ref) else {
        return Ok(None);
    };
    let store = reader.store(&dss).ok_or_else(|| {
        Error::InvalidPdf(format!("the /DSS holds more than {MAX_STORE_BYTES} bytes"))
    })?;
    if store.is_empty() {
        Ok(None)
    } else {
        Ok(Some(store))
    }
}

#[cfg(test)]
#[path = "_tests/dss_read__tests.rs"]
mod tests;
