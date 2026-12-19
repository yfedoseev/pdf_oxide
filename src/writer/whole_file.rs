//! A whole document's objects, re-laid out as a new file: packed into
//! object streams (ISO 32000-1:2008 §7.5.7, §7.5.8) or linearized (Annex F,
//! in [`super::linearized`]).

use super::object_serializer::ObjectSerializer;
use super::object_streams::{add_free_entries, write_cross_reference_stream, write_objects_packed};
use crate::encryption::EncryptionWriteHandler;
use crate::error::{Error, Result};
use crate::object::{Object, ObjectRef};
use std::collections::BTreeMap;

/// Every object of a document, with what its trailer says about it.
#[derive(Debug, Clone)]
pub(crate) struct WholeDocument {
    /// The version the header declares.
    pub version: (u8, u8),
    /// Each object by number: its generation and the object.
    pub objects: BTreeMap<u32, (u16, Object)>,
    /// The catalog (the trailer's `/Root`).
    pub root: ObjectRef,
    /// The document information dictionary (the trailer's `/Info`).
    pub info: Option<ObjectRef>,
    /// The file identifier (the trailer's `/ID`), when it has one.
    pub id: Option<(Vec<u8>, Vec<u8>)>,
}

/// The encryption a new file is written with (§7.6): its encryption
/// dictionary, the handler holding the file key, and the file identifier the
/// key was made with.
pub(crate) struct SaveEncryption {
    /// The encryption dictionary, written as an object of its own.
    pub dict: Object,
    /// Encrypts strings and streams with the file key.
    pub handler: EncryptionWriteHandler,
    /// The file identifier the key was derived from (§7.6.3.3).
    pub id: (Vec<u8>, Vec<u8>),
}

impl SaveEncryption {
    /// Serialize object `id` as the file's encryption requires. The
    /// encryption dictionary is never encrypted (§7.6.1), and an XMP
    /// metadata stream stays readable when `/EncryptMetadata` is false
    /// (Table 20); everything else is encrypted with its own number and
    /// generation (§7.6.2).
    pub(crate) fn write_indirect(
        handler: Option<&EncryptionWriteHandler>,
        encrypt_dict_id: Option<u32>,
        id: u32,
        generation: u16,
        object: &Object,
    ) -> Result<Vec<u8>> {
        let serializer = ObjectSerializer::compact();
        let metadata = matches!(object, Object::Stream { dict, .. }
            if dict.get("Type").and_then(|t| t.as_name()) == Some("Metadata"));
        match handler {
            Some(h) if Some(id) != encrypt_dict_id && (h.encrypt_metadata() || !metadata) => {
                serializer.serialize_indirect_encrypted(id, generation, object, h)
            },
            _ => Ok(serializer.try_serialize_indirect(id, generation, object)?),
        }
    }
}

/// The header line and the binary-marker comment (§7.5.2) of a file of
/// `version`.
pub(crate) fn header(version: (u8, u8)) -> Vec<u8> {
    let mut out = format!("%PDF-{}.{}\n", version.0, version.1).into_bytes();
    out.extend_from_slice(b"%\x80\x81\x82\x83\n");
    out
}

/// One past the highest object number `doc` uses.
pub(crate) fn next_free_number(doc: &WholeDocument) -> Result<u32> {
    doc.objects
        .keys()
        .next_back()
        .map_or(Some(1), |last| last.checked_add(1))
        .ok_or_else(|| Error::InvalidOperation("object numbers are exhausted".into()))
}

/// `doc` as a file whose objects other than streams are packed into
/// compressed object streams, indexed by a cross-reference stream
/// (§7.5.7, §7.5.8).
///
/// Both need PDF 1.5, so a header of an earlier version is raised to 1.5.
/// Encrypted, the encryption dictionary and the streams stay outside the
/// object streams, each object stream is encrypted as a stream, and the
/// cross-reference stream is not encrypted (§7.6.1, §7.6.2). Object numbers
/// are kept; the object streams and the cross-reference stream take the
/// numbers after the last one.
pub(crate) fn write_with_object_streams(
    doc: &WholeDocument,
    encryption: Option<&SaveEncryption>,
    compress: bool,
) -> Result<Vec<u8>> {
    let mut out = header(doc.version.max((1, 5)));
    let mut next = next_free_number(doc)?;
    let mut objects: Vec<(u32, u16, Object)> = doc
        .objects
        .iter()
        .map(|(&id, (generation, object))| (id, *generation, object.clone()))
        .collect();
    let encrypt_dict_id = encryption.map(|e| {
        let id = next;
        objects.push((id, 0, e.dict.clone()));
        id
    });
    if encrypt_dict_id.is_some() {
        next += 1;
    }
    let handler = encryption.map(|e| &e.handler);
    let write_indirect = |id: u32, generation: u16, object: &Object| {
        SaveEncryption::write_indirect(handler, encrypt_dict_id, id, generation, object)
    };
    let mut entries = write_objects_packed(
        &mut out,
        &objects,
        &|id| Some(id) == encrypt_dict_id,
        &mut next,
        compress,
        &write_indirect,
    )?;
    let xref_id = next;
    add_free_entries(&mut entries, xref_id);

    let root_generation = doc.objects.get(&doc.root.id).map_or(0, |(g, _)| *g);
    let mut trailer =
        vec![("Root", Object::Reference(ObjectRef::new(doc.root.id, root_generation)))];
    if let Some(info) = doc.info {
        trailer.push(("Info", Object::Reference(info)));
    }
    if let Some(id) = encrypt_dict_id {
        trailer.push(("Encrypt", Object::Reference(ObjectRef::new(id, 0))));
    }
    // §14.4: encrypted, the identifier the key was made with; otherwise the
    // document's permanent half and a digest of this layout as the changing
    // half, so the same document saved twice gives the same bytes.
    let (permanent, changing) = match encryption {
        Some(e) => e.id.clone(),
        None => {
            let changing = super::file_identifier(&[&out]).to_vec();
            let permanent = doc
                .id
                .as_ref()
                .map_or_else(|| changing.clone(), |(p, _)| p.clone());
            (permanent, changing)
        },
    };
    trailer.push(("ID", Object::Array(vec![Object::String(permanent), Object::String(changing)])));
    write_cross_reference_stream(&mut out, &mut entries, xref_id, xref_id + 1, trailer, compress)?;
    Ok(out)
}
