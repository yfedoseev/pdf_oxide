//! What an incremental update appended to an existing file carries over from
//! the revision it extends (ISO 32000-1:2008 §7.5.6).
//!
//! "The added trailer shall contain all the entries except the Prev entry (if
//! present) from the previous trailer, whether modified or not. In addition,
//! the added trailer dictionary shall contain a Prev entry giving the location
//! of the previous cross-reference section."

use crate::document::PdfDocument;
use crate::error::Result;
use crate::object::Object;

/// The byte offset of the previous revision's cross-reference section: the
/// value its last `startxref` names, found the way the reader finds it — a
/// window grown from the end of the file, so a file padded after `%%EOF` is
/// read as well as a tight one.
pub(crate) fn previous_xref_offset(pdf: &[u8]) -> Result<u64> {
    crate::xref::find_xref_offset(&mut std::io::Cursor::new(pdf))
}

/// The previous trailer's entries a new trailer must repeat, serialised as
/// ` /Key value` pairs: every entry but `/Size` and `/Prev`, which the update
/// writes itself, and those that describe a cross-reference *stream* rather
/// than the document (Table 17: `/Type`, `/W`, `/Index`, `/Filter`,
/// `/DecodeParms`, `/Length`) or a hybrid file's `/XRefStm` (§7.5.8.4) —
/// the update's own section is a classic table. Sorted by key, so the bytes
/// are stable.
pub(crate) fn carried_trailer_entries(doc: &PdfDocument) -> Result<String> {
    const NOT_CARRIED: &[&str] = &[
        "Size",
        "Prev",
        "Type",
        "W",
        "Index",
        "Filter",
        "DecodeParms",
        "Length",
        "XRefStm",
    ];
    let Some(trailer) = doc.trailer().as_dict() else {
        return Ok(String::new());
    };
    let serializer = crate::writer::ObjectSerializer::new();
    let mut keys: Vec<&String> = trailer
        .keys()
        .filter(|k| !NOT_CARRIED.contains(&k.as_str()))
        .collect();
    keys.sort();
    let mut out = String::new();
    for key in keys {
        let value: &Object = &trailer[key];
        out.push_str(&format!(
            " /{key} {}",
            String::from_utf8_lossy(&serializer.try_serialize(value)?)
        ));
    }
    Ok(out)
}
