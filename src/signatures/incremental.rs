//! What an incremental update appended to an existing file carries over from
//! the revision it extends (ISO 32000-1:2008 §7.5.6).
//!
//! "The added trailer shall contain all the entries except the Prev entry (if
//! present) from the previous trailer, whether modified or not. In addition,
//! the added trailer dictionary shall contain a Prev entry giving the location
//! of the previous cross-reference section."

use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::lexer::{token, Token};
use crate::object::{Object, ObjectRef};
use crate::writer::offset_bases::OffsetBases;
use std::collections::{HashMap, HashSet};

/// The byte offset of the previous revision's cross-reference section: the
/// value its last `startxref` names, found the way the reader finds it — a
/// window grown from the end of the file, so a file padded after `%%EOF` is
/// read as well as a tight one.
pub(crate) fn previous_xref_offset(pdf: &[u8]) -> Result<u64> {
    crate::xref::find_xref_offset(&mut std::io::Cursor::new(pdf))
}

/// The trailer entries an update does not repeat; see
/// [`carried_trailer_entries`].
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

/// The previous trailer's entries a new trailer must repeat, serialised as
/// ` /Key value` pairs: every entry but `/Size` and `/Prev`, which the update
/// writes itself, and those that describe a cross-reference *stream* rather
/// than the document (Table 17: `/Type`, `/W`, `/Index`, `/Filter`,
/// `/DecodeParms`, `/Length`) or a hybrid file's `/XRefStm` (§7.5.8.4) —
/// the update's own section is a classic table. Sorted by key, so the bytes
/// are stable.
pub(crate) fn carried_trailer_entries(doc: &PdfDocument) -> Result<String> {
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

/// The revision an update extends: the document as a reader shows it before
/// the update, and every object it defines or refers to.
///
/// A signer appends to a file somebody else wrote and vouches for what the
/// result shows. The update therefore takes only object numbers the file
/// never mentions, and [`Self::ensure_unchanged_by`] reads the result back.
pub(crate) struct Revision<'a> {
    doc: &'a PdfDocument,
    length: u64,
    named: Vec<ObjectRef>,
    /// The last `startxref` value.
    previous_section: u64,
    bases: OffsetBases,
}

/// What is said of an object that other bytes of the update would become a
/// part of.
fn runs_on(id: u32) -> String {
    format!("object {id} has no end in the file, and would run on into the update")
}

/// What follows the header of object `id` that `rest` begins with. The words
/// of a header may stand any white space apart, and comments (§7.2.2).
fn after_header(rest: &[u8], id: u32) -> Option<&[u8]> {
    let (rest, Token::Integer(number)) = token(rest).ok()? else {
        return None;
    };
    let (rest, Token::Integer(_)) = token(rest).ok()? else {
        return None;
    };
    let (value, Token::ObjStart) = token(rest).ok()? else {
        return None;
    };
    (number == i64::from(id)).then_some(value)
}

/// Looks for the objects of a file that do not end in it: what is appended
/// would become a part of them.
struct Ends<'a> {
    doc: &'a PdfDocument,
    pdf: &'a [u8],
    /// The bytes still to be read to find where objects end. Each of any
    /// number may run on to the end of the file.
    left: u64,
    /// Where the last object of the file begins, and its number.
    last: Option<(usize, u32)>,
}

impl<'a> Ends<'a> {
    fn of(doc: &'a PdfDocument, pdf: &'a [u8]) -> Self {
        const FREE_BYTES: u64 = 256 * 1024 * 1024;
        const TIMES_THE_FILE: u64 = 16;
        Self {
            doc,
            pdf,
            left: (pdf.len() as u64)
                .saturating_mul(TIMES_THE_FILE)
                .saturating_add(FREE_BYTES),
            last: None,
        }
    }

    /// Where the value of object `id`, read as `object`, begins: after the
    /// header the table leads to, or else the one a scan of the file finds.
    /// `None` when it is in an object stream, or there is none.
    fn value_of(&self, id: u32, object: Option<&Object>) -> Result<Option<usize>> {
        let after_header_at = |at: u64| {
            let rest = self.pdf.get(usize::try_from(at).ok()?..)?;
            Some(self.pdf.len() - after_header(rest, id)?.len())
        };
        let listed = self.doc.position_of_object(id);
        if let Some(value) = listed.and_then(after_header_at) {
            return Ok(Some(value));
        }
        if self.doc.is_in_object_stream(id) {
            return Ok(None);
        }
        let found = self.doc.scanned_position_of_object(id);
        match found.and_then(after_header_at) {
            Some(value) => Ok(Some(value)),
            None if listed.is_some() && object.is_some_and(|o| !o.is_null()) => {
                Err(Error::InvalidPdf(format!(
                    "where object {id} begins in the file cannot be told, so neither can whether \
                     it ends there"
                )))
            },
            None => Ok(None),
        }
    }

    /// Fails when the object `id`, read as `object`, does not end in the file.
    fn ensure_ends(&mut self, id: u32, object: Option<&Object>) -> Result<()> {
        let Some(value) = self.value_of(id, object)? else {
            return Ok(());
        };
        self.last = self.last.max(Some((value, id)));
        match object {
            Some(Object::Stream { dict, data }) => {
                self.ensure_data_ends(id, value, dict, data.len())
            },
            _ => self.ensure_value_ends(id, value),
        }
    }

    /// Fails when a string of the value at `value` is open to the end of the
    /// file. This reader ends an object at the header of the next, which the
    /// string may hide from one that reads on for its `)` or `>` (§7.3.4).
    fn ensure_value_ends(&mut self, id: u32, value: usize) -> Result<()> {
        let value = &self.pdf[value..];
        // Some editors leave an object with nothing in it, or a comment, where
        // one was deleted: nothing is there to run on.
        let first = crate::lexer::skip_ws(value).map_or(value, |(first, _)| first);
        let (after, is_read) = if first.starts_with(b"endobj") {
            (first, true)
        } else {
            match crate::parser::parse_object(value) {
                Ok((after, _)) => (after, true),
                Err(_) => (&[][..], false),
            }
        };
        self.left = self
            .left
            .checked_sub((value.len() - after.len()) as u64)
            .ok_or_else(|| {
                Error::InvalidPdf(
                    "the objects of the file run on past their ends again and again".into(),
                )
            })?;
        if is_read && after.trim_ascii().is_empty() {
            return Err(Error::InvalidPdf(runs_on(id)));
        }
        Ok(())
    }

    /// Fails when the `/Length` of the stream at `value`, of which `read`
    /// bytes were read, takes its data past the end of the file. This reader
    /// goes by the `endstream` it finds; one that goes by `/Length`
    /// (§7.3.8.2) would take in what is appended.
    fn ensure_data_ends(
        &self,
        id: u32,
        value: usize,
        dict: &HashMap<String, Object>,
        read: usize,
    ) -> Result<()> {
        let stated = dict
            .get("Length")
            .and_then(|length| self.doc.resolve_shared(length).ok()?.as_integer())
            .and_then(|length| usize::try_from(length).ok())
            .filter(|&stated| stated > read);
        let Some(stated) = stated else {
            return Ok(());
        };
        // The data read ends at an `endstream`, so that is where it began.
        let from = value.saturating_add(read);
        let end = self
            .pdf
            .get(from..)
            .and_then(|rest| memchr::memmem::find(rest, b"endstream"))
            .map_or(self.pdf.len(), |found| from + found);
        if (end - read).saturating_add(stated) > self.pdf.len() {
            return Err(Error::InvalidPdf(runs_on(id)));
        }
        Ok(())
    }

    /// Fails when nothing ends the last object of the file.
    fn ensure_last_ends(&self) -> Result<()> {
        let Some((value, id)) = self.last else {
            return Ok(());
        };
        let is_followed_by =
            |keyword: &[u8]| memchr::memmem::find(&self.pdf[value..], keyword).is_some();
        if is_followed_by(b"endobj") || is_followed_by(b"startxref") {
            return Ok(());
        }
        Err(Error::InvalidPdf(runs_on(id)))
    }
}

impl<'a> Revision<'a> {
    /// The revision `doc`, read from the file `pdf`.
    ///
    /// # Errors
    ///
    /// When the document is encrypted — the update's objects would be written
    /// in the clear, which §7.6.1 does not allow. When its cross-reference
    /// table places an object at or past the end of the file: there is no
    /// such object yet, and the update would put one there. And when
    /// nothing ends the file's last object, or a stream's `/Length` goes past
    /// the end of the file, so that a reader takes what follows for its rest.
    pub(crate) fn of(doc: &'a PdfDocument, pdf: &[u8]) -> Result<Self> {
        if doc.is_encrypted() {
            return Err(Error::Unsupported(
                "extending an encrypted document: the objects of the update would be written \
                 unencrypted"
                    .into(),
            ));
        }
        let mut ends = Ends::of(doc, pdf);
        let mut named: HashSet<ObjectRef> = HashSet::new();
        let mut pending = PdfDocument::find_references(doc.trailer());
        // An object the table leaves out is found by scanning the file, which
        // the first reference to one does: the list of objects can grow while
        // the references are followed.
        loop {
            pending.extend(
                doc.every_object_id()
                    .into_iter()
                    .map(|id| ObjectRef::new(id, doc.object_generation(id)))
                    .filter(|r| !named.contains(r)),
            );
            if pending.is_empty() {
                break;
            }
            while let Some(r) = pending.pop() {
                if !named.insert(r) {
                    continue;
                }
                let object = doc.load_object_shared(r);
                ends.ensure_ends(r.id, object.as_deref().ok())?;
                if let Ok(object) = object {
                    pending.extend(
                        PdfDocument::find_references(&object)
                            .into_iter()
                            .filter(|r| !named.contains(r)),
                    );
                }
            }
        }
        let mut named: Vec<ObjectRef> = named.into_iter().collect();
        named.sort_unstable_by_key(|r| (r.id, r.gen));

        let length = pdf.len() as u64;
        let is_past_the_end =
            |r: &&ObjectRef| doc.position_of_object(r.id).is_some_and(|at| at >= length);
        if let Some(r) = named.iter().find(is_past_the_end) {
            return Err(Error::InvalidPdf(format!(
                "the cross-reference table places object {} past the end of the file, where \
                 the update would be read as that object",
                r.id
            )));
        }
        ends.ensure_last_ends()?;

        let previous_section = previous_xref_offset(pdf)?;
        let bases = OffsetBases::of(doc, pdf, previous_section);
        Ok(Self {
            doc,
            length,
            named,
            previous_section,
            bases,
        })
    }

    /// `count` object numbers for an update's own objects: the first, from the
    /// trailer's `/Size` on, that the document neither defines nor refers to.
    /// A reference to an undefined object reads as null (§7.3.10) and has to
    /// go on doing so.
    ///
    /// An object the table lists at or past `/Size` "shall be ignored" (Table
    /// 15), and the update's larger `/Size` ends that for a reader that did.
    /// This reader never ignored it, and too many files have a wrong `/Size`
    /// for all of them to be refused.
    ///
    /// # Errors
    ///
    /// When the trailer has no `/Size`, or there are not that many numbers.
    pub(crate) fn unused_numbers(&self, count: usize) -> Result<Vec<u32>> {
        use crate::xref::MAX_OBJECT_NUMBER;

        let size = self
            .doc
            .trailer()
            .as_dict()
            .and_then(|t| t.get("Size"))
            .and_then(Object::as_integer)
            .ok_or_else(|| Error::InvalidPdf("the trailer has no /Size".into()))?;
        // Past the limit of Annex C.2 it is damage, not a number to go on from.
        let first = u32::try_from(size)
            .ok()
            .filter(|&size| size <= MAX_OBJECT_NUMBER)
            .unwrap_or_else(|| self.doc.highest_known_object_id().saturating_add(1))
            .max(1);
        let table = self.doc.xref_table();
        let is_named = |id: u32| {
            let at = self.named.partition_point(|r| r.id < id);
            self.named.get(at).is_some_and(|r| r.id == id)
        };
        // Nor one the file has an object of that nothing leads to.
        let reads_as_null = |id: u32| {
            let object = self.doc.load_object_shared(ObjectRef::new(id, 0));
            matches!(object.as_deref(), Ok(Object::Null) | Err(Error::ObjectNotFound(..)))
        };
        let unused: Vec<u32> = (first..=MAX_OBJECT_NUMBER)
            .filter(|&id| !is_named(id) && !table.contains(id) && reads_as_null(id))
            .take(count)
            .collect();
        if unused.len() < count {
            return Err(Error::InvalidPdf(format!(
                "the document leaves no object number up to {MAX_OBJECT_NUMBER} for the update"
            )));
        }
        Ok(unused)
    }

    /// Where the file's last cross-reference section is, as `/Prev` states it.
    pub(crate) fn previous_section(&self) -> u64 {
        self.previous_section
    }

    /// The cross-reference entry of an object of generation `gen` written at
    /// `position` in the file.
    pub(crate) fn entry(&self, position: usize, gen: u16) -> String {
        // §7.5.4: an entry is exactly 20 bytes, its end of line included.
        format!("{:010} {gen:05} n \n", position as u64 - self.bases.entries)
    }

    /// The `startxref` value for a cross-reference section written at
    /// `position` in the file.
    pub(crate) fn section_offset(&self, position: usize) -> u64 {
        position as u64 - self.bases.sections
    }

    /// Reads `updated`, this revision's file with the update appended, and
    /// fails unless it shows the same document: the same trailer entries, the
    /// objects `written` — number and position — where the update put them,
    /// and every other object as it was. An object the file leaves open at its
    /// end would take in the update, the part of it no signature covers
    /// included; a damaged table could become readable, and show another
    /// document. Gives `updated` back.
    pub(crate) fn ensure_unchanged_by(
        &self,
        updated: Vec<u8>,
        written: &[(u32, usize)],
    ) -> Result<Vec<u8>> {
        // Read in place: a signed file may be large.
        let updated = std::sync::Arc::new(updated);
        let after = PdfDocument::from_bytes(std::sync::Arc::clone(&updated))?;
        self.ensure_reads_as_before(&after, written)?;
        drop(after);
        Ok(std::sync::Arc::try_unwrap(updated).unwrap_or_else(|shared| shared.to_vec()))
    }

    fn ensure_reads_as_before(&self, after: &PdfDocument, written: &[(u32, usize)]) -> Result<()> {
        let carried = |doc: &PdfDocument| -> HashMap<String, Object> {
            let mut entries = doc.trailer().as_dict().cloned().unwrap_or_default();
            entries.retain(|key, _| !NOT_CARRIED.contains(&key.as_str()));
            entries
        };
        if carried(self.doc) != carried(after) {
            return Err(Error::InvalidPdf(
                "the file cannot be extended: with the update appended its trailer reads \
                 differently"
                    .into(),
            ));
        }
        for &(id, position) in written {
            if after.position_of_object(id) != Some(position as u64) {
                return Err(Error::InvalidPdf(format!(
                    "the file cannot be extended: the update's object {id} cannot be read back"
                )));
            }
        }

        let written: HashSet<u32> = written.iter().map(|&(id, _)| id).collect();
        let mut compared: HashSet<ObjectRef> = self.named.iter().copied().collect();
        compared.extend(
            after
                .every_object_id()
                .into_iter()
                .map(|id| ObjectRef::new(id, after.object_generation(id))),
        );
        let mut compared: Vec<ObjectRef> = compared
            .into_iter()
            .filter(|r| !written.contains(&r.id))
            .collect();
        compared.sort_unstable_by_key(|r| (r.id, r.gen));
        for r in compared {
            let same = match (self.doc.load_object_shared(r), after.load_object_shared(r)) {
                (Ok(before), Ok(after)) => before == after,
                (Err(_), Err(_)) => true,
                _ => false,
            };
            let is_inside = after
                .position_of_object(r.id)
                .is_none_or(|at| at < self.length);
            if !same || !is_inside {
                return Err(Error::InvalidPdf(format!(
                    "the file cannot be extended: with the update appended, its object {} {} \
                     reads differently",
                    r.id, r.gen
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "_tests/incremental__tests.rs"]
mod tests;
