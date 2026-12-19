//! Compressed object streams and cross-reference streams (ISO 32000-1:2008
//! §7.5.7, §7.5.8), shared by every writer that can pack its objects.
//!
//! A writer hands [`write_objects_packed`] its objects and gets back where
//! each one went; [`write_cross_reference_stream`] then indexes them, the
//! free entries and itself, and ends the file section.

use super::object_serializer::ObjectSerializer;
use crate::error::{Error, Result};
use crate::object::Object;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;

/// How many objects go in one object stream. Fewer makes the streams compress
/// less; more makes a reader inflate more to find one object.
pub(crate) const OBJECTS_PER_OBJECT_STREAM: usize = 100;

/// One row of a cross-reference stream (§7.5.8.3, Table 18).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XrefEntry {
    /// Type 0: a free object, the number of the next free one, and the
    /// generation a new object of this number would take.
    Free {
        /// The next free object number (0 ends the list).
        next: u32,
        /// The generation the object would be reused with.
        generation: u16,
    },
    /// Type 1: an object written at a byte offset.
    Offset {
        /// The byte offset of the object's `N G obj` line.
        offset: u64,
        /// The object's generation.
        generation: u16,
    },
    /// Type 2: the `index`th object of object stream `stream`.
    Packed {
        /// The object number of the object stream.
        stream: u32,
        /// The object's index inside that stream.
        index: u32,
    },
}

/// Whether §7.5.7 lets an object of generation `generation` be stored in an
/// object stream: not a stream, generation 0, and not a signature
/// dictionary, whose `/Contents` is found and filled at a byte offset of the
/// file (§12.8.1) and so cannot be compressed. The caller excludes the
/// encryption dictionary, which it alone knows.
pub(crate) fn may_be_packed(generation: u16, object: &Object) -> bool {
    generation == 0
        && match object {
            Object::Stream { .. } => false,
            Object::Dictionary(dict) => !dict.contains_key("ByteRange"),
            _ => true,
        }
}

fn deflate(data: Vec<u8>, compress: bool) -> (Vec<u8>, bool) {
    if compress {
        use flate2::{write::ZlibEncoder, Compression};
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        if encoder.write_all(&data).is_ok() {
            if let Ok(compressed) = encoder.finish() {
                return (compressed, true);
            }
        }
    }
    (data, false)
}

/// Append `objects` (number, generation, object) to `out`.
///
/// The ones [`may_be_packed`] allows, and `stay_outside` does not hold back,
/// are packed a hundred to an object stream (§7.5.7: pairs of object number
/// and offset from `/First`, then the objects as written outside a stream,
/// deflated together when `compress`). Every other object is written at its
/// own offset by `write_indirect`, which also writes the object streams and
/// so applies the file's encryption to them: an object inside an object
/// stream is not encrypted on its own (§7.6.2), the stream holding it is.
///
/// Object streams take their numbers from `next_id`. Returns where each
/// object, object streams included, now is.
pub(crate) fn write_objects_packed(
    out: &mut Vec<u8>,
    objects: &[(u32, u16, Object)],
    stay_outside: &dyn Fn(u32) -> bool,
    next_id: &mut u32,
    compress: bool,
    write_indirect: &dyn Fn(u32, u16, &Object) -> Result<Vec<u8>>,
) -> Result<BTreeMap<u32, XrefEntry>> {
    let serializer = ObjectSerializer::compact();
    let mut entries = BTreeMap::new();
    let mut packed: Vec<(u32, Vec<u8>)> = Vec::new();
    for (id, generation, object) in objects {
        if may_be_packed(*generation, object) && !stay_outside(*id) {
            packed.push((*id, serializer.try_serialize(object)?));
        } else {
            entries.insert(
                *id,
                XrefEntry::Offset {
                    offset: out.len() as u64,
                    generation: *generation,
                },
            );
            out.extend_from_slice(&write_indirect(*id, *generation, object)?);
        }
    }

    for group in packed.chunks(OBJECTS_PER_OBJECT_STREAM) {
        let stream_id = *next_id;
        *next_id = next_id
            .checked_add(1)
            .ok_or_else(|| Error::InvalidOperation("object numbers are exhausted".into()))?;
        let (mut header, mut bodies) = (String::new(), Vec::new());
        for (index, (id, body)) in group.iter().enumerate() {
            header.push_str(&format!("{id} {} ", bodies.len()));
            bodies.extend_from_slice(body);
            bodies.push(b'\n');
            entries.insert(
                *id,
                XrefEntry::Packed {
                    stream: stream_id,
                    index: index as u32,
                },
            );
        }
        let first = header.len();
        let mut data = header.into_bytes();
        data.extend_from_slice(&bodies);
        let (data, deflated) = deflate(data, compress);
        let mut dict = HashMap::from([
            ("Type".to_string(), Object::Name("ObjStm".to_string())),
            ("N".to_string(), Object::Integer(group.len() as i64)),
            ("First".to_string(), Object::Integer(first as i64)),
            ("Length".to_string(), Object::Integer(data.len() as i64)),
        ]);
        if deflated {
            dict.insert("Filter".to_string(), Object::Name("FlateDecode".to_string()));
        }
        entries.insert(
            stream_id,
            XrefEntry::Offset {
                offset: out.len() as u64,
                generation: 0,
            },
        );
        let stream = Object::Stream {
            dict,
            data: bytes::Bytes::from(data),
        };
        out.extend_from_slice(&write_indirect(stream_id, 0, &stream)?);
    }
    Ok(entries)
}

/// Give every number below `size` that `entries` lacks a free entry, object
/// 0 included, linked in ascending order (§7.5.4: entry 0 heads the list,
/// each free entry names the next, the last names 0). A number never used is
/// not to be reused, so it takes generation 65535, as object 0 does.
pub(crate) fn add_free_entries(entries: &mut BTreeMap<u32, XrefEntry>, size: u32) {
    let free: Vec<u32> = (0..size).filter(|id| !entries.contains_key(id)).collect();
    for (i, &id) in free.iter().enumerate() {
        let next = free.get(i + 1).copied().unwrap_or(0);
        entries.insert(
            id,
            XrefEntry::Free {
                next,
                generation: 65535,
            },
        );
    }
}

/// The fewest bytes that hold `value`, and at least one.
fn byte_width(value: u64) -> usize {
    (((64 - value.leading_zeros()) as usize).div_ceil(8)).max(1)
}

/// Append the cross-reference stream object `xref_id` indexing `entries`
/// and itself, then `startxref` and `%%EOF`, and return the stream's offset.
///
/// §7.5.8.2: the stream's dictionary is the trailer, so `trailer` holds the
/// entries a trailer would (`/Root`, `/Info`, `/Encrypt`, `/ID`, `/Prev`);
/// `/Size` is `size`. The `/W` widths are the fewest bytes that hold the
/// largest offset, object-stream number and generation or index. `/Index`
/// lists the runs of consecutive numbers present when they are not the one
/// run `0..size` (an update lists only what it changed). The stream is
/// never encrypted (§7.6.1), and is deflated when `compress`.
pub(crate) fn write_cross_reference_stream(
    out: &mut Vec<u8>,
    entries: &mut BTreeMap<u32, XrefEntry>,
    xref_id: u32,
    size: u32,
    trailer: Vec<(&str, Object)>,
    compress: bool,
) -> Result<u64> {
    let xref_start = out.len() as u64;
    entries.insert(
        xref_id,
        XrefEntry::Offset {
            offset: xref_start,
            generation: 0,
        },
    );
    if entries.keys().next_back().is_some_and(|&last| last >= size) {
        return Err(Error::InvalidOperation(format!(
            "a cross-reference stream of /Size {size} cannot index object {}",
            entries.keys().next_back().copied().unwrap_or_default()
        )));
    }

    let (mut widest2, mut widest3) = (0u64, 0u64);
    for entry in entries.values() {
        let (field2, field3) = match *entry {
            XrefEntry::Free { next, generation } => (u64::from(next), u64::from(generation)),
            XrefEntry::Offset { offset, generation } => (offset, u64::from(generation)),
            XrefEntry::Packed { stream, index } => (u64::from(stream), u64::from(index)),
        };
        widest2 = widest2.max(field2);
        widest3 = widest3.max(field3);
    }
    let (w2, w3) = (byte_width(widest2), byte_width(widest3));

    let mut table = Vec::with_capacity(entries.len() * (1 + w2 + w3));
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for (&id, entry) in entries.iter() {
        match runs.last_mut() {
            Some((start, count)) if *start + *count == id => *count += 1,
            _ => runs.push((id, 1)),
        }
        let (kind, field2, field3) = match *entry {
            XrefEntry::Free { next, generation } => (0u8, u64::from(next), u64::from(generation)),
            XrefEntry::Offset { offset, generation } => (1u8, offset, u64::from(generation)),
            XrefEntry::Packed { stream, index } => (2u8, u64::from(stream), u64::from(index)),
        };
        table.push(kind);
        table.extend_from_slice(&field2.to_be_bytes()[8 - w2..]);
        table.extend_from_slice(&field3.to_be_bytes()[8 - w3..]);
    }

    let (table, deflated) = deflate(table, compress);
    let mut dict: HashMap<String, Object> = trailer
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    dict.insert("Type".to_string(), Object::Name("XRef".to_string()));
    dict.insert("Size".to_string(), Object::Integer(i64::from(size)));
    dict.insert(
        "W".to_string(),
        Object::Array(vec![
            Object::Integer(1),
            Object::Integer(w2 as i64),
            Object::Integer(w3 as i64),
        ]),
    );
    if runs != [(0, size)] {
        let index = runs
            .iter()
            .flat_map(|&(start, count)| {
                [
                    Object::Integer(i64::from(start)),
                    Object::Integer(i64::from(count)),
                ]
            })
            .collect();
        dict.insert("Index".to_string(), Object::Array(index));
    }
    dict.insert("Length".to_string(), Object::Integer(table.len() as i64));
    if deflated {
        dict.insert("Filter".to_string(), Object::Name("FlateDecode".to_string()));
    }
    let stream = Object::Stream {
        dict,
        data: bytes::Bytes::from(table),
    };
    out.extend_from_slice(
        &ObjectSerializer::compact().try_serialize_indirect(xref_id, 0, &stream)?,
    );
    write!(out, "startxref\n{xref_start}\n%%EOF\n")?;
    Ok(xref_start)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(id: u32, generation: u16, object: &Object) -> Result<Vec<u8>> {
        Ok(ObjectSerializer::compact().try_serialize_indirect(id, generation, object)?)
    }

    #[test]
    fn test_streams_and_nonzero_generations_stay_outside_object_streams() {
        let stream = Object::Stream {
            dict: HashMap::new(),
            data: bytes::Bytes::from_static(b"q Q"),
        };
        let objects = vec![
            (1, 0, Object::Integer(7)),
            (2, 0, stream),
            (3, 2, Object::Integer(8)),
            (4, 0, Object::Integer(9)),
        ];
        let mut out = Vec::new();
        let mut next = 5;
        let entries =
            write_objects_packed(&mut out, &objects, &|id| id == 4, &mut next, false, &plain)
                .unwrap();
        assert_eq!(
            entries[&1],
            XrefEntry::Packed {
                stream: 5,
                index: 0
            }
        );
        assert!(matches!(entries[&2], XrefEntry::Offset { generation: 0, .. }));
        assert!(matches!(entries[&3], XrefEntry::Offset { generation: 2, .. }));
        assert!(matches!(entries[&4], XrefEntry::Offset { .. }), "held back by the caller");
        assert!(matches!(entries[&5], XrefEntry::Offset { .. }), "the object stream itself");
        assert_eq!(next, 6);
        let text = String::from_utf8_lossy(&out);
        assert!(text.contains("/Type /ObjStm"), "{text}");
        assert!(text.contains("stream\n1 0 7\n"), "{text}");
    }

    #[test]
    fn test_a_signature_dictionary_is_not_packed() {
        let sig = Object::Dictionary(HashMap::from([(
            "ByteRange".to_string(),
            Object::Array(vec![Object::Integer(0)]),
        )]));
        assert!(!may_be_packed(0, &sig));
        assert!(may_be_packed(0, &Object::Dictionary(HashMap::new())));
    }

    #[test]
    fn test_object_streams_hold_at_most_a_hundred_objects() {
        let objects: Vec<_> = (1..=250)
            .map(|id| (id, 0, Object::Integer(id as i64)))
            .collect();
        let mut out = Vec::new();
        let mut next = 251;
        let entries =
            write_objects_packed(&mut out, &objects, &|_| false, &mut next, true, &plain).unwrap();
        assert_eq!(next, 254, "three object streams");
        assert_eq!(
            entries[&100],
            XrefEntry::Packed {
                stream: 251,
                index: 99
            }
        );
        assert_eq!(
            entries[&101],
            XrefEntry::Packed {
                stream: 252,
                index: 0
            }
        );
        assert_eq!(
            entries[&250],
            XrefEntry::Packed {
                stream: 253,
                index: 49
            }
        );
    }

    #[test]
    fn test_free_entries_form_one_ascending_list() {
        let mut entries = BTreeMap::from([(
            2,
            XrefEntry::Offset {
                offset: 9,
                generation: 0,
            },
        )]);
        add_free_entries(&mut entries, 5);
        assert_eq!(
            entries[&0],
            XrefEntry::Free {
                next: 1,
                generation: 65535
            }
        );
        assert_eq!(
            entries[&1],
            XrefEntry::Free {
                next: 3,
                generation: 65535
            }
        );
        assert_eq!(
            entries[&3],
            XrefEntry::Free {
                next: 4,
                generation: 65535
            }
        );
        assert_eq!(
            entries[&4],
            XrefEntry::Free {
                next: 0,
                generation: 65535
            }
        );
    }

    #[test]
    fn test_a_cross_reference_stream_of_a_whole_file_has_no_index() {
        let mut entries = BTreeMap::from([(
            1,
            XrefEntry::Offset {
                offset: 15,
                generation: 0,
            },
        )]);
        add_free_entries(&mut entries, 2);
        let mut out = vec![0; 40];
        write_cross_reference_stream(&mut out, &mut entries, 2, 3, vec![], false).unwrap();
        let text = String::from_utf8_lossy(&out[40..]);
        assert!(!text.contains("/Index"), "{text}");
        assert!(text.contains("/W [1 1 2]"), "{text}");
        assert!(text.ends_with("startxref\n40\n%%EOF\n"), "{text}");
    }

    #[test]
    fn test_a_cross_reference_stream_of_an_update_lists_its_runs() {
        let at = |offset| XrefEntry::Offset {
            offset,
            generation: 0,
        };
        let mut entries = BTreeMap::from([(3, at(100)), (4, at(120)), (9, at(140))]);
        let mut out = vec![0; 200];
        write_cross_reference_stream(&mut out, &mut entries, 10, 11, vec![], false).unwrap();
        let text = String::from_utf8_lossy(&out[200..]);
        assert!(text.contains("/Index [3 2 9 2]"), "{text}");
    }

    #[test]
    fn test_a_cross_reference_stream_refuses_an_object_past_its_size() {
        let mut entries = BTreeMap::new();
        let err = write_cross_reference_stream(&mut Vec::new(), &mut entries, 4, 4, vec![], false)
            .unwrap_err();
        assert!(matches!(err, Error::InvalidOperation(_)), "{err:?}");
    }
}
