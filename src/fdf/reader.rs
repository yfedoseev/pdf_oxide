//! FDF and XFDF readers: the field values a form-data file carries.
//!
//! The counterpart of [`FdfWriter`](super::FdfWriter) and
//! [`XfdfWriter`](super::XfdfWriter). A file is read into a flat list of
//! `(full field name, value)` entries; a field nested under a parent is named
//! `parent.child`, the way a form field's fully qualified name is built
//! (ISO 32000-1 §12.7.3.2).

use super::FdfValue;
use crate::error::{Error, Result};
use crate::object::Object;
use quick_xml::events::Event;
use quick_xml::Reader;
use std::collections::HashMap;

/// One field value read from a form-data file.
#[derive(Debug, Clone, PartialEq)]
pub struct FdfEntry {
    /// The fully qualified field name.
    pub name: String,
    /// The value the file assigns to it.
    pub value: FdfValue,
}

/// Read the field values of an FDF file (ISO 32000-1 §12.7.7).
///
/// The `/FDF` dictionary's `/Fields` array is read recursively; a field with
/// `/Kids` contributes its children under its own name, and a field with no
/// `/V` contributes nothing. FDF is ordinary PDF object syntax, so the
/// dictionary, the fields, their kids and values may each be an inline object or
/// an indirect reference to one of the file's `N G obj` bodies.
pub fn read_fdf(bytes: &[u8]) -> Result<Vec<FdfEntry>> {
    let objects = scan_objects(bytes);
    let start = find_key(bytes, b"/FDF")
        .ok_or_else(|| Error::InvalidPdf("not an FDF file: no /FDF dictionary".into()))?;
    let (_, value) = crate::parser::parse_object(&bytes[start..])
        .map_err(|_| Error::InvalidPdf("the /FDF dictionary of the file does not parse".into()))?;
    let fdf = resolve(&objects, &value)?;
    let fields = fdf
        .as_dict()
        .and_then(|d| d.get("Fields"))
        .map(|f| resolve(&objects, f))
        .transpose()?
        .and_then(Object::as_array)
        .ok_or_else(|| Error::InvalidPdf("the /FDF dictionary has no /Fields array".into()))?;
    let mut entries = Vec::new();
    let mut budget = NameBudget::for_input(bytes.len());
    for field in fields {
        read_fdf_field(&objects, field, "", &mut entries, &mut budget, 0)?;
    }
    Ok(entries)
}

/// The `N G obj` objects of the file, by object number. The first definition of
/// a number wins.
///
/// Each object is parsed from its header and the scan resumes where the parser
/// stopped, so an `obj` or `endobj` inside a string or an array starts nothing.
/// A stream's data (an FDF `/Differences` or `/AP` stream holds whole PDF
/// objects) is skipped up to `endstream`. An object that does not parse is
/// skipped to the point where the parser gave up, so every byte is read once.
fn scan_objects(bytes: &[u8]) -> HashMap<u32, Object> {
    let mut objects = HashMap::new();
    // A header is at least `1 0 obj`: more objects than that cannot be present.
    let mut remaining_headers = bytes.len() / 7 + 1;
    let mut at = 0;
    while let Some(found) = find(&bytes[at..], b"obj") {
        let obj = at + found;
        at = obj + 3;
        let is_keyword = (obj == 0 || bytes[obj - 1].is_ascii_whitespace())
            && bytes
                .get(obj + 3)
                .is_none_or(|b| !b.is_ascii_alphanumeric());
        if !is_keyword {
            continue;
        }
        let Some(number) = object_number_before(bytes, obj) else {
            continue;
        };
        if remaining_headers == 0 {
            break;
        }
        remaining_headers -= 1;
        let body = &bytes[obj + 3..];
        let (rest, object) = match crate::parser::parse_object(body) {
            Ok(parsed) => parsed,
            // Resume where the parser gave up, so the bytes it read are not read
            // again by the next header found inside them.
            Err(nom::Err::Error(e) | nom::Err::Failure(e)) => {
                at = at.max(bytes.len() - e.input.len());
                continue;
            },
            Err(nom::Err::Incomplete(_)) => break,
        };
        at = bytes.len() - rest.len();
        if let Some(stream) = skip_whitespace(rest).strip_prefix(b"stream") {
            at = bytes.len() - find(stream, b"endstream").map_or(0, |e| stream.len() - e);
        }
        objects.entry(number).or_insert(object);
    }
    objects
}

fn skip_whitespace(bytes: &[u8]) -> &[u8] {
    let start = bytes.iter().take_while(|b| b.is_ascii_whitespace()).count();
    &bytes[start..]
}

/// The object number of the `N G obj` header whose `obj` keyword starts at `obj`.
fn object_number_before(bytes: &[u8], obj: usize) -> Option<u32> {
    let mut i = obj;
    let skip_space = |i: &mut usize| {
        while *i > 0 && bytes[*i - 1].is_ascii_whitespace() {
            *i -= 1;
        }
    };
    let take_digits = |i: &mut usize| {
        let end = *i;
        while *i > 0 && bytes[*i - 1].is_ascii_digit() {
            *i -= 1;
        }
        (*i < end).then(|| &bytes[*i..end])
    };
    skip_space(&mut i);
    take_digits(&mut i)?; // generation
    skip_space(&mut i);
    let number = take_digits(&mut i)?;
    std::str::from_utf8(number).ok()?.parse().ok()
}

/// Follow indirect references (a bounded number of hops) to the object they name.
fn resolve<'a>(objects: &'a HashMap<u32, Object>, mut object: &'a Object) -> Result<&'a Object> {
    for _ in 0..MAX_REFERENCE_HOPS {
        match object {
            Object::Reference(r) => {
                object = objects.get(&r.id).ok_or_else(|| {
                    Error::InvalidPdf(format!(
                        "the file refers to object {} which it does not define",
                        r.id
                    ))
                })?;
            },
            _ => return Ok(object),
        }
    }
    Err(Error::InvalidPdf("indirect references in the file loop".into()))
}

/// How many indirect references may point at each other in a row.
const MAX_REFERENCE_HOPS: usize = 16;

/// How deep `/Kids` may nest before a file is refused.
const MAX_FIELD_DEPTH: usize = 64;

/// The bytes of fully qualified names a file may produce, as a multiple of its
/// own size plus a floor. Each entry carries its whole parent path, so a deep
/// chain of long names with many small children would otherwise cost memory
/// proportional to the square of the input.
const NAME_BYTES_PER_INPUT_BYTE: usize = 8;
const NAME_BYTES_FLOOR: usize = 64 * 1024;
/// What visiting one field costs before its name and value.
const VISIT_COST: usize = 32;

pub(crate) struct NameBudget(usize);

impl NameBudget {
    pub(crate) fn for_input(len: usize) -> Self {
        Self::with_floor(len, NAME_BYTES_FLOOR)
    }

    /// The budget for `len` bytes of input, with a `floor` of its own.
    pub(crate) fn with_floor(len: usize, floor: usize) -> Self {
        Self(
            len.saturating_mul(NAME_BYTES_PER_INPUT_BYTE)
                .saturating_add(floor),
        )
    }

    /// Charge a visited field: its name, a fixed cost so that empty names are
    /// not free, and the size of the value it carries. The same object reached
    /// through many references is charged each time it is read.
    pub(crate) fn take(&mut self, name: &str, value_bytes: usize) -> Result<()> {
        let cost = name
            .len()
            .saturating_add(value_bytes)
            .saturating_add(VISIT_COST);
        self.0 = self.0.checked_sub(cost).ok_or_else(|| {
            Error::InvalidPdf("the form data's fields are larger than its size allows".into())
        })?;
        Ok(())
    }
}

fn read_fdf_field(
    objects: &HashMap<u32, Object>,
    field: &Object,
    parent: &str,
    entries: &mut Vec<FdfEntry>,
    budget: &mut NameBudget,
    depth: usize,
) -> Result<()> {
    if depth > MAX_FIELD_DEPTH {
        return Err(Error::InvalidPdf("FDF fields nest too deeply".into()));
    }
    let Some(dict) = resolve(objects, field)?.as_dict() else {
        return Err(Error::InvalidPdf("an FDF field is not a dictionary".into()));
    };
    let partial = match dict.get("T") {
        Some(t) => resolve(objects, t)?
            .as_string()
            .map(crate::text_string::decode_text_string),
        None => None,
    }
    .ok_or_else(|| Error::InvalidPdf("an FDF field has no /T name".into()))?;
    let name = if parent.is_empty() {
        partial
    } else {
        format!("{parent}.{partial}")
    };
    let value = match dict.get("V") {
        Some(value) => Some(fdf_value(objects, resolve(objects, value)?)?),
        None => None,
    };
    budget.take(&name, value.as_ref().map_or(0, value_size))?;
    if let Some(value) = value {
        entries.push(FdfEntry {
            name: name.clone(),
            value,
        });
    }
    if let Some(kids) = dict.get("Kids") {
        let kids = resolve(objects, kids)?
            .as_array()
            .ok_or_else(|| Error::InvalidPdf("an FDF field's /Kids is not an array".into()))?;
        for kid in kids {
            read_fdf_field(objects, kid, &name, entries, budget, depth + 1)?;
        }
    }
    Ok(())
}

/// The bytes a value holds.
fn value_size(value: &FdfValue) -> usize {
    match value {
        FdfValue::Text(t) | FdfValue::Name(t) => t.len(),
        FdfValue::Array(items) => items.iter().map(|item| item.len() + VISIT_COST).sum(),
        FdfValue::Boolean(_) | FdfValue::None => 0,
    }
}

fn fdf_value(objects: &HashMap<u32, Object>, value: &Object) -> Result<FdfValue> {
    Ok(match value {
        Object::Null => FdfValue::None,
        Object::Boolean(b) => FdfValue::Boolean(*b),
        Object::Name(n) => FdfValue::Name(n.clone()),
        Object::String(bytes) => FdfValue::Text(crate::text_string::decode_text_string(bytes)),
        Object::Array(items) => FdfValue::Array(
            items
                .iter()
                .map(|item| match resolve(objects, item)? {
                    Object::String(bytes) => Ok(crate::text_string::decode_text_string(bytes)),
                    Object::Name(n) => Ok(n.clone()),
                    _ => Err(Error::InvalidPdf("an FDF array value holds a non-text item".into())),
                })
                .collect::<Result<Vec<_>>>()?,
        ),
        _ => {
            return Err(Error::InvalidPdf(
                "an FDF field value is not a string, name, array or null".into(),
            ))
        },
    })
}

/// Read the field values of an XFDF file (the XML form of FDF).
///
/// Each `<field name="…">` carries one `<value>` (text) or several (a
/// multi-select list); nested `<field>` elements are named under their parent.
pub fn read_xfdf(bytes: &[u8]) -> Result<Vec<FdfEntry>> {
    let mut reader = Reader::from_reader(bytes);
    let mut buffer = Vec::new();
    let mut entries = Vec::new();
    // Open fields, innermost last: the full name and the values read so far.
    let mut stack: Vec<(String, Vec<String>)> = Vec::new();
    let mut budget = NameBudget::for_input(bytes.len());
    let mut in_value = false;
    let mut text = String::new();
    let mut saw_root = false;
    loop {
        match reader.read_event_into(&mut buffer) {
            Ok(Event::Start(e)) => {
                let tag = local_name(e.name().as_ref());
                match tag.as_str() {
                    "xfdf" => saw_root = true,
                    "field" => {
                        let partial = attribute(&e, "name").ok_or_else(|| {
                            Error::InvalidPdf("an XFDF field has no name attribute".into())
                        })?;
                        let full = match stack.last() {
                            Some((parent, _)) => format!("{parent}.{partial}"),
                            None => partial,
                        };
                        if stack.len() >= MAX_FIELD_DEPTH {
                            return Err(Error::InvalidPdf("XFDF fields nest too deeply".into()));
                        }
                        budget.take(&full, 0)?;
                        stack.push((full, Vec::new()));
                    },
                    "value" if !stack.is_empty() => {
                        in_value = true;
                        text.clear();
                    },
                    _ => {},
                }
            },
            Ok(Event::Text(e)) if in_value => {
                // The reader has decoded the text already; a document that
                // does not decode fails as a reader error.
                text.push_str(&e.xml10_content());
            },
            Ok(Event::CData(e)) if in_value => {
                text.push_str(&e.xml10_content());
            },
            Ok(Event::GeneralRef(e)) if in_value => match e.resolve_char_ref() {
                Ok(Some(c)) => text.push(c),
                _ => {
                    let name: &str = e.as_ref();
                    match quick_xml::escape::resolve_predefined_entity(name) {
                        Some(value) => text.push_str(value),
                        None => {
                            return Err(Error::InvalidPdf(format!(
                                "XFDF holds the unknown entity &{name};"
                            )))
                        },
                    }
                },
            },
            Ok(Event::End(e)) => match local_name(e.name().as_ref()).as_str() {
                "value" if in_value => {
                    in_value = false;
                    if let Some((_, values)) = stack.last_mut() {
                        values.push(std::mem::take(&mut text));
                    }
                },
                "field" => {
                    if let Some((name, mut values)) = stack.pop() {
                        match values.len() {
                            0 => {},
                            1 => entries.push(FdfEntry {
                                name,
                                value: FdfValue::Text(values.remove(0)),
                            }),
                            _ => entries.push(FdfEntry {
                                name,
                                value: FdfValue::Array(values),
                            }),
                        }
                    }
                },
                _ => {},
            },
            Ok(Event::Eof) => break,
            Err(e) => return Err(Error::InvalidPdf(format!("the XFDF file does not parse: {e}"))),
            _ => {},
        }
        buffer.clear();
    }
    if !saw_root {
        return Err(Error::InvalidPdf("not an XFDF file: no <xfdf> element".into()));
    }
    Ok(entries)
}

/// The element name without any namespace prefix.
fn local_name(name: &str) -> String {
    name.rsplit(':').next().unwrap_or("").to_string()
}

fn attribute(e: &quick_xml::events::BytesStart<'_>, key: &str) -> Option<String> {
    // Without the check that no name is repeated, which compares each name with
    // all before it.
    e.attributes()
        .with_checks(false)
        .flatten()
        .find(|a| a.key.as_ref() == key)
        .and_then(|a| {
            a.normalized_value(quick_xml::XmlVersion::Implicit1_0)
                .ok()
                .map(|v| v.into_owned())
        })
}

/// The offset just after the first occurrence of the name `key` (such as `/FDF`),
/// skipping longer names that merely begin with it (`/FDFx`).
fn find_key(bytes: &[u8], key: &[u8]) -> Option<usize> {
    let mut at = 0;
    while let Some(found) = find(&bytes[at..], key) {
        let end = at + found + key.len();
        if bytes.get(end).is_none_or(|b| !b.is_ascii_alphanumeric()) {
            return Some(end);
        }
        at = end;
    }
    None
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
#[path = "_tests/reader__tests.rs"]
mod tests;
