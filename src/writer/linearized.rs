//! Linearized files (ISO 32000-1:2008 Annex F).
//!
//! [`write_linearized`] lays a whole document out in the order of F.3.1:
//! the linearization parameter dictionary, the first-page cross-reference
//! table and trailer, the catalog and the document-level objects of F.3.5,
//! the primary hint stream, the first page's objects, every other page's
//! own objects in page order, the objects those pages share, the rest, and
//! the main cross-reference table. The objects are renumbered as F.3.1
//! requires: the second group (pages after the first, shared objects, the
//! rest) from 1, the first group after it, the hint stream last.
//!
//! The hint stream holds the page offset hint table (F.4.1) and the shared
//! object hint table (F.4.2), computed from the layout itself, with every
//! position counted as if the hint stream were absent (F.4). Each column of
//! items starts on a byte boundary, as existing linearizers write and
//! readers of hint tables expect.
//!
//! The first page is page 0. A document opening at another page (an
//! `/OpenAction` destination) is linearized for page 0, as existing
//! linearizers do; the
//! file says so, since `/P` is absent and defaults to 0.

use super::whole_file::{header, SaveEncryption, WholeDocument};
use crate::encryption::EncryptionWriteHandler;
use crate::error::{Error, Result};
use crate::object::{Object, ObjectRef};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::Write;

/// The attributes a page may inherit from its ancestors (§7.7.3.4, Table 30).
/// F.3.7: a linearized page states them itself.
const INHERITABLE: [&str; 4] = ["Resources", "MediaBox", "CropBox", "Rotate"];

/// The width the linearization dictionary is padded to, so that its numbers
/// can be filled in after the rest of the file is laid out without moving
/// anything.
const LINEARIZATION_DICT_WIDTH: usize = 160;

/// The width the first-page trailer's `/Prev` value is padded to.
const PREV_WIDTH: usize = 20;

fn reference_id(object: &Object) -> Option<u32> {
    object.as_reference().map(|r| r.id)
}

/// The object numbers `object` refers to, in a fixed order (dictionary keys
/// sorted), skipping the dictionary keys `skip`.
fn references(object: &Object, skip: &[&str], out: &mut Vec<u32>) {
    match object {
        Object::Reference(r) => out.push(r.id),
        Object::Array(items) => {
            for item in items {
                references(item, &[], out);
            }
        },
        Object::Dictionary(dict) | Object::Stream { dict, .. } => {
            let mut keys: Vec<&String> = dict.keys().collect();
            keys.sort();
            for key in keys {
                if !skip.contains(&key.as_str()) {
                    references(&dict[key], &[], out);
                }
            }
        },
        _ => {},
    }
}

fn dict_of(object: &Object) -> Option<&HashMap<String, Object>> {
    match object {
        Object::Dictionary(d) | Object::Stream { dict: d, .. } => Some(d),
        _ => None,
    }
}

/// The leaf pages of the tree under `root`, in order.
fn page_tree(objects: &BTreeMap<u32, Object>, root: u32) -> Vec<u32> {
    let (mut pages, mut seen) = (Vec::new(), HashSet::new());
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(dict) = objects.get(&id).and_then(dict_of) else {
            continue;
        };
        let is_node = dict.get("Type").and_then(|t| t.as_name()) == Some("Pages")
            || (dict.get("Type").is_none() && dict.contains_key("Kids"));
        if is_node {
            if let Some(Object::Array(kids)) = dict.get("Kids") {
                // Depth first, in order: push the kids reversed.
                stack.extend(kids.iter().rev().filter_map(reference_id));
            }
        } else {
            pages.push(id);
        }
    }
    pages
}

/// Copy into each page the attributes it inherits (F.3.7, F.3.10: "pushed
/// down and replicated in each of the leaf page objects").
fn push_down_inherited(objects: &mut BTreeMap<u32, Object>, pages: &[u32]) {
    for &page in pages {
        let mut inherited: Vec<(String, Object)> = Vec::new();
        let Some(dict) = objects.get(&page).and_then(dict_of) else {
            continue;
        };
        for key in INHERITABLE {
            if dict.contains_key(key) {
                continue;
            }
            let mut seen = HashSet::new();
            let mut parent = dict.get("Parent").and_then(reference_id);
            while let Some(id) = parent {
                if !seen.insert(id) {
                    break;
                }
                let Some(node) = objects.get(&id).and_then(dict_of) else {
                    break;
                };
                if let Some(value) = node.get(key) {
                    inherited.push((key.to_string(), value.clone()));
                    break;
                }
                parent = node.get("Parent").and_then(reference_id);
            }
        }
        if let Some(Object::Dictionary(dict)) = objects.get_mut(&page) {
            dict.extend(inherited);
        }
    }
}

/// Whether `id` names an object other than `null`: a reference to the null
/// object is a null value (§7.3.9), and leads nowhere.
fn is_object(objects: &BTreeMap<u32, Object>, id: u32) -> bool {
    objects.get(&id).is_some_and(|o| !matches!(o, Object::Null))
}

/// The objects reachable from `start`, `start` first, breadth first, not
/// entering any object in `stop`. From a page, its `/Contents` come first
/// and its `/Parent` and `/Thumb` are not followed (F.3.7).
fn closure(
    objects: &BTreeMap<u32, Object>,
    start: u32,
    stop: &HashSet<u32>,
    is_page: bool,
) -> Vec<u32> {
    let mut order = vec![start];
    let mut seen: HashSet<u32> = HashSet::from([start]);
    let mut queue: VecDeque<u32> = VecDeque::new();
    if let Some(object) = objects.get(&start) {
        let mut first = Vec::new();
        if is_page {
            if let Some(contents) = dict_of(object).and_then(|d| d.get("Contents")) {
                references(contents, &[], &mut first);
            }
            references(object, &["Contents", "Parent", "Thumb"], &mut first);
        } else {
            references(object, &[], &mut first);
        }
        queue.extend(first);
    }
    while let Some(id) = queue.pop_front() {
        if stop.contains(&id) || !is_object(objects, id) || !seen.insert(id) {
            continue;
        }
        order.push(id);
        let mut next = Vec::new();
        references(&objects[&id], &[], &mut next);
        queue.extend(next);
    }
    order
}

/// The objects reachable from `start` through the page's `/Contents` and
/// `/Resources` only: those a page needs to draw its content stream.
fn content_closure(
    objects: &BTreeMap<u32, Object>,
    page: u32,
    stop: &HashSet<u32>,
) -> HashSet<u32> {
    let mut seeds = Vec::new();
    if let Some(dict) = objects.get(&page).and_then(dict_of) {
        for key in ["Contents", "Resources"] {
            if let Some(value) = dict.get(key) {
                references(value, &[], &mut seeds);
            }
        }
    }
    let mut seen = HashSet::new();
    let mut queue: VecDeque<u32> = seeds.into();
    while let Some(id) = queue.pop_front() {
        if stop.contains(&id) || !is_object(objects, id) || !seen.insert(id) {
            continue;
        }
        let mut next = Vec::new();
        references(&objects[&id], &[], &mut next);
        queue.extend(next);
    }
    seen
}

/// `object` with every reference renumbered through `map` (old number to
/// the old generation and the new number). A reference to an object the
/// document lacks, or to a generation it does not hold, reads as null
/// (§7.3.10), and a new number must not make it name some other object, so
/// it becomes `null`.
fn renumber(object: &Object, map: &HashMap<u32, (u16, u32)>) -> Object {
    match object {
        Object::Reference(r) => match map.get(&r.id) {
            Some(&(generation, id)) if generation == r.gen => {
                Object::Reference(ObjectRef::new(id, 0))
            },
            _ => Object::Null,
        },
        Object::Array(items) => Object::Array(items.iter().map(|o| renumber(o, map)).collect()),
        Object::Dictionary(dict) => Object::Dictionary(
            dict.iter()
                .map(|(k, v)| (k.clone(), renumber(v, map)))
                .collect(),
        ),
        Object::Stream { dict, data } => Object::Stream {
            dict: dict
                .iter()
                .map(|(k, v)| (k.clone(), renumber(v, map)))
                .collect(),
            data: data.clone(),
        },
        other => other.clone(),
    }
}

/// The number of bits that hold `value` (0 for 0).
fn bits_for(value: u64) -> u16 {
    (64 - value.leading_zeros()) as u16
}

/// Writes fields of any width, high-order bit first (F.4).
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    current: u8,
    used: u8,
}

impl BitWriter {
    fn write(&mut self, value: u64, bits: u16) {
        for i in (0..bits).rev() {
            self.current = (self.current << 1) | ((value >> i) & 1) as u8;
            self.used += 1;
            if self.used == 8 {
                self.bytes.push(self.current);
                self.current = 0;
                self.used = 0;
            }
        }
    }

    /// Pad to the next byte boundary.
    fn align(&mut self) {
        if self.used > 0 {
            self.current <<= 8 - self.used;
            self.bytes.push(self.current);
            self.current = 0;
            self.used = 0;
        }
    }

    fn column(&mut self, values: impl IntoIterator<Item = u64>, bits: u16) {
        for value in values {
            self.write(value, bits);
        }
        self.align();
    }
}

/// Where the objects of the layout lie, with the hint stream left out.
struct Placement {
    offset: HashMap<u32, u64>,
    length: HashMap<u32, u64>,
}

impl Placement {
    fn start(&self, id: u32) -> u64 {
        self.offset[&id]
    }

    fn end(&self, id: u32) -> u64 {
        self.offset[&id] + self.length[&id]
    }
}

/// One page's entry of the page offset hint table (Table F.4).
struct PageHint {
    objects: u64,
    length: u64,
    shared: Vec<(u64, u64)>,
    content_offset: u64,
    content_length: u64,
}

/// Fail on a value the hint tables' 32-bit fields cannot hold.
fn u32_field(value: u64, what: &str) -> Result<u64> {
    if value > u64::from(u32::MAX) {
        return Err(Error::InvalidOperation(format!(
            "{what} ({value}) does not fit the 32 bits a hint table gives it"
        )));
    }
    Ok(value)
}

/// The primary hint stream's data and the offset of its shared object hint
/// table (`/S`).
fn hint_tables(
    pages: &[PageHint],
    first_page_location: u64,
    groups: &[(u64, u64)],
    first_page_groups: usize,
    (first_shared_number, first_shared_location): (u64, u64),
    outline: Option<[u64; 4]>,
) -> Result<(Vec<u8>, usize, Option<usize>)> {
    let mut data = Vec::new();
    let min = |f: &dyn Fn(&PageHint) -> u64| pages.iter().map(f).min().unwrap_or(0);
    let max = |f: &dyn Fn(&PageHint) -> u64| pages.iter().map(f).max().unwrap_or(0);
    let least_objects = min(&|p| p.objects);
    let least_length = min(&|p| p.length);
    let least_content_offset = min(&|p| p.content_offset);
    let least_content_length = min(&|p| p.content_length);
    let objects_bits = bits_for(max(&|p| p.objects) - least_objects);
    let length_bits = bits_for(max(&|p| p.length) - least_length);
    let content_offset_bits = bits_for(max(&|p| p.content_offset) - least_content_offset);
    let content_length_bits = bits_for(max(&|p| p.content_length) - least_content_length);
    let shared_count_bits = bits_for(max(&|p| p.shared.len() as u64));
    let shared_id_bits = bits_for(
        pages
            .iter()
            .flat_map(|p| p.shared.iter().map(|s| s.0))
            .max()
            .unwrap_or(0),
    );
    let numerator_bits = bits_for(
        pages
            .iter()
            .flat_map(|p| p.shared.iter().map(|s| s.1))
            .max()
            .unwrap_or(0),
    );

    // Table F.3.
    let header32 = |data: &mut Vec<u8>, value: u64, what: &str| -> Result<()> {
        data.extend_from_slice(&(u32_field(value, what)? as u32).to_be_bytes());
        Ok(())
    };
    let header16 = |data: &mut Vec<u8>, value: u16| data.extend_from_slice(&value.to_be_bytes());
    header32(&mut data, least_objects, "the least number of objects in a page")?;
    header32(&mut data, first_page_location, "the first page's location")?;
    header16(&mut data, objects_bits);
    header32(&mut data, least_length, "the least page length")?;
    header16(&mut data, length_bits);
    header32(&mut data, least_content_offset, "the least content stream offset")?;
    header16(&mut data, content_offset_bits);
    header32(&mut data, least_content_length, "the least content stream length")?;
    header16(&mut data, content_length_bits);
    header16(&mut data, shared_count_bits);
    header16(&mut data, shared_id_bits);
    header16(&mut data, numerator_bits);
    // The denominator: a numerator of 0 places a shared object's first use
    // in the content stream, 2 (the denominator plus one) after the content
    // and the page's images.
    header16(&mut data, 1);

    // Table F.4, item by item for all pages.
    let mut bits = BitWriter::default();
    bits.column(pages.iter().map(|p| p.objects - least_objects), objects_bits);
    bits.column(pages.iter().map(|p| p.length - least_length), length_bits);
    bits.column(pages.iter().map(|p| p.shared.len() as u64), shared_count_bits);
    bits.column(pages.iter().flat_map(|p| p.shared.iter().map(|s| s.0)), shared_id_bits);
    bits.column(pages.iter().flat_map(|p| p.shared.iter().map(|s| s.1)), numerator_bits);
    bits.column(
        pages
            .iter()
            .map(|p| p.content_offset - least_content_offset),
        content_offset_bits,
    );
    bits.column(
        pages
            .iter()
            .map(|p| p.content_length - least_content_length),
        content_length_bits,
    );
    data.extend_from_slice(&bits.bytes);

    // Table F.5 and F.6: a group is (length, number of objects).
    let shared_offset = data.len();
    let least_group = groups.iter().map(|g| g.0).min().unwrap_or(0);
    let group_length_bits = bits_for(groups.iter().map(|g| g.0).max().unwrap_or(0) - least_group);
    let group_objects_bits = bits_for(
        groups
            .iter()
            .map(|g| g.1.saturating_sub(1))
            .max()
            .unwrap_or(0),
    );
    header32(&mut data, first_shared_number, "the first shared object's number")?;
    header32(&mut data, first_shared_location, "the first shared object's location")?;
    header32(&mut data, first_page_groups as u64, "the first page's shared object entries")?;
    header32(&mut data, groups.len() as u64, "the shared object entries")?;
    header16(&mut data, group_objects_bits);
    header32(&mut data, least_group, "the least shared object group length")?;
    header16(&mut data, group_length_bits);
    let mut bits = BitWriter::default();
    bits.column(groups.iter().map(|g| g.0 - least_group), group_length_bits);
    // No group carries a signature (item 2 is 0, item 3 absent).
    bits.column(groups.iter().map(|_| 0), 1);
    bits.column(groups.iter().map(|g| g.1 - 1), group_objects_bits);
    data.extend_from_slice(&bits.bytes);

    // Table F.9: the outline hint table, a generic hint table: the group's
    // first object number and location, its object count and length.
    let outline_offset = match outline {
        Some([number, location, count, length]) => {
            let at = data.len();
            header32(&mut data, number, "the first outline object's number")?;
            header32(&mut data, location, "the first outline object's location")?;
            header32(&mut data, count, "the number of outline objects")?;
            header32(&mut data, length, "the length of the outline objects")?;
            Some(at)
        },
        None => None,
    };
    Ok((data, shared_offset, outline_offset))
}

/// The users of an object that decide where it goes.
#[derive(Debug, Clone, Default)]
struct Users {
    /// The pages (by index) whose page object reaches it.
    pages: std::collections::BTreeSet<usize>,
    /// Reached from an entry the document needs on opening.
    opening: bool,
    /// Reached from the catalog's /Outlines.
    outline: bool,
    /// How many other catalog or trailer entries reach it.
    others: usize,
}

/// Which catalog or trailer entry a traversal stands for.
#[derive(Clone, Copy)]
enum UserKind {
    Opening,
    Outline,
    Other,
}

/// Where in the file an object goes (F.3.1's parts).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    /// Part 4.
    Opening,
    /// The outline hierarchy: part 6 or part 9.
    Outline,
    /// Part 6.
    FirstPage,
    /// Part 7, with the page of this index.
    Page(usize),
    /// Part 8.
    Shared,
    /// Part 9.
    Other,
}

/// `doc` as a linearized file (Annex F), encrypted with `encryption` when
/// given, its hint stream deflated when `compress`.
///
/// Fails, writing nothing, on a document without pages (a linearized file
/// is organised around its first page) or one too large for the hint
/// tables' 32-bit fields.
pub(crate) fn write_linearized(
    doc: &WholeDocument,
    encryption: Option<&SaveEncryption>,
    compress: bool,
) -> Result<Vec<u8>> {
    let mut objects: BTreeMap<u32, Object> = doc
        .objects
        .iter()
        .map(|(&id, (_, o))| (id, o.clone()))
        .collect();
    let root = doc.root.id;
    let catalog = objects
        .get(&root)
        .and_then(dict_of)
        .cloned()
        .ok_or_else(|| Error::InvalidPdf("the catalog is not a dictionary".into()))?;
    let pages_root = catalog
        .get("Pages")
        .and_then(reference_id)
        .ok_or_else(|| Error::InvalidPdf("the catalog has no page tree".into()))?;
    let pages = page_tree(&objects, pages_root);
    if pages.is_empty() {
        return Err(Error::InvalidOperation(
            "a document without pages cannot be linearized: Annex F lays a file out around its \
             first page"
                .into(),
        ));
    }
    push_down_inherited(&mut objects, &pages);

    // Who uses each object, as the de facto convention of existing
    // linearizers and their validators reckons it (Annex F's own rules leave
    // room): each page, from
    // its page object, not entering other pages and not following the
    // page's /Parent or /Thumb (F.3.7); each catalog entry; each trailer
    // entry. The catalog's /ViewerPreferences, /PageMode, /Threads,
    // /OpenAction and /AcroForm and the trailer's /Encrypt are what the
    // document needs on opening (F.3.5); /Outlines is the outline (F.3.10).
    let page_set: HashSet<u32> = pages.iter().copied().collect();
    let stop: HashSet<u32> = objects
        .iter()
        .filter(|(id, o)| {
            page_set.contains(id)
                || dict_of(o)
                    .and_then(|d| d.get("Type"))
                    .and_then(|t| t.as_name())
                    == Some("Page")
        })
        .map(|(id, _)| *id)
        .collect();
    let closure_of = |page: u32| {
        let mut stop = stop.clone();
        stop.remove(&page);
        closure(&objects, page, &stop, true)
    };
    let page_closures: Vec<Vec<u32>> = pages.iter().map(|&p| closure_of(p)).collect();
    let mut users: HashMap<u32, Users> = HashMap::new();
    for (index, reached) in page_closures.iter().enumerate() {
        for &id in reached {
            users.entry(id).or_default().pages.insert(index);
        }
    }
    let mut keyed: Vec<(&str, Object)> = Vec::new();
    let mut catalog_keys: Vec<&String> = catalog.keys().collect();
    catalog_keys.sort();
    for key in catalog_keys {
        keyed.push((key.as_str(), catalog[key].clone()));
    }
    let mut document_level: Vec<u32> = Vec::new();
    let mut outline_order: Vec<u32> = Vec::new();
    let mut add_users = |value: &Object, kind: UserKind, users: &mut HashMap<u32, Users>| {
        let mut seeds = Vec::new();
        references(value, &[], &mut seeds);
        let mut seen = HashSet::new();
        for seed in seeds {
            if stop.contains(&seed) || !is_object(&objects, seed) {
                continue;
            }
            for id in closure(&objects, seed, &stop, false) {
                if !seen.insert(id) {
                    continue;
                }
                let u = users.entry(id).or_default();
                match kind {
                    UserKind::Opening => {
                        u.opening = true;
                        document_level.push(id);
                    },
                    UserKind::Outline => {
                        u.outline = true;
                        outline_order.push(id);
                    },
                    UserKind::Other => u.others += 1,
                }
            }
        }
    };
    for (key, value) in &keyed {
        let kind = match *key {
            "ViewerPreferences" | "PageMode" | "Threads" | "OpenAction" | "AcroForm" => {
                UserKind::Opening
            },
            "Outlines" => UserKind::Outline,
            _ => UserKind::Other,
        };
        add_users(value, kind, &mut users);
    }
    if let Some(info) = doc.info {
        add_users(&Object::Reference(info), UserKind::Other, &mut users);
    }
    let place_of = |id: u32| -> Place {
        let u = users.get(&id).cloned().unwrap_or_default();
        let first = u.pages.contains(&0);
        let later = u.pages.iter().filter(|&&p| p != 0).count();
        if id == root {
            Place::Opening
        } else if u.outline {
            Place::Outline
        } else if u.opening {
            Place::Opening
        } else if first {
            Place::FirstPage
        } else if later == 1 && u.others == 0 {
            Place::Page(*u.pages.iter().next().unwrap_or(&0))
        } else if later > 1 {
            Place::Shared
        } else {
            Place::Other
        }
    };
    let outlines_first = catalog.get("PageMode").and_then(|m| m.as_name()) == Some("UseOutlines");

    // F.3.5, part 4: the catalog first, then what the document needs on
    // opening; the encryption dictionary is added after them.
    let mut placed: HashSet<u32> = HashSet::from([root]);
    let mut part4: Vec<u32> = vec![root];
    for &id in &document_level {
        if place_of(id) == Place::Opening && placed.insert(id) {
            part4.push(id);
        }
    }
    // F.3.7, part 6: the first page's page object, then its objects; the
    // outline after them when the document opens showing it.
    let outline_group: Vec<u32> = outline_order
        .iter()
        .copied()
        .filter(|&id| place_of(id) == Place::Outline)
        .collect();
    let mut part6: Vec<u32> = Vec::new();
    for &id in &page_closures[0] {
        if (id == pages[0] || place_of(id) == Place::FirstPage) && placed.insert(id) {
            part6.push(id);
        }
    }
    if outlines_first {
        for &id in &outline_group {
            if placed.insert(id) {
                part6.push(id);
            }
        }
    }
    let part6_set: HashSet<u32> = part6.iter().copied().collect();
    // F.3.8, F.3.9: every other page's own objects, its page object first,
    // then the objects two or more of them share.
    let closures: Vec<Vec<u32>> = page_closures[1..].to_vec();
    let mut part7: Vec<Vec<u32>> = Vec::new();
    for (k, reached) in closures.iter().enumerate() {
        let mut own = Vec::new();
        for &id in reached {
            if place_of(id) == Place::Page(k + 1) && placed.insert(id) {
                own.push(id);
            }
        }
        part7.push(own);
    }
    let mut part8: Vec<u32> = Vec::new();
    for &id in closures.iter().flatten() {
        if place_of(id) == Place::Shared && placed.insert(id) {
            part8.push(id);
        }
    }

    // F.3.10, part 9: the outline (unless it went to part 6), then
    // everything else in the order the catalog and the information
    // dictionary reach it, then any object nothing reaches.
    let mut part9: Vec<u32> = Vec::new();
    for &id in &outline_group {
        if placed.insert(id) {
            part9.push(id);
        }
    }
    let mut seeds = vec![root];
    seeds.extend(doc.info.map(|i| i.id));
    for seed in seeds {
        for id in closure(&objects, seed, &HashSet::new(), false) {
            if placed.insert(id) {
                part9.push(id);
            }
        }
    }
    for &id in objects.keys() {
        if placed.insert(id) {
            part9.push(id);
        }
    }

    // F.3.1: the second group numbered from 1, then the first group, the
    // hint stream last.
    let mut number: HashMap<u32, u32> = HashMap::new();
    let mut next: u32 = 1;
    for &id in part7.iter().flatten().chain(&part8).chain(&part9) {
        number.insert(id, next);
        next += 1;
    }
    let second_group_last = next - 1;
    let linearization_number = next;
    next += 1;
    for &id in &part4 {
        number.insert(id, next);
        next += 1;
    }
    let encrypt_number = encryption.map(|_| next);
    if encrypt_number.is_some() {
        next += 1;
    }
    for &id in &part6 {
        number.insert(id, next);
        next += 1;
    }
    let hint_number = next;
    let highest = hint_number;

    // The renumbered objects, serialized (and encrypted) once: their
    // lengths do not depend on where they are written.
    let handler: Option<&EncryptionWriteHandler> = encryption.map(|e| &e.handler);
    let renumbering: HashMap<u32, (u16, u32)> = number
        .iter()
        .map(|(&old, &new)| (old, (doc.objects.get(&old).map_or(0, |(g, _)| *g), new)))
        .collect();
    let mut bytes: HashMap<u32, Vec<u8>> = HashMap::new();
    for (&old, object) in &objects {
        let new = number[&old];
        let renumbered = renumber(object, &renumbering);
        bytes.insert(
            new,
            SaveEncryption::write_indirect(handler, encrypt_number, new, 0, &renumbered)?,
        );
    }
    if let (Some(e), Some(n)) = (encryption, encrypt_number) {
        bytes.insert(n, SaveEncryption::write_indirect(handler, Some(n), n, 0, &e.dict)?);
    }

    let mut part4_numbers: Vec<u32> = part4.iter().map(|id| number[id]).collect();
    part4_numbers.extend(encrypt_number);
    let part6_numbers: Vec<u32> = part6.iter().map(|id| number[id]).collect();
    let part7_numbers: Vec<Vec<u32>> = part7
        .iter()
        .zip(&pages[1..])
        .map(|(own, page)| {
            std::iter::once(number[page])
                .chain(own.iter().filter(|id| *id != page).map(|id| number[id]))
                .collect()
        })
        .collect();
    let part8_numbers: Vec<u32> = part8.iter().map(|id| number[id]).collect();
    let part9_numbers: Vec<u32> = part9.iter().map(|id| number[id]).collect();

    // The trailer entries other than /Prev, in the file's encoding.
    let (permanent, changing) = match encryption {
        Some(e) => e.id.clone(),
        None => {
            let digest = {
                let mut layout = Vec::new();
                for n in 1..hint_number {
                    if let Some(b) = bytes.get(&n) {
                        layout.extend_from_slice(b);
                    }
                }
                super::file_identifier(&[&layout]).to_vec()
            };
            let permanent = doc
                .id
                .as_ref()
                .map_or_else(|| digest.clone(), |(p, _)| p.clone());
            (permanent, digest)
        },
    };
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02X}")).collect::<String>();
    let mut trailer_rest = format!("/Root {} 0 R", number[&root]);
    if let Some(info) = doc.info.and_then(|i| number.get(&i.id)) {
        trailer_rest.push_str(&format!("/Info {info} 0 R"));
    }
    if let Some(n) = encrypt_number {
        trailer_rest.push_str(&format!("/Encrypt {n} 0 R"));
    }
    trailer_rest.push_str(&format!("/ID [<{}> <{}>]", hex(&permanent), hex(&changing)));

    let head = header(doc.version);
    let linearization_dict = |values: [u64; 7]| -> Result<Vec<u8>> {
        let [l, h_offset, h_length, o, e, n, t] = values;
        let dict =
            format!("<</Linearized 1/L {l}/H [{h_offset} {h_length}]/O {o}/E {e}/N {n}/T {t}>>");
        if dict.len() > LINEARIZATION_DICT_WIDTH {
            return Err(Error::InvalidOperation(
                "the file is too large for its linearization dictionary".into(),
            ));
        }
        Ok(
            format!("{linearization_number} 0 obj\n{dict:<LINEARIZATION_DICT_WIDTH$}\nendobj\n")
                .into_bytes(),
        )
    };
    let first_xref_count = highest - second_group_last;
    let first_xref = |offsets: &HashMap<u32, u64>| -> Vec<u8> {
        let mut out = format!("xref\n{linearization_number} {first_xref_count}\n").into_bytes();
        for n in linearization_number..=highest {
            out.extend_from_slice(format!("{:010} 00000 n \n", offsets[&n]).as_bytes());
        }
        out
    };
    let first_trailer = |prev: u64| -> Vec<u8> {
        let prev = format!("{prev}");
        format!(
            "trailer\n<</Size {}/Prev {prev:<PREV_WIDTH$}{trailer_rest}>>\nstartxref\n0\n%%EOF\n",
            highest + 1
        )
        .into_bytes()
    };

    // Lay out everything but the hint stream. The front matter has a fixed
    // size: padded dictionary, one 20-byte entry per object, padded /Prev.
    let placeholder_offsets: HashMap<u32, u64> =
        (linearization_number..=highest).map(|n| (n, 0)).collect();
    let front_len = (head.len()
        + linearization_dict([0; 7])?.len()
        + first_xref(&placeholder_offsets).len()
        + first_trailer(0).len()) as u64;
    let first_xref_offset = (head.len() + linearization_dict([0; 7])?.len()) as u64;
    let mut placement = Placement {
        offset: HashMap::new(),
        length: HashMap::new(),
    };
    let mut position = front_len;
    let mut place = |n: u32, position: &mut u64| {
        let len = bytes[&n].len() as u64;
        placement.offset.insert(n, *position);
        placement.length.insert(n, len);
        *position += len;
    };
    for &n in &part4_numbers {
        place(n, &mut position);
    }
    let hint_offset = position;
    for &n in part6_numbers
        .iter()
        .chain(part7_numbers.iter().flatten())
        .chain(&part8_numbers)
        .chain(&part9_numbers)
    {
        place(n, &mut position);
    }
    let end_of_part7 = part7_numbers
        .last()
        .and_then(|p| p.last())
        .map_or_else(|| placement.end(*part6_numbers.last().unwrap_or(&0)), |&n| placement.end(n));

    // F.4.1: the page offset hint table, the first page then the others.
    let first_page_shared: HashSet<u32> = closures
        .iter()
        .flatten()
        .filter(|id| part6_set.contains(id))
        .map(|id| number[id])
        .collect();
    // F.4.2: the first page's objects as groups, a run of objects no other
    // page uses as one group and each object another page uses as its own,
    // then one group per shared object.
    let mut groups: Vec<(u64, u64)> = Vec::new();
    let mut group_of: HashMap<u32, u64> = HashMap::new();
    let mut run: Vec<u32> = Vec::new();
    let close_run = |run: &mut Vec<u32>, groups: &mut Vec<(u64, u64)>| {
        if let (Some(&a), Some(&b)) = (run.first(), run.last()) {
            groups.push((placement.end(b) - placement.start(a), run.len() as u64));
            run.clear();
        }
    };
    // F.4.2 NOTE: in a document of one page every object counts as shared.
    let all_shared = pages.len() == 1;
    for &n in &part6_numbers {
        if all_shared || first_page_shared.contains(&n) {
            close_run(&mut run, &mut groups);
            group_of.insert(n, groups.len() as u64);
            groups.push((placement.length[&n], 1));
        } else {
            run.push(n);
        }
    }
    close_run(&mut run, &mut groups);
    let first_page_groups = groups.len();
    for &n in &part8_numbers {
        group_of.insert(n, groups.len() as u64);
        groups.push((placement.length[&n], 1));
    }

    let content_span = |page: u32, section: &[u32]| -> (u64, u64) {
        let mut contents = Vec::new();
        if let Some(c) = objects
            .get(&page)
            .and_then(dict_of)
            .and_then(|d| d.get("Contents"))
        {
            references(c, &[], &mut contents);
        }
        let contents: Vec<u32> = contents
            .iter()
            .filter_map(|id| number.get(id).copied())
            .collect();
        if contents.is_empty() || !contents.iter().all(|n| section.contains(n)) {
            return (0, 0);
        }
        let start = contents
            .iter()
            .map(|&n| placement.start(n))
            .min()
            .unwrap_or(0);
        let end = contents
            .iter()
            .map(|&n| placement.end(n))
            .max()
            .unwrap_or(0);
        (start - placement.start(number[&page]), end - start)
    };
    let mut page_hints = Vec::with_capacity(pages.len());
    let (offset0, length0) = content_span(pages[0], &part6_numbers);
    let first_location = placement.start(part6_numbers[0]);
    page_hints.push(PageHint {
        objects: part6_numbers.len() as u64,
        length: placement.end(*part6_numbers.last().unwrap_or(&0)) - first_location,
        shared: Vec::new(),
        content_offset: offset0,
        content_length: length0,
    });
    for ((section, &page), reach) in part7_numbers.iter().zip(&pages[1..]).zip(&closures) {
        let drawn = {
            let mut stop = stop.clone();
            stop.remove(&page);
            content_closure(&objects, page, &stop)
        };
        let mut shared: Vec<(u64, u64)> = reach
            .iter()
            .filter_map(|id| {
                let group = *group_of.get(&number[id])?;
                // Table F.4 item 5: 0 for a first use in the content stream; with
                // a denominator of 1, 2 (d + 1) for an object needed after the
                // contents and images, as annotations are.
                Some((group, if drawn.contains(id) { 0 } else { 2 }))
            })
            .collect();
        shared.sort_unstable();
        shared.dedup_by_key(|s| s.0);
        let (content_offset, content_length) = content_span(page, section);
        let start = placement.start(section[0]);
        page_hints.push(PageHint {
            objects: section.len() as u64,
            length: placement.end(*section.last().unwrap_or(&section[0])) - start,
            shared,
            content_offset,
            content_length,
        });
    }
    let (first_shared_number, first_shared_location) = match part8_numbers.first() {
        Some(&n) => (u64::from(n), placement.start(n)),
        // No shared section: where it would begin.
        None => (
            u64::from(part7_numbers.iter().map(|p| p.len() as u32).sum::<u32>() + 1),
            end_of_part7,
        ),
    };
    let outline_numbers: Vec<u32> = outline_group.iter().map(|id| number[id]).collect();
    let outline = match (outline_numbers.first(), outline_numbers.last()) {
        (Some(&first), Some(&last)) => Some([
            u64::from(first),
            placement.start(first),
            outline_numbers.len() as u64,
            placement.end(last) - placement.start(first),
        ]),
        _ => None,
    };
    let (hint_data, shared_table_offset, outline_table_offset) = hint_tables(
        &page_hints,
        first_location,
        &groups,
        first_page_groups,
        (first_shared_number, first_shared_location),
        outline,
    )?;
    let hint_stream = {
        let (data, deflated) = if compress {
            use flate2::{write::ZlibEncoder, Compression};
            let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(&hint_data)?;
            (encoder.finish()?, true)
        } else {
            (hint_data, false)
        };
        let mut dict = HashMap::from([
            ("S".to_string(), Object::Integer(shared_table_offset as i64)),
            ("Length".to_string(), Object::Integer(data.len() as i64)),
        ]);
        if let Some(at) = outline_table_offset {
            dict.insert("O".to_string(), Object::Integer(at as i64));
        }
        if deflated {
            dict.insert("Filter".to_string(), Object::Name("FlateDecode".to_string()));
        }
        Object::Stream {
            dict,
            data: bytes::Bytes::from(data),
        }
    };
    let hint_bytes =
        SaveEncryption::write_indirect(handler, encrypt_number, hint_number, 0, &hint_stream)?;
    let hint_length = hint_bytes.len() as u64;

    // The real offsets: everything after the hint stream moves by its length.
    let mut offsets: HashMap<u32, u64> = placement
        .offset
        .iter()
        .map(|(&n, &o)| (n, if o >= hint_offset { o + hint_length } else { o }))
        .collect();
    offsets.insert(hint_number, hint_offset);
    offsets.insert(linearization_number, head.len() as u64);
    let end_of_first_page = position_after(&offsets, &placement, &part6_numbers);
    let main_xref_offset = position + hint_length;
    let main_xref_head = format!("xref\n0 {}", second_group_last + 1);
    let main_first_entry = main_xref_offset + main_xref_head.len() as u64;
    let mut main = format!("{main_xref_head}\n0000000000 65535 f \n").into_bytes();
    for n in 1..=second_group_last {
        main.extend_from_slice(format!("{:010} 00000 n \n", offsets[&n]).as_bytes());
    }
    main.extend_from_slice(
        format!(
            "trailer\n<</Size {}>>\nstartxref\n{first_xref_offset}\n%%EOF\n",
            second_group_last + 1
        )
        .as_bytes(),
    );
    let file_length = main_xref_offset + main.len() as u64;

    let mut out = Vec::with_capacity(file_length as usize);
    out.extend_from_slice(&head);
    out.extend_from_slice(&linearization_dict([
        file_length,
        hint_offset,
        hint_length,
        u64::from(part6_numbers[0]),
        end_of_first_page,
        pages.len() as u64,
        main_first_entry,
    ])?);
    out.extend_from_slice(&first_xref(&offsets));
    out.extend_from_slice(&first_trailer(main_xref_offset));
    debug_assert_eq!(out.len() as u64, front_len);
    for &n in &part4_numbers {
        out.extend_from_slice(&bytes[&n]);
    }
    out.extend_from_slice(&hint_bytes);
    for &n in part6_numbers
        .iter()
        .chain(part7_numbers.iter().flatten())
        .chain(&part8_numbers)
        .chain(&part9_numbers)
    {
        out.extend_from_slice(&bytes[&n]);
    }
    if out.len() as u64 != main_xref_offset {
        return Err(Error::InvalidOperation(
            "the linearized layout came out at a different length than it was planned".into(),
        ));
    }
    out.extend_from_slice(&main);
    Ok(out)
}

/// The real offset just past the last of `section`.
fn position_after(offsets: &HashMap<u32, u64>, placement: &Placement, section: &[u32]) -> u64 {
    section
        .last()
        .map_or(0, |n| offsets[n] + placement.length[n])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bits_for_counts_the_bits_a_value_needs() {
        assert_eq!(bits_for(0), 0);
        assert_eq!(bits_for(1), 1);
        assert_eq!(bits_for(2), 2);
        assert_eq!(bits_for(255), 8);
        assert_eq!(bits_for(256), 9);
    }

    #[test]
    fn test_each_hint_column_starts_on_a_byte_boundary() {
        let mut w = BitWriter::default();
        w.column([1, 0, 1], 1);
        w.column([3], 2);
        assert_eq!(w.bytes, vec![0b1010_0000, 0b1100_0000]);
    }

    #[test]
    fn test_a_reference_to_a_missing_object_or_generation_becomes_null() {
        let map = HashMap::from([(5, (0, 1)), (7, (2, 3))]);
        let object = Object::Array(vec![
            Object::Reference(ObjectRef::new(5, 0)),
            Object::Reference(ObjectRef::new(6, 0)),
            Object::Reference(ObjectRef::new(7, 2)),
            Object::Reference(ObjectRef::new(7, 0)),
        ]);
        assert_eq!(
            renumber(&object, &map),
            Object::Array(vec![
                Object::Reference(ObjectRef::new(1, 0)),
                Object::Null,
                Object::Reference(ObjectRef::new(3, 0)),
                Object::Null,
            ])
        );
    }

    #[test]
    fn test_a_page_inherits_its_media_box_from_the_tree() {
        let node = Object::Dictionary(HashMap::from([
            ("Type".to_string(), Object::Name("Pages".into())),
            (
                "MediaBox".to_string(),
                Object::Array(vec![Object::Integer(0), Object::Integer(0)]),
            ),
        ]));
        let page = Object::Dictionary(HashMap::from([
            ("Type".to_string(), Object::Name("Page".into())),
            ("Parent".to_string(), Object::Reference(ObjectRef::new(1, 0))),
        ]));
        let mut objects = BTreeMap::from([(1, node), (2, page)]);
        push_down_inherited(&mut objects, &[2]);
        assert!(dict_of(&objects[&2]).unwrap().contains_key("MediaBox"));
    }

    #[test]
    fn test_a_page_closure_stops_at_other_pages_and_starts_with_contents() {
        let page = |contents: u32, other: u32| {
            Object::Dictionary(HashMap::from([
                ("Contents".to_string(), Object::Reference(ObjectRef::new(contents, 0))),
                ("Annots".to_string(), Object::Reference(ObjectRef::new(other, 0))),
            ]))
        };
        let objects = BTreeMap::from([
            (1, page(3, 4)),
            (2, page(3, 4)),
            (3, Object::Integer(0)),
            (4, Object::Array(vec![Object::Reference(ObjectRef::new(2, 0))])),
        ]);
        let order = closure(&objects, 1, &HashSet::from([2]), true);
        assert_eq!(order, vec![1, 3, 4]);
    }
}
