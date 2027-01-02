//! Shared Optional Content (OCG / OCMD) helpers.
//!
//! Both the text-extraction path (`extractors::text`) and the rendering
//! pipeline (`rendering::page_renderer`) need to decide whether a BDC scope
//! tagged `/OC` belongs to an excluded layer. This module owns the logic so
//! the two callers cannot drift apart (a previous duplication caused a real
//! correctness bug where the renderer failed to decode UTF-16LE / PDFDocEncoding
//! layer names that the extractor handled correctly).
//!
//! NOTE — the two callers apply different *default* policies, by design.
//! `render_page` honours the PDF's own default configuration `/OCProperties/D`
//! (so an OCG marked off in `/D/OFF`, or off under `/D/BaseState /OFF`, is hidden
//! even when the caller passes no layer filter). `extract_text` instead treats
//! all content as visible unless the caller explicitly names layers to exclude,
//! and skips OCG evaluation entirely when that set is empty. Both are spec-
//! defensible — §8.11.3 NOTE 4 leaves it to the consumer whether optional content
//! is processed for a non-interactive (e.g. text-extraction) purpose — but it
//! means the two surfaces can legitimately disagree on visibility for the same
//! PDF. Callers wanting render/extract parity should pass matching `excluded_layers`.
//!
//! References:
//!  - ISO 32000-1:2008 §8.11.2 — Optional Content
//!  - ISO 32000-1:2008 §8.11.2.2 — Optional Content Membership Dictionaries
//!  - ISO 32000-1:2008 §7.9.2 — Text string encoding (UTF-16BE/LE/PDFDocEncoding)

use std::collections::{HashMap, HashSet};

use crate::document::{PdfDocument, Resolved};
use crate::limits::Allowance;
use crate::object::{Object, ObjectRef};

/// The entry under which [`default_off_groups`] holds a group: its object
/// identity. /D lists group *dictionaries* (§8.11.4.3); a group's /Name is a
/// label for a user interface (§8.11.2.1), and two groups may share one. The
/// leading NUL keeps the entry from equalling a layer name a caller passes:
/// a name object cannot contain NUL (§7.3.5).
pub(crate) fn group_key(r: ObjectRef) -> String {
    format!("\0{} {}", r.id, r.gen)
}

/// The entry under which [`default_off_groups`] also holds an off group's
/// name, for a group met with no identity: a direct dictionary, which
/// §8.11.2.1 does not allow but files carry, can only be matched by name.
fn unidentified_key(name: &str) -> String {
    format!("\u{1}{name}")
}

/// The entry under which a configuration held by identity records that the
/// group held under `key` takes no part in visibility: none of its intents is
/// one of the configuration's (§8.11.2.3). A group's own entries never begin
/// with this marker.
fn no_part_key(key: &str) -> String {
    format!("\u{2}{key}")
}

/// Whether a group, found at `at` (when indirect) with dictionary `dict`,
/// takes no part in visibility under the configuration `excluded` came from.
/// §8.11.2.3: "If there is no match, the group shall have no effect on
/// visibility."
fn takes_no_part(
    at: Option<ObjectRef>,
    dict: &HashMap<String, Object>,
    excluded: &HashSet<String>,
) -> bool {
    match at {
        Some(r) => excluded.contains(&no_part_key(&group_key(r))),
        None => group_name(dict).is_some_and(|n| excluded.contains(&no_part_key(&n))),
    }
}

/// A group's /Name as text, whether a name object or a text string.
fn group_name(dict: &HashMap<String, Object>) -> Option<String> {
    match dict.get("Name")? {
        Object::Name(n) => Some(n.clone()),
        o => Some(decode_pdf_text_string(o.as_string()?)),
    }
}

/// Whether a group, found at `at` (when indirect) with dictionary `dict`, is
/// off: its identity is in `excluded` (the document's configuration), or,
/// met as a direct dictionary, its name is among the configuration's off
/// groups, or its /Name is one of a caller's layer names.
fn group_is_off(
    at: Option<ObjectRef>,
    dict: &HashMap<String, Object>,
    excluded: &HashSet<String>,
) -> bool {
    let by_config = match at {
        Some(r) => excluded.contains(&group_key(r)),
        None => group_name(dict).is_some_and(|n| excluded.contains(&unidentified_key(&n))),
    };
    by_config
        || dict
            .get("Name")
            .is_some_and(|n| ocg_name_is_excluded(n, excluded))
}

/// Compute the document's default-off OCG names per ISO 32000-1 §8.11.4.
///
/// Reads `/OCProperties/D` (the default configuration) and returns the set of
/// OCG `/Name` strings that are off in the default state. Logic:
///
///  - `/D/BaseState` = `/ON` (or absent): OCGs default to on. `/D/OFF` lists
///     names that are explicitly turned off.
///  - `/D/BaseState` = `/OFF`: OCGs default to off. All OCGs in `/OCProperties
///    /OCGs` that are NOT in `/D/ON` are off.
///  - `/D/BaseState` = `/Unchanged`: treat as `/ON` (libraries have no prior
///    viewer state to preserve).
///  - `/OCProperties` or `/D` absent: returns empty set (all OCGs on).
///
/// Callers typically combine this with caller-supplied `excluded_layers` via
/// `default_off | excluded_layers` to get the effective "off" set for filtering.
pub fn compute_default_off_ocgs(doc: &PdfDocument) -> HashSet<String> {
    default_off(doc, false)
}

/// The OCG names an alternate configuration (an `/OCProperties /Configs`
/// entry, ISO 32000-1 §8.11.4.3) turns off, found as
/// [`compute_default_off_ocgs`] finds the default's: pass them as
/// `excluded_layers` to extract a page as that configuration shows it. A
/// name no configuration carries is an error.
pub fn compute_config_off_ocgs(
    doc: &PdfDocument,
    name: &str,
) -> crate::error::Result<HashSet<String>> {
    config_off(doc, Some(name), false)
}

/// The groups configuration `name` turns off (the default `/D` when `None`),
/// held by identity as [`default_off_groups`] holds them.
#[cfg(feature = "rendering")]
pub(crate) fn config_off_groups(
    doc: &PdfDocument,
    name: Option<&str>,
) -> crate::error::Result<HashSet<String>> {
    config_off(doc, name, true)
}

/// The groups the document's default configuration turns off, as
/// [`compute_default_off_ocgs`] finds them, each held by its identity
/// ([`group_key`]) rather than its name, so a group that shares a name with
/// one turned off stays on. A group given directly rather than by reference
/// (which §8.11.2.1 does not allow) is held by its name.
pub(crate) fn default_off_groups(doc: &PdfDocument) -> HashSet<String> {
    default_off(doc, true)
}

/// Apply the document's Print usage applications to `off` (a
/// [`default_off_groups`] set) for a render made to be printed: each `/D /AS`
/// entry whose `/Event` is `/Print` and whose `/Category` includes `/Print`
/// sets every group it lists from that group's `/Usage /Print /PrintState`
/// (§8.11.4.4, Tables 101 to 103), whatever `/D` said. A usage dictionary no
/// application names switches nothing.
#[cfg(feature = "rendering")]
pub(crate) fn apply_print_usage(doc: &PdfDocument, off: &mut HashSet<String>) {
    apply_usage(doc, off, "Print", "PrintState");
}

/// Apply the document's View usage applications to `off` (a
/// [`default_off_groups`] set) for content shown on screen: each `/D /AS`
/// entry whose `/Event` is `/View` and whose `/Category` includes `/View`
/// sets every group it lists from that group's `/Usage /View /ViewState`
/// (§8.11.4.4, Tables 101 and 102) — /OFF hides it, /ON shows it, whatever
/// `/ON` and `/OFF` said.
pub(crate) fn apply_view_usage(doc: &PdfDocument, off: &mut HashSet<String>) {
    apply_usage(doc, off, "View", "ViewState");
}

/// The usage applications of the default configuration for `event` (a
/// Table 103 `/Event` that is also the usage category's name), each group
/// they list set from its `/Usage /<event> /<state_key>`.
fn apply_usage(doc: &PdfDocument, off: &mut HashSet<String>, event: &str, state_key: &str) {
    let Some(d) = doc
        .catalog()
        .ok()
        .and_then(|c| {
            c.as_dict()
                .and_then(|c| resolve_indirect(c.get("OCProperties"), doc))
        })
        .and_then(|oc| {
            oc.as_dict()
                .and_then(|oc| resolve_indirect(oc.get("D"), doc))
        })
    else {
        return;
    };
    let Some(apps) = d.as_dict().and_then(|d| resolve_indirect(d.get("AS"), doc)) else {
        return;
    };
    let mut lists = HashSet::new();
    let mut judged = HashSet::new();
    let has_event = |categories: Option<&Object>| {
        categories
            .and_then(|c| doc.resolve_shared(c).ok())
            .is_some_and(|c| {
                c.as_array()
                    .is_some_and(|c| c.iter().any(|o| o.as_name() == Some(event)))
            })
    };
    // Any number of entries may name one array of categories.
    let mut shared: HashMap<ObjectRef, bool> = HashMap::new();
    for app in distinct_entries(&apps) {
        let Ok(app) = doc.resolve_shared(app) else {
            continue;
        };
        let Some(app) = app.as_dict() else {
            continue;
        };
        let is_event =
            resolve_indirect(app.get("Event"), doc).is_some_and(|e| e.as_name() == Some(event));
        let categories = app.get("Category");
        let names_category = match categories.and_then(Object::as_reference) {
            Some(r) => *shared.entry(r).or_insert_with(|| has_event(categories)),
            None => has_event(categories),
        };
        if !is_event || !names_category {
            continue;
        }
        // A group's state is the same wherever it is listed.
        let list = app.get("OCGs");
        if let Some(r) = list.and_then(Object::as_reference) {
            if !lists.insert(r.id) {
                continue;
            }
        }
        let Some(groups) = resolve_indirect(list, doc) else {
            continue;
        };
        for item in distinct_entries(&groups) {
            if item.as_reference().is_some_and(|r| !judged.insert(r.id)) {
                continue;
            }
            let Some((key, group)) = group_entry(item, doc, true) else {
                continue;
            };
            let entry = |of: &Object, key: &str| {
                let value = of.as_dict()?.get(key)?;
                Some(doc.resolve_shared(value).ok()?.into_shared())
            };
            let state = entry(&group, "Usage")
                .and_then(|usage| entry(&usage, event))
                .and_then(|view| view.as_dict()?.get(state_key).cloned());
            let name_key = group
                .as_dict()
                .and_then(group_name)
                .map(|n| unidentified_key(&n));
            match state.as_ref().and_then(Object::as_name) {
                Some("OFF") => {
                    off.insert(key);
                    off.extend(name_key);
                },
                Some("ON") => {
                    off.remove(&key);
                    if let Some(k) = name_key {
                        off.remove(&k);
                    }
                },
                _ => {},
            }
        }
    }
}

fn default_off(doc: &PdfDocument, by_identity: bool) -> HashSet<String> {
    // The default configuration always exists to apply; a malformed one
    // turns nothing off.
    config_off(doc, None, by_identity).unwrap_or_default()
}

/// The groups configuration `name` turns off (`/D` when `None`), held by
/// identity or by name as [`default_off_groups`] and
/// [`compute_default_off_ocgs`] hold them. A name no `/Configs` entry carries
/// is an error.
fn config_off(
    doc: &PdfDocument,
    name: Option<&str>,
    by_identity: bool,
) -> crate::error::Result<HashSet<String>> {
    let unknown = |name: &str| {
        crate::error::Error::InvalidOperation(format!(
            "the document has no optional content configuration named {name:?}"
        ))
    };
    let oc_dict = doc
        .catalog()
        .ok()
        .and_then(|c| {
            c.as_dict()
                .and_then(|c| resolve_indirect(c.get("OCProperties"), doc))
        })
        .and_then(|o| o.as_dict().cloned());
    let Some(oc_dict) = oc_dict else {
        return match name {
            Some(n) => Err(unknown(n)),
            None => Ok(HashSet::new()),
        };
    };
    let default = resolve_indirect(oc_dict.get("D"), doc).and_then(|d| d.as_dict().cloned());
    let config = match name {
        None => default.clone(),
        Some(n) => {
            let configs = resolve_indirect(oc_dict.get("Configs"), doc);
            let found = configs
                .as_ref()
                .and_then(Object::as_array)
                .map(Vec::as_slice)
                .unwrap_or_default()
                .iter()
                .filter_map(|c| resolve_indirect(Some(c), doc).and_then(|c| c.as_dict().cloned()))
                .find(|c| group_name(c).as_deref() == Some(n));
            Some(found.ok_or_else(|| unknown(n))?)
        },
    };
    let Some(config) = config else {
        return Ok(HashSet::new());
    };

    // §7.3.10: an indirect name is the same value as a direct one.
    let base_state = resolve_indirect(config.get("BaseState"), doc);
    let base_state = base_state
        .as_ref()
        .and_then(Object::as_name)
        .unwrap_or("ON");
    let on_set = collect_ocg_name_set(config.get("ON"), doc, by_identity);
    let off_set = collect_ocg_name_set(config.get("OFF"), doc, by_identity);

    let mut off = HashSet::new();
    match base_state {
        "OFF" => {
            // All OCGs default off; explicit /ON entries are on.
            let all_ocgs = collect_ocg_name_set(oc_dict.get("OCGs"), doc, by_identity);
            #[expect(clippy::iter_over_hash_type, reason = "inserts into a set")]
            for group in all_ocgs {
                if !on_set.contains(&group) {
                    off.insert(group);
                }
            }
        },
        // Table 101: an alternate configuration's /Unchanged keeps the state
        // the groups have, which for a reader with no interactive history is
        // the default configuration's; its /ON and /OFF then change it. /D's
        // own /Unchanged, with nothing before it, is /ON.
        "Unchanged" if name.is_some() => {
            off = config_off(doc, None, by_identity)?;
            // Which groups take part is this configuration's to say, below.
            off.retain(|key| !key.starts_with('\u{2}'));
            #[expect(clippy::iter_over_hash_type, reason = "removes from a set")]
            for group in &on_set {
                off.remove(group);
            }
            off.extend(off_set);
        },
        // /ON: only the explicit /OFF entries are off.
        _ => off.extend(off_set),
    }

    // §8.11.2.3: "If one or more of a group's intents is contained in the
    // current configuration's set of intents, the group shall be used in
    // determining visibility. If there is no match, the group shall have no
    // effect on visibility." Table 101 makes the configuration's `/Intent`
    // default to `/View` (and requires `/View` for `/D`); Table 98 gives a
    // group the same default. `/All` stands for every intent; an empty
    // array is no intent, so no group is used and nothing is off.
    //
    // Held by identity, each group that takes no part is also recorded
    // ([`no_part_key`]), so that a membership dictionary's /P policy leaves it
    // out rather than counting it as on.
    let config_intents = intent_names(config.get("Intent"), doc);
    if !config_intents.contains("All") {
        let idle = groups_without_part(oc_dict.get("OCGs"), &config_intents, doc, by_identity);
        off.retain(|group| !config_intents.is_empty() && !idle.contains(group));
        if by_identity {
            off.extend(idle.iter().map(|group| no_part_key(group)));
        }
    }

    Ok(off)
}

/// An `/Intent` value — a name or an array of names — defaulting to `/View`
/// when absent. An empty array is no intent at all (§8.11.2.3), not the
/// default.
fn stated_intents(obj: Option<&Object>, doc: &PdfDocument) -> Vec<String> {
    stated_intents_within(obj, doc, &Allowance::of(usize::MAX))
}

fn stated_intents_within(obj: Option<&Object>, doc: &PdfDocument, room: &Allowance) -> Vec<String> {
    match resolve_within(obj, doc, room).as_deref() {
        Some(Object::Name(n)) => vec![n.clone()],
        Some(Object::Array(a)) => a
            .iter()
            .filter_map(|o| o.as_name().map(str::to_string))
            .collect(),
        _ => vec!["View".to_string()],
    }
}

/// [`stated_intents`] as a set, to look one up in.
fn intent_names(obj: Option<&Object>, doc: &PdfDocument) -> HashSet<String> {
    stated_intents(obj, doc).into_iter().collect()
}

/// The groups of `/OCGs` with no intent among `config_intents`. What a group
/// with no `/Name`, or one not listed, is for is not known: it takes part.
fn groups_without_part(
    arr_obj: Option<&Object>,
    config_intents: &HashSet<String>,
    doc: &PdfDocument,
    by_identity: bool,
) -> HashSet<String> {
    let takes_part = |intent: Option<&Object>| {
        let intents = intent_names(intent, doc);
        !config_intents.is_empty()
            && (intents.contains("All") || !intents.is_disjoint(config_intents))
    };
    // Any number of groups may name one array of intents.
    let mut shared: HashMap<u32, bool> = HashMap::new();
    let mut idle = HashSet::new();
    let Some(arr) = resolve_indirect(arr_obj, doc) else {
        return idle;
    };
    for item in distinct_entries(&arr) {
        let Some((key, group)) = group_entry(item, doc, by_identity) else {
            continue;
        };
        let intent = group.as_dict().and_then(|d| d.get("Intent"));
        let has_part = match intent.and_then(Object::as_reference) {
            Some(r) => *shared.entry(r.id).or_insert_with(|| takes_part(intent)),
            None => takes_part(intent),
        };
        // Of several groups with one name, the last counts.
        if has_part {
            idle.remove(&key);
        } else {
            idle.insert(key);
        }
    }
    idle
}

/// The entries of an array of groups, each object once: a few bytes name a
/// group again, and reading it costs what it holds. They are told apart by
/// number alone: under another generation the same object is read.
pub(crate) fn distinct_entries(groups: &Object) -> impl Iterator<Item = &Object> {
    let mut seen = HashSet::new();
    groups
        .as_array()
        .into_iter()
        .flatten()
        .filter(move |item| item.as_reference().is_none_or(|r| seen.insert(r.id)))
}

/// A group listed in /OCGs, /ON or /OFF: the key it is held under (its
/// identity when `by_identity` and it is indirect, else its /Name) and its
/// dictionary.
fn group_entry<'a>(
    item: &'a Object,
    doc: &PdfDocument,
    by_identity: bool,
) -> Option<(String, Resolved<'a>)> {
    let group = doc.resolve_shared(item).ok()?;
    let dict = group.as_dict()?;
    let key = match item.as_reference() {
        Some(r) if by_identity => group_key(r),
        _ => group_name(dict)?,
    };
    Some((key, group))
}

fn resolve_indirect(obj: Option<&Object>, doc: &PdfDocument) -> Option<Object> {
    let obj = obj?;
    match obj.as_reference() {
        Some(r) => doc.load_object(r).ok(),
        None => Some(obj.clone()),
    }
}

fn collect_ocg_name_set(
    arr_obj: Option<&Object>,
    doc: &PdfDocument,
    by_identity: bool,
) -> HashSet<String> {
    let Some(resolved) = resolve_indirect(arr_obj, doc) else {
        return HashSet::new();
    };
    let mut keys = HashSet::new();
    for item in distinct_entries(&resolved) {
        let Some((key, group)) = group_entry(item, doc, by_identity) else {
            continue;
        };
        // A group held by identity is also held by name under its own
        // marker, for a direct dictionary that names it.
        if by_identity {
            if let Some(name) = group.as_dict().and_then(group_name) {
                keys.insert(unidentified_key(&name));
            }
        }
        keys.insert(key);
    }
    keys
}

/// OCMD visibility policy (`/P` entry). Per ISO 32000-1 §8.11.2.2 Table 102.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcmdPolicy {
    /// Visible if **any** referenced OCG is on. (Default per spec.)
    AnyOn,
    /// Visible only if **all** referenced OCGs are on.
    AllOn,
    /// Visible if **any** referenced OCG is off.
    AnyOff,
    /// Visible only if **all** referenced OCGs are off.
    AllOff,
}

impl OcmdPolicy {
    fn from_name(s: &str) -> Self {
        match s {
            "AllOn" => OcmdPolicy::AllOn,
            "AnyOff" => OcmdPolicy::AnyOff,
            "AllOff" => OcmdPolicy::AllOff,
            // "AnyOn" or anything unknown -> spec default
            _ => OcmdPolicy::AnyOn,
        }
    }
}

/// Decode a text string (ISO 32000-1 §7.9.2.2): UTF-16BE behind `FE FF`,
/// UTF-8 behind `EF BB BF`, else PDFDocEncoding. See
/// `crate::text_string::decode_text_string`, which this is.
pub fn decode_pdf_text_string(bytes: &[u8]) -> String {
    crate::text_string::decode_text_string(bytes)
}

/// Check if a `Name` value (which can be either a `/Name` token or a PDF string)
/// matches any entry in `excluded`.
pub fn ocg_name_is_excluded(name_obj: &Object, excluded: &HashSet<String>) -> bool {
    if let Some(name_str) = name_obj.as_name() {
        return excluded.contains(name_str);
    }
    if let Some(name_bytes) = name_obj.as_string() {
        let name_str = decode_pdf_text_string(name_bytes);
        return excluded.contains(&name_str);
    }
    false
}

/// Resolve a BDC `properties` operand into a property dictionary.
///
/// `properties` is either an inline dictionary (e.g. `BDC /OC << /Name /Foo >>`)
/// or a name (e.g. `BDC /OC /MC0`) which references an entry in the page's
/// `/Resources /Properties` dictionary.
///
/// Handles indirect references at every level (the resources dict, the
/// Properties sub-dict, and the property entry itself can all be `Reference`s).
/// `doc` may be `None` — in that case only the inline-dict fast path resolves;
/// the name-reference path requires indirect-object resolution.
pub fn resolve_bdc_properties(
    properties: &Object,
    resources: Option<&Object>,
    doc: Option<&PdfDocument>,
) -> Option<HashMap<String, Object>> {
    let (properties, _) = resolve_bdc_properties_at(properties, resources, doc)?;
    properties.as_dict().cloned()
}

/// [`resolve_bdc_properties`], also returning the reference the dictionary
/// was found at when it is indirect, which is a group's identity.
/// `properties` may also be a bare reference (an XObject's or annotation's
/// /OC).
pub(crate) fn resolve_bdc_properties_at<'a>(
    properties: &'a Object,
    resources: Option<&'a Object>,
    doc: Option<&PdfDocument>,
) -> Option<(Resolved<'a>, Option<ObjectRef>)> {
    if properties.as_dict().is_some() {
        return Some((Resolved::Borrowed(properties), None));
    }
    let shared = |doc: &PdfDocument, r| {
        let found = doc.load_object_shared(r).ok()?;
        found.as_dict()?;
        Some((Resolved::Shared(found), Some(r)))
    };
    if let Some(r) = properties.as_reference() {
        return shared(doc?, r);
    }

    let prop_name = properties.as_name()?;
    let resources = resources?;
    let doc = doc?;
    // Written in the resources, a property list is read where it is: a page
    // may name it any number of times.
    let lists = doc
        .resolve_shared(resources)
        .ok()?
        .into_entry("Properties")?;
    let lists = match lists.as_reference() {
        Some(r) => Resolved::Shared(doc.load_object_shared(r).ok()?),
        None => lists,
    };
    let found = lists.into_entry(prop_name)?;
    if let Some(r) = found.as_reference() {
        return shared(doc, r);
    }
    found.as_dict()?;
    Some((found, None))
}

/// Collect the `/Name` strings of every OCG referenced by an OCMD `/OCGs` entry.
///
/// `/OCGs` may be either a single OCG dictionary (or reference) or an array of
/// them. Each entry that resolves to a dictionary with a `/Name` contributes
/// one name. References that fail to resolve are silently skipped.
fn collect_ocmd_ocg_names(
    ocgs_obj: &Object,
    doc: &PdfDocument,
) -> Vec<(Option<ObjectRef>, std::sync::Arc<Object>)> {
    let group = |obj: &Object| {
        let found = doc.resolve_shared(obj).ok()?;
        found.as_dict()?;
        Some((obj.as_reference(), found.into_shared()))
    };
    // An indirect /OCGs may stand for the array as well as for one group.
    match doc.resolve_shared(ocgs_obj) {
        Ok(list) if list.as_array().is_some() => {
            distinct_entries(&list).filter_map(group).collect()
        },
        _ => group(ocgs_obj).into_iter().collect(),
    }
}

/// Whether `dict` is an optional-content membership dictionary (`/OCMD`).
///
/// §8.11.2.2 names the kind by `/Type`. A dictionary with no `/Type` is a
/// membership dictionary when it carries `/OCGs` or `/VE`, which a group
/// never does.
pub(crate) fn is_membership_dictionary(dict: &HashMap<String, Object>, doc: &PdfDocument) -> bool {
    match resolve_indirect(dict.get("Type"), doc)
        .as_ref()
        .and_then(Object::as_name)
    {
        Some(kind) => kind == "OCMD",
        None => dict.contains_key("OCGs") || dict.contains_key("VE"),
    }
}

/// What an optional-content group's `/Usage /PageElement /Subtype` declares
/// its content to be (ISO 32000-1:2008 §8.11.4.4, Table 102): a header or
/// footer (`HF`), foreground (`FG`) or background (`BG`) artwork, or a logo
/// (`L`). A classification, not a visibility switch: the group may be on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PageElement {
    /// `HF`: running header or footer.
    HeaderFooter,
    /// `FG`, `BG` or `L`: artwork that is not a paragraph.
    Artwork,
}

fn page_element_of_group(
    group: &HashMap<String, Object>,
    doc: &PdfDocument,
) -> Option<PageElement> {
    let usage = resolve_indirect(group.get("Usage"), doc)?;
    let element = resolve_indirect(usage.as_dict()?.get("PageElement"), doc)?;
    let subtype = resolve_indirect(element.as_dict()?.get("Subtype"), doc)?;
    match subtype.as_name()? {
        "HF" => Some(PageElement::HeaderFooter),
        "FG" | "BG" | "L" => Some(PageElement::Artwork),
        _ => None,
    }
}

/// The page element a marked-content `/OC` property list declares, when it
/// is a group (or a membership dictionary all of whose groups declare the
/// same kind). `None` when nothing is declared or the groups disagree.
pub(crate) fn declared_page_element(
    properties: &Object,
    resources: Option<&Object>,
    doc: Option<&PdfDocument>,
) -> Option<PageElement> {
    /// A membership dictionary naming more groups than this is not read.
    const MAX_GROUPS: usize = 64;
    let doc = doc?;
    let (found, _) = resolve_bdc_properties_at(properties, resources, Some(doc))?;
    let dict = found.as_dict()?;
    if !is_membership_dictionary(dict, doc) {
        return page_element_of_group(dict, doc);
    }
    let listed = dict.get("OCGs")?;
    let groups = doc.resolve_shared(listed).ok()?;
    let items: Vec<&Object> = match groups.as_array() {
        Some(_) => distinct_entries(&groups).take(MAX_GROUPS + 1).collect(),
        None => vec![listed],
    };
    if items.is_empty() || items.len() > MAX_GROUPS {
        return None;
    }
    let mut kind = None;
    for item in items {
        let group = doc.resolve_shared(item).ok()?;
        let this = page_element_of_group(group.as_dict()?, doc)?;
        if *kind.get_or_insert(this) != this {
            return None;
        }
    }
    kind
}

/// Decide whether a resolved BDC properties dict represents an excluded
/// optional-content scope (OCG or OCMD).
///
/// Semantics:
///  - **OCG** (dict has `/Name`): excluded iff the name is in `excluded`.
///  - **OCMD** (dict has `/Type /OCMD`): if `/VE` is present, evaluate the
///    visibility expression tree (`/And`, `/Or`, `/Not`); otherwise apply
///    the `/P` policy (`AnyOn` default) over the `/OCGs` membership where
///    `on = !excluded`. Content is excluded iff the result is "hidden".
pub fn check_ocg_excluded(
    props_dict: &HashMap<String, Object>,
    doc: &PdfDocument,
    excluded: &HashSet<String>,
) -> bool {
    check_ocg_excluded_at(props_dict, None, doc, excluded)
}

/// [`check_ocg_excluded`] for a dictionary found at `at`, so that a group
/// the document's configuration turns off is matched by identity.
fn check_ocg_excluded_at(
    props_dict: &HashMap<String, Object>,
    at: Option<ObjectRef>,
    doc: &PdfDocument,
    excluded: &HashSet<String>,
) -> bool {
    // A membership dictionary is one by its `/Type` (or, with none, by its
    // `/OCGs` or `/VE`), whatever `/Name` it also carries (§8.11.2.2); any
    // other dictionary is a group, which the configuration turns on or off by
    // identity whether or not it has a label.
    if !is_membership_dictionary(props_dict, doc) {
        return group_is_off(at, props_dict, excluded);
    }

    // §7.3.10: any of these entries may be written as an indirect object.
    // /VE takes precedence over /P per ISO 32000-1 §8.11.2.2.
    if let Some(ve) = props_dict.get("VE") {
        return !evaluate_visibility_expression(ve, doc, excluded);
    }

    // /P — visibility policy. Defaults to /AnyOn.
    let policy = resolve_indirect(props_dict.get("P"), doc)
        .as_ref()
        .and_then(Object::as_name)
        .map(OcmdPolicy::from_name)
        .unwrap_or(OcmdPolicy::AnyOn);

    let groups = match props_dict.get("OCGs") {
        Some(o) => collect_ocmd_ocg_names(o, doc),
        None => return false,
    };

    ocmd_is_hidden(&groups, policy, excluded)
}

/// Evaluate an OCMD `/VE` visibility expression to a boolean visibility state.
///
/// Per ISO 32000-1 §8.11.2.2 a visibility expression is an array whose first
/// element is the operator (`/And`, `/Or`, or `/Not`) and remaining elements
/// are operands. Each operand is either:
///  - An indirect reference to an OCG dict (evaluates to that OCG's on-state)
///  - A nested visibility expression array (evaluates recursively)
///
/// Returns `true` if the expression resolves to "visible", `false` to "hidden".
/// For our exclusion model an OCG is on iff its `/Name` is NOT in `excluded`.
/// Bounded recursion depth prevents stack overflow on hostile/malformed input.
fn evaluate_visibility_expression(
    expr: &Object,
    doc: &PdfDocument,
    excluded: &HashSet<String>,
) -> bool {
    /// The most expression nodes one evaluation visits. A visibility
    /// expression names each group once or a few times; its operands may be
    /// shared references, so without a bound a chain of shared operands is
    /// evaluated exponentially many times.
    const MAX_VISIBILITY_NODES: usize = 4096;

    struct Walk<'a> {
        doc: &'a PdfDocument,
        excluded: &'a HashSet<String>,
        // Each referenced sub-expression's value, computed once.
        known: HashMap<u32, bool>,
        visited: usize,
        cut: bool,
    }

    fn eval(w: &mut Walk<'_>, expr: &Object, depth: u8) -> bool {
        w.visited += 1;
        if depth > 16 || w.visited > MAX_VISIBILITY_NODES {
            w.cut = true;
            return true;
        }
        let reference = expr.as_reference();
        if let Some(r) = reference {
            if let Some(&v) = w.known.get(&r.id) {
                return v;
            }
        }
        let value = eval_resolved(w, expr, reference, depth);
        if let Some(r) = reference {
            w.known.insert(r.id, value);
        }
        value
    }

    fn eval_resolved(
        w: &mut Walk<'_>,
        expr: &Object,
        reference: Option<crate::object::ObjectRef>,
        depth: u8,
    ) -> bool {
        // Resolve indirect references — operands may be direct OCG refs.
        let Ok(resolved) = w.doc.resolve_shared(expr) else {
            return true;
        };

        // Leaf: an OCG dictionary. On iff it is not off.
        if let Some(d) = resolved.as_dict() {
            if !is_membership_dictionary(d, w.doc) {
                return !group_is_off(reference, d, w.excluded);
            }
            return true;
        }

        // Expression: array starting with operator name.
        let arr = match resolved.as_array() {
            Some(a) => a,
            None => return true,
        };
        let op = match arr.first().and_then(|o| o.as_name()) {
            Some(n) => n,
            None => return true,
        };

        match op {
            "Not" => !arr.get(1).map(|o| eval(w, o, depth + 1)).unwrap_or(true),
            "And" => arr[1..].iter().all(|o| eval(w, o, depth + 1)),
            "Or" => arr[1..].iter().any(|o| eval(w, o, depth + 1)),
            _ => true,
        }
    }

    let mut walk = Walk {
        doc,
        excluded,
        known: HashMap::new(),
        visited: 0,
        cut: false,
    };
    let visible = eval(&mut walk, expr, 0);
    if walk.cut {
        // §8.11.2.2 gives no limit, so a deeper or larger expression is
        // read as visible — and said so, not silently.
        let message = format!(
            "optional-content visibility expression deeper than 16 levels or over {MAX_VISIBILITY_NODES} \
             nodes; the part past the limit is read as visible"
        );
        log::warn!("{message}");
        crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::SpecViolation,
            page: None,
            message,
            spec_section: Some("8.11.2.2"),
        });
    }
    visible
}

/// Resolve BDC properties and decide if the resulting scope is excluded.
///
/// Convenience wrapper combining [`resolve_bdc_properties`] and
/// [`check_ocg_excluded`] — the typical call site (BDC operator handler) just
/// needs the boolean.
pub fn resolve_and_check_ocg_excluded(
    properties: &Object,
    resources: Option<&Object>,
    doc: Option<&PdfDocument>,
    excluded: &HashSet<String>,
) -> bool {
    let Some((found, at)) = resolve_bdc_properties_at(properties, resources, doc) else {
        return false;
    };
    let Some(props_dict) = found.as_dict() else {
        return false;
    };
    // OCMD evaluation needs the document to resolve referenced OCG /Name fields,
    // but the inline-OCG case (Name in the props dict) does not. If we have no
    // doc, only the OCG-Name short-circuit inside check_ocg_excluded can fire.
    match doc {
        Some(d) => check_ocg_excluded_at(props_dict, at, d, excluded),
        None => {
            // Without a doc, only direct OCG checks (Name in props dict) are
            // possible — the OCMD path needs to resolve /OCGs refs.
            if let Some(ocg_name) = props_dict.get("Name") {
                return ocg_name_is_excluded(ocg_name, excluded);
            }
            false
        },
    }
}

/// Resolve an annotation `/OC` entry (an OCG or OCMD dict, possibly indirect)
/// and decide whether the annotation belongs to an excluded layer.
///
/// Per ISO 32000-1 §12.5.2, annotation dictionaries can carry an `/OC` entry
/// that references the OCG / OCMD the annotation belongs to. If that scope is
/// excluded, the annotation should not be rendered.
pub fn annotation_is_excluded(
    oc_obj: &Object,
    doc: &PdfDocument,
    excluded: &HashSet<String>,
) -> bool {
    // No short cut on an empty `excluded`: an OCMD's /VE or /P can hide
    // content while every group is on.
    let resolved = if let Some(r) = oc_obj.as_reference() {
        match doc.load_object(r) {
            Ok(o) => o,
            Err(_) => return false,
        }
    } else {
        oc_obj.clone()
    };
    let dict = match resolved.as_dict() {
        Some(d) => d,
        None => return false,
    };
    check_ocg_excluded_at(dict, oc_obj.as_reference(), doc, excluded)
}

/// Apply an OCMD policy to a list of referenced OCG names.
///
/// Returns `true` if the content should be **hidden** (i.e. the scope evaluates
/// to "not visible"). With no referenced OCGs the result is `false` (spec says
/// such an OCMD is always visible, which mirrors the AnyOn-with-empty case).
///
/// Semantics (membership state: `on = !excluded`):
///  - `AnyOn`  — visible iff any referenced OCG is on → hide iff all are off.
///  - `AllOn`  — visible iff all referenced OCGs are on → hide iff any is off.
///  - `AnyOff` — visible iff any referenced OCG is off → hide iff all are on.
///  - `AllOff` — visible iff all referenced OCGs are off → hide iff any is on.
///
/// A group the configuration does not use (§8.11.2.3) has no effect on
/// visibility, so it is left out of the policy; with none left, the content
/// is visible.
fn ocmd_is_hidden(
    groups: &[(Option<ObjectRef>, std::sync::Arc<Object>)],
    policy: OcmdPolicy,
    excluded: &HashSet<String>,
) -> bool {
    let groups: Vec<_> = groups
        .iter()
        .filter_map(|(at, group)| Some((*at, group.as_dict()?)))
        .filter(|(at, group)| !takes_no_part(*at, group, excluded))
        .collect();
    if groups.is_empty() {
        return false;
    }

    let mut any_on = false;
    let mut any_off = false;
    let mut all_on = true;
    let mut all_off = true;

    for (at, group) in groups {
        let is_off = group_is_off(at, group, excluded);
        if is_off {
            any_off = true;
            all_on = false;
        } else {
            any_on = true;
            all_off = false;
        }
    }

    match policy {
        OcmdPolicy::AnyOn => !any_on,   // hide when none are on
        OcmdPolicy::AllOn => !all_on,   // hide when any is off
        OcmdPolicy::AnyOff => !any_off, // hide when none are off
        OcmdPolicy::AllOff => !all_off, // hide when any is on
    }
}

/// A document's optional content properties (Table 100), as written.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct OcProperties {
    /// Every optional content group the document lists in /OCGs.
    pub groups: Vec<OcGroup>,
    /// The default configuration, /D.
    pub default_config: OcConfig,
    /// Alternate configurations, /Configs.
    pub configs: Vec<OcConfig>,
}

/// One optional content group (Table 98).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct OcGroup {
    /// The group's identity: its object reference.
    pub id: ObjectRef,
    /// /Name, the label a user interface shows.
    pub name: String,
    /// /Intent, `View` when absent.
    pub intents: Vec<String>,
    /// Whether the default configuration shows the group.
    pub visible_by_default: bool,
}

/// An optional content configuration (Table 101).
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct OcConfig {
    /// /Name.
    pub name: Option<String>,
    /// /Creator.
    pub creator: Option<String>,
    /// /BaseState: `ON` (the default), `OFF` or `Unchanged`.
    pub base_state: String,
    /// /ON: groups turned on.
    pub on: Vec<ObjectRef>,
    /// /OFF: groups turned off.
    pub off: Vec<ObjectRef>,
    /// /Intent: `View` when absent.
    pub intent: Vec<String>,
    /// /Order: how a user interface lists the groups.
    pub order: Vec<OcOrderItem>,
    /// /ListMode: `AllPages` (the default) or `VisiblePages`.
    pub list_mode: String,
    /// /RBGroups: sets of groups of which at most one is on at a time.
    pub rb_groups: Vec<Vec<ObjectRef>>,
    /// /Locked: groups a user may not toggle.
    pub locked: Vec<ObjectRef>,
}

/// An entry of a configuration's /Order (Table 101).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub enum OcOrderItem {
    /// A group.
    Group(ObjectRef),
    /// A nested list, labelled when its first element is a text string.
    Labeled {
        /// The label.
        label: Option<String>,
        /// The list's entries.
        items: Vec<OcOrderItem>,
    },
}

impl PdfDocument {
    /// The document's optional content properties (§8.11.4, Table 100):
    /// the groups with their default visibility, the default configuration
    /// and the alternate ones; `None` when the catalog has no /OCProperties.
    pub fn optional_content(&self) -> crate::error::Result<Option<OcProperties>> {
        self.require_strings_readable()?;
        let catalog = self.catalog()?;
        let Some(oc) = catalog
            .as_dict()
            .and_then(|c| resolve_indirect(c.get("OCProperties"), self))
        else {
            return Ok(None);
        };
        let Some(oc) = oc.as_dict() else {
            return Ok(None);
        };
        let room = Allowance::of(MAX_LISTED_BYTES);
        let off = default_off_groups(self);
        let listed = resolve_indirect(oc.get("OCGs"), self).unwrap_or(Object::Null);
        let groups = distinct_entries(&listed)
            .filter_map(|item| {
                let id = item.as_reference()?;
                let group = self.load_object_shared(id).ok()?;
                let dict = group.as_dict()?;
                Some(OcGroup {
                    id,
                    name: group_name(dict).unwrap_or_default(),
                    intents: stated_intents_within(dict.get("Intent"), self, &room),
                    visible_by_default: !off.contains(&group_key(id)),
                })
            })
            .collect();
        let config = |c: Option<&Object>| {
            resolve_within(c, self, &room)
                .and_then(|c| c.as_dict().map(|d| read_config(d, self, &room)))
                .unwrap_or_else(|| read_config(&HashMap::new(), self, &room))
        };
        let configs = resolve_within(oc.get("Configs"), self, &room)
            .as_deref()
            .and_then(Object::as_array)
            .into_iter()
            .flatten()
            .map(|c| config(Some(c)))
            .collect();
        let default_config = config(oc.get("D"));
        if room.is_spent() {
            return Err(crate::error::Error::InvalidPdf(format!(
                "the optional content properties name lists that come to more than \
                 {MAX_LISTED_BYTES} bytes, each counted as often as it is named"
            )));
        }
        Ok(Some(OcProperties {
            groups,
            default_config,
            configs,
        }))
    }
}

/// The most bytes of lists and names [`PdfDocument::optional_content`] copies
/// into its answer, each as often as it is named.
const MAX_LISTED_BYTES: usize = if cfg!(test) { 16 << 20 } else { 256 << 20 };

/// Read a configuration dictionary (Table 101), with its defaults.
fn read_config(d: &HashMap<String, Object>, doc: &PdfDocument, room: &Allowance) -> OcConfig {
    let refs = |o: Option<&Object>| -> Vec<ObjectRef> {
        resolve_within(o, doc, room)
            .as_deref()
            .and_then(Object::as_array)
            .into_iter()
            .flatten()
            .filter_map(Object::as_reference)
            .collect()
    };
    let text = |k: &str| {
        resolve_within(d.get(k), doc, room).and_then(|v| v.as_string().map(decode_pdf_text_string))
    };
    let name = |k: &str, default: &str| {
        resolve_within(d.get(k), doc, room)
            .as_deref()
            .and_then(Object::as_name)
            .unwrap_or(default)
            .to_string()
    };
    OcConfig {
        name: text("Name"),
        creator: text("Creator"),
        base_state: name("BaseState", "ON"),
        on: refs(d.get("ON")),
        off: refs(d.get("OFF")),
        intent: stated_intents_within(d.get("Intent"), doc, room),
        order: resolve_within(d.get("Order"), doc, room)
            .and_then(|o| o.as_array().map(|a| read_order(a, doc, room, 0)))
            .unwrap_or_default(),
        list_mode: name("ListMode", "AllPages"),
        rb_groups: resolve_within(d.get("RBGroups"), doc, room)
            .as_deref()
            .and_then(Object::as_array)
            .into_iter()
            .flatten()
            .map(|g| refs(Some(g)))
            .collect(),
        locked: refs(d.get("Locked")),
    }
}

/// The object `obj` stands for, its size taken from `room`; `None` when that
/// is spent. A few bytes name a large array, and what is made of each use of
/// it is a copy.
fn resolve_within<'a>(
    obj: Option<&'a Object>,
    doc: &PdfDocument,
    room: &Allowance,
) -> Option<Resolved<'a>> {
    let found = doc.resolve_shared(obj?).ok()?;
    room.take_object(&found).then_some(found)
}

/// Read an /Order array: group references and nested lists, the latter
/// labelled when their first element is a text string. Nesting is bounded.
fn read_order(
    items: &[Object],
    doc: &PdfDocument,
    room: &Allowance,
    depth: usize,
) -> Vec<OcOrderItem> {
    if depth > 32 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for item in items {
        if let Some(r) = item.as_reference() {
            match resolve_within(Some(item), doc, room).as_deref() {
                Some(Object::Array(nested)) => out.push(nested_order(nested, doc, room, depth)),
                _ => out.push(OcOrderItem::Group(r)),
            }
        } else if let Object::Array(nested) = item {
            out.push(nested_order(nested, doc, room, depth));
        }
    }
    out
}

fn nested_order(
    nested: &[Object],
    doc: &PdfDocument,
    room: &Allowance,
    depth: usize,
) -> OcOrderItem {
    let (label, rest) = match nested.first() {
        Some(Object::String(s)) => (Some(decode_pdf_text_string(s)), &nested[1..]),
        _ => (None, nested),
    };
    OcOrderItem::Labeled {
        label,
        items: read_order(rest, doc, room, depth + 1),
    }
}

#[cfg(test)]
#[path = "_tests/optional_content__tests.rs"]
mod tests;
