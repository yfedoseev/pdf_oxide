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

use crate::document::PdfDocument;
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
    for app in apps.as_array().map(Vec::as_slice).unwrap_or_default() {
        let Some(app) = resolve_indirect(Some(app), doc) else {
            continue;
        };
        let Some(app) = app.as_dict() else {
            continue;
        };
        let is_event =
            resolve_indirect(app.get("Event"), doc).is_some_and(|e| e.as_name() == Some(event));
        let categories = resolve_indirect(app.get("Category"), doc);
        let names_category = categories
            .as_ref()
            .and_then(Object::as_array)
            .is_some_and(|c| c.iter().any(|o| o.as_name() == Some(event)));
        if !is_event || !names_category {
            continue;
        }
        let groups = resolve_indirect(app.get("OCGs"), doc);
        for item in groups
            .as_ref()
            .and_then(Object::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
        {
            let Some((key, group)) = group_entry(item, doc, true) else {
                continue;
            };
            let state = resolve_indirect(group.get("Usage"), doc)
                .and_then(|u| {
                    u.as_dict()
                        .and_then(|u| resolve_indirect(u.get(event), doc))
                })
                .and_then(|v| v.as_dict().and_then(|v| v.get(state_key)).cloned());
            let name_key = group_name(&group).map(|n| unidentified_key(&n));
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
    if !config_intents.iter().any(|i| i == "All") {
        let groups = collect_ocg_intents(oc_dict.get("OCGs"), doc, by_identity);
        let takes_part = |group: &str| {
            !config_intents.is_empty()
                && groups.get(group).is_none_or(|intents| {
                    intents
                        .iter()
                        .any(|i| i == "All" || config_intents.contains(i))
                })
        };
        off.retain(|group| takes_part(group.as_str()));
        if by_identity {
            #[expect(clippy::iter_over_hash_type, reason = "inserts into a set")]
            for group in groups.keys() {
                if !takes_part(group.as_str()) {
                    off.insert(no_part_key(group));
                }
            }
        }
    }

    Ok(off)
}

/// An `/Intent` value — a name or an array of names — defaulting to `/View`
/// when absent. An empty array is no intent at all (§8.11.2.3), not the
/// default.
fn intent_names(obj: Option<&Object>, doc: &PdfDocument) -> Vec<String> {
    match resolve_indirect(obj, doc) {
        Some(Object::Name(n)) => vec![n],
        Some(Object::Array(a)) => a
            .iter()
            .filter_map(|o| o.as_name().map(str::to_string))
            .collect(),
        _ => vec!["View".to_string()],
    }
}

/// Each optional-content group's `/Name` and its intents, from `/OCGs`.
fn collect_ocg_intents(
    arr_obj: Option<&Object>,
    doc: &PdfDocument,
    by_identity: bool,
) -> HashMap<String, Vec<String>> {
    let mut out = HashMap::new();
    let Some(arr) = resolve_indirect(arr_obj, doc) else {
        return out;
    };
    let Some(arr) = arr.as_array() else {
        return out;
    };
    for item in arr {
        if let Some((key, d)) = group_entry(item, doc, by_identity) {
            out.insert(key, intent_names(d.get("Intent"), doc));
        }
    }
    out
}

/// A group listed in /OCGs, /ON or /OFF: the key it is held under (its
/// identity when `by_identity` and it is indirect, else its /Name) and its
/// dictionary.
fn group_entry(
    item: &Object,
    doc: &PdfDocument,
    by_identity: bool,
) -> Option<(String, HashMap<String, Object>)> {
    let group = resolve_indirect(Some(item), doc)?;
    let d = group.as_dict()?.clone();
    if by_identity {
        if let Some(r) = item.as_reference() {
            return Some((group_key(r), d));
        }
    }
    let name = group_name(&d)?;
    Some((name, d))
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
    let Some(arr) = resolved.as_array() else {
        return HashSet::new();
    };
    let mut keys = HashSet::new();
    for item in arr {
        let Some((key, dict)) = group_entry(item, doc, by_identity) else {
            continue;
        };
        // A group held by identity is also held by name under its own
        // marker, for a direct dictionary that names it.
        if by_identity {
            if let Some(name) = group_name(&dict) {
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
    resolve_bdc_properties_at(properties, resources, doc).map(|(d, _)| d)
}

/// [`resolve_bdc_properties`], also returning the reference the dictionary
/// was found at when it is indirect, which is a group's identity.
/// `properties` may also be a bare reference (an XObject's or annotation's
/// /OC).
fn resolve_bdc_properties_at(
    properties: &Object,
    resources: Option<&Object>,
    doc: Option<&PdfDocument>,
) -> Option<(HashMap<String, Object>, Option<ObjectRef>)> {
    if let Some(dict) = properties.as_dict() {
        return Some((dict.clone(), None));
    }
    if let Some(r) = properties.as_reference() {
        let d = doc?.load_object(r).ok()?.as_dict()?.clone();
        return Some((d, Some(r)));
    }

    let prop_name = properties.as_name()?;
    let resources = resources?;
    let doc = doc?;
    let res_dict = if let Some(res_ref) = resources.as_reference() {
        doc.load_object(res_ref).ok()?
    } else {
        resources.clone()
    };
    let res_dict = res_dict.as_dict()?;
    let properties_dict_obj = res_dict.get("Properties")?;
    let properties_dict = if let Some(r) = properties_dict_obj.as_reference() {
        doc.load_object(r).ok()?
    } else {
        properties_dict_obj.clone()
    };
    let properties_dict = properties_dict.as_dict()?;
    let prop_obj = properties_dict.get(prop_name)?;
    match prop_obj.as_reference() {
        Some(r) => Some((doc.load_object(r).ok()?.as_dict()?.clone(), Some(r))),
        None => Some((prop_obj.as_dict()?.clone(), None)),
    }
}

/// Collect the `/Name` strings of every OCG referenced by an OCMD `/OCGs` entry.
///
/// `/OCGs` may be either a single OCG dictionary (or reference) or an array of
/// them. Each entry that resolves to a dictionary with a `/Name` contributes
/// one name. References that fail to resolve are silently skipped.
fn collect_ocmd_ocg_names(
    ocgs_obj: &Object,
    doc: &PdfDocument,
) -> Vec<(Option<ObjectRef>, HashMap<String, Object>)> {
    // An indirect /OCGs may stand for the array as well as for one group.
    let resolved = resolve_indirect(Some(ocgs_obj), doc);
    let refs: Vec<&Object> = match resolved.as_ref().and_then(Object::as_array) {
        Some(arr) => arr.iter().collect(),
        None => vec![ocgs_obj],
    };
    refs.into_iter()
        .filter_map(|obj| {
            let d = resolve_indirect(Some(obj), doc)?.as_dict()?.clone();
            Some((obj.as_reference(), d))
        })
        .collect()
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
    let (dict, _) = resolve_bdc_properties_at(properties, resources, Some(doc))?;
    if !is_membership_dictionary(&dict, doc) {
        return page_element_of_group(&dict, doc);
    }
    let groups = resolve_indirect(dict.get("OCGs"), doc)?;
    let items: Vec<Object> = match groups.as_array() {
        Some(a) => a.iter().take(MAX_GROUPS + 1).cloned().collect(),
        None => vec![dict.get("OCGs")?.clone()],
    };
    if items.is_empty() || items.len() > MAX_GROUPS {
        return None;
    }
    let mut kind = None;
    for item in &items {
        let group = resolve_indirect(Some(item), doc)?;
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
        known: std::collections::HashMap<crate::object::ObjectRef, bool>,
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
            if let Some(&v) = w.known.get(&r) {
                return v;
            }
        }
        let value = eval_resolved(w, expr, reference, depth);
        if let Some(r) = reference {
            w.known.insert(r, value);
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
        let resolved = match reference {
            Some(r) => w.doc.load_object(r).unwrap_or_else(|_| expr.clone()),
            None => expr.clone(),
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
        known: std::collections::HashMap::new(),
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
    let (props_dict, at) = match resolve_bdc_properties_at(properties, resources, doc) {
        Some(found) => found,
        None => return false,
    };
    // OCMD evaluation needs the document to resolve referenced OCG /Name fields,
    // but the inline-OCG case (Name in the props dict) does not. If we have no
    // doc, only the OCG-Name short-circuit inside check_ocg_excluded can fire.
    match doc {
        Some(d) => check_ocg_excluded_at(&props_dict, at, d, excluded),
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
    groups: &[(Option<ObjectRef>, HashMap<String, Object>)],
    policy: OcmdPolicy,
    excluded: &HashSet<String>,
) -> bool {
    let groups: Vec<_> = groups
        .iter()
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
        let is_off = group_is_off(*at, group, excluded);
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
        let off = default_off_groups(self);
        let groups = resolve_indirect(oc.get("OCGs"), self)
            .and_then(|a| a.as_array().cloned())
            .unwrap_or_default()
            .iter()
            .filter_map(|item| {
                let id = item.as_reference()?;
                let dict = resolve_indirect(Some(item), self)?.as_dict()?.clone();
                Some(OcGroup {
                    id,
                    name: group_name(&dict).unwrap_or_default(),
                    intents: intent_names(dict.get("Intent"), self),
                    visible_by_default: !off.contains(&group_key(id)),
                })
            })
            .collect();
        let config = |c: Option<&Object>| {
            resolve_indirect(c, self)
                .and_then(|c| c.as_dict().map(|d| read_config(d, self)))
                .unwrap_or_else(|| read_config(&HashMap::new(), self))
        };
        let configs = resolve_indirect(oc.get("Configs"), self)
            .and_then(|a| a.as_array().cloned())
            .unwrap_or_default()
            .iter()
            .map(|c| config(Some(c)))
            .collect();
        Ok(Some(OcProperties {
            groups,
            default_config: config(oc.get("D")),
            configs,
        }))
    }
}

/// Read a configuration dictionary (Table 101), with its defaults.
fn read_config(d: &HashMap<String, Object>, doc: &PdfDocument) -> OcConfig {
    let refs = |o: Option<&Object>| -> Vec<ObjectRef> {
        resolve_indirect(o, doc)
            .and_then(|a| a.as_array().cloned())
            .unwrap_or_default()
            .iter()
            .filter_map(Object::as_reference)
            .collect()
    };
    let text = |k: &str| {
        resolve_indirect(d.get(k), doc).and_then(|v| v.as_string().map(decode_pdf_text_string))
    };
    let name = |k: &str, default: &str| {
        resolve_indirect(d.get(k), doc)
            .as_ref()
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
        intent: intent_names(d.get("Intent"), doc),
        order: resolve_indirect(d.get("Order"), doc)
            .and_then(|o| o.as_array().map(|a| read_order(a, doc, 0)))
            .unwrap_or_default(),
        list_mode: name("ListMode", "AllPages"),
        rb_groups: resolve_indirect(d.get("RBGroups"), doc)
            .and_then(|a| a.as_array().cloned())
            .unwrap_or_default()
            .iter()
            .map(|g| refs(Some(g)))
            .collect(),
        locked: refs(d.get("Locked")),
    }
}

/// Read an /Order array: group references and nested lists, the latter
/// labelled when their first element is a text string. Nesting is bounded.
fn read_order(items: &[Object], doc: &PdfDocument, depth: usize) -> Vec<OcOrderItem> {
    if depth > 32 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for item in items {
        if let Some(r) = item.as_reference() {
            match resolve_indirect(Some(item), doc) {
                Some(Object::Array(nested)) => out.push(nested_order(&nested, doc, depth)),
                _ => out.push(OcOrderItem::Group(r)),
            }
        } else if let Object::Array(nested) = item {
            out.push(nested_order(nested, doc, depth));
        }
    }
    out
}

fn nested_order(nested: &[Object], doc: &PdfDocument, depth: usize) -> OcOrderItem {
    let (label, rest) = match nested.first() {
        Some(Object::String(s)) => (Some(decode_pdf_text_string(s)), &nested[1..]),
        _ => (None, nested),
    };
    OcOrderItem::Labeled {
        label,
        items: read_order(rest, doc, depth + 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-page document whose catalog carries `catalog_extra`, with
    /// `extra` objects numbered from 4.
    fn doc_with(catalog_extra: &str, extra: &[&str]) -> PdfDocument {
        let mut objects = vec![
            format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".to_string(),
        ];
        objects.extend(extra.iter().map(|e| e.to_string()));
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        PdfDocument::from_bytes(pdf).unwrap()
    }

    /// A visibility expression whose operands are shared references — each
    /// level `[/And next next next]`, fourteen levels down to one group — is
    /// evaluated once per operand, not once per path (3^14 paths), and its
    /// value is right with the group on and with it off.
    #[test]
    fn test_a_visibility_expression_with_shared_operands_is_evaluated_once_each() {
        // Object 4 is the group; 5 is the top level, each level names the next
        // three times, and the last names the group.
        let mut extra = vec!["<< /Type /OCG /Name (Layer) >>".to_string()];
        for level in 0..14 {
            let next = if level == 13 { 4 } else { 6 + level };
            extra.push(format!("[/And {next} 0 R {next} 0 R {next} 0 R]"));
        }
        let extra: Vec<&str> = extra.iter().map(String::as_str).collect();
        let doc = doc_with("", &extra);
        let top = Object::Reference(ObjectRef::new(5, 0));
        let started = crate::test_clock::thread_cpu();
        assert!(evaluate_visibility_expression(&top, &doc, &HashSet::new()));
        let off: HashSet<String> = [group_key(ObjectRef::new(4, 0))].into_iter().collect();
        assert!(!evaluate_visibility_expression(&top, &doc, &off));
        assert!(
            crate::test_clock::thread_cpu().saturating_sub(started)
                < std::time::Duration::from_secs(2),
            "{:?}",
            crate::test_clock::thread_cpu().saturating_sub(started)
        );
    }

    /// Table 101: an absent `/Intent` is `/View`; §8.11.2.3: an empty array
    /// is no intent.
    #[test]
    fn intent_names_default_only_when_absent() {
        let doc = doc_with("", &[]);
        assert_eq!(intent_names(None, &doc), vec!["View".to_string()]);
        assert!(intent_names(Some(&Object::Array(vec![])), &doc).is_empty());
        assert_eq!(
            intent_names(Some(&Object::Name("Design".into())), &doc),
            vec!["Design".to_string()]
        );
    }

    /// Table 101: an alternate configuration's `/BaseState /Unchanged` starts
    /// from the default configuration's state, which its `/ON` and `/OFF`
    /// then change; `/ON` starts from every group on.
    #[test]
    fn test_alternate_configuration_starts_from_its_base_state() {
        let doc = doc_with(
            "/OCProperties << /OCGs [4 0 R 5 0 R 6 0 R] /D << /OFF [4 0 R] >> \
             /Configs [ << /Name (Keep) /BaseState /Unchanged /ON [4 0 R] /OFF [5 0 R] >> \
             << /Name (Fresh) /OFF [6 0 R] >> ] >>",
            &[
                "<< /Type /OCG /Name (A) >>",
                "<< /Type /OCG /Name (B) >>",
                "<< /Type /OCG /Name (C) >>",
            ],
        );
        let names = |name: Option<&str>| {
            let mut off: Vec<String> = config_off(&doc, name, false).unwrap().into_iter().collect();
            off.sort();
            off
        };
        assert_eq!(names(None), ["A"]);
        assert_eq!(names(Some("Keep")), ["B"]);
        assert_eq!(names(Some("Fresh")), ["C"]);
        assert!(config_off(&doc, Some("Missing"), false).is_err());
    }

    /// A document with no optional content has no configuration to name.
    #[test]
    fn test_naming_a_configuration_without_optional_content_is_an_error() {
        let doc = doc_with("", &[]);
        assert!(config_off(&doc, None, false).unwrap().is_empty());
        assert!(config_off(&doc, Some("Any"), false).is_err());
    }

    /// §7.3.10: an indirect `/BaseState /OFF` turns every group off.
    #[test]
    fn indirect_base_state_is_resolved() {
        let doc = doc_with(
            "/OCProperties << /OCGs [4 0 R 5 0 R] /D << /BaseState 6 0 R /ON [4 0 R] >> >>",
            &[
                "<< /Type /OCG /Name (A) >>",
                "<< /Type /OCG /Name (B) >>",
                "/OFF",
            ],
        );
        let off = default_off(&doc, false);
        assert!(off.iter().any(|n| n.contains('B')), "{off:?}");
        assert!(!off.iter().any(|n| n.contains('A')), "{off:?}");
        let config =
            HashMap::from([("BaseState".to_string(), Object::Reference(ObjectRef::new(6, 0)))]);
        assert_eq!(read_config(&config, &doc).base_state, "OFF");
    }

    /// Table 101 /AS: a View usage application turns its groups off or on
    /// from their /Usage /View /ViewState; a group it does not list, and an
    /// application for another event, change nothing.
    #[test]
    fn test_apply_view_usage_sets_listed_groups_from_their_view_state() {
        let doc = doc_with(
            "/OCProperties << /OCGs [4 0 R 5 0 R 6 0 R] /D << /OFF [6 0 R] /AS [\
             << /Event /View /Category [/View] /OCGs [4 0 R 6 0 R] >> \
             << /Event /Print /Category [/Print] /OCGs [5 0 R] >>] >> >>",
            &[
                "<< /Type /OCG /Name (A) /Usage << /View << /ViewState /OFF >> >> >>",
                "<< /Type /OCG /Name (B) /Usage << /View << /ViewState /OFF >> >> >>",
                "<< /Type /OCG /Name (C) /Usage << /View << /ViewState /ON >> >> >>",
            ],
        );
        let mut off = default_off_groups(&doc);
        apply_view_usage(&doc, &mut off);
        assert!(off.contains(&group_key(ObjectRef::new(4, 0))), "{off:?}");
        assert!(!off.contains(&group_key(ObjectRef::new(5, 0))), "{off:?}");
        assert!(!off.contains(&group_key(ObjectRef::new(6, 0))), "{off:?}");
    }

    /// §8.11.2.3: a group whose intent the configuration does not use has no
    /// effect on visibility, so a membership policy leaves it out instead of
    /// counting it as on.
    #[test]
    fn test_a_membership_policy_leaves_out_a_group_the_configuration_does_not_use() {
        let doc = doc_with(
            "/OCProperties << /OCGs [4 0 R 5 0 R] /D << /OFF [4 0 R] >> >>",
            &[
                "<< /Type /OCG /Name (Viewed) >>",
                "<< /Type /OCG /Name (Designed) /Intent /Design >>",
                "<< /Type /OCMD /OCGs [4 0 R 5 0 R] /P /AllOff >>",
                "<< /Type /OCMD /OCGs [4 0 R 5 0 R] /P /AnyOn >>",
                "<< /Type /OCMD /OCGs 5 0 R /P /AllOn >>",
            ],
        );
        let off = default_off_groups(&doc);
        let hidden =
            |id: u32| annotation_is_excluded(&Object::Reference(ObjectRef::new(id, 0)), &doc, &off);
        // The only group that takes part is off: /AllOff holds, /AnyOn does not.
        assert!(!hidden(6), "a group outside the intent was counted as on for /AllOff");
        assert!(hidden(7), "a group outside the intent was counted as on for /AnyOn");
        // No group takes part: the policy has nothing to hide by.
        assert!(!hidden(8));
    }

    /// §7.3.10: a membership dictionary's /P and /OCGs may be indirect.
    #[test]
    fn test_an_indirect_policy_and_group_list_are_read() {
        let doc = doc_with(
            "/OCProperties << /OCGs [4 0 R 5 0 R] /D << /OFF [5 0 R] >> >>",
            &[
                "<< /Type /OCG /Name (A) >>",
                "<< /Type /OCG /Name (B) >>",
                "/AllOn",
                "[4 0 R 5 0 R]",
                "<< /Type /OCMD /OCGs [4 0 R 5 0 R] /P 6 0 R >>",
                "<< /Type /OCMD /OCGs 7 0 R /P /AllOn >>",
            ],
        );
        let off = default_off_groups(&doc);
        let hidden =
            |id: u32| annotation_is_excluded(&Object::Reference(ObjectRef::new(id, 0)), &doc, &off);
        assert!(hidden(8), "/P /AllOn through a reference was read as /AnyOn");
        assert!(hidden(9), "/OCGs through a reference was read as no group");
    }

    /// §8.11.2.2: an OCMD whose /VE hides an on group hides an annotation
    /// even when no group is off.
    #[test]
    fn test_annotation_ocmd_hides_with_no_group_off() {
        let doc = doc_with("", &["<< /Type /OCG /Name (A) >>"]);
        let ocmd = Object::Dictionary(HashMap::from([
            ("Type".to_string(), Object::Name("OCMD".into())),
            (
                "VE".to_string(),
                Object::Array(vec![
                    Object::Name("Not".into()),
                    Object::Reference(ObjectRef::new(4, 0)),
                ]),
            ),
        ]));
        assert!(annotation_is_excluded(&ocmd, &doc, &HashSet::new()));
    }

    #[test]
    fn decode_utf16be_bom() {
        // FE FF "Layer"
        let bytes = b"\xFE\xFF\x00L\x00a\x00y\x00e\x00r";
        assert_eq!(decode_pdf_text_string(bytes), "Layer");
    }

    #[test]
    fn decode_utf16le_bom() {
        // FF FE "Layer"
        let bytes = b"\xFF\xFEL\x00a\x00y\x00e\x00r\x00";
        assert_eq!(decode_pdf_text_string(bytes), "Layer");
    }

    #[test]
    fn decode_utf8_ascii() {
        assert_eq!(decode_pdf_text_string(b"Hello"), "Hello");
    }

    #[test]
    fn decode_pdfdoc_fallback() {
        // 0x85 in PDFDocEncoding = U+2013 (endash)
        assert_eq!(decode_pdf_text_string(&[0x85]), "\u{2013}");
    }

    #[test]
    fn ocg_name_is_excluded_matches_name_token() {
        let mut excluded = HashSet::new();
        excluded.insert("Watermark".to_string());
        assert!(ocg_name_is_excluded(&Object::Name("Watermark".into()), &excluded));
        assert!(!ocg_name_is_excluded(&Object::Name("Other".into()), &excluded));
    }

    #[test]
    fn ocg_name_is_excluded_matches_utf16le_string() {
        let mut excluded = HashSet::new();
        excluded.insert("Layer".to_string());
        let bytes: Vec<u8> = b"\xFF\xFEL\x00a\x00y\x00e\x00r\x00".to_vec();
        assert!(ocg_name_is_excluded(&Object::String(bytes), &excluded));
    }

    #[test]
    fn policy_default_is_any_on() {
        assert_eq!(OcmdPolicy::from_name("nonsense"), OcmdPolicy::AnyOn);
        assert_eq!(OcmdPolicy::from_name("AnyOn"), OcmdPolicy::AnyOn);
        assert_eq!(OcmdPolicy::from_name("AllOn"), OcmdPolicy::AllOn);
        assert_eq!(OcmdPolicy::from_name("AnyOff"), OcmdPolicy::AnyOff);
        assert_eq!(OcmdPolicy::from_name("AllOff"), OcmdPolicy::AllOff);
    }

    fn names(slice: &[&str]) -> Vec<(Option<ObjectRef>, HashMap<String, Object>)> {
        slice
            .iter()
            .map(|s| (None, HashMap::from([("Name".to_string(), Object::Name((*s).into()))])))
            .collect()
    }

    #[test]
    fn policy_any_on_hides_when_all_excluded() {
        let mut excluded = HashSet::new();
        excluded.insert("A".to_string());
        excluded.insert("B".to_string());

        // both off -> hidden
        assert!(ocmd_is_hidden(&names(&["A", "B"]), OcmdPolicy::AnyOn, &excluded));
        // one on -> visible
        assert!(!ocmd_is_hidden(&names(&["A", "C"]), OcmdPolicy::AnyOn, &excluded));
    }

    #[test]
    fn policy_all_on_hides_when_any_excluded() {
        let mut excluded = HashSet::new();
        excluded.insert("A".to_string());

        // any off -> hidden
        assert!(ocmd_is_hidden(&names(&["A", "B"]), OcmdPolicy::AllOn, &excluded));
        // all on -> visible
        assert!(!ocmd_is_hidden(&names(&["C", "B"]), OcmdPolicy::AllOn, &excluded));
    }

    #[test]
    fn policy_any_off_hides_when_all_on() {
        let mut excluded = HashSet::new();
        excluded.insert("A".to_string());

        // some off -> visible
        assert!(!ocmd_is_hidden(&names(&["A", "B"]), OcmdPolicy::AnyOff, &excluded));
        // all on -> hidden
        assert!(ocmd_is_hidden(&names(&["B", "C"]), OcmdPolicy::AnyOff, &excluded));
    }

    #[test]
    fn policy_all_off_hides_when_any_on() {
        let mut excluded = HashSet::new();
        excluded.insert("A".to_string());
        excluded.insert("B".to_string());

        // any on -> hidden
        assert!(ocmd_is_hidden(&names(&["A", "C"]), OcmdPolicy::AllOff, &excluded));
        // all off -> visible
        assert!(!ocmd_is_hidden(&names(&["A", "B"]), OcmdPolicy::AllOff, &excluded));
    }

    #[test]
    fn empty_ocgs_is_not_hidden() {
        let excluded = HashSet::new();
        assert!(!ocmd_is_hidden(&[], OcmdPolicy::AnyOn, &excluded));
        assert!(!ocmd_is_hidden(&[], OcmdPolicy::AllOn, &excluded));
        assert!(!ocmd_is_hidden(&[], OcmdPolicy::AnyOff, &excluded));
        assert!(!ocmd_is_hidden(&[], OcmdPolicy::AllOff, &excluded));
    }
}
