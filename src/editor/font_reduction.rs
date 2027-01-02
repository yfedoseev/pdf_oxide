//! What the fonts of redacted text still say of it.
//!
//! A font made for a document lists the characters it was made for: their widths,
//! what they stand for (`/ToUnicode`, ISO 32000-1:2008 §9.10.3), their names
//! (§9.6.6.1), and in a Type 3 font their drawings (§9.6.5). Once text is removed,
//! a character on those lists that the document no longer shows is one of the
//! removed text. So a save writes each such font with what the document still shows
//! in it and no more: taking out only what was removed would mark it.
//!
//! An embedded font program is written as it is. Where it holds only the glyphs the
//! document had used, those of removed text are in it still.

use super::DocumentEditor;
use crate::content::operators::{Operator, TextElement};
use crate::document::Resolved;
use crate::error::Result;
use crate::extractors::warnings::{Warning, WarningCategory};
use crate::object::{Object, ObjectRef};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;

type Dictionary = HashMap<String, Object>;

/// What showed a string, read both ways a font that can be redacted reads one: a
/// byte a code, or two.
#[derive(Default)]
struct Shown {
    bytes: BTreeSet<u32>,
    pairs: BTreeSet<u32>,
}

impl Shown {
    fn add(&mut self, string: &[u8]) {
        self.bytes.extend(string.iter().map(|&b| u32::from(b)));
        let pairs = string.as_chunks::<2>().0.iter();
        self.pairs
            .extend(pairs.map(|&pair| u32::from(u16::from_be_bytes(pair))));
    }

    fn add_all(&mut self, other: &Self) {
        self.bytes.extend(&other.bytes);
        self.pairs.extend(&other.pairs);
    }
}

/// What a content stream shows, by the name of the font.
#[derive(Default)]
struct ShownByName {
    named: HashMap<String, Shown>,
    /// In the font the stream is drawn with, before it selects one (§8.10.1).
    inherited: Shown,
}

impl ShownByName {
    /// None when `content` is not read to its end.
    fn of(content: &[u8]) -> Option<Self> {
        let operators = crate::content::parser::parse_content_stream(content).ok()?;
        if operators.len() >= crate::content::parser::effective_max_operators() {
            return None;
        }
        let mut shown = Self::default();
        let mut font: Option<&String> = None;
        let mut saved = Vec::new();
        for operator in &operators {
            match operator {
                Operator::SaveState => saved.push(font),
                Operator::RestoreState => font = saved.pop().unwrap_or(font),
                Operator::Tf { font: name, .. } => font = Some(name),
                Operator::Tj { text }
                | Operator::Quote { text }
                | Operator::DoubleQuote { text, .. } => shown.in_font(font).add(text),
                Operator::TJ { array } => {
                    let shown = shown.in_font(font);
                    for element in array {
                        if let TextElement::String(string) = element {
                            shown.add(string);
                        }
                    }
                },
                _ => {},
            }
        }
        Some(shown)
    }

    fn in_font(&mut self, font: Option<&String>) -> &mut Shown {
        match font {
            Some(name) => self.named.entry(name.clone()).or_default(),
            None => &mut self.inherited,
        }
    }
}

/// What an object that leads to a font is, by where the font, or the next such
/// object, is named in it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Link {
    Font,
    /// The `/Font` dictionary of a resource dictionary.
    Fonts,
    Resources,
}

/// The fonts to reduce, and where the document names them.
#[derive(Default)]
struct Uses {
    /// The objects that lead to fonts, and to which.
    links: HashMap<u32, (Link, BTreeSet<u32>)>,
    /// Fonts used in a way that is not followed: these are left whole.
    whole: HashSet<u32>,
    /// The objects with resources of their own that lead to one.
    owners: BTreeSet<u32>,
}

impl Uses {
    /// Notes what `object` names of the objects known so far, and what it is by
    /// that.
    fn look_through(&mut self, id: u32, object: &Object) {
        let mut found = Vec::new();
        find_links(object, &mut Vec::new(), &self.links, &mut found);
        for (target, path) in found {
            let (link, fonts) = self.links[&target].clone();
            let path: Vec<&str> = path.iter().map(String::as_str).collect();
            let by = match (link, path.as_slice()) {
                (Link::Font, ["Resources", "Font", _])
                | (Link::Fonts, ["Resources", "Font"])
                | (Link::Resources, ["Resources"]) => None,
                (Link::Font, ["Font", _]) | (Link::Fonts, ["Font"]) => Some(Link::Resources),
                (Link::Font, [_]) => Some(Link::Fonts),
                _ => {
                    self.whole.extend(fonts);
                    continue;
                },
            };
            match by {
                None => {
                    self.owners.insert(id);
                },
                Some(link) => {
                    let known = self.links.entry(id).or_insert((link, BTreeSet::new()));
                    if known.0 == link {
                        known.1.extend(fonts);
                    } else {
                        self.whole.extend(fonts);
                    }
                },
            }
        }
    }
}

/// The references in `object` to one of `links`, each with the keys it stands under.
/// One in an array stands under none that is known.
fn find_links(
    object: &Object,
    path: &mut Vec<String>,
    links: &HashMap<u32, (Link, BTreeSet<u32>)>,
    found: &mut Vec<(u32, Vec<String>)>,
) {
    match object {
        Object::Reference(r) if links.contains_key(&r.id) => found.push((r.id, path.clone())),
        Object::Array(items) => {
            path.push("[]".to_string());
            path.push("[]".to_string());
            items.iter().for_each(|o| find_links(o, path, links, found));
            path.truncate(path.len() - 2);
        },
        Object::Dictionary(dict) | Object::Stream { dict, .. } =>
        {
            #[expect(clippy::iter_over_hash_type, reason = "what is found goes into sets")]
            for (key, value) in dict {
                path.push(key.clone());
                find_links(value, path, links, found);
                path.pop();
            }
        },
        _ => {},
    }
}

impl DocumentEditor {
    /// Stage the fonts that redacted text was in with only what the pages to be
    /// saved still show. For one save: with other pages, or after another redaction,
    /// it is not the same.
    pub(super) fn stage_reduced_fonts(&mut self) -> Result<()> {
        let (mut fonts, mut left_whole) = self.fonts_of_redacted_text()?;
        if fonts.is_empty() && left_whole == 0 {
            return Ok(());
        }
        for (id, codes) in self.codes_still_shown(&mut fonts, &mut left_whole)? {
            let font = self.current_object_shared(self.listed(id));
            let reduced = font
                .as_deref()
                .and_then(Object::as_dict)
                .zip(codes)
                .and_then(|(font, codes)| self.reduced_font(font, &codes));
            let Some(reduced) = reduced else {
                left_whole += 1;
                continue;
            };
            if let Some(font) = font {
                let mut named = Vec::new();
                crate::redaction::sanitize::collect_ref_ids(&font, &mut named);
                // What its parts name in turn, as a composite font's do.
                self.redaction_candidates.extend(named);
            }
            self.modified_objects
                .insert(id, Object::Dictionary(reduced));
        }
        if left_whole > 0 {
            self.source().push_structured_warning_once(Warning {
                category: WarningCategory::Font,
                page: None,
                message: format!(
                    "fonts that redacted text was in are saved as they were ({left_whole}), as it \
                     cannot be told what else is shown in them; they may list characters that \
                     only the redacted text had"
                ),
                spec_section: Some("9.10.3"),
            });
        }
        self.drop_unused_candidates();
        Ok(())
    }

    fn stage_new(&mut self, object: Object) -> Object {
        let id = self.allocate_object_id();
        self.modified_objects.insert(id, object);
        Object::Reference(ObjectRef::new(id, 0))
    }

    /// The fonts that removed text was in, on the pages to be saved and in the
    /// annotations taken from them, each an object of its own, and how many are not.
    fn fonts_of_redacted_text(&self) -> Result<(BTreeSet<u32>, usize)> {
        let mut fonts = BTreeSet::new();
        let mut direct = 0;
        for page in self.output_source_indices() {
            let Some(names) = self.redacted_fonts.get(&page) else {
                continue;
            };
            let resources = self.resources_of_source_page(page)?;
            let named = self.fonts_named_in(&resources);
            for font in names.iter().filter_map(|name| named.get(name)) {
                match font {
                    Some(id) => {
                        fonts.insert(*id);
                    },
                    None => direct += 1,
                }
            }
        }
        #[expect(clippy::iter_over_hash_type, reason = "what is found goes into a set")]
        for &id in &self.redacted_orphan_ids {
            let object = self.source().load_object_shared(self.listed(id)).ok();
            let resources = object.as_deref().and_then(Object::as_dict);
            let resources = resources.and_then(|dict| dict.get("Resources"));
            let resources = resources.and_then(|r| self.current_value(Resolved::Borrowed(r)));
            if let Some(resources) = resources.as_deref() {
                fonts.extend(self.fonts_named_in(resources).into_values().flatten());
            }
        }
        Ok((fonts, direct))
    }

    /// Adds to `fonts` those of the `reachable` objects that have a part in common
    /// with one of them: what the part says of removed text would stay for them.
    /// Gives how many have a part that something else names too, as a font written in
    /// the resources does, for which it stays.
    fn add_fonts_of_shared_parts(&self, fonts: &mut BTreeSet<u32>, reachable: &[u32]) -> usize {
        let mut parts_of: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut users: HashMap<u32, Vec<u32>> = HashMap::new();
        for &id in reachable {
            let object = self.current_object_shared(self.listed(id));
            let Some(dict) = object.as_deref().and_then(Object::as_dict) else {
                continue;
            };
            let subtype = self.name_in(dict, "Subtype");
            let is_font = self.name_in(dict, "Type").as_deref() == Some("Font")
                && subtype.is_some_and(|subtype| !subtype.starts_with("CIDFont"));
            if is_font || fonts.contains(&id) {
                let parts = self.parts_of_font(dict);
                for &part in &parts {
                    users.entry(part).or_default().push(id);
                }
                parts_of.insert(id, parts);
            }
        }
        let mut parts: HashSet<u32> = HashSet::new();
        let mut to_join: Vec<u32> = fonts.iter().copied().collect();
        while let Some(font) = to_join.pop() {
            for &part in parts_of.get(&font).into_iter().flatten() {
                if parts.insert(part) {
                    let others = users[&part].iter().copied();
                    to_join.extend(others.filter(|&other| fonts.insert(other)));
                }
            }
        }
        let mut shared: HashSet<u32> = HashSet::new();
        for &id in reachable {
            if fonts.contains(&id) || parts.contains(&id) {
                continue;
            }
            let mut named = Vec::new();
            if let Some(object) = self.current_object_shared(self.listed(id)) {
                crate::redaction::sanitize::collect_ref_ids(&object, &mut named);
            }
            let named = named.iter().filter(|part| parts.contains(part));
            shared.extend(named.flat_map(|part| &users[part]));
        }
        shared.len()
    }

    /// The objects that hold the lists of a font, and those of its descendant.
    fn parts_of_font(&self, font: &Dictionary) -> Vec<u32> {
        const LISTS: [&str; 10] = [
            "Widths",
            "Encoding",
            "ToUnicode",
            "CharProcs",
            "FontDescriptor",
            "DescendantFonts",
            "W",
            "W2",
            "CIDToGIDMap",
            "CharSet",
        ];
        let named = |dict: &Dictionary| -> Vec<u32> {
            let references = LISTS
                .iter()
                .filter_map(|key| dict.get(*key)?.as_reference());
            references.map(|r| r.id).collect()
        };
        let mut parts = named(font);
        let descendants = font.get("DescendantFonts");
        let descendants = descendants.and_then(|d| self.current_value(Resolved::Borrowed(d)));
        let first = descendants.as_deref().and_then(Object::as_array);
        if let Some(first) = first.and_then(|all| all.first()) {
            parts.extend(first.as_reference().map(|r| r.id));
            let descendant = self.current_value(Resolved::Borrowed(first));
            if let Some(descendant) = descendant.as_deref().and_then(Object::as_dict) {
                parts.extend(named(descendant));
            }
        }
        parts
    }

    /// The fonts of a resource dictionary, with the number of each that is an object
    /// of its own.
    fn fonts_named_in(&self, resources: &Object) -> BTreeMap<String, Option<u32>> {
        let fonts = resources.as_dict().and_then(|d| d.get("Font"));
        let fonts = fonts.and_then(|fonts| self.current_value(Resolved::Borrowed(fonts)));
        let fonts = fonts.as_deref().and_then(Object::as_dict);
        fonts
            .into_iter()
            .flatten()
            .map(|(name, font)| (name.clone(), font.as_reference().map(|r| r.id)))
            .collect()
    }

    /// The codes each of `fonts` is still shown by; none where that cannot be told.
    /// Adds to `left_whole` those of which a part stays as it is.
    fn codes_still_shown(
        &mut self,
        fonts: &mut BTreeSet<u32>,
        left_whole: &mut usize,
    ) -> Result<BTreeMap<u32, Option<BTreeSet<u32>>>> {
        if fonts.is_empty() {
            return Ok(BTreeMap::new());
        }
        // Imported pages are kept apart from the document's own objects.
        if !self.merged_pages.is_empty() {
            return Ok(fonts.iter().map(|&id| (id, None)).collect());
        }
        let reachable = self.collect_reachable_ids_blocking(&self.redacted_orphan_ids);
        let mut reachable: Vec<u32> = reachable.into_iter().collect();
        reachable.sort_unstable();
        *left_whole += self.add_fonts_of_shared_parts(fonts, &reachable);
        // One that only what was removed was shown in is not written at all.
        fonts.retain(|id| reachable.binary_search(id).is_ok());
        let fonts = &*fonts;
        let nothing_known = || Ok(fonts.iter().map(|&id| (id, None)).collect());
        let mut uses = Uses::default();
        for &font in fonts {
            uses.links
                .insert(font, (Link::Font, BTreeSet::from([font])));
        }
        // A font is named by a `/Font` dictionary, that by resources, and those by
        // what has them: each may be an object of its own.
        let mut known = 0;
        while known < uses.links.len() {
            known = uses.links.len();
            for &id in &reachable {
                if let Some(object) = self.current_object_shared(self.listed(id)) {
                    uses.look_through(id, &object);
                }
            }
        }
        for overlay in self.redaction_overlays.values().flat_map(|all| all.iter()) {
            #[expect(clippy::iter_over_hash_type, reason = "what is found goes into a set")]
            for resource in overlay.resources.values() {
                let mut found = Vec::new();
                find_links(resource, &mut Vec::new(), &uses.links, &mut found);
                for (target, _) in found {
                    let named = uses.links[&target].1.clone();
                    uses.whole.extend(named);
                }
            }
        }

        let mut shown: BTreeMap<u32, Shown> = BTreeMap::new();
        let mut names: HashMap<String, BTreeSet<u32>> = HashMap::new();
        let mut note = |named: &BTreeMap<String, u32>, by_name: Option<&ShownByName>| {
            for (name, id) in named {
                names.entry(name.clone()).or_default().insert(*id);
                let Some(by_name) = by_name else {
                    uses.whole.insert(*id);
                    continue;
                };
                if let Some(more) = by_name.named.get(name) {
                    shown.entry(*id).or_default().add_all(more);
                }
            }
        };
        let wanted = |named: &BTreeMap<String, Option<u32>>| -> BTreeMap<String, u32> {
            let named = named
                .iter()
                .filter_map(|(name, id)| Some((name.clone(), (*id)?)));
            named.filter(|(_, id)| fonts.contains(id)).collect()
        };
        // A reader may look for a name that the resources do not have in those of
        // what draws the stream.
        let without = |mut by_name: ShownByName, named: &BTreeMap<String, Option<u32>>| {
            by_name.named.retain(|name, _| !named.contains_key(name));
            by_name
        };
        // Shown by what has no resources of its own, in fonts of whatever draws it.
        let mut elsewhere: Vec<ShownByName> = Vec::new();
        let mut pages: HashSet<u32> = HashSet::new();
        for page in self.output_source_indices() {
            pages.insert(self.source().get_page_ref(page)?.id);
            if self.modified_content.contains_key(&page) {
                continue;
            }
            let named = self.fonts_named_in(&self.resources_of_source_page(page)?);
            let content = match self.redacted_content.get(&page) {
                Some(redacted) => Some(redacted.to_vec()),
                None => self.get_page_content_bytes(page).ok(),
            };
            let by_name = content.as_deref().and_then(ShownByName::of);
            note(&wanted(&named), by_name.as_ref());
            elsewhere.extend(by_name.map(|by_name| without(by_name, &named)));
        }
        for &id in &reachable {
            let Some(object) = self.current_object_shared(self.listed(id)) else {
                continue;
            };
            let Some(contents) = self.contents_drawn_by(id, &object) else {
                let is_page =
                    pages.contains(&id) || object.as_dict().is_some_and(|d| d.contains_key("Kids"));
                if uses.owners.contains(&id) && !is_page {
                    return nothing_known();
                }
                continue;
            };
            let resources = object.as_dict().and_then(|d| d.get("Resources"));
            let resources = resources.and_then(|r| self.current_value(Resolved::Borrowed(r)));
            let named = resources.as_deref().map(|r| self.fonts_named_in(r));
            let wanted = named.as_ref().map(wanted).unwrap_or_default();
            for content in contents {
                let by_name = content.as_deref().and_then(ShownByName::of);
                match (&named, by_name) {
                    (Some(named), Some(by_name)) => {
                        note(&wanted, Some(&by_name));
                        elsewhere.push(without(by_name, named));
                    },
                    (None, Some(by_name)) => elsewhere.push(by_name),
                    // It may show text in a font of what draws it.
                    (_, None) => return nothing_known(),
                }
            }
        }
        for by_name in &elsewhere {
            #[expect(clippy::iter_over_hash_type, reason = "what is shown goes into sets")]
            for (name, more) in &by_name.named {
                for id in names.get(name).into_iter().flatten() {
                    shown.entry(*id).or_default().add_all(more);
                }
            }
            for id in fonts {
                shown.entry(*id).or_default().add_all(&by_name.inherited);
            }
        }
        Ok(fonts
            .iter()
            .map(|&id| {
                let shown = shown.remove(&id).unwrap_or_default();
                let font = self.current_object_shared(self.listed(id));
                let is_composite = font
                    .as_deref()
                    .and_then(Object::as_dict)
                    .is_some_and(|d| self.name_in(d, "Subtype").as_deref() == Some("Type0"));
                let codes = if is_composite {
                    shown.pairs
                } else {
                    shown.bytes
                };
                (id, (!uses.whole.contains(&id)).then_some(codes))
            })
            .collect())
    }

    /// The content streams of a form XObject, a tiling pattern or a Type 3 font, each
    /// as far as it can be read; none for an object that draws nothing.
    fn contents_drawn_by(&self, id: u32, object: &Object) -> Option<Vec<Option<Vec<u8>>>> {
        let dict = object.as_dict()?;
        if matches!(object, Object::Stream { .. }) {
            let is_form = self.name_in(dict, "Subtype").as_deref() == Some("Form");
            let pattern = dict.get("PatternType");
            let pattern = pattern.and_then(|p| self.current_value(Resolved::Borrowed(p)));
            let is_tiling = pattern.and_then(|p| p.as_integer()) == Some(1);
            return (is_form || is_tiling).then(|| vec![self.current_stream_data(id, object)]);
        }
        if self.name_in(dict, "Subtype").as_deref() != Some("Type3") {
            return None;
        }
        let glyphs = self.current_value(Resolved::Borrowed(dict.get("CharProcs")?))?;
        let glyphs = glyphs.as_dict()?.values().filter_map(Object::as_reference);
        let mut glyphs: Vec<u32> = glyphs.map(|r| r.id).collect();
        glyphs.sort_unstable();
        glyphs.dedup();
        let read = |id: u32| {
            let glyph = self.current_object_shared(self.listed(id))?;
            self.current_stream_data(id, &glyph)
        };
        Some(glyphs.into_iter().map(read).collect())
    }

    /// The decoded data of the stream `object`, which is the object `id`.
    pub(crate) fn current_stream_data(&self, id: u32, object: &Object) -> Option<Vec<u8>> {
        if self.modified_objects.contains_key(&id) {
            let object = self.source().with_filters_in_place(object);
            object.decode_stream_data().ok()
        } else {
            self.source()
                .decode_stream_with_encryption(object, self.listed(id))
                .ok()
        }
    }

    fn name_in(&self, dict: &Dictionary, key: &str) -> Option<String> {
        let value = self.current_value(Resolved::Borrowed(dict.get(key)?))?;
        value.as_name().map(str::to_string)
    }

    /// The entry `key` of `dict`, if it is a dictionary.
    fn dictionary_in(&self, dict: &Dictionary, key: &str) -> Option<Dictionary> {
        let value = self.current_value(Resolved::Borrowed(dict.get(key)?))?;
        value.as_dict().cloned()
    }

    /// `font` with what it says of `codes` only; none when it is of a kind that is
    /// not reduced.
    fn reduced_font(&mut self, font: &Dictionary, codes: &BTreeSet<u32>) -> Option<Dictionary> {
        let subtype = self.name_in(font, "Subtype")?;
        if codes.is_empty() {
            // Nothing is shown in it: one of the standard fonts stands in its place.
            let name = |name: &str| Object::Name(name.to_string());
            return Some(HashMap::from([
                ("Type".to_string(), name("Font")),
                ("Subtype".to_string(), name("Type1")),
                ("BaseFont".to_string(), name("Helvetica")),
            ]));
        }
        let mut reduced = font.clone();
        let is_composite = subtype == "Type0";
        if is_composite {
            if self.name_in(font, "Encoding").as_deref() != Some("Identity-H") {
                return None;
            }
            let descendant = self.reduced_descendant(font, codes)?;
            let descendant = self.stage_new(Object::Dictionary(descendant));
            reduced.insert("DescendantFonts".to_string(), Object::Array(vec![descendant]));
        } else {
            self.reduce_widths(font, codes, &mut reduced);
            self.reduce_names(font, codes, &mut reduced);
            self.reduce_descriptor(font, &mut reduced);
        }
        if let Some(Object::Reference(to_unicode)) = font.get("ToUnicode") {
            let map = self.current_object_shared(*to_unicode)?;
            let data = self.current_stream_data(to_unicode.id, &map)?;
            let map = crate::fonts::cmap::parse_tounicode_cmap(&data).ok()?;
            let data = to_unicode_of(codes, is_composite, |code| map.get(&code).map(Into::into));
            let stream = Object::Stream {
                dict: HashMap::new(),
                data: data.into_bytes().into(),
            };
            let stream = self.stage_new(stream);
            reduced.insert("ToUnicode".to_string(), stream);
        }
        Some(reduced)
    }

    /// `/Widths` for the codes from the first shown to the last (Table 111).
    fn reduce_widths(&self, font: &Dictionary, codes: &BTreeSet<u32>, reduced: &mut Dictionary) {
        let (Some(&first), Some(&last)) = (codes.first(), codes.last()) else {
            return;
        };
        let Some(widths) = font
            .get("Widths")
            .and_then(|widths| self.current_value(Resolved::Borrowed(widths)))
        else {
            return;
        };
        let begins = font
            .get("FirstChar")
            .and_then(|begins| self.current_value(Resolved::Borrowed(begins)))
            .and_then(|begins| begins.as_integer())
            .unwrap_or(0);
        let missing = self
            .dictionary_in(font, "FontDescriptor")
            .and_then(|descriptor| descriptor.get("MissingWidth").cloned())
            .unwrap_or(Object::Integer(0));
        let widths = widths.as_array().map(Vec::as_slice).unwrap_or_default();
        let width = |code: u32| {
            if !codes.contains(&code) {
                return Object::Integer(0);
            }
            let place = usize::try_from(i64::from(code) - begins).ok();
            let width = place.and_then(|place| widths.get(place));
            width.cloned().unwrap_or_else(|| missing.clone())
        };
        reduced.insert("FirstChar".to_string(), Object::Integer(first.into()));
        reduced.insert("LastChar".to_string(), Object::Integer(last.into()));
        reduced.insert("Widths".to_string(), Object::Array((first..=last).map(width).collect()));
    }

    /// The names `/Differences` gives the codes, and the drawings of a Type 3 font,
    /// which go by them.
    fn reduce_names(&self, font: &Dictionary, codes: &BTreeSet<u32>, reduced: &mut Dictionary) {
        let Some(mut encoding) = self.dictionary_in(font, "Encoding") else {
            return;
        };
        let Some(differences) = encoding
            .get("Differences")
            .and_then(|all| self.current_value(Resolved::Borrowed(all)))
            .and_then(|all| all.as_array().cloned())
        else {
            return;
        };
        let mut named: BTreeMap<u32, String> = BTreeMap::new();
        let mut code = 0;
        for entry in differences {
            match self.current_value(Resolved::Borrowed(&entry)).as_deref() {
                Some(Object::Integer(next)) => code = u32::try_from(*next).unwrap_or(u32::MAX),
                Some(Object::Name(name)) => {
                    named.insert(code, name.clone());
                    code = code.saturating_add(1);
                },
                _ => {},
            }
        }
        let all_named: HashSet<String> = named.values().cloned().collect();
        named.retain(|code, _| codes.contains(code));
        if let Some(mut glyphs) = self.dictionary_in(font, "CharProcs") {
            let shown: HashSet<&String> = named.values().collect();
            // A code without a name here has the one of the base encoding.
            let by_base = codes.iter().any(|code| !named.contains_key(code));
            glyphs.retain(|name, _| shown.contains(name) || (by_base && !all_named.contains(name)));
            reduced.insert("CharProcs".to_string(), Object::Dictionary(glyphs));
        }
        let mut differences = Vec::new();
        let mut follows = None;
        for (code, name) in named {
            if follows != Some(code) {
                differences.push(Object::Integer(code.into()));
            }
            differences.push(Object::Name(name));
            follows = code.checked_add(1);
        }
        encoding.insert("Differences".to_string(), Object::Array(differences));
        reduced.insert("Encoding".to_string(), Object::Dictionary(encoding));
    }

    /// The font descriptor without its lists of the glyphs in the font program
    /// (Tables 122 and 124).
    fn reduce_descriptor(&mut self, font: &Dictionary, reduced: &mut Dictionary) {
        let Some(mut descriptor) = self.dictionary_in(font, "FontDescriptor") else {
            return;
        };
        let lists = ["CharSet", "CIDSet"].map(|key| descriptor.remove(key));
        if lists.iter().any(Option::is_some) {
            let descriptor = self.stage_new(Object::Dictionary(descriptor));
            reduced.insert("FontDescriptor".to_string(), descriptor);
        }
    }

    /// The descendant of a composite font read by Identity-H, where a code is the CID
    /// (§9.7.5.2), with the widths and glyphs of `codes`.
    fn reduced_descendant(
        &mut self,
        font: &Dictionary,
        codes: &BTreeSet<u32>,
    ) -> Option<Dictionary> {
        let read =
            crate::fonts::FontInfo::from_dict(&Object::Dictionary(font.clone()), self.source());
        let read = read.ok()?;
        let descendants = self.current_value(Resolved::Borrowed(font.get("DescendantFonts")?))?;
        let first = descendants.as_array()?.first()?.clone();
        let descendant = self.current_value(Resolved::Borrowed(&first))?;
        let descendant = descendant.as_dict()?.clone();
        let mut reduced = descendant.clone();
        if descendant.contains_key("W") {
            let widths = codes.iter().flat_map(|&code| {
                let width = Object::Real(f64::from(read.glyph_width(code)));
                [Object::Integer(code.into()), Object::Array(vec![width])]
            });
            reduced.insert("W".to_string(), Object::Array(widths.collect()));
        }
        // For vertical writing, which Identity-H is not.
        reduced.remove("W2");
        if let Some(Object::Reference(map)) = descendant.get("CIDToGIDMap") {
            let glyphs = self.current_object_shared(*map)?;
            if matches!(&*glyphs, Object::Stream { .. }) {
                let mut glyphs = self.current_stream_data(map.id, &glyphs)?;
                let last = codes.last().map_or(0, |&last| last as usize + 1);
                glyphs.truncate(2 * last);
                for (code, glyph) in glyphs.chunks_mut(2).enumerate() {
                    if !codes.contains(&(code as u32)) {
                        glyph.fill(0);
                    }
                }
                let stream = Object::Stream {
                    dict: HashMap::new(),
                    data: glyphs.into(),
                };
                let stream = self.stage_new(stream);
                reduced.insert("CIDToGIDMap".to_string(), stream);
            }
        }
        self.reduce_descriptor(&descendant, &mut reduced);
        Some(reduced)
    }
}

/// A `/ToUnicode` CMap (§9.10.3) of what `text_of` gives for `codes`.
fn to_unicode_of(
    codes: &BTreeSet<u32>,
    is_composite: bool,
    text_of: impl Fn(u32) -> Option<Arc<str>>,
) -> String {
    let digits = if is_composite { 4 } else { 2 };
    let all = "F".repeat(digits);
    let none = "0".repeat(digits);
    let mut map = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<{none}> <{all}>\nendcodespacerange\n"
    );
    let entries: Vec<String> = codes
        .iter()
        .filter_map(|&code| {
            let mut entry = format!("<{code:0digits$X}> <");
            for unit in text_of(code)?.encode_utf16() {
                let _ = write!(entry, "{unit:04X}");
            }
            entry.push_str(">\n");
            Some(entry)
        })
        .collect();
    // A section has at most 100 entries.
    for section in entries.chunks(100) {
        let _ = write!(map, "{} beginbfchar\n{}endbfchar\n", section.len(), section.concat());
    }
    map.push_str("endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n");
    map
}

#[cfg(test)]
#[path = "_tests/font_reduction__tests.rs"]
mod tests;
