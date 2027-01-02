//! What a content stream can name: the fonts and the colour spaces of its resources,
//! and, for names they do not have, those of the streams it is drawn in.
//!
//! A form may be drawn any number of times, and its resources may name any number of
//! fonts. So a dictionary is read once for the page, into a table, and a stream being
//! drawn adds its table to those in reach without copying either.

use crate::document::PdfDocument;
use crate::error::Result;
use crate::fonts::FontInfo;
use crate::object::{Object, ObjectRef};
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) use crate::color::space::NamedSpaces;

/// The default spaces of §8.6.5.6, which are those of the current resource dictionary
/// and of no other.
const DEFAULT_SPACES: [&str; 3] = ["DefaultGray", "DefaultRGB", "DefaultCMYK"];

/// One `/ColorSpace` or `/Font` dictionary with what it names.
type Table<T> = Arc<HashMap<String, T>>;

/// Tables in reach of one another: the innermost first.
struct Chain<T>(Option<Arc<Level<T>>>);

struct Level<T> {
    table: Table<T>,
    outer: Chain<T>,
}

impl<T> Clone for Chain<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Default for Chain<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T> Chain<T> {
    fn within(&self, table: Table<T>) -> Self {
        Self(Some(Arc::new(Level {
            table,
            outer: self.clone(),
        })))
    }

    fn levels(&self) -> impl Iterator<Item = &Arc<Level<T>>> {
        std::iter::successors(self.0.as_ref(), |level| level.outer.0.as_ref())
    }

    fn get(&self, name: &str) -> Option<&T> {
        self.levels().find_map(|level| level.table.get(name))
    }

    fn innermost(&self) -> Option<&HashMap<String, T>> {
        self.0.as_ref().map(|level| &*level.table)
    }

    /// Whether both reach the same tables in the same order.
    fn is(&self, other: &Self) -> bool {
        let (mut ours, mut theirs) = (self.levels(), other.levels());
        loop {
            match (ours.next(), theirs.next()) {
                (Some(a), Some(b)) if Arc::ptr_eq(a, b) => return true,
                (Some(a), Some(b)) if Arc::ptr_eq(&a.table, &b.table) => {},
                (None, None) => return true,
                _ => return false,
            }
        }
    }
}

/// The colour spaces a content stream can name.
#[derive(Clone, Default)]
pub(crate) struct ColorSpaces(Chain<Arc<Object>>);

impl ColorSpaces {
    pub(crate) fn get(&self, name: &str) -> Option<&Object> {
        self.shared(name).map(|space| &**space)
    }

    /// [`get`](Self::get), to keep.
    pub(crate) fn shared(&self, name: &str) -> Option<&Arc<Object>> {
        match DEFAULT_SPACES.contains(&name) {
            true => self.0.innermost()?.get(name),
            false => self.0.get(name),
        }
    }

    /// These, in reach of a stream whose own resources have `table`.
    pub(crate) fn within(&self, table: Table<Arc<Object>>) -> Self {
        let has_defaults = self
            .0
            .innermost()
            .is_some_and(|own| DEFAULT_SPACES.iter().any(|name| own.contains_key(*name)));
        // A table without spaces still ends the reach of the defaults.
        match table.is_empty() && !has_defaults {
            true => self.clone(),
            false => Self(self.0.within(table)),
        }
    }

    /// Whether every name is that of the same space in both.
    pub(crate) fn is(&self, other: &Self) -> bool {
        self.0.is(&other.0)
    }
}

impl NamedSpaces for ColorSpaces {
    fn named(&self, name: &str) -> Option<&Object> {
        self.get(name)
    }
}

#[cfg(test)]
impl From<HashMap<String, Object>> for ColorSpaces {
    fn from(spaces: HashMap<String, Object>) -> Self {
        let table = spaces
            .into_iter()
            .map(|(name, space)| (name, Arc::new(space)))
            .collect();
        Self::default().within(Arc::new(table))
    }
}

/// A font as a resource dictionary gives it.
#[derive(Clone)]
pub(crate) struct NamedFont {
    pub info: Arc<FontInfo>,
    /// The font's object, mostly a reference.
    pub object: Object,
}

/// The fonts a content stream can show text in.
#[derive(Clone, Default)]
pub(crate) struct Fonts {
    named: Chain<NamedFont>,
    /// Fonts held by their object, under a name that no resource has: those that a
    /// graphics state dictionary selects (Table 58). They are in reach everywhere.
    held: HashMap<String, NamedFont>,
}

/// The fonts that were in reach by name before a stream was entered.
pub(crate) struct NamedFonts(Chain<NamedFont>);

impl Fonts {
    pub(crate) fn get(&self, name: &str) -> Option<&Arc<FontInfo>> {
        self.font(name).map(|font| &font.info)
    }

    pub(crate) fn font(&self, name: &str) -> Option<&NamedFont> {
        self.held.get(name).or_else(|| self.named.get(name))
    }

    /// Hold `font` under `name`, one that no resource has.
    pub(crate) fn hold(&mut self, name: &str, font: NamedFont) {
        self.held.insert(name.to_string(), font);
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        self.font(name).is_some()
    }

    /// Bring `table` in reach, and return what was before, for
    /// [`return_to`](Self::return_to).
    pub(crate) fn enter(&mut self, table: Table<NamedFont>) -> NamedFonts {
        let outer = self.named.clone();
        if !table.is_empty() {
            self.named = self.named.within(table);
        }
        NamedFonts(outer)
    }

    pub(crate) fn return_to(&mut self, outer: NamedFonts) {
        self.named = outer.0;
    }

    /// Those in reach by name.
    pub(crate) fn by_name(&self) -> NamedFonts {
        NamedFonts(self.named.clone())
    }

    /// Whether every resource name is that of the same font as in `named`.
    pub(crate) fn are_named_as_in(&self, named: &NamedFonts) -> bool {
        self.named.is(&named.0)
    }
}

/// The most entries the tables of a page hold in all; past it they are read anew.
const MAX_RESOURCE_ENTRIES: usize = 1 << 20;

/// The object a table is, or else the one it is written in, and whether it is the first:
/// one object may be both.
type TableKey = (ObjectRef, bool);

/// The resource dictionaries a page has read.
#[derive(Default)]
pub(crate) struct ReadTables {
    fonts: HashMap<TableKey, Table<NamedFont>>,
    spaces: HashMap<TableKey, Table<Arc<Object>>>,
    /// Each font object read; none where it is no font.
    infos: HashMap<ObjectRef, Option<Arc<FontInfo>>>,
    entries: usize,
}

impl ReadTables {
    /// What is named by the category `key` of `resources`, which `holder` is or has.
    /// None without that category.
    fn category<'a>(
        doc: &PdfDocument,
        resources: &'a Object,
        holder: Option<ObjectRef>,
        key: &str,
    ) -> Result<Option<(crate::document::Resolved<'a>, Option<TableKey>)>> {
        let Some(entry) = resources.as_dict().and_then(|dict| dict.get(key)) else {
            return Ok(None);
        };
        let own = entry.as_reference().map(|at| (at, true));
        let at = own.or_else(|| holder.map(|at| (at, false)));
        Ok(Some((doc.resolve_shared(entry)?, at)))
    }

    /// The fonts that `resources` name. `holder` is the object they are, or the stream
    /// or font they are written in; none where it is not known.
    pub(crate) fn fonts(
        &mut self,
        doc: &PdfDocument,
        resources: &Object,
        holder: Option<ObjectRef>,
    ) -> Result<Table<NamedFont>> {
        let Some((dict, at)) = Self::category(doc, resources, holder, "Font")? else {
            return Ok(Table::default());
        };
        if let Some(table) = at.and_then(|at| self.fonts.get(&at)) {
            return Ok(Arc::clone(table));
        }
        let mut table = HashMap::new();
        for (name, object) in dict.as_dict().into_iter().flatten() {
            if let Some(info) = self.font(doc, object) {
                let object = object.clone();
                table.insert(name.clone(), NamedFont { info, object });
            }
        }
        let table = Arc::new(table);
        if let Some(at) = at {
            self.make_room(table.len() + 1);
            self.fonts.insert(at, Arc::clone(&table));
        }
        Ok(table)
    }

    /// The font that `object` is or refers to. One that cannot be read is left out, and
    /// said so once.
    pub(crate) fn font(&mut self, doc: &PdfDocument, object: &Object) -> Option<Arc<FontInfo>> {
        let at = object.as_reference();
        if let Some(info) = at.and_then(|at| self.infos.get(&at)) {
            return info.clone();
        }
        crate::work::add(crate::work::Work::FontsReadForPage, 1);
        let info = doc
            .get_or_load_font_for_rendering(object)
            .map_err(|e| {
                log::warn!("a font could not be read: {e}. Text in it may be drawn wrong.");
            })
            .ok();
        if let Some(at) = at {
            self.make_room(1);
            self.infos.insert(at, info.clone());
        }
        info
    }

    /// The colour spaces that `resources` name; `holder` as in [`fonts`](Self::fonts).
    pub(crate) fn spaces(
        &mut self,
        doc: &PdfDocument,
        resources: &Object,
        holder: Option<ObjectRef>,
    ) -> Result<Table<Arc<Object>>> {
        let Some((dict, at)) = Self::category(doc, resources, holder, "ColorSpace")? else {
            return Ok(Table::default());
        };
        if let Some(table) = at.and_then(|at| self.spaces.get(&at)) {
            return Ok(Arc::clone(table));
        }
        let mut table = HashMap::new();
        for (name, space) in dict.as_dict().into_iter().flatten() {
            if let Ok(space) = doc.resolve_shared(space) {
                table.insert(name.clone(), space.into_shared());
            }
        }
        let table = Arc::new(table);
        if let Some(at) = at {
            self.make_room(table.len() + 1);
            self.spaces.insert(at, Arc::clone(&table));
        }
        Ok(table)
    }

    fn make_room(&mut self, entries: usize) {
        if self.entries.saturating_add(entries) > MAX_RESOURCE_ENTRIES {
            *self = Self::default();
        }
        self.entries += entries;
    }
}

/// The object that the `/Resources` of `dict` are, or that they are written in: the one
/// `dict` is the dictionary of.
pub(crate) fn holder_of_resources(
    dict: &HashMap<String, Object>,
    owner: Option<ObjectRef>,
) -> Option<ObjectRef> {
    dict.get("Resources")
        .and_then(Object::as_reference)
        .or(owner)
}

#[cfg(test)]
#[path = "_tests/scope__tests.rs"]
mod tests;
