//! PDF document outline (bookmarks) support.
//!
//! Provides access to the PDF document outline, also known as bookmarks,
//! which allow users to navigate a PDF document.

use crate::cache::MutexExt;
use crate::document::{PdfDocument, Resolved};
use crate::error::{Error, Result};
use crate::object::Object;

/// Outline levels read below the root. Real outlines are a handful of levels
/// deep; the bound keeps a hostile chain of `/First` links from recursing, here
/// and when the returned tree is dropped, one stack frame per level.
const MAX_OUTLINE_DEPTH: usize = 256;

/// The most bytes that the titles of an outline and the names of its destinations take.
/// Any number of items may name one string.
const MAX_OUTLINE_TEXT_BYTES: usize = 64 * 1024 * 1024;

/// The most entries of a destination array: a page, a fit type and the four numbers of
/// `FitR` (Table 151).
const MAX_DESTINATION_ENTRIES: usize = 6;

/// `title` as a warning quotes it.
fn quoted(title: &str) -> &str {
    crate::utils::safe_prefix(title, 200)
}

/// A single outline item (bookmark) in the document hierarchy (Table 153).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OutlineItem {
    /// The title of this bookmark
    pub title: String,

    /// The destination (page number or named destination)
    /// None if destination cannot be determined
    pub dest: Option<Destination>,

    /// Child bookmarks under this item
    pub children: Vec<OutlineItem>,

    /// `/C`: the title's colour in DeviceRGB, or `None` when absent (black).
    pub color: Option<[f32; 3]>,

    /// `/F` bit 1: the title is shown in italic.
    pub italic: bool,

    /// `/F` bit 2: the title is shown in bold.
    pub bold: bool,

    /// `/Count`: positive when the item is open (the number of descendants
    /// visible), negative when closed; `None` when the item states none.
    pub count: Option<i64>,

    /// Whether the item is open: its `/Count` is positive.
    pub is_open: bool,

    /// `/SE` (PDF 1.3): the structure element the item goes to.
    pub structure_element: Option<crate::object::ObjectRef>,

    /// The view an explicit destination names (Table 151): its fit type
    /// and parameters. `None` when the destination gives none or does not
    /// resolve.
    pub view: Option<DestinationView>,
}

/// How a destination shows its page (ISO 32000-1:2008 §12.3.2.2, Table 151).
#[derive(Debug, Clone, PartialEq)]
pub struct DestinationView {
    /// `XYZ`, `Fit`, `FitH`, `FitV`, `FitR`, `FitB`, `FitBH` or `FitBV`.
    pub fit_type: String,
    /// The parameters in their positions; `None` is a `null`, which Table
    /// 151 reads as "leave the current value unchanged".
    pub params: Vec<Option<f32>>,
}

#[cfg(test)]
impl OutlineItem {
    /// An item with no colour, style, count or structure element.
    pub(crate) fn new(
        title: String,
        dest: Option<Destination>,
        children: Vec<OutlineItem>,
    ) -> Self {
        Self {
            title,
            dest,
            children,
            color: None,
            italic: false,
            bold: false,
            count: None,
            is_open: false,
            structure_element: None,
            view: None,
        }
    }
}

/// Destination in the PDF
#[derive(Debug, Clone)]
pub enum Destination {
    /// Direct page reference (page index, 0-based)
    PageIndex(usize),

    /// Named destination (string identifier)
    Named(String),
}

/// Outline entries read when the converters look for the document's own
/// headings; an outline longer than this is read to here.
const MAX_HEADING_OUTLINE_ENTRIES: usize = 50_000;
/// The titles of one page kept for finding its headings, and their total size.
const MAX_HEADING_TITLES_PER_PAGE: usize = 2_000;
const MAX_HEADING_TITLE_BYTES_PER_PAGE: usize = 64 * 1024;

/// A title in the form a run of page text is matched against it by: no
/// whitespace (a title's spaces and a page's are drawn by different rules, and
/// some scripts set none), no invisible format characters, case folded.
pub(crate) fn normalize_outline_title(title: &str) -> String {
    title
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '\u{00AD}' | '\u{200B}' | '\u{FEFF}'))
        .flat_map(char::to_lowercase)
        .collect()
}

/// The top of the view a destination shows (Table 151), `NAN` when it names none.
fn view_top(view: Option<&DestinationView>) -> f32 {
    let Some(view) = view else {
        return f32::NAN;
    };
    let at = match view.fit_type.as_str() {
        "XYZ" => 1,
        "FitH" | "FitBH" => 0,
        _ => return f32::NAN,
    };
    view.params
        .get(at)
        .copied()
        .flatten()
        .filter(|t| t.is_finite())
        .unwrap_or(f32::NAN)
}

impl PdfDocument {
    /// The outline entries that go to page `page`, as normalised titles (see
    /// [`normalize_outline_title`]) with the heading level the entry's depth
    /// gives (a top-level entry is level 1, to a limit of 6) and the top of the
    /// view it shows. An entry whose destination frames a rectangle is not
    /// kept: it shows an object, not a heading. `None` when the
    /// document has no outline or none of it goes to the page. The outline is
    /// read once for the document.
    pub(crate) fn outline_headings_for_page(
        &self,
        page: usize,
    ) -> Option<std::sync::Arc<Vec<(String, u8, f32)>>> {
        let by_page = self.outline_headings_cache.get_or_init(|| {
            let mut by_page: std::collections::HashMap<usize, Vec<(String, u8, f32)>> =
                std::collections::HashMap::new();
            let Ok(Some(items)) = self.get_outline() else {
                return std::collections::HashMap::new();
            };
            let mut stack: Vec<(&OutlineItem, usize)> =
                items.iter().rev().map(|item| (item, 0)).collect();
            let mut read = 0usize;
            let mut dropped = 0usize;
            let mut bytes_by_page: std::collections::HashMap<usize, usize> =
                std::collections::HashMap::new();
            while let Some((item, depth)) = stack.pop() {
                read += 1;
                if read > MAX_HEADING_OUTLINE_ENTRIES {
                    self.report_outline_skip(format!(
                        "the outline is read for headings to its first \
                         {MAX_HEADING_OUTLINE_ENTRIES} entries; the rest are not used"
                    ));
                    break;
                }
                let target = match &item.dest {
                    Some(Destination::PageIndex(p)) => Some(*p),
                    Some(Destination::Named(name)) => {
                        self.resolve_named_destination(name).ok().flatten()
                    },
                    None => None,
                };
                let title = normalize_outline_title(&item.title);
                // A destination that frames a rectangle (Table 151, `/FitR`)
                // shows an object on the page, a part or a label, not the
                // place where a section begins: its title names no heading.
                let frames_an_object = item
                    .view
                    .as_ref()
                    .is_some_and(|view| view.fit_type == "FitR");
                if let (Some(p), false, false) = (target, title.is_empty(), frames_an_object) {
                    // The titles one page keeps are bounded in number and in
                    // total length, so matching them against the page's text
                    // costs a bounded amount whatever the file holds.
                    let bytes = bytes_by_page.entry(p).or_insert(0usize);
                    let kept = by_page.entry(p).or_default();
                    if kept.len() >= MAX_HEADING_TITLES_PER_PAGE
                        || *bytes + title.len() > MAX_HEADING_TITLE_BYTES_PER_PAGE
                        || title.chars().count() > 512
                    {
                        dropped += 1;
                    } else {
                        *bytes += title.len();
                        kept.push((title, (depth + 1).min(6) as u8, view_top(item.view.as_ref())));
                    }
                }
                stack.extend(item.children.iter().rev().map(|c| (c, depth + 1)));
            }
            if dropped > 0 {
                self.report_outline_skip(format!(
                    "{dropped} outline titles were not used to find headings: a page keeps at most \
                     {MAX_HEADING_TITLES_PER_PAGE} titles and {} KiB of them",
                    MAX_HEADING_TITLE_BYTES_PER_PAGE / 1024
                ));
            }
            by_page
                .into_iter()
                .map(|(p, v)| (p, std::sync::Arc::new(v)))
                .collect()
        });
        by_page.get(&page).cloned()
    }

    /// Get the document outline (bookmarks) if present.
    ///
    /// Returns a hierarchical structure of bookmarks that can be used
    /// for document navigation.
    ///
    /// # Returns
    ///
    /// - `Ok(Some(Vec<OutlineItem>))` - Bookmarks found and parsed
    /// - `Ok(None)` - No bookmarks in document
    /// - `Err` - Error parsing bookmarks
    ///
    /// # Example
    ///
    /// ```no_run
    /// use pdf_oxide::PdfDocument;
    ///
    /// let mut doc = PdfDocument::open("sample.pdf")?;
    /// if let Some(outline) = doc.get_outline()? {
    ///     for item in outline {
    ///         println!("Bookmark: {}", item.title);
    ///     }
    /// }
    /// # Ok::<(), pdf_oxide::error::Error>(())
    /// ```
    pub fn get_outline(&self) -> Result<Option<Vec<OutlineItem>>> {
        // Outline titles are encrypted strings: a locked document refuses.
        self.require_strings_readable()?;
        // Get catalog
        let catalog = self.catalog()?;

        // Check if catalog has /Outlines entry
        let outlines_ref = match catalog.as_dict() {
            Some(dict) => match dict.get("Outlines") {
                Some(Object::Reference(obj_ref)) => *obj_ref,
                _ => return Ok(None),
            },
            None => return Ok(None),
        };

        // Load the outlines dictionary
        let outlines_dict = self.load_object(outlines_ref)?;

        // Get the first outline item
        let first_ref = match outlines_dict.as_dict() {
            Some(dict) => match dict.get("First") {
                Some(Object::Reference(obj_ref)) => *obj_ref,
                _ => return Ok(None),
            },
            None => return Ok(None),
        };

        let mut visited = std::collections::HashSet::new();
        visited.insert(outlines_ref);
        let texts = crate::limits::Allowance::of(MAX_OUTLINE_TEXT_BYTES);
        let items = self.outline_level(first_ref, 1, &mut visited, &texts);

        if items.is_empty() {
            Ok(None)
        } else {
            Ok(Some(items))
        }
    }

    /// Read one level of the outline: the item at `first` and its `/Next`
    /// siblings, each with its `/First` children below it.
    ///
    /// §12.3.3 (Table 153) makes the outline a tree whose levels are linked
    /// lists, so every item is reached exactly once. `visited` holds every
    /// item reached so far: a link back to one of them is a cycle, which ends
    /// that list rather than looping over it (a `/Next` cycle) or recursing
    /// into it (a `/First` cycle). Levels below [`MAX_OUTLINE_DEPTH`] are not
    /// read, which bounds the recursion here and in the drop of the returned
    /// tree. Each of these, and an item whose destination cannot be read, is
    /// reported as a structured warning; nothing is dropped silently.
    fn outline_level(
        &self,
        first: crate::object::ObjectRef,
        depth: usize,
        visited: &mut std::collections::HashSet<crate::object::ObjectRef>,
        texts: &crate::limits::Allowance,
    ) -> Vec<OutlineItem> {
        let mut items = Vec::new();
        let mut current = Some(first);
        while let Some(item_ref) = current {
            if !visited.insert(item_ref) {
                self.report_outline_skip(format!(
                    "outline item {} {} R is linked to a second time (a cycle); the rest of \
                     its level is not read",
                    item_ref.id, item_ref.gen
                ));
                break;
            }
            let item_obj = match self.load_object_shared(item_ref) {
                Ok(obj) => obj,
                Err(e) => {
                    self.report_outline_skip(format!(
                        "outline item {} {} R could not be read ({e}); the rest of its level \
                         is not read",
                        item_ref.id, item_ref.gen
                    ));
                    break;
                },
            };
            let Some(dict) = item_obj.as_dict() else {
                self.report_outline_skip(format!(
                    "outline item {} {} R is not a dictionary; the rest of its level is not read",
                    item_ref.id, item_ref.gen
                ));
                break;
            };

            // Extract title. `/Title` is a PDF text string (ISO 32000-1
            // §7.9.2.2): UTF-16BE/LE prefixed with a BOM, or PDFDocEncoding
            // for the BOM-less form. hyperref emits UTF-16BE-with-BOM by
            // default, so a bare `String::from_utf8_lossy` mangles it —
            // route every case through the shared text-string decoder. The
            // value may also be given as an indirect reference.
            let is_first_refused = !texts.is_spent();
            let title = dict
                .get("Title")
                .and_then(|title| self.resolve_shared(title).ok());
            let title = title
                .as_ref()
                .and_then(|title| title.as_string())
                .and_then(|title| crate::text_string::decode_within(title, texts))
                .unwrap_or_else(|| "(No Title)".to_string());

            // An item keeps its place, and its children, when its destination
            // cannot be read; the destination is then absent and reported.
            let dest = match self.parse_outline_destination(&item_obj) {
                Ok(dest) => dest,
                Err(e) => {
                    self.report_outline_skip(format!(
                        "outline item \"{}\" has a destination that could not be read ({e}); it \
                         is kept with none",
                        quoted(&title)
                    ));
                    None
                },
            };
            let has_read = dest.is_some();
            let dest = dest.filter(|dest| match dest {
                Destination::Named(name) => texts.take(name.len()),
                Destination::PageIndex(_) => true,
            });
            if is_first_refused && texts.is_spent() {
                self.report_outline_skip(format!(
                    "the titles of the outline and the names of its destinations take more than \
                     {MAX_OUTLINE_TEXT_BYTES} bytes; the other items are kept without them"
                ));
            }
            if self.outline_action_is_remote(dict) {
                self.report_outline_skip(format!(
                    "outline item \"{}\" goes to a place in another file; it is kept with no \
                     destination in this one",
                    quoted(&title)
                ));
            } else if self.outline_action_is_thread_of_this_file(dict) {
                self.report_outline_skip(format!(
                    "outline item \"{}\" starts a thread of this file, which names no \
                     destination here; it is kept with none",
                    quoted(&title)
                ));
            } else if !has_read && self.outline_item_declares_destination(dict) {
                self.report_outline_skip(format!(
                    "outline item \"{}\" names a destination that does not resolve; it is kept \
                     with none",
                    quoted(&title)
                ));
            }

            let children = match dict.get("First") {
                Some(Object::Reference(child)) if depth < MAX_OUTLINE_DEPTH => {
                    self.outline_level(*child, depth + 1, visited, texts)
                },
                Some(Object::Reference(_)) => {
                    self.report_outline_skip(format!(
                        "outline item \"{}\" is {depth} levels deep; the levels below it are not \
                         read",
                        quoted(&title)
                    ));
                    Vec::new()
                },
                _ => Vec::new(),
            };

            // Table 153: /C is an RGB triple, /F a flags integer (1 italic,
            // 2 bold), /Count signed by the open state, /SE a reference.
            let number = |o: &Object| match o {
                Object::Integer(i) => Some(*i as f32),
                Object::Real(r) => Some(*r as f32),
                _ => None,
            };
            let color = match dict.get("C") {
                Some(Object::Array(c)) if c.len() == 3 => {
                    match (number(&c[0]), number(&c[1]), number(&c[2])) {
                        (Some(r), Some(g), Some(b)) => Some([r, g, b]),
                        _ => None,
                    }
                },
                _ => None,
            };
            let flags = dict.get("F").and_then(Object::as_integer).unwrap_or(0);
            let count = dict.get("Count").and_then(Object::as_integer);
            let structure_element = dict.get("SE").and_then(Object::as_reference);

            items.push(OutlineItem {
                title,
                dest,
                children,
                color,
                italic: flags & 1 != 0,
                bold: flags & 2 != 0,
                count,
                is_open: count.is_some_and(|c| c > 0),
                structure_element,
                view: self.outline_view(&item_obj),
            });

            current = match dict.get("Next") {
                Some(Object::Reference(next)) => Some(*next),
                _ => None,
            };
        }
        items
    }

    /// Whether an item gives a destination to go to: a `/Dest`, or an `/A`
    /// that is not a dictionary of some other kind of action. A URI or
    /// JavaScript action has no destination, and its absence is not a fault.
    fn outline_item_declares_destination(
        &self,
        dict: &std::collections::HashMap<String, Object>,
    ) -> bool {
        if dict.contains_key("Dest") {
            return true;
        }
        if !dict.contains_key("A") {
            return false;
        }
        // The action is read the same way whether it is written inline or as
        // an object of its own; one that is not a dictionary is not an action
        // at all.
        match self.outline_action(dict) {
            Some(action) => kind_of_action(&action) == Some("GoTo"),
            None => true,
        }
    }

    /// The item's `/A` as a dictionary, whether written inline or as an
    /// object of its own.
    fn outline_action<'a>(
        &self,
        dict: &'a std::collections::HashMap<String, Object>,
    ) -> Option<Resolved<'a>> {
        let action = self.resolve_shared(dict.get("A")?).ok()?;
        action.as_dict().is_some().then_some(action)
    }

    fn report_outline_skip(&self, message: String) {
        self.push_structured_warning(crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::ContentSkipped,
            page: None,
            message,
            spec_section: Some("12.3.3"),
        });
    }

    /// The destination of an outline item that lies in this document: its
    /// `/Dest`, or the `/D` of a `GoTo` action (§12.6.4.2, Table 199).
    ///
    /// The `/D` of a `GoToR`, `GoToE` or `Thread` action names a destination
    /// or thread in another file (Tables 200, 202 and 205); resolved against
    /// this document it would give a page that has nothing to do with the
    /// item, so such an action has no destination here.
    fn outline_local_destination<'a>(
        &self,
        dict: &'a std::collections::HashMap<String, Object>,
    ) -> Result<Option<Resolved<'a>>> {
        if let Some(dest_obj) = dict.get("Dest") {
            return Ok(Some(Resolved::Borrowed(dest_obj)));
        }
        let Some(action) = dict.get("A") else {
            return Ok(None);
        };
        let action = self.resolve_shared(action)?;
        if !matches!(&*action, Object::Dictionary(_)) || kind_of_action(&action) != Some("GoTo") {
            return Ok(None);
        }
        Ok(action.into_entry("D"))
    }

    /// Whether an outline item's action goes to a place in another file: a
    /// `GoToR` or `GoToE` action, or a `Thread` action that names a file in
    /// `/F` (Table 205: without one, the thread is in this file). An item
    /// that also has a `/Dest` is not: its `/Dest` is the destination.
    fn outline_action_is_remote(&self, dict: &std::collections::HashMap<String, Object>) -> bool {
        if dict.contains_key("Dest") {
            return false;
        }
        let Some(action) = self.outline_action(dict) else {
            return false;
        };
        match kind_of_action(&action) {
            Some("GoToR" | "GoToE") => true,
            Some("Thread") => has_file(&action),
            _ => false,
        }
    }

    /// Whether the item's action reads a thread of this file (Table 205: a
    /// `Thread` action without `/F`). The thread's first bead names a page,
    /// but an item's destination is a page and a view, so it has none.
    fn outline_action_is_thread_of_this_file(
        &self,
        dict: &std::collections::HashMap<String, Object>,
    ) -> bool {
        !dict.contains_key("Dest")
            && self.outline_action(dict).is_some_and(|action| {
                kind_of_action(&action) == Some("Thread") && !has_file(&action)
            })
    }

    /// Parse destination from an outline item.
    fn parse_outline_destination(&self, item: &Object) -> Result<Option<Destination>> {
        let Some(dict) = item.as_dict() else {
            return Ok(None);
        };
        match self.outline_local_destination(dict)? {
            Some(dest_obj) => self.resolve_destination(&dest_obj),
            None => Ok(None),
        }
    }

    /// The view the outline item `item` goes to, following its /Dest or its
    /// GoTo action's /D through references and names as the page lookup does.
    fn outline_view(&self, item: &Object) -> Option<DestinationView> {
        let dict = item.as_dict()?;
        let dest = self.outline_local_destination(dict).ok()??;
        self.destination_view(&dest, 0)
    }

    /// The view an explicit destination array names, reached from `dest`
    /// through at most [`MAX_DESTINATION_STEPS`] references, names and /D
    /// dictionaries.
    fn destination_view(&self, dest: &Object, steps: usize) -> Option<DestinationView> {
        if steps > MAX_DESTINATION_STEPS {
            return None;
        }
        let named = |bytes: &[u8]| {
            let catalog = self.catalog_shared().ok()?;
            let resolve = |r: crate::object::ObjectRef| self.load_object_shared(r).ok();
            self.lookup_named_dest_indexed(catalog.as_dict()?, bytes, &resolve)
        };
        match dest {
            Object::Reference(r) => {
                self.destination_view(&*self.load_object_shared(*r).ok()?, steps + 1)
            },
            Object::Dictionary(d) => self.destination_view(d.get("D")?, steps + 1),
            Object::String(name) => self.destination_view(&named(name)?, steps + 1),
            Object::Name(name) => self.destination_view(&named(name.as_bytes())?, steps + 1),
            Object::Array(arr) if arr.len() >= 2 => Some(DestinationView {
                fit_type: crate::utils::safe_prefix(arr[1].as_name()?, 127).to_string(),
                params: arr[2..]
                    .iter()
                    .take(MAX_DESTINATION_ENTRIES - 2)
                    .map(|o| match o {
                        Object::Integer(i) => Some(*i as f32),
                        Object::Real(r) => Some(*r as f32),
                        _ => None,
                    })
                    .collect(),
            }),
            _ => None,
        }
    }

    /// Resolve a *named* destination (PDF 1.1 catalog `/Dests` dict, or
    /// PDF 1.2+ `/Names` → `/Dests` name tree, ISO 32000-1 §12.3.2.3 /
    /// §7.9.6) to a 0-based page index. `Ok(None)` when the name is
    /// genuinely unresolvable (caller keeps [`Destination::Named`]).
    ///
    /// Named destinations are referenced by string from Link/GoTo actions and
    /// outline items; a consumer that follows those references needs to turn a
    /// name into the page it targets.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use pdf_oxide::PdfDocument;
    ///
    /// let doc = PdfDocument::open("doc.pdf")?;
    /// if let Some(page) = doc.resolve_named_destination("section.1")? {
    ///     println!("named destination -> page {page}");
    /// }
    /// # Ok::<(), pdf_oxide::error::Error>(())
    /// ```
    pub fn resolve_named_destination(&self, name: &str) -> Result<Option<usize>> {
        self.require_strings_readable()?;
        // The keys are byte strings (§7.9.6); a name read as a text string
        // (§7.9.2.2) is looked up as it reads, then as the PDFDocEncoding or
        // UTF-16BE bytes a producer writes a text string with.
        if let Some(i) = self.resolve_named_destination_bytes(name.as_bytes())? {
            return Ok(Some(i));
        }
        let encoded = crate::object::encode_pdf_text_string(name);
        if encoded != name.as_bytes() {
            if let Some(i) = self.resolve_named_destination_bytes(&encoded)? {
                return Ok(Some(i));
            }
        }
        let mut utf16 = vec![0xFE, 0xFF];
        for unit in name.encode_utf16() {
            utf16.extend_from_slice(&unit.to_be_bytes());
        }
        self.resolve_named_destination_bytes(&utf16)
    }

    /// Byte-exact form of [`Self::resolve_named_destination`].
    ///
    /// Name-tree keys are **byte strings**. ISO 32000-1:2008 §7.9.6
    /// (`docs/spec/pdf.md`:6505): "Any encoding of the keys may be used as long
    /// as it is self-consistent; keys shall be compared for equality on a simple
    /// byte-by-byte basis." §12.3.2.3 (`:25146`) types the name itself — a
    /// destination may be named "by means of a name object *(PDF 1.1)* or a
    /// **byte string** *(PDF 1.2)*" — and adds (`:25170`) that the keys "may be
    /// treated as text strings **for display purposes**", which licenses a lossy
    /// decode for display and not for this lookup. §7.9.2.2 lets a text string
    /// be stored as UTF-16BE behind a `FE FF` byte-order mark, which is what
    /// Adobe Distiller writes.
    /// `FE FF` is not valid UTF-8, so routing such a key through `&str` replaces
    /// each byte with `U+FFFD` and `as_bytes()` returns
    /// `EF BF BD EF BF BD 00 41 00 33` where the tree holds `FE FF 00 41 00 33`.
    /// Those can never compare equal, so **every UTF-16BE named destination
    /// resolved to `Ok(None)`** while the outline titles beside them — decoded
    /// through the text-string path, which handles the BOM — read perfectly.
    ///
    /// A caller could not work around it either: by the time it holds a
    /// [`Destination::Named`] the original bytes are gone, and there was no
    /// byte-taking entry point. This is that entry point; the `&str` form keeps
    /// its signature and its behaviour for every ASCII name.
    pub fn resolve_named_destination_bytes(&self, name: &[u8]) -> Result<Option<usize>> {
        self.require_strings_readable()?;
        self.resolve_named_destination_at(name, 0)
    }

    fn resolve_named_destination_at(&self, name: &[u8], steps: usize) -> Result<Option<usize>> {
        let catalog = self.catalog_shared()?;
        let Some(cat) = catalog.as_dict() else {
            return Ok(None);
        };
        let resolve = |r: crate::object::ObjectRef| self.load_object_shared(r).ok();
        let Some(dest) = self.lookup_named_dest_indexed(cat, name, &resolve) else {
            return Ok(None);
        };
        // The found value is a dest array (or was already normalised
        // from a `<< /D [...] >>` wrapper). Reuse the array path.
        match self.resolve_destination_at(&dest, steps)? {
            Some(Destination::PageIndex(i)) => Ok(Some(i)),
            _ => Ok(None),
        }
    }

    /// [`lookup_named_dest`], answered from the document's index of its name
    /// tree, built on the first lookup: a page of links each naming a
    /// destination walked the tree, and copied its leaves, once per link.
    fn lookup_named_dest_indexed(
        &self,
        catalog: &std::collections::HashMap<String, Object>,
        target: &[u8],
        resolve: &Load,
    ) -> Option<Object> {
        let index = self.named_dest_index(catalog, resolve);
        // Step A, the catalog's `/Dests` dictionary, read once into the index.
        if let Some(found) = std::str::from_utf8(target)
            .ok()
            .and_then(|key| index.dests.as_ref()?.get(key))
            .and_then(|v| normalize_dest_value(v, resolve))
        {
            return Some(found);
        }
        crate::work::add(crate::work::Work::NameTreeEntries, 1);
        match &index.names {
            Some(names) => names
                .get(target)
                .and_then(|v| normalize_dest_value(v, resolve)),
            None => {
                let root = name_tree_root(catalog, resolve)?;
                walk_name_tree(&root, target, resolve, 0, &mut std::collections::HashSet::new())
            },
        }
    }

    /// The document's [`NamedDestIndex`], built once. The tree is read with
    /// no lock held (it loads objects); two threads may both build it, and
    /// the first to store wins.
    fn named_dest_index(
        &self,
        catalog: &std::collections::HashMap<String, Object>,
        resolve: &Load,
    ) -> std::sync::Arc<NamedDestIndex> {
        if let Some(index) = self.named_dest_index_cache().lock_or_reset().as_ref() {
            return std::sync::Arc::clone(index);
        }
        #[cfg(test)]
        self.name_tree_flattens
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let built = std::sync::Arc::new(NamedDestIndex {
            dests: catalog
                .get("Dests")
                .and_then(|d| deref_obj(d, resolve))
                .and_then(|d| d.as_dict().cloned()),
            names: name_tree_root(catalog, resolve)
                .and_then(|root| flatten_name_tree(&root, resolve)),
        });
        let mut cache = self.named_dest_index_cache().lock_or_reset();
        std::sync::Arc::clone(cache.get_or_insert(built))
    }

    /// Resolve a destination object to a Destination enum.
    fn resolve_destination(&self, dest_obj: &Object) -> Result<Option<Destination>> {
        self.resolve_destination_at(dest_obj, 0)
    }

    /// [`Self::resolve_destination`], `steps` indirections in. A destination
    /// reached through more than [`MAX_DESTINATION_STEPS`] references or
    /// names leads nowhere: objects that lead back to themselves would
    /// otherwise be followed until the stack ran out.
    fn resolve_destination_at(
        &self,
        dest_obj: &Object,
        steps: usize,
    ) -> Result<Option<Destination>> {
        if steps > MAX_DESTINATION_STEPS {
            log::warn!("destination not resolved after {MAX_DESTINATION_STEPS} indirections");
            return Ok(None);
        }
        match dest_obj {
            // Named destination — a byte string (`/Dest (name)`) or a
            // name object (`/Dest /name`). Resolve via the catalog
            // /Dests dict / /Names name tree; fall back to the
            // unresolved name for backward compatibility (the
            // `bookmarks` JSON still prints names when unresolvable).
            Object::String(name) => {
                // Look the name up by its **bytes**: a `/Dest` written as a
                // UTF-16BE text string (§7.9.2.2) carries a `FE FF` BOM that is
                // not valid UTF-8, and decoding it first destroys the key the
                // name tree is written with. The lossy `String` survives only as
                // the display fallback for a name that genuinely does not
                // resolve, which is all `Destination::Named` was ever for.
                match self.resolve_named_destination_at(name, steps + 1)? {
                    Some(idx) => Ok(Some(Destination::PageIndex(idx))),
                    None => Ok(Some(Destination::Named(String::from_utf8_lossy(name).to_string()))),
                }
            },
            Object::Name(name) => {
                match self.resolve_named_destination_at(name.as_bytes(), steps + 1)? {
                    Some(idx) => Ok(Some(Destination::PageIndex(idx))),
                    None => Ok(Some(Destination::Named(name.clone()))),
                }
            },

            // Direct destination (array)
            Object::Array(arr) if !arr.is_empty() => {
                // First element is page reference
                match &arr[0] {
                    Object::Reference(page_ref) => {
                        // Try to find which page this is
                        if let Ok(page_index) = self.find_page_index(*page_ref) {
                            Ok(Some(Destination::PageIndex(page_index)))
                        } else {
                            Ok(None)
                        }
                    },
                    _ => Ok(None),
                }
            },

            // Indirect reference to destination
            Object::Reference(dest_ref) => {
                let resolved = self.load_object_shared(*dest_ref)?;
                self.resolve_destination_at(&resolved, steps + 1)
            },

            _ => Ok(None),
        }
    }

    /// Find the page index for a given page object reference.
    fn find_page_index(&self, page_ref: crate::object::ObjectRef) -> Result<usize> {
        // One tree walk for the document (see `first_page_index_of_ref`): a
        // walk per bookmark made an outline quadratic in pages.
        self.first_page_index_of_ref(page_ref)?
            .ok_or_else(|| Error::InvalidPdf(format!("Page reference {:?} not found", page_ref)))
    }
}

/// Indirections — a reference to the destination, or a name for it — one
/// destination may take before it is given up on. A real destination takes
/// one or two.
const MAX_DESTINATION_STEPS: usize = 16;

/// Max name-tree descent — guards malformed/cyclic `/Kids` trees from
/// unbounded recursion (foundation §6.3 untrusted-input limits).
const NAME_TREE_MAX_DEPTH: u8 = 32;

/// Gives the object a reference names.
type Load<'a> = dyn Fn(crate::object::ObjectRef) -> Option<std::sync::Arc<Object>> + 'a;

/// Follow one level of indirection, without a copy: a direct `/Kids` array
/// holds the whole tree below it. Pure given `resolve`.
fn deref_obj<'a>(o: &'a Object, resolve: &Load) -> Option<Resolved<'a>> {
    match o.as_reference() {
        Some(r) => resolve(r).map(Resolved::Shared),
        None => Some(Resolved::Borrowed(o)),
    }
}

/// A name-tree / `/Dests` value is either the destination **array**
/// directly, or a dictionary with a `/D` entry holding it
/// (ISO 32000-1 §12.3.2.3). Normalise to the array object, as far as it
/// means anything.
fn normalize_dest_value(v: &Object, resolve: &Load) -> Option<Object> {
    let of_use = |v: &Object| match v {
        Object::Array(entries) => {
            let end = entries.len().min(MAX_DESTINATION_ENTRIES);
            Object::Array(entries[..end].to_vec())
        },
        v => v.clone(),
    };
    let v = deref_obj(v, resolve)?;
    if let Some(inner) = v.as_dict().and_then(|d| d.get("D")) {
        return Some(of_use(&*deref_obj(inner, resolve)?));
    }
    v.as_array().is_some().then(|| of_use(&v))
}

/// The type of the action `action` (Table 193).
fn kind_of_action(action: &Object) -> Option<&str> {
    action.as_dict()?.get("S")?.as_name()
}

/// Whether the action `action` names a file.
fn has_file(action: &Object) -> bool {
    action
        .as_dict()
        .is_some_and(|action| action.contains_key("F"))
}

/// Whether [`normalize_dest_value`] finds a destination in `v`.
fn is_dest_value(v: &Object, resolve: &Load) -> bool {
    let Some(v) = deref_obj(v, resolve) else {
        return false;
    };
    match v.as_dict().and_then(|d| d.get("D")) {
        Some(inner) => deref_obj(inner, resolve).is_some(),
        None => v.as_array().is_some(),
    }
}

/// Walk a name-tree node (`/Names` leaf or `/Kids` intermediate),
/// `/Limits`-guided per ISO 32000-1 §7.9.6. Pure given `resolve`.
///
/// §7.9.6 makes the name tree a tree: a node reached a second time, through
/// `/Kids` that share it, has been searched already and is skipped. Walking
/// it once per path multiplied the work by the sharing at every level.
fn walk_name_tree(
    node: &Object,
    target: &[u8],
    resolve: &Load,
    depth: u8,
    visited: &mut std::collections::HashSet<crate::object::ObjectRef>,
) -> Option<Object> {
    if depth > NAME_TREE_MAX_DEPTH {
        return None;
    }
    let node = deref_obj(node, resolve)?;
    let dict = node.as_dict()?;

    // Leaf: `/Names` is a flat [key1 val1 key2 val2 …] array.
    if let Some(names) = dict
        .get("Names")
        .and_then(|n| deref_obj(n, resolve))
        .filter(|d| d.as_array().is_some())
    {
        let arr = names.as_array().expect("checked array above");
        let mut i = 0;
        while i + 1 < arr.len() {
            crate::work::add(crate::work::Work::NameTreeEntries, 1);
            if arr[i].as_string() == Some(target) {
                return normalize_dest_value(&arr[i + 1], resolve);
            }
            i += 2;
        }
        // A pure-leaf node with no match is terminal.
        if !dict.contains_key("Kids") {
            return None;
        }
    }

    // Intermediate: `/Kids` are child node refs; `/Limits [lo hi]`
    // (byte strings) bracket each child's key range.
    if let Some(kids) = dict
        .get("Kids")
        .and_then(|k| deref_obj(k, resolve))
        .filter(|k| k.as_array().is_some())
    {
        for kid in kids.as_array().expect("checked array above") {
            if kid.as_reference().is_some_and(|r| !visited.insert(r)) {
                continue;
            }
            let Some(kid_node) = deref_obj(kid, resolve) else {
                continue;
            };
            let in_range = match kid_node.as_dict().and_then(|d| d.get("Limits")) {
                Some(lim) => match deref_obj(lim, resolve)
                    .as_deref()
                    .and_then(Object::as_array)
                {
                    Some(l) if l.len() == 2 => match (l[0].as_string(), l[1].as_string()) {
                        (Some(lo), Some(hi)) => lo <= target && target <= hi,
                        // Malformed Limits → search the kid anyway (robust).
                        _ => true,
                    },
                    _ => true,
                },
                None => true,
            };
            if in_range {
                if let Some(found) = walk_name_tree(&kid_node, target, resolve, depth + 1, visited)
                {
                    return Some(found);
                }
            }
        }
    }
    None
}

/// Resolve `target` to its destination object via the catalog
/// `/Dests` dictionary (PDF 1.1) then the `/Names` → `/Dests` name
/// tree (PDF 1.2+). Pure given `resolve`; bounded; returns the
/// normalised destination array object, or `None`.
#[cfg(test)]
fn lookup_named_dest(
    catalog: &std::collections::HashMap<String, Object>,
    target: &[u8],
    resolve: &Load,
    depth: u8,
) -> Option<Object> {
    if let Some(found) = lookup_in_dests_dict(catalog, target, resolve) {
        return Some(found);
    }
    let root = name_tree_root(catalog, resolve)?;
    walk_name_tree(&root, target, resolve, depth, &mut std::collections::HashSet::new())
}

/// Step A of [`lookup_named_dest`]: the catalog's `/Dests` dictionary (a
/// name→dest *dictionary*, PDF 1.1).
#[cfg(test)]
fn lookup_in_dests_dict(
    catalog: &std::collections::HashMap<String, Object>,
    target: &[u8],
    resolve: &Load,
) -> Option<Object> {
    let dests = catalog.get("Dests").and_then(|d| deref_obj(d, resolve))?;
    let dd = dests.as_dict()?;
    // The key's **bytes** are compared, for the same reason step B does:
    // decoding `target` lossily would map any byte that is not valid UTF-8
    // to `U+FFFD` and never match again. The keys are distinct strings, so
    // the one key whose bytes are `target` is found by `target` read as
    // UTF-8, and a `target` that is not UTF-8 matches no key.
    let key = std::str::from_utf8(target).ok()?;
    dd.get(key).and_then(|v| normalize_dest_value(v, resolve))
}

/// The root of the catalog's `/Names` → `/Dests` name tree (PDF 1.2+).
fn name_tree_root<'a>(
    catalog: &'a std::collections::HashMap<String, Object>,
    resolve: &Load,
) -> Option<Resolved<'a>> {
    let dests = deref_obj(catalog.get("Names")?, resolve)?.into_entry("Dests")?;
    match dests.as_reference() {
        Some(r) => resolve(r).map(Resolved::Shared),
        None => Some(dests),
    }
}

/// A document's named destinations, read from its name tree once.
pub(crate) struct NamedDestIndex {
    /// The catalog's `/Dests` dictionary (PDF 1.1), read once.
    dests: Option<std::collections::HashMap<String, Object>>,
    /// Each key's value at the first occurrence the walk stops at (see
    /// [`flatten_node`]), or `None` when
    /// the tree is one whose guided walk ([`walk_name_tree`]) can answer
    /// otherwise than a full reading of it: a node reached twice, or a key
    /// outside the `/Limits` of a node above it (§7.9.6). Such a tree keeps
    /// the walk per lookup.
    names: Option<std::collections::HashMap<Vec<u8>, Object>>,
}

/// Every key of the name tree under `root` with the value the guided walk
/// returns for it, or `None` when the tree is not consistent (see
/// [`NamedDestIndex::names`]).
///
/// The tree is read in the walk's order — a node's `/Names` before its
/// `/Kids`, kids in array order — and a key keeps its first value, so the
/// value found for a key is the one the walk stops at. In a consistent tree
/// the walk's `/Limits` skip only kids that hold no occurrence of the key.
fn flatten_name_tree(
    root: &Object,
    resolve: &Load,
) -> Option<std::collections::HashMap<Vec<u8>, Object>> {
    let mut names = std::collections::HashMap::new();
    let mut seen = std::collections::HashSet::new();
    let mut limits = Vec::new();
    flatten_node(root, resolve, 0, &mut limits, &mut seen, &mut names).then_some(names)
}

/// [`flatten_name_tree`] from `node`; `false` when the tree is found not to
/// be consistent.
fn flatten_node(
    node: &Object,
    resolve: &Load,
    depth: u8,
    limits: &mut Vec<(Vec<u8>, Vec<u8>)>,
    seen: &mut std::collections::HashSet<crate::object::ObjectRef>,
    names: &mut std::collections::HashMap<Vec<u8>, Object>,
) -> bool {
    // The walk gives up below this depth: nothing under it is found.
    if depth > NAME_TREE_MAX_DEPTH {
        return true;
    }
    let Some(node) = deref_obj(node, resolve) else {
        return true;
    };
    let Some(dict) = node.as_dict() else {
        return true;
    };
    if let Some(leaf) = dict
        .get("Names")
        .and_then(|n| deref_obj(n, resolve))
        .filter(|d| d.as_array().is_some())
    {
        let arr = leaf.as_array().expect("checked array above");
        // The walk decides a key in the first leaf that holds it by the
        // key's first occurrence there: its value if that is a destination,
        // or, if not, nothing from this node, and the walk goes on to the next
        // kid of the node above. A key is kept only from an occurrence that
        // decides it; one whose first occurrence in a node that also has kids
        // is not a destination is left to the walk (the walk then skips those
        // kids, which a reading of the whole tree would not).
        let mut here: std::collections::HashSet<&[u8]> = std::collections::HashSet::new();
        let has_kids = dict.contains_key("Kids");
        let mut i = 0;
        while i + 1 < arr.len() {
            crate::work::add(crate::work::Work::NameTreeEntries, 1);
            if let Some(key) = arr[i].as_string() {
                if !limits
                    .iter()
                    .all(|(lo, hi)| lo.as_slice() <= key && key <= hi.as_slice())
                {
                    return false;
                }
                if here.insert(key) && !names.contains_key(key) {
                    if is_dest_value(&arr[i + 1], resolve) {
                        names.insert(key.to_vec(), arr[i + 1].clone());
                    } else if has_kids {
                        return false;
                    }
                }
            }
            i += 2;
        }
        if !dict.contains_key("Kids") {
            return true;
        }
    }
    if let Some(kids) = dict
        .get("Kids")
        .and_then(|k| deref_obj(k, resolve))
        .filter(|k| k.as_array().is_some())
    {
        for kid in kids.as_array().expect("checked array above") {
            if kid.as_reference().is_some_and(|r| !seen.insert(r)) {
                return false;
            }
            let Some(kid_node) = deref_obj(kid, resolve) else {
                continue;
            };
            // Malformed `/Limits` are searched anyway by the walk: no bound.
            let bound = kid_node
                .as_dict()
                .and_then(|d| d.get("Limits"))
                .and_then(|lim| deref_obj(lim, resolve))
                .and_then(|lim| match lim.as_array() {
                    Some(l) if l.len() == 2 => match (l[0].as_string(), l[1].as_string()) {
                        (Some(lo), Some(hi)) => Some((lo.to_vec(), hi.to_vec())),
                        _ => None,
                    },
                    _ => None,
                });
            let bounded = bound.is_some();
            limits.extend(bound);
            let consistent = flatten_node(&kid_node, resolve, depth + 1, limits, seen, names);
            if bounded {
                limits.pop();
            }
            if !consistent {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
#[path = "_tests/outline__tests.rs"]
mod tests;
