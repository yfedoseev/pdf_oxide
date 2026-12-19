//! Parser for PDF structure trees.
//!
//! Parses StructTreeRoot and StructElem dictionaries according to PDF spec Section 14.7.

use super::types::{StructChild, StructElem, StructObjectKind, StructTreeRoot, StructType};
use crate::document::PdfDocument;
use crate::error::Error;
use crate::object::{Object, ObjectRef};
use std::collections::{HashMap, HashSet};

use std::time::Duration;

/// An optional bound on structure-tree parsing.
///
/// A parsing library returns the *complete* tree by default, so the unbounded
/// guard (`ParseBudget::unbounded`) applies no time limit and no element cap.
/// Callers that deliberately want to bound the work — e.g. the extraction
/// reading-order strategy, which can fall back to content-stream order — build a
/// bounded guard from a wall-clock `Duration`, which also caps the element count
/// at [`MAX_STRUCT_ELEMENTS`]. On `wasm32-unknown-unknown` `std::time::Instant`
/// panics, so the time limit is a no-op there and only the element cap applies.
#[derive(Clone, Copy, Default)]
struct ParseBudget {
    #[cfg(not(target_arch = "wasm32"))]
    deadline: Option<std::time::Instant>,
    max_elements: Option<usize>,
}

impl ParseBudget {
    /// No limit — parse the entire tree (the default for a general-purpose API).
    fn unbounded() -> Self {
        Self::default()
    }

    /// Bound parsing by `budget` wall-clock time, and cap the element count at
    /// [`MAX_STRUCT_ELEMENTS`] as a companion guard against pathological trees.
    fn from_option(budget: Option<Duration>) -> Self {
        match budget {
            None => Self::unbounded(),
            Some(_budget) => Self {
                #[cfg(not(target_arch = "wasm32"))]
                deadline: Some(std::time::Instant::now() + _budget),
                max_elements: Some(MAX_STRUCT_ELEMENTS),
            },
        }
    }

    /// Whether either bound has been exceeded at the current element count.
    /// Always `false` for an unbounded guard.
    #[inline]
    fn exceeded(&self, element_count: usize) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(deadline) = self.deadline {
            if std::time::Instant::now() > deadline {
                return true;
            }
        }
        self.max_elements.is_some_and(|max| element_count > max)
    }
}

/// A timer for measuring elapsed time, WASM-safe.
#[derive(Clone, Copy)]
struct Timer {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

impl Timer {
    fn now() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                start: std::time::Instant::now(),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self {}
        }
    }

    fn elapsed_debug(&self) -> String {
        #[cfg(not(target_arch = "wasm32"))]
        {
            format!("{:?}", self.start.elapsed())
        }
        #[cfg(target_arch = "wasm32")]
        {
            "(time unavailable on wasm)".to_string()
        }
    }
}

/// Maximum number of structure elements to parse.
/// Trees larger than this cause expensive traversal (seconds for 50K+ elements).
/// 10K elements is sufficient for any normal document; larger trees indicate
/// deeply structured books where content-stream order works equally well.
const MAX_STRUCT_ELEMENTS: usize = 10_000;

/// Decode a text string (§7.9.2.2) with the crate's one decoder.
fn decode_pdf_text_string(bytes: &[u8]) -> String {
    crate::text_string::decode_text_string(bytes)
}

/// Helper function to resolve an object (handles both direct objects and references).
fn resolve_object(document: &PdfDocument, obj: &Object) -> Result<Object, Error> {
    match obj {
        Object::Reference(obj_ref) => document.load_object(*obj_ref),
        _ => Ok(obj.clone()),
    }
}

/// [`resolve_object`] without a copy of an object that is already direct:
/// a structure element's dictionary is read where it lies, in the `/K` array
/// that holds it or as loaded once, never copied to be read.
fn resolve_borrowed<'a>(
    document: &PdfDocument,
    obj: &'a Object,
) -> Result<std::borrow::Cow<'a, Object>, Error> {
    match obj {
        Object::Reference(obj_ref) => document.load_object(*obj_ref).map(std::borrow::Cow::Owned),
        _ => Ok(std::borrow::Cow::Borrowed(obj)),
    }
}

/// Build a mapping from page object IDs to page indices.
/// This allows resolving /Pg references in marked content references.
///
/// Taken from the document's own page list (`all_page_refs`), the one walk of
/// the page tree that guards against a `/Kids` entry naming an ancestor. A
/// private walk here had no such guard and recursed into a self-containing
/// `/Pages` node until the stack overflowed; it also numbered pages by its own
/// rules, so a `/Pg` index could differ from the one `get_page` uses.
fn build_page_map(document: &PdfDocument) -> HashMap<u32, u32> {
    let Ok(refs) = document.all_page_refs() else {
        return HashMap::new();
    };
    refs.iter()
        .enumerate()
        .filter_map(|(i, r)| Some((r.id, u32::try_from(i).ok()?)))
        .collect()
}

/// Parse the complete structure tree from a PDF document.
///
/// Reads the `/StructTreeRoot` from the catalog and recursively parses every
/// structure element. This is the general-purpose entry point: it applies **no**
/// time budget and **no** element cap, so it returns the whole tree however large
/// it is. Callers that need to bound the work (e.g. to keep an interactive
/// pipeline responsive and fall back to another strategy) should use
/// [`parse_structure_tree_with_budget`].
///
/// # Returns
/// * `Ok(Some(StructTreeRoot))` - the document's structure tree
/// * `Ok(None)` - the document is not tagged (no `/StructTreeRoot`)
/// * `Err(Error)` - parsing failed
pub fn parse_structure_tree(document: &PdfDocument) -> Result<Option<StructTreeRoot>, Error> {
    parse_structure_tree_inner(document, ParseBudget::unbounded(), false)
}

/// The structure tree as far as the document's own content reaches into it:
/// the elements that own its content, found through the parent tree
/// (§14.7.4.4), and their ancestors. A tree that describes no more than the
/// document, or whose parent tree cannot be followed, is read in full. Every
/// element that owns content of the document is in it, in the order of the
/// whole tree, so reading order is the whole tree's.
pub(crate) fn parse_structure_tree_of_document_content(
    document: &PdfDocument,
) -> Result<Option<StructTreeRoot>, Error> {
    parse_structure_tree_inner(document, ParseBudget::unbounded(), true)
}

/// Parse the structure tree with an optional bound on the work done.
///
/// `budget` is a wall-clock limit: `None` parses the complete tree (identical to
/// [`parse_structure_tree`]); `Some(duration)` stops once the deadline is
/// exceeded (or a companion element cap is hit) and returns `Ok(None)` so the
/// caller can fall back to another strategy. Prefer `None` unless you have a
/// concrete responsiveness requirement — a bound can drop the tree on a slow
/// machine even when the document is perfectly valid.
pub fn parse_structure_tree_with_budget(
    document: &PdfDocument,
    budget: Option<Duration>,
) -> Result<Option<StructTreeRoot>, Error> {
    parse_structure_tree_inner(document, ParseBudget::from_option(budget), false)
}

fn parse_structure_tree_inner(
    document: &PdfDocument,
    deadline: ParseBudget,
    scoped: bool,
) -> Result<Option<StructTreeRoot>, Error> {
    let parse_start = Timer::now();

    // Get catalog
    let catalog = document.catalog()?;

    // Check for StructTreeRoot in catalog dictionary
    let catalog_dict = catalog
        .as_dict()
        .ok_or_else(|| Error::InvalidPdf("Catalog is not a dictionary".into()))?;

    let struct_tree_root_ref = match catalog_dict.get("StructTreeRoot") {
        Some(obj) => obj,
        None => return Ok(None), // Not a tagged PDF
    };

    // Build page map for resolving /Pg references
    let page_map = build_page_map(document);

    // Resolve the StructTreeRoot object
    let struct_tree_root_obj = resolve_object(document, struct_tree_root_ref)?;

    // Parse StructTreeRoot dictionary — treat non-dict (e.g. Null from a
    // corrupted parse) as "no structure tree" rather than a hard error.
    let struct_tree_dict = match struct_tree_root_obj.as_dict() {
        Some(d) => d,
        None => {
            // Reported, not only logged: the document is then read in page
            // order rather than its structure order, and the caller is told
            // why (§14.7.2: /StructTreeRoot is a dictionary).
            document.push_structured_warning(crate::extractors::warnings::Warning {
                category: crate::extractors::warnings::WarningCategory::SpecViolation,
                page: None,
                message: format!(
                    "the structure tree root is {} where a dictionary is required; \
                     the document is read without its structure tree",
                    struct_tree_root_obj.type_name()
                ),
                spec_section: Some("14.7.2"),
            });
            return Ok(None);
        },
    };

    let mut struct_tree = StructTreeRoot::new();

    // Parse RoleMap (optional)
    if let Some(role_map_obj) = struct_tree_dict.get("RoleMap") {
        let role_map_obj = resolve_object(document, role_map_obj)?;
        if let Some(role_map_dict) = role_map_obj.as_dict() {
            #[expect(
                clippy::iter_over_hash_type,
                reason = "each role is inserted into a map under its own name"
            )]
            for (key, value) in role_map_dict.iter() {
                if let Some(name) = value.as_name() {
                    struct_tree.role_map.insert(key.clone(), name.to_string());
                }
            }
        }
    }

    let parse_role_map = role_map_for_parsing(document, &struct_tree.role_map).into_owned();

    // Skip ParentTree parsing — it's expensive (recursively loads/parses objects)
    // and not needed for text extraction. The forward traversal of /K children
    // provides reading order. ParentTree is only needed for reverse lookups
    // (MCID → StructElem), which are not used in the extraction pipeline.

    let class_map = ClassMap::of(document, struct_tree_dict);

    let scope = if scoped {
        content_scope(document, struct_tree_root_ref.as_reference(), struct_tree_dict)
    } else {
        None
    };
    let top = Inherited {
        below: Below {
            off_document: false,
            scope: scope.as_ref(),
        },
        ..Inherited::default()
    };

    // Parse K (children) - can be a single element or array of elements
    let mut element_count: usize = 0;
    let mut visited: HashSet<u32> = HashSet::new();
    let mut owners: HashMap<ObjectRef, ObjectRef> = HashMap::new();

    if let Some(k_obj) = struct_tree_dict.get("K") {
        let k_obj = resolve_object(document, k_obj)?;

        match k_obj {
            Object::Array(arr) => {
                // Multiple root elements
                for elem_obj in arr {
                    if deadline.exceeded(element_count) {
                        log::debug!(
                            "Structure tree parse budget exceeded, falling back to content order"
                        );
                        return Ok(None);
                    }
                    let mut inherited = top.clone();
                    if let (Some(scope), Object::Reference(r)) = (top.below.scope, &elem_obj) {
                        match scope.below(r.id) {
                            Some(below) => inherited.below.scope = below,
                            None if scope.leaves_out(document, *r, &page_map) => continue,
                            None => {},
                        }
                    }
                    // Record root element IDs before descending so that a back-reference
                    // from any descendant to this root is detectable as a cycle.
                    if let Object::Reference(obj_ref) = &elem_obj {
                        if !visited.insert(obj_ref.id) {
                            log::warn!(
                                "Cycle in structure tree: root object {} already visited, skipping",
                                obj_ref.id
                            );
                            continue;
                        }
                    }
                    if let Some(elem) = parse_struct_elem(
                        document,
                        &elem_obj,
                        &parse_role_map,
                        &class_map,
                        &page_map,
                        deadline,
                        &mut element_count,
                        &mut visited,
                        &mut owners,
                        &inherited,
                        0,
                    )? {
                        struct_tree.add_root_element(elem);
                    }
                }
            },
            _ => {
                // Single root element
                if let Some(elem) = parse_struct_elem(
                    document,
                    &k_obj,
                    &parse_role_map,
                    &class_map,
                    &page_map,
                    deadline,
                    &mut element_count,
                    &mut visited,
                    &mut owners,
                    &top,
                    0,
                )? {
                    struct_tree.add_root_element(elem);
                }
            },
        }
    }

    // A walk that did not meet every owner went another way than the
    // owners' `/P` chains: read the whole tree instead.
    if let Some(scope) = &scope {
        if !scope.walk_matches(&visited) {
            log::debug!("the structure tree's parent links do not match its /K entries");
            return parse_structure_tree_inner(document, deadline, false);
        }
    }

    log::debug!(
        "Structure tree parsed: {} elements, {} root elements in {}",
        element_count,
        struct_tree.root_elements.len(),
        parse_start.elapsed_debug()
    );

    struct_tree.stream_owners = owners;
    Ok(Some(struct_tree))
}

/// The most objects the search for the document's content-stream keys, the
/// walk of the parent tree and the climbs to the root visit together. Past it
/// the whole tree is read.
const CONTENT_SCOPE_BUDGET: usize = 200_000;

/// The structure elements that the document's own content can belong to,
/// found from that content through the parent tree (ISO 32000-1:2008
/// §14.7.4.4) rather than by reading the whole tree.
///
/// A tree often describes more than the document holds: a page kept on its
/// own from a longer document keeps the tree of every page. Each content
/// stream that holds structural content names its entry in the parent tree
/// (`/StructParents`, Table 326), and each entry lists the elements that own
/// the stream's marked-content sequences; an object that is content on its
/// own (an annotation, an XObject) names its element by `/StructParent`.
/// Every such element, and every element on its `/P` chain up to the root, is
/// read. Any other element owns no content of the document; it is left
/// unread when its own `/Pg` names a page the document does not have, and
/// read as the whole tree reads it otherwise (an empty table cell keeps its
/// place).
pub(crate) struct ContentScope {
    /// The elements on a path from the root to an owner, owners included.
    reach: HashSet<u32>,
    /// The elements that own content: below one, everything is read.
    owners: HashSet<u32>,
    /// The kids of the elements the walk left out.
    left_out_kids: std::cell::RefCell<Vec<u32>>,
}

impl ContentScope {
    /// The scope for the children of the indirect element `id`: `None` to
    /// leave it unread, `Some(None)` to read all of it, `Some(scope)` to read
    /// it with its children still in scope.
    fn below(&self, id: u32) -> Option<Option<&ContentScope>> {
        if self.owners.contains(&id) {
            Some(None)
        } else if self.reach.contains(&id) {
            Some(Some(self))
        } else {
            None
        }
    }

    /// Whether the element `r`, which owns no content of the document and is
    /// on no owner's way to the root, is left out: its own `/Pg` names a page
    /// the document does not have. Any other such element is read as the
    /// whole tree reads it: an element with no content at all (an empty
    /// table cell) still has its place.
    fn leaves_out(
        &self,
        document: &PdfDocument,
        r: ObjectRef,
        page_map: &HashMap<u32, u32>,
    ) -> bool {
        document
            .load_object(r)
            .is_ok_and(|element| self.leaves_out_resolved(document, &element, page_map))
    }

    /// [`Self::leaves_out`] for the element as loaded. An element is not
    /// left out while one of its own kids names a page of the document, or is
    /// on an owner's way to the root; the kids of an element left out are
    /// noted, so a walk that meets one elsewhere reads the whole tree.
    fn leaves_out_resolved(
        &self,
        document: &PdfDocument,
        element: &Object,
        page_map: &HashMap<u32, u32>,
    ) -> bool {
        if !names_a_left_out_page(document, element, page_map) {
            return false;
        }
        let kids = match element.as_dict().and_then(|d| d.get("K")) {
            Some(k) => match resolve_borrowed(document, k) {
                Ok(k) => k.into_owned(),
                Err(_) => return false,
            },
            None => return true,
        };
        let kids = match kids {
            Object::Array(items) => items,
            other => vec![other],
        };
        let mut noted = Vec::new();
        for kid in &kids {
            let item = match kid {
                Object::Reference(k) => {
                    if self.reach.contains(&k.id) {
                        return false;
                    }
                    noted.push(k.id);
                    match document.dictionary_entries(*k, &["Pg"]) {
                        Ok(item) => item,
                        Err(_) => return false,
                    }
                },
                other => other.clone(),
            };
            if names_a_kept_page(document, &item, page_map) {
                return false;
            }
        }
        self.left_out_kids.borrow_mut().extend(noted);
        true
    }

    /// Whether a walk that marked the objects it met read what the whole
    /// tree reads: it met every owner, and no kid of an element it left out.
    fn walk_matches(&self, visited: &HashSet<u32>) -> bool {
        self.owners.iter().all(|id| visited.contains(id))
            && !self
                .left_out_kids
                .borrow()
                .iter()
                .any(|id| visited.contains(id))
    }
}

/// Every key and value of the number tree `node` (§7.9.7), in no particular
/// order. `None` when the walk cannot finish within `budget` nodes or meets a
/// node it cannot read: an incomplete list cannot say what is left out.
fn number_tree_entries(
    document: &PdfDocument,
    node: &Object,
    budget: &mut usize,
) -> Option<Vec<(i64, Object)>> {
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    let mut stack = vec![(node.clone(), 0usize)];
    while let Some((node, depth)) = stack.pop() {
        if *budget == 0 || depth > 32 {
            return None;
        }
        *budget -= 1;
        if let Object::Reference(r) = &node {
            if !seen.insert(r.id) {
                continue;
            }
        }
        let node = resolve_borrowed(document, &node).ok()?;
        let node = node.as_dict()?;
        if let Some(nums) = node.get("Nums") {
            let nums = resolve_borrowed(document, nums).ok()?;
            let nums = nums.as_array()?;
            // Each entry held is charged, so a leaf of any length is bounded.
            *budget = budget.checked_sub(nums.len() / 2)?;
            for pair in nums.chunks(2) {
                let [k, v] = pair else { return None };
                entries.push((k.as_integer()?, v.clone()));
            }
        }
        if let Some(kids) = node.get("Kids") {
            let kids = resolve_borrowed(document, kids).ok()?;
            let kids = kids.as_array()?;
            *budget = budget.checked_sub(kids.len())?;
            for kid in kids {
                stack.push((kid.clone(), depth + 1));
            }
        }
    }
    Some(entries)
}

/// The parent-tree keys (`/StructParents`, Table 326) of the content streams
/// the document draws: its pages, the forms, patterns, soft masks and Type 3
/// glyphs their resources reach, and the appearance streams of their
/// annotations. `None` when the walk would pass `budget`.
///
/// The bound covers what the walk holds, not only what it reads: each object
/// put on the stack is charged when it is put there, an object named by
/// reference is put there once however many dictionaries name it, and a
/// dictionary reached by reference (a `/Resources` shared by many forms, an
/// `/XObject` map) is opened once.
fn content_stream_keys(document: &PdfDocument, budget: &mut usize) -> Option<HashSet<i64>> {
    /// A content stream's key (`/StructParents`), or the key of an object
    /// that is content on its own (`/StructParent`, an image or a form).
    fn key_of(dict: &HashMap<String, Object>) -> impl Iterator<Item = i64> + '_ {
        ["StructParents", "StructParent"]
            .into_iter()
            .filter_map(|k| dict.get(k).and_then(Object::as_integer))
    }
    /// The objects still to read, and every reference ever put there.
    struct Pending {
        stack: Vec<Object>,
        seen: HashSet<u32>,
    }
    impl Pending {
        /// Put `object` on the stack, charging the budget; a reference met
        /// before is not put there again. `None` once the budget is spent.
        fn push(&mut self, object: &Object, budget: &mut usize) -> Option<()> {
            if let Object::Reference(r) = object {
                if !self.seen.insert(r.id) {
                    return Some(());
                }
            }
            *budget = budget.checked_sub(1)?;
            self.stack.push(object.clone());
            #[cfg(test)]
            CONTENT_WALK_MOST_PENDING.with(|n| n.set(n.get().max(self.stack.len())));
            Some(())
        }

        /// Open `entry` (a dictionary, or a reference to one), once for a
        /// reference: `None` when it was opened before or cannot be read.
        fn open<'d>(
            &mut self,
            document: &PdfDocument,
            entry: &'d Object,
        ) -> Option<std::borrow::Cow<'d, Object>> {
            if let Object::Reference(r) = entry {
                if !self.seen.insert(r.id) {
                    return None;
                }
            }
            resolve_borrowed(document, entry).ok()
        }

        /// Put every value of the dictionary `entry` on the stack.
        fn push_values(
            &mut self,
            document: &PdfDocument,
            entry: &Object,
            budget: &mut usize,
        ) -> Option<()> {
            let Some(map) = self.open(document, entry) else {
                return Some(());
            };
            for value in map.as_dict().into_iter().flat_map(|d| d.values()) {
                self.push(value, budget)?;
            }
            Some(())
        }
    }
    let mut keys = HashSet::new();
    let mut pending = Pending {
        stack: Vec::new(),
        seen: HashSet::new(),
    };
    let pages = document.page_count().ok()?;
    for index in 0..pages {
        let page = document.page_object(index).ok()?;
        let page = page.as_dict()?;
        keys.extend(key_of(page));
        if let Some(resources) = page.get("Resources") {
            let holder: HashMap<String, Object> = [("Resources".to_string(), resources.clone())]
                .into_iter()
                .collect();
            pending.push(&Object::Dictionary(holder), budget)?;
        }
        let Some(annots) = page.get("Annots") else {
            continue;
        };
        let Some(annots) = pending.open(document, annots) else {
            continue;
        };
        for annot in annots.as_array().into_iter().flatten() {
            *budget = budget.checked_sub(1)?;
            let Some(annot) = pending.open(document, annot) else {
                continue;
            };
            // An annotation that is content on its own names its element.
            keys.extend(annot.as_dict().into_iter().flat_map(key_of));
            let Some(ap) = annot.as_dict().and_then(|a| a.get("AP")) else {
                continue;
            };
            let Some(ap) = pending.open(document, ap) else {
                continue;
            };
            for appearance in ap.as_dict().into_iter().flat_map(|d| d.values()) {
                // A stream, or a dictionary of streams by state (§12.5.5).
                match appearance {
                    Object::Dictionary(states) =>
                    {
                        #[expect(
                            clippy::iter_over_hash_type,
                            reason = "the keys found form a set, in any order"
                        )]
                        for state in states.values() {
                            pending.push(state, budget)?;
                        }
                    },
                    other => pending.push(other, budget)?,
                }
            }
        }
    }
    while let Some(object) = pending.stack.pop() {
        let Ok(object) = resolve_borrowed(document, &object) else {
            continue;
        };
        let dict = match &*object {
            Object::Stream { dict, .. } => dict,
            Object::Dictionary(dict) => dict,
            _ => continue,
        };
        keys.extend(key_of(dict));
        // A Type 3 font's glyph descriptions are content streams too.
        if let Some(procs) = dict.get("CharProcs") {
            pending.push_values(document, procs, budget)?;
        }
        // A soft mask's group (§11.6.5.2).
        if let Some(group) = dict.get("G") {
            pending.push(group, budget)?;
        }
        if let Some(mask) = dict.get("SMask") {
            pending.push(mask, budget)?;
        }
        let Some(resources) = dict.get("Resources") else {
            continue;
        };
        let Some(resources) = pending.open(document, resources) else {
            continue;
        };
        for category in ["XObject", "Pattern", "Font", "ExtGState"] {
            if let Some(entries) = resources.as_dict().and_then(|r| r.get(category)) {
                pending.push_values(document, entries, budget)?;
            }
        }
    }
    Some(keys)
}

/// The scope of the document's content in its structure tree, when the tree
/// describes content the document does not hold; `None` when it describes no
/// more than the document, or when the parent tree cannot be followed in
/// full, so the whole tree is read.
fn content_scope(
    document: &PdfDocument,
    root_ref: Option<ObjectRef>,
    root: &HashMap<String, Object>,
) -> Option<ContentScope> {
    let root_ref = root_ref?;
    let tree = root.get("ParentTree")?;
    let mut budget = CONTENT_SCOPE_BUDGET;
    // The keys the pages name, and their annotations: in most documents
    // every key of the tree.
    let mut page_keys = HashSet::new();
    for index in 0..document.page_count().ok()? {
        let page = document.page_object(index).ok()?;
        let page = page.as_dict()?;
        page_keys.extend(page.get("StructParents").and_then(Object::as_integer));
        let annots = page.get("Annots").map(|a| resolve_borrowed(document, a));
        if let Some(Ok(annots)) = annots {
            for annot in annots.as_array().into_iter().flatten() {
                budget = budget.checked_sub(1)?;
                if let Ok(annot) = resolve_borrowed(document, annot) {
                    page_keys.extend(
                        annot
                            .as_dict()
                            .and_then(|a| a.get("StructParent"))
                            .and_then(Object::as_integer),
                    );
                }
            }
        }
    }
    // Table 322: every key of the parent tree is below `/ParentTreeNextKey`.
    // When the pages hold each of those keys, the tree describes the
    // document's content and no more, and need not be walked to know it.
    if let Some(next) = root.get("ParentTreeNextKey").and_then(Object::as_integer) {
        let held_by_pages = usize::try_from(next).is_ok_and(|n| n <= page_keys.len())
            && (0..next).all(|key| page_keys.contains(&key));
        if held_by_pages {
            return None;
        }
    }
    let entries = number_tree_entries(document, tree, &mut budget)?;
    // Most trees describe the document and no more: when the pages and their
    // annotations name every key, nothing is left out, and the resources
    // need not be searched.
    if entries.iter().all(|(key, _)| page_keys.contains(key)) {
        return None;
    }
    let mut keys = content_stream_keys(document, &mut budget)?;
    keys.extend(page_keys);
    // A content stream whose key the tree does not hold has content the tree
    // can only reach by reading all of it.
    let held: HashSet<i64> = entries.iter().map(|(k, _)| *k).collect();
    if !keys.iter().all(|k| held.contains(k)) {
        return None;
    }
    // The owners of the keys the document's content names: an array of them
    // (a content stream's) or one (an object's). A key no content names is
    // content the document does not hold, and is not read.
    let mut owners: HashMap<u32, ObjectRef> = HashMap::new();
    let mut left_out = false;
    for (key, value) in &entries {
        if !keys.contains(key) {
            left_out = true;
            continue;
        }
        budget = budget.checked_sub(1)?;
        // An owner must be an indirect object (Table 323 `/P`, §14.7.4.4):
        // the parent tree's value names it by reference.
        let array = match value {
            Object::Null => continue,
            Object::Array(items) => std::borrow::Cow::Borrowed(items),
            Object::Reference(r) => match document.load_object(*r).ok()? {
                Object::Array(items) => std::borrow::Cow::Owned(items),
                Object::Null => continue,
                _ => {
                    owners.insert(r.id, *r);
                    continue;
                },
            },
            _ => return None,
        };
        for item in array.iter() {
            match item {
                Object::Reference(r) => {
                    owners.insert(r.id, *r);
                },
                Object::Null => {},
                _ => return None,
            }
        }
    }
    if !left_out {
        return None;
    }
    let mut reach: HashSet<u32> = HashSet::new();
    #[expect(
        clippy::iter_over_hash_type,
        reason = "each owner's climb adds to a set; the set is the same in any order"
    )]
    for owner in owners.values() {
        let mut at = *owner;
        let mut hops = 0;
        let mut climb: HashSet<u32> = HashSet::new();
        loop {
            // A `/P` chain that comes back to an element of its own climb
            // never reaches the root.
            if !climb.insert(at.id) {
                return None;
            }
            if !reach.insert(at.id) {
                // Met on an earlier climb, which reached the root: a climb
                // ends at the root, at an element of an earlier climb, or
                // gives up the scope.
                break;
            }
            hops += 1;
            budget = budget.checked_sub(1)?;
            if hops > MAX_STRUCT_DEPTH {
                return None;
            }
            let element = document.dictionary_entries(at, &["P"]).ok()?;
            match element.as_dict()?.get("P") {
                Some(Object::Reference(p)) if *p == root_ref => break,
                Some(Object::Reference(p)) => at = *p,
                _ => return None,
            }
        }
    }
    Some(ContentScope {
        reach,
        left_out_kids: std::cell::RefCell::new(Vec::new()),
        owners: owners.into_keys().collect(),
    })
}

/// A text entry's text: a text string as it is, or from a multi-language
/// text array `[(lang) (text) …]` (ISO 32000-1 §14.9.2.4) the text in the
/// document's `/Lang` — an exact match, else one of the same primary
/// language (`fr` for `fr-CA`), else the first text.
fn text_in_document_language(
    document: &PdfDocument,
    obj: &Object,
) -> Result<Option<String>, Error> {
    if let Some(bytes) = obj.as_string() {
        return Ok(Some(decode_pdf_text_string(bytes)));
    }
    let Some(items) = obj.as_array() else {
        return Ok(None);
    };
    let mut pairs: Vec<(String, String)> = Vec::new();
    for pair in items.chunks(2) {
        if let [lang, text] = pair {
            let lang = resolve_object(document, lang)?;
            let text = resolve_object(document, text)?;
            if let (Some(lang), Some(text)) = (lang.as_string(), text.as_string()) {
                pairs.push((
                    decode_pdf_text_string(lang).to_ascii_lowercase(),
                    decode_pdf_text_string(text),
                ));
            }
        }
    }
    let wanted = document
        .catalog()
        .ok()
        .and_then(|c| c.as_dict().and_then(|d| d.get("Lang")).cloned())
        .map(|l| resolve_object(document, &l))
        .transpose()?
        .and_then(|l| l.as_string().map(decode_pdf_text_string))
        .map(|l| l.to_ascii_lowercase());
    let primary = |tag: &str| tag.split('-').next().unwrap_or(tag).to_string();
    let chosen = wanted
        .as_deref()
        .and_then(|want| {
            pairs.iter().find(|(lang, _)| lang == want).or_else(|| {
                pairs
                    .iter()
                    .find(|(lang, _)| primary(lang) == primary(want))
            })
        })
        .or_else(|| pairs.first());
    Ok(chosen.map(|(_, text)| text.clone()))
}

/// Name-tree nodes walked below the `/IDTree` root (§7.9.6).
const ID_TREE_MAX_DEPTH: usize = 32;

/// The structure element whose `/ID` is `id`, found through the structure
/// tree root's `/IDTree` (ISO 32000-1 Table 322). A tree without an
/// `/IDTree` is searched by the elements' own `/ID` entries instead.
///
/// `Ok(None)` when the document is not tagged or no element has that ID.
pub fn structure_element_by_id(
    document: &PdfDocument,
    id: &[u8],
) -> Result<Option<StructElem>, Error> {
    let catalog = document.catalog()?;
    let Some(root_ref) = catalog.as_dict().and_then(|c| c.get("StructTreeRoot")) else {
        return Ok(None);
    };
    let root = resolve_object(document, root_ref)?;
    let Some(root_dict) = root.as_dict() else {
        return Ok(None);
    };

    let Some(id_tree) = root_dict.get("IDTree") else {
        return Ok(parse_structure_tree(document)?
            .and_then(|tree| find_by_id(&tree.root_elements, id).cloned()));
    };
    let mut visited = HashSet::new();
    let Some(target) = lookup_id_tree(document, id_tree, id, 0, &mut visited)? else {
        return Ok(None);
    };

    let mut role_map = HashMap::new();
    if let Some(map) = root_dict
        .get("RoleMap")
        .map(|m| resolve_object(document, m))
        .transpose()?
    {
        if let Some(map) = map.as_dict() {
            #[expect(
                clippy::iter_over_hash_type,
                reason = "each entry is inserted into a map; the order changes nothing"
            )]
            for (from, to) in map {
                if let Some(to) = to.as_name() {
                    role_map.insert(from.clone(), to.to_string());
                }
            }
        }
    }
    let class_map = ClassMap::of(document, root_dict);
    let page_map = build_page_map(document);
    let mut element_count = 0;
    let mut seen = HashSet::new();
    let role_map = role_map_for_parsing(document, &role_map).into_owned();
    parse_struct_elem(
        document,
        &target,
        &role_map,
        &class_map,
        &page_map,
        ParseBudget::unbounded(),
        &mut element_count,
        &mut seen,
        &mut HashMap::new(),
        &Inherited::default(),
        0,
    )
}

/// The value the `/IDTree` name tree holds for `key`: a `/Names` leaf, or the
/// `/Kids` whose `/Limits` admit it. A node met twice is not walked again.
fn lookup_id_tree(
    document: &PdfDocument,
    node: &Object,
    key: &[u8],
    depth: usize,
    visited: &mut HashSet<u32>,
) -> Result<Option<Object>, Error> {
    if depth > ID_TREE_MAX_DEPTH {
        return Ok(None);
    }
    if let Object::Reference(r) = node {
        if !visited.insert(r.id) {
            return Ok(None);
        }
    }
    let node = resolve_object(document, node)?;
    let Some(dict) = node.as_dict() else {
        return Ok(None);
    };
    if let Some(names) = dict
        .get("Names")
        .map(|n| resolve_object(document, n))
        .transpose()?
    {
        if let Some(pairs) = names.as_array() {
            for pair in pairs.chunks(2) {
                if let [name, value] = pair {
                    if name.as_string() == Some(key) {
                        return Ok(Some(value.clone()));
                    }
                }
            }
        }
    }
    if let Some(kids) = dict
        .get("Kids")
        .map(|k| resolve_object(document, k))
        .transpose()?
    {
        for kid in kids.as_array().into_iter().flatten() {
            let resolved = resolve_object(document, kid)?;
            let in_range = match resolved
                .as_dict()
                .and_then(|d| d.get("Limits"))
                .and_then(|l| l.as_array())
                .map(Vec::as_slice)
            {
                Some([lo, hi]) => match (lo.as_string(), hi.as_string()) {
                    (Some(lo), Some(hi)) => lo <= key && key <= hi,
                    _ => true,
                },
                _ => true,
            };
            if in_range {
                if let Some(found) = lookup_id_tree(document, kid, key, depth + 1, visited)? {
                    return Ok(Some(found));
                }
            }
        }
    }
    Ok(None)
}

/// The element with `/ID` `id` among `elements` and their descendants.
fn find_by_id<'a>(elements: &'a [StructElem], id: &[u8]) -> Option<&'a StructElem> {
    elements.iter().find_map(|e| {
        if e.id.as_deref() == Some(id) {
            return Some(e);
        }
        let children: Vec<&StructElem> = e
            .children
            .iter()
            .filter_map(|c| match c {
                StructChild::StructElem(child) => Some(child.as_ref()),
                _ => None,
            })
            .collect();
        children
            .into_iter()
            .find_map(|c| find_by_id(std::slice::from_ref(c), id))
    })
}

/// Structure elements read below the root. Real trees are tens of levels deep;
/// PDF/UA validation walks to the same bound.
const MAX_STRUCT_DEPTH: usize = 256;

/// Parse a structure element (StructElem) from a PDF object.
///
/// Returns `Ok(None)` if the deadline is exceeded, causing the caller to
/// abandon the tree and fall back to content-stream order.
/// The role map the element parser follows: the file's own, less its
/// entries for standard type names in a file before PDF 1.5, when an element
/// named by a standard type was not mapped (§14.8.3 NOTE 1 dates the rule
/// that it always is to PDF 1.5). Read once per tree, not per element.
fn role_map_for_parsing<'a>(
    document: &PdfDocument,
    role_map: &'a HashMap<String, String>,
) -> std::borrow::Cow<'a, HashMap<String, String>> {
    let standard_named = |k: &str| !StructType::from_str(k).follows_role_map();
    if role_map.keys().any(|k| standard_named(k)) && document.version() < (1, 5) {
        std::borrow::Cow::Owned(
            role_map
                .iter()
                .filter(|(k, _)| !standard_named(k))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        )
    } else {
        std::borrow::Cow::Borrowed(role_map)
    }
}

fn parse_struct_elem(
    document: &PdfDocument,
    obj: &Object,
    role_map: &HashMap<String, String>,
    class_map: &ClassMap<'_>,
    page_map: &HashMap<u32, u32>,
    deadline: ParseBudget,
    element_count: &mut usize,
    visited: &mut HashSet<u32>,
    owners: &mut HashMap<ObjectRef, ObjectRef>,
    inherited: &Inherited<'_>,
    depth: usize,
) -> Result<Option<StructElem>, Error> {
    // Check the (optional) budget before doing work.
    if deadline.exceeded(*element_count) {
        return Ok(None);
    }
    // One stack frame per `/K` level: `visited` stops a cycle but not a long
    // acyclic chain, so the depth is bounded here, which also bounds every
    // later recursion over the tree and the recursive drop of it.
    if depth >= MAX_STRUCT_DEPTH {
        document.push_structured_warning_once(crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::ContentSkipped,
            page: None,
            message: format!(
                "structure tree is nested deeper than {MAX_STRUCT_DEPTH} levels; the elements \
                 below that depth are not read"
            ),
            spec_section: Some("14.7.2"),
        });
        return Ok(None);
    }
    *element_count += 1;
    #[cfg(test)]
    STRUCT_ELEMS_READ.with(|n| n.set(n.get() + 1));

    let obj = resolve_borrowed(document, obj)?;

    let dict = match obj.as_dict() {
        Some(d) => d,
        None => return Ok(None), // Not a dictionary, skip
    };

    // Check /Type (should be /StructElem, but optional)
    if let Some(type_obj) = dict.get("Type") {
        if let Some(type_name) = type_obj.as_name() {
            if type_name == "OBJR" {
                // Per PDF spec §14.7.4 Table 323, an OBJR (Object Reference) dictionary
                // references a StructElem (or other PDF object) via its /Obj entry.
                // Transparently dereference it so the caller gets the real StructElem.
                if let Some(obj_ref_obj) = dict.get("Obj") {
                    if let Some(obj_ref) = obj_ref_obj.as_reference() {
                        if !visited.insert(obj_ref.id) {
                            log::debug!(
                                "OBJR: cycle detected — object {} already visited, skipping",
                                obj_ref.id
                            );
                            return Ok(None);
                        }
                        match document.load_object(obj_ref) {
                            Ok(resolved) => {
                                return parse_struct_elem(
                                    document,
                                    &resolved,
                                    role_map,
                                    class_map,
                                    page_map,
                                    deadline,
                                    element_count,
                                    visited,
                                    owners,
                                    inherited,
                                    depth,
                                );
                            },
                            Err(e) => {
                                log::warn!(
                                    "OBJR: failed to load /Obj {} {}: {}",
                                    obj_ref.id,
                                    obj_ref.gen,
                                    e
                                );
                                return Ok(None);
                            },
                        }
                    }
                }
                return Ok(None);
            }
            if type_name != "StructElem" {
                return Ok(None); // Not a StructElem
            }
        }
    }

    // Get /S (structure type) - REQUIRED
    let s_obj = match dict.get("S") {
        Some(obj) => obj,
        None => return Ok(None), // Missing /S, skip gracefully
    };
    let s_name = match s_obj.as_name() {
        Some(name) => name,
        None => return Ok(None), // /S not a name, skip
    };

    // Map types through the RoleMap, following the chain "until it either
    // finds a structure type it recognizes or returns to one it has already
    // encountered" (§14.7.3 NOTE 2). Beginning with PDF 1.5 a standard name is
    // mapped too, if the role map holds it (§14.8.3 NOTE 1; the map passed in
    // has no such entries for an earlier file): one step from the standard
    // name, then on through custom names. Preserve the original role name
    // when mapping occurs.
    let mut struct_type_str = s_name;
    let mut seen = vec![s_name];
    let mut first = true;
    loop {
        let follows = StructType::from_str(struct_type_str).follows_role_map()
            || (first && role_map.contains_key(struct_type_str));
        first = false;
        if !follows {
            break;
        }
        match role_map.get(struct_type_str) {
            Some(next) if !seen.contains(&next.as_str()) => {
                struct_type_str = next.as_str();
                seen.push(struct_type_str);
            },
            _ => break,
        }
    }
    // A chain that leaves a standard name for a custom one the map does not
    // resolve keeps the last standard type it passed: the custom name is
    // unknown to a consumer, the standard one is the file's meaning.
    if matches!(StructType::from_str(struct_type_str), StructType::Custom(_)) {
        if let Some(standard) = seen
            .iter()
            .rev()
            .find(|n| !matches!(StructType::from_str(n), StructType::Custom(_)))
        {
            struct_type_str = standard;
        }
    }
    let struct_type = StructType::from_str(struct_type_str);

    let mut struct_elem = StructElem::new(struct_type);
    if struct_type_str != s_name {
        struct_elem.source_role = Some(s_name.to_string());
    }

    // Get /Pg (page) - optional, resolve to page number. Table 323: the page
    // an element's content is on; an element without /Pg is on its nearest
    // ancestor's.
    let (page, off_document) = element_page(document, dict.get("Pg"), page_map, inherited);
    struct_elem.page = page;
    let below = Below {
        off_document,
        scope: inherited.below.scope,
    };
    // Table 323: /Lang, inherited by the element's content and children.
    struct_elem.lang = dict
        .get("Lang")
        .and_then(|l| resolve_object(document, l).ok())
        .and_then(|l| l.as_string().map(crate::text_string::decode_text_string))
        .map(std::sync::Arc::from)
        .or_else(|| inherited.lang.clone());

    // /C and /A (§14.7.5): attribute classes, named in /C and defined in the
    // root's /ClassMap, then attribute objects in /A — each an object or an
    // array of them, each possibly followed by a revision number. /A comes
    // after the classes, so its entries take precedence (§14.7.5.2). `/O`
    // names an object's owner and is not an attribute. A table's keys
    // (Table 349) are read only from objects the Table owner holds
    // (§14.7.5.1): a key of the same name under another owner means
    // something else. Read for their consumers — table spans, the PDF/UA
    // table check's `/Scope` and `/Headers` — not for reading order.
    // An attribute that cannot be read is left out; it never fails the tree.
    // Classes first, each once and no more than the bound, then /A.
    let mut class_names: Vec<String> = Vec::new();
    if let Some(c) = dict.get("C").and_then(|c| resolve_object(document, c).ok()) {
        let named: Vec<&str> = match &c {
            Object::Array(items) => items.iter().filter_map(|i| i.as_name()).collect(),
            other => other.as_name().into_iter().collect(),
        };
        for name in named {
            if class_names.len() >= MAX_ELEMENT_CLASSES {
                break;
            }
            if !class_names.iter().any(|n| n == name) {
                class_names.push(name.to_string());
            }
        }
    }
    let mut apply = |attrs: &std::collections::HashMap<String, Object>| {
        let owner = attrs.get("O").and_then(|o| o.as_name()).unwrap_or("");
        #[expect(
            clippy::iter_over_hash_type,
            reason = "each entry is copied under its own key; the order is not observable"
        )]
        for (key, value) in attrs {
            if key == "O" || (is_table_attribute(key) && owner != "Table") {
                continue;
            }
            struct_elem.attributes.insert(key.clone(), value.clone());
        }
    };
    // The classes' objects are resolved once, with the map, when an element
    // first names a class; borrowed here.
    for object in class_names
        .iter()
        .filter_map(|n| class_map.objects_of(n))
        .flatten()
    {
        if let Some(attrs) = object.as_dict() {
            apply(attrs);
        }
    }
    if let Some(a) = dict.get("A").and_then(|a| resolve_object(document, a).ok()) {
        let objects = match a {
            Object::Array(items) => items,
            other => vec![other],
        };
        for object in objects {
            if matches!(object, Object::Integer(_)) {
                continue;
            }
            let Ok(object) = resolve_object(document, &object) else {
                continue;
            };
            if let Some(attrs) = object.as_dict() {
                apply(attrs);
            }
        }
    }
    // /ID (Table 323), by which a table cell's /Headers names this element.
    if let Some(id) = dict.get("ID") {
        struct_elem.id = resolve_object(document, id)
            .ok()
            .and_then(|id| id.as_string().map(<[u8]>::to_vec));
    }

    // /Alt (alternate description, §14.9.3) and /E (expansion of an
    // abbreviation, §14.9.5). Text extraction does not read them, but
    // `StructElem` exposes both and its consumers do — the formula
    // renderer's alternate text, the PDF/UA figure check.
    let text_entry = |key: &str| -> Result<Option<String>, Error> {
        let Some(obj) = dict.get(key) else {
            return Ok(None);
        };
        let obj = resolve_object(document, obj)?;
        Ok(text_in_document_language(document, &obj)?.filter(|t| !t.is_empty()))
    };
    struct_elem.alt_text = text_entry("Alt")?;
    struct_elem.expansion = text_entry("E")?;
    struct_elem.title = text_entry("T")?;
    struct_elem.revision = match dict
        .get("R")
        .map(|r| resolve_object(document, r))
        .transpose()?
    {
        Some(Object::Integer(r)) => u32::try_from(r).unwrap_or(0),
        _ => 0,
    };

    // Get /ActualText (replacement text) - optional, per PDF spec Section 14.9.4
    // When present, this text replaces all descendant content for the element.
    if let Some(at_obj) = dict.get("ActualText") {
        let at_obj = resolve_object(document, at_obj)?;
        if let Some(text) = text_in_document_language(document, &at_obj)? {
            if !text.is_empty() {
                struct_elem.actual_text = Some(text);
            }
        }
    }

    // Parse /K (children)
    if let Some(k_obj_raw) = dict.get("K") {
        // When /K is an indirect reference that resolves to a struct elem dictionary
        // (as opposed to an array), we lose the object ID after resolve_object and
        // the Dictionary arm of parse_k_children cannot check for cycles.
        // Load it here while we still have the reference ID, insert into visited,
        // and short-circuit if it has already been visited.
        if let Object::Reference(r) = k_obj_raw {
            let k_resolved = match document.load_object(*r) {
                Ok(obj) => obj,
                Err(e) => {
                    log::warn!("Failed to load /K reference {}: {}", r.id, e);
                    return Ok(Some(struct_elem));
                },
            };
            let mut below = below;
            if let (Some(scope), Some(k)) = (below.scope, k_resolved.as_dict()) {
                if k.contains_key("S") {
                    match scope.below(r.id) {
                        Some(scope) => below.scope = scope,
                        None if scope.leaves_out_resolved(document, &k_resolved, page_map) => {
                            return Ok(Some(struct_elem))
                        },
                        None => {},
                    }
                }
            }
            if k_resolved.as_dict().is_some() {
                // /K points directly at a struct elem — guard against cycles.
                if !visited.insert(r.id) {
                    log::warn!(
                        "Cycle in structure tree: /K object {} already visited, skipping children",
                        r.id
                    );
                    return Ok(Some(struct_elem));
                }
            }
            parse_k_children(
                document,
                &k_resolved,
                &mut struct_elem,
                role_map,
                class_map,
                page_map,
                deadline,
                element_count,
                visited,
                owners,
                below,
                depth,
            )?;
        } else {
            let k_obj = resolve_borrowed(document, k_obj_raw)?;
            parse_k_children(
                document,
                &k_obj,
                &mut struct_elem,
                role_map,
                class_map,
                page_map,
                deadline,
                element_count,
                visited,
                owners,
                below,
                depth,
            )?;
        }
    }

    Ok(Some(struct_elem))
}

/// Parse the /K entry (children) of a structure element.
fn parse_k_children(
    document: &PdfDocument,
    k_obj: &Object,
    parent: &mut StructElem,
    role_map: &HashMap<String, String>,
    class_map: &ClassMap<'_>,
    page_map: &HashMap<u32, u32>,
    deadline: ParseBudget,
    element_count: &mut usize,
    visited: &mut HashSet<u32>,
    owners: &mut HashMap<ObjectRef, ObjectRef>,
    below: Below<'_>,
    depth: usize,
) -> Result<(), Error> {
    match k_obj {
        Object::Integer(_) if below.off_document => {},
        Object::Integer(mcid) => {
            // Single MCID — bare integer child references the page's
            // own content stream (ISO 32000-1:2008 §14.7.4.2 "MCR"
            // form is reserved for cross-stream refs).
            //
            // Out-of-range identifiers are dropped rather than wrapped; see
            // the note on /MCID in `parse_mcr_dict`.
            if let Some(mcid) = marked_content_id(*mcid) {
                let page = parent.page.unwrap_or(0);
                parent.add_child(StructChild::MarkedContentRef {
                    mcid,
                    page,
                    scope: crate::structure::McidScope::Page(page),
                });
            }
        },

        Object::Array(arr) => {
            // Array of children
            for child_obj in arr {
                // Check the (optional) budget before descending.
                if deadline.exceeded(*element_count) {
                    return Ok(());
                }
                let mut below = below;
                if let (Some(scope), Object::Reference(r)) = (below.scope, child_obj) {
                    match scope.below(r.id) {
                        Some(scope) => below.scope = scope,
                        None if scope.leaves_out(document, *r, page_map) => continue,
                        None => {},
                    }
                }

                // Guard against cycles before resolving: an indirect reference that has
                // already been visited would resolve to a dictionary and slip through to
                // parse_struct_elem without any ID to check. Capture the ID now, while we
                // still have the unresolved Reference, so the check happens before loading.
                if let Object::Reference(obj_ref) = child_obj {
                    if !visited.insert(obj_ref.id) {
                        log::warn!(
                            "Cycle in structure tree: object {} already visited, skipping",
                            obj_ref.id
                        );
                        continue;
                    }
                }

                let child_obj = resolve_borrowed(document, child_obj)?;

                match &*child_obj {
                    Object::Integer(_) if below.off_document => {},
                    Object::Integer(mcid) => {
                        // Bare integer MCID — page's own content stream.
                        // Out-of-range identifiers are dropped rather than
                        // wrapped; see the note on /MCID in `parse_mcr_dict`.
                        if let Some(mcid) = marked_content_id(*mcid) {
                            let page = parent.page.unwrap_or(0);
                            parent.add_child(StructChild::MarkedContentRef {
                                mcid,
                                page,
                                scope: crate::structure::McidScope::Page(page),
                            });
                        }
                    },

                    Object::Dictionary(_) => {
                        add_dict_child(
                            document,
                            &child_obj,
                            parent,
                            role_map,
                            class_map,
                            page_map,
                            deadline,
                            element_count,
                            visited,
                            owners,
                            below,
                            depth,
                        )?;
                    },

                    Object::Reference(obj_ref) => {
                        // Double-indirect reference — guard against cycles here too.
                        if !visited.insert(obj_ref.id) {
                            log::warn!(
                                "Cycle in structure tree: object {} already visited, skipping",
                                obj_ref.id
                            );
                            continue;
                        }
                        // Resolve indirect reference and try to parse as StructElem
                        match document.load_object(*obj_ref) {
                            Ok(resolved) => {
                                add_dict_child(
                                    document,
                                    &resolved,
                                    parent,
                                    role_map,
                                    class_map,
                                    page_map,
                                    deadline,
                                    element_count,
                                    visited,
                                    owners,
                                    below,
                                    depth,
                                )?;
                            },
                            Err(e) => {
                                log::warn!(
                                    "Failed to resolve ObjectRef {} {}: {}",
                                    obj_ref.id,
                                    obj_ref.gen,
                                    e
                                );
                            },
                        }
                    },

                    _ => {
                        // Unknown child type, skip
                    },
                }
            }
        },

        Object::Dictionary(_) => {
            // Single dictionary child
            add_dict_child(
                document,
                k_obj,
                parent,
                role_map,
                class_map,
                page_map,
                deadline,
                element_count,
                visited,
                owners,
                below,
                depth,
            )?;
        },

        Object::Reference(obj_ref) => {
            let mut below = below;
            if let Some(scope) = below.scope {
                match scope.below(obj_ref.id) {
                    Some(scope) => below.scope = scope,
                    None if scope.leaves_out(document, *obj_ref, page_map) => return Ok(()),
                    None => {},
                }
            }
            // Guard against cycles: skip if this object has already been visited.
            if !visited.insert(obj_ref.id) {
                log::warn!(
                    "Cycle in structure tree: object {} already visited, skipping",
                    obj_ref.id
                );
                return Ok(());
            }
            // Resolve indirect reference and try to parse as StructElem
            match document.load_object(*obj_ref) {
                Ok(resolved) => {
                    add_dict_child(
                        document,
                        &resolved,
                        parent,
                        role_map,
                        class_map,
                        page_map,
                        deadline,
                        element_count,
                        visited,
                        owners,
                        below,
                        depth,
                    )?;
                },
                Err(e) => {
                    log::warn!("Failed to resolve ObjectRef {} {}: {}", obj_ref.id, obj_ref.gen, e);
                },
            }
        },

        _ => {
            // Unknown K type
        },
    }

    Ok(())
}

/// Whether `key` is an attribute of the Table owner (ISO 32000-1:2008
/// §14.8.5.7, Table 349).
fn is_table_attribute(key: &str) -> bool {
    matches!(key, "RowSpan" | "ColSpan" | "Headers" | "Scope" | "Summary")
}

/// The most attribute objects one class stands for, and the most distinct
/// classes one element applies. Real classes hold an object or two and an
/// element names a few; the bounds keep a hostile tree from multiplying its
/// size by every element that names a class.
const MAX_CLASS_OBJECTS: usize = 64;
const MAX_ELEMENT_CLASSES: usize = 64;

#[cfg(test)]
thread_local! {
    /// How many times this thread resolved a root's `/ClassMap`.
    static CLASS_MAP_RESOLVES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many structure elements this thread has read.
    static STRUCT_ELEMS_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The most objects the content-stream walk has held at once on this
    /// thread.
    static CONTENT_WALK_MOST_PENDING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The root's `/ClassMap` (§14.7.5.2), read when an element first names a
/// class. Most trees name none, and a map the file does not hold sends its load
/// through the search of the whole file.
struct ClassMap<'a> {
    document: &'a PdfDocument,
    root: &'a std::collections::HashMap<String, Object>,
    classes: std::cell::OnceCell<HashMap<String, Vec<Object>>>,
}

impl<'a> ClassMap<'a> {
    fn of(document: &'a PdfDocument, root: &'a std::collections::HashMap<String, Object>) -> Self {
        Self {
            document,
            root,
            classes: std::cell::OnceCell::new(),
        }
    }

    /// The attribute objects of the class `name`.
    fn objects_of(&self, name: &str) -> Option<&Vec<Object>> {
        self.classes
            .get_or_init(|| class_map_of(self.document, self.root))
            .get(name)
    }
}

/// The root's `/ClassMap` (§14.7.5.2): each class name with its attribute
/// objects, resolved once for the tree. An entry that cannot be read is
/// left out.
fn class_map_of(
    document: &PdfDocument,
    root: &std::collections::HashMap<String, Object>,
) -> HashMap<String, Vec<Object>> {
    #[cfg(test)]
    CLASS_MAP_RESOLVES.with(|n| n.set(n.get() + 1));
    let Some(map) = root
        .get("ClassMap")
        .and_then(|m| resolve_object(document, m).ok())
    else {
        return HashMap::new();
    };
    let Some(map) = map.as_dict() else {
        return HashMap::new();
    };
    map.iter()
        .filter_map(|(name, class)| {
            let objects = match resolve_object(document, class).ok()? {
                Object::Array(items) => items
                    .iter()
                    .filter(|o| !matches!(o, Object::Integer(_)))
                    .take(MAX_CLASS_OBJECTS)
                    .filter_map(|o| resolve_object(document, o).ok())
                    .collect(),
                other => vec![other],
            };
            Some((name.clone(), objects))
        })
        .collect()
}

/// What a structure element passes to its children (Table 323): the page
/// its content is on and its language, for children that name neither.
#[derive(Clone, Default)]
struct Inherited<'s> {
    page: Option<u32>,
    /// Shared, not copied: every descendant holds the same string.
    lang: Option<std::sync::Arc<str>>,
    below: Below<'s>,
}

/// What an element passes to the content items and elements below it, beside
/// its page and language.
#[derive(Clone, Copy, Default)]
struct Below<'s> {
    /// The element's `/Pg` (or the nearest ancestor's) names a page object
    /// that is not one of the document's pages: its content is on no page
    /// here.
    off_document: bool,
    /// The part of the tree still to read, `None` for all of it.
    scope: Option<&'s ContentScope>,
}

/// What a `/Pg` entry (Tables 323, 324, 325) names.
#[derive(Debug, PartialEq)]
enum PageTarget {
    /// One of the document's pages.
    Page(u32),
    /// A page dictionary (Table 30, `/Type /Page`) the page tree does not
    /// hold, or an object the file no longer holds (null, §7.3.10): a page
    /// left out of the document, as when a page is kept from a longer
    /// document with the tree of every page and the other pages' objects are
    /// emptied.
    LeftOut,
    /// No page: an object that is not a page dictionary, or one that cannot
    /// be told from a page because the document's pages cannot be listed.
    Unknown,
}

/// What the `/Pg` reference `pg` names. An object that is not a page at all
/// is reported, once for the document: the element's content is then read
/// on its parent's page, as if `/Pg` were absent.
fn page_target(document: &PdfDocument, pg: ObjectRef, page_map: &HashMap<u32, u32>) -> PageTarget {
    if let Some(&page) = page_map.get(&pg.id) {
        return PageTarget::Page(page);
    }
    if page_map.is_empty() {
        return PageTarget::Unknown;
    }
    let target = document.dictionary_entries(pg, &["Type"]);
    let left_out = match &target {
        Ok(Object::Null) | Err(_) => true,
        Ok(object) => {
            object
                .as_dict()
                .and_then(|d| d.get("Type"))
                .and_then(Object::as_name)
                == Some("Page")
        },
    };
    if left_out {
        return PageTarget::LeftOut;
    }
    document.push_structured_warning_once(crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::SpecViolation,
        page: None,
        message: "a structure element's /Pg names an object that is not a page; its content \
                  is read on its parent's page"
            .to_string(),
        spec_section: Some("14.7.2"),
    });
    PageTarget::Unknown
}

/// An element's page (Table 323 `/Pg`) and whether it is a page the document
/// does not have. Without `/Pg`, or with one that names no page object, the
/// element is on its parent's page. A `/Pg` that names a page dictionary the
/// page tree does not hold is a page left out of the document.
fn element_page(
    document: &PdfDocument,
    pg: Option<&Object>,
    page_map: &HashMap<u32, u32>,
    inherited: &Inherited<'_>,
) -> (Option<u32>, bool) {
    let parents = (inherited.page, inherited.below.off_document);
    match pg {
        Some(Object::Reference(pg)) => match page_target(document, *pg, page_map) {
            PageTarget::Page(page) => (Some(page), false),
            PageTarget::LeftOut => (None, true),
            PageTarget::Unknown => parents,
        },
        _ => parents,
    }
}

/// Whether `obj` is a structure element whose own `/Pg` (Table 323) names a
/// page left out of the document.
fn names_a_left_out_page(
    document: &PdfDocument,
    obj: &Object,
    page_map: &HashMap<u32, u32>,
) -> bool {
    let Some(dict) = obj.as_dict() else {
        return false;
    };
    dict.contains_key("S")
        && matches!(dict.get("Pg"), Some(Object::Reference(pg))
            if page_target(document, *pg, page_map) == PageTarget::LeftOut)
}

/// Whether the content item `obj` (an element, a marked-content reference or
/// an object reference) names one of the document's pages as its own `/Pg`.
fn names_a_kept_page(document: &PdfDocument, obj: &Object, page_map: &HashMap<u32, u32>) -> bool {
    matches!(obj.as_dict().and_then(|d| d.get("Pg")), Some(Object::Reference(pg))
        if matches!(page_target(document, *pg, page_map), PageTarget::Page(_)))
}

/// Whether the marked-content reference `obj` (Table 324) is content of a
/// page the document does not have: its own `/Pg`, or else its element's,
/// names one. A sequence in another stream (`/Stm`) keeps its place: the
/// stream may be drawn on a page of the document.
fn marked_content_on_no_page(
    document: &PdfDocument,
    obj: &Object,
    page_map: &HashMap<u32, u32>,
    element_off_document: bool,
) -> bool {
    let Some(dict) = obj.as_dict() else {
        return false;
    };
    if dict.contains_key("Stm") {
        return false;
    }
    match dict.get("Pg") {
        Some(Object::Reference(pg)) => match page_target(document, *pg, page_map) {
            PageTarget::Page(_) => false,
            PageTarget::LeftOut => true,
            PageTarget::Unknown => element_off_document,
        },
        _ => element_off_document,
    }
}

/// Add the dictionary child `obj` of `parent`: a structure element, an
/// object reference to something other than a structure element (an
/// annotation, an XObject — kept as [`StructChild::ObjectReference`], Table 325),
/// or a marked-content reference.
#[allow(clippy::too_many_arguments)]
fn add_dict_child(
    document: &PdfDocument,
    obj: &Object,
    parent: &mut StructElem,
    role_map: &HashMap<String, String>,
    class_map: &ClassMap<'_>,
    page_map: &HashMap<u32, u32>,
    deadline: ParseBudget,
    element_count: &mut usize,
    visited: &mut HashSet<u32>,
    owners: &mut HashMap<ObjectRef, ObjectRef>,
    below: Below<'_>,
    depth: usize,
) -> Result<(), Error> {
    let inherited = Inherited {
        page: parent.page,
        lang: parent.lang.clone(),
        below,
    };
    if let Some(child_elem) = parse_struct_elem(
        document,
        obj,
        role_map,
        class_map,
        page_map,
        deadline,
        element_count,
        visited,
        owners,
        &inherited,
        depth + 1,
    )? {
        parent.add_child(StructChild::StructElem(Box::new(child_elem)));
        return Ok(());
    }
    if let Some(target) = objr_target_other_than_struct_elem(document, obj) {
        let own_page = obj.as_dict().and_then(|d| d.get("Pg"));
        let page = match own_page {
            Some(Object::Reference(pg)) => page_map.get(&pg.id).copied(),
            _ => None,
        }
        .or(parent.page)
        .or_else(|| {
            // Under an element of a left-out page, an object reference with
            // no `/Pg` of its own is on the page its annotation is on
            // (Table 168 `/P`), when that page is the document's.
            if own_page.is_some() || !below.off_document {
                return None;
            }
            match document.dictionary_entry(&Object::Reference(target), "P") {
                Some(Object::Reference(p)) => page_map.get(&p.id).copied(),
                _ => None,
            }
        });
        // An object number the stand-in id cannot carry is not a valid one
        // (§7.3.10 bounds it well below 2^31); such a target is not placed.
        let kind = if target.id > 0x7FFF_FFFF {
            StructObjectKind::Other
        } else {
            object_reference_kind(document, target)
        };
        parent.add_child(StructChild::ObjectReference {
            obj: target,
            page,
            kind,
        });
        return Ok(());
    }
    if marked_content_on_no_page(document, obj, page_map, below.off_document) {
        return Ok(());
    }
    if let Some(mcr) = parse_marked_content_ref(document, obj, page_map, owners, parent.page)? {
        parent.add_child(mcr);
    }
    Ok(())
}

/// A marked-content id as a file states it, when it is one a content stream can
/// number: a non-negative integer below 2^31. The upper half of the range
/// belongs to the stand-in ids of annotations placed by an object reference
/// (see `object_reference_mcid`), so a content id there would share a key with
/// an annotation.
fn marked_content_id(value: i64) -> Option<u32> {
    i32::try_from(value)
        .ok()
        .and_then(|m| u32::try_from(m).ok())
}

/// What the object an OBJR names is: its annotation subtype or XObject
/// subtype (ISO 32000-1:2008 §12.5.2, §8.8).
fn object_reference_kind(document: &PdfDocument, target: ObjectRef) -> StructObjectKind {
    let Ok(obj) = document.load_object(target) else {
        return StructObjectKind::Other;
    };
    let Some(dict) = obj.as_dict() else {
        return StructObjectKind::Other;
    };
    let subtype = dict.get("Subtype").and_then(Object::as_name);
    let is_annot =
        dict.get("Type").and_then(Object::as_name) == Some("Annot") || dict.contains_key("Rect");
    match subtype {
        Some(st) if st.eq_ignore_ascii_case("widget") => StructObjectKind::Widget,
        Some(st) if st.eq_ignore_ascii_case("link") => StructObjectKind::Link,
        Some("Form") => StructObjectKind::FormXObject,
        Some("Image") => StructObjectKind::ImageXObject,
        Some(_) if is_annot => StructObjectKind::Annotation,
        _ => StructObjectKind::Other,
    }
}

/// The `/Obj` of an object reference dictionary (`/Type /OBJR`, Table 325)
/// when it names something other than a structure element.
fn objr_target_other_than_struct_elem(document: &PdfDocument, obj: &Object) -> Option<ObjectRef> {
    let dict = obj.as_dict()?;
    if dict.get("Type").and_then(Object::as_name) != Some("OBJR") {
        return None;
    }
    let target = dict.get("Obj")?.as_reference()?;
    let resolved = document.load_object(target).ok()?;
    let is_struct_elem = resolved.as_dict().is_some_and(|d| {
        d.get("S").is_some() && d.get("Type").and_then(Object::as_name) != Some("Annot")
    });
    (!is_struct_elem).then_some(target)
}

/// Parse a marked content reference dictionary.
///
/// According to ISO 32000-1:2008 §14.7.4.2, a marked content reference
/// (MCR) dictionary has:
/// - `/Type /MCR` (optional but, when present, fixes the dict's identity)
/// - `/Pg` — page reference (optional; inherits enclosing StructElem
///   `/Pg` when absent)
/// - `/MCID` — required marked-content identifier
/// - `/Stm` — optional reference to the content stream that holds the
///   MCID. When absent, the MCID lives in the page's own content
///   stream. When present, the stream's dictionary determines the
///   scope:
///     - `/Subtype /Form` → Form XObject scope
///     - `/PatternType 1` → Tiling Pattern scope
///     - anything else → falls back to Page scope with a debug log,
///       since we can't classify the stream.
fn parse_marked_content_ref(
    document: &PdfDocument,
    obj: &Object,
    page_map: &HashMap<u32, u32>,
    owners: &mut HashMap<ObjectRef, ObjectRef>,
    element_page: Option<u32>,
) -> Result<Option<StructChild>, Error> {
    let dict = match obj.as_dict() {
        Some(d) => d,
        None => return Ok(None),
    };

    // Check for /Type /MCR
    if let Some(type_obj) = dict.get("Type") {
        if let Some(type_name) = type_obj.as_name() {
            if type_name != "MCR" {
                return Ok(None);
            }
        }
    }

    // Get /MCID.
    //
    // Table 324 (`docs/spec/pdf.md`:35912) types this "integer", and a PDF
    // integer is signed and not bounded to 32 bits, so a file may carry an
    // /MCID that no `u32` can hold. `as u32` WRAPS such a value onto a
    // different, valid identifier — 2^32 becomes 0, -1 becomes 4294967295 —
    // and the content is then attributed to whichever real marked-content
    // sequence it collided with. Silent misattribution is worse than no
    // association: a real MCID 0 exists on almost every tagged page.
    //
    // Reject instead. An identifier outside the range cannot match any
    // sequence actually present in the content stream, so there is nothing
    // correct to associate it with.
    let mcid = match dict
        .get("MCID")
        .and_then(|obj| obj.as_integer())
        .and_then(marked_content_id)
    {
        Some(mcid) => mcid,
        None => return Ok(None), // Missing or out-of-range /MCID, skip gracefully
    };

    // Get /Pg (page reference) and resolve to page number.
    let page = dict
        .get("Pg")
        .and_then(|pg_obj| {
            if let Object::Reference(pg_ref) = pg_obj {
                page_map.get(&pg_ref.id).copied()
            } else {
                None
            }
        })
        // Table 324: an MCR without /Pg is on the page of the structure
        // element that holds it (which may itself inherit it).
        .or(element_page)
        .unwrap_or(0);

    // Resolve /Stm to determine the MCID's content-stream scope.
    let scope = resolve_mcr_scope(document, dict, page);
    // Table 324: /StmOwn names the object owning the /Stm stream, such as
    // the annotation an appearance stream belongs to.
    if let (Some(Object::Reference(stm)), Some(Object::Reference(owner))) =
        (dict.get("Stm"), dict.get("StmOwn"))
    {
        owners.insert(*stm, *owner);
    }

    Ok(Some(StructChild::MarkedContentRef { mcid, page, scope }))
}

/// Determine the `McidScope` for a marked-content reference dict.
///
/// When `/Stm` is absent the MCID belongs to the enclosing page's
/// content stream; the scope is `Page(page)`. When `/Stm` is present
/// the referenced stream's dictionary classifies the scope: Form
/// XObjects produce `Form(ref)`, Tiling Patterns produce
/// `Pattern(ref)`. An unclassifiable `/Stm` (unresolved, missing
/// subtype, or unrecognised type) falls back to `Page(page)` with a
/// debug log so the assembler still has *some* lookup key — at worst
/// the lookup misses and the raw glyphs flow through unchanged, which
/// is strictly safer than a collision.
fn resolve_mcr_scope(
    document: &PdfDocument,
    mcr_dict: &HashMap<String, Object>,
    page: u32,
) -> crate::structure::McidScope {
    use crate::structure::McidScope;

    let stm = match mcr_dict.get("Stm") {
        Some(s) => s,
        None => return McidScope::Page(page),
    };

    let stm_ref = match stm {
        Object::Reference(r) => *r,
        _ => {
            log::debug!("MCR /Stm is not an indirect reference; defaulting to page scope");
            return McidScope::Page(page);
        },
    };

    let stm_obj = match document.load_object(stm_ref) {
        Ok(o) => o,
        Err(e) => {
            log::debug!(
                "MCR /Stm {} {} could not be resolved ({}); defaulting to page scope",
                stm_ref.id,
                stm_ref.gen,
                e
            );
            return McidScope::Page(page);
        },
    };

    // For both streams and dictionaries, locate the dict-half.
    let stream_dict: &HashMap<String, Object> = match &stm_obj {
        Object::Stream { dict, .. } => dict,
        Object::Dictionary(d) => d,
        _ => {
            log::debug!(
                "MCR /Stm {} {} resolves to non-stream/non-dict; defaulting to page scope",
                stm_ref.id,
                stm_ref.gen
            );
            return McidScope::Page(page);
        },
    };

    // Form XObject: /Type /XObject /Subtype /Form (or /Subtype /Form
    // alone — producers sometimes omit /Type because it is optional on
    // an XObject stream per §8.8).
    if let Some(subtype) = stream_dict.get("Subtype").and_then(|o| o.as_name()) {
        if subtype == "Form" {
            return McidScope::Form(stm_ref);
        }
    }

    // Tiling Pattern: /PatternType 1 (per §8.7.3.3). Shading patterns
    // (PatternType 2) do not have a content stream of their own and
    // cannot host MCIDs.
    if let Some(pt) = stream_dict.get("PatternType").and_then(|o| o.as_integer()) {
        if pt == 1 {
            return McidScope::Pattern(stm_ref);
        }
    }

    log::debug!(
        "MCR /Stm {} {} has unknown subtype/pattern type; defaulting to page scope",
        stm_ref.id,
        stm_ref.gen
    );
    McidScope::Page(page)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest document that opens; these tests exercise `/K` parsing and
    /// never read the page tree, so the receiver only has to exist.
    fn minimal_pdf() -> Vec<u8> {
        let mut out = b"%PDF-1.7\n".to_vec();
        let objs: [&[u8]; 3] = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>",
        ];
        let mut offs = Vec::new();
        for (i, body) in objs.iter().enumerate() {
            offs.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            out.extend_from_slice(body);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
        out.extend_from_slice(b"0000000000 65535 f \n");
        for off in &offs {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
                objs.len() + 1,
                xref
            )
            .as_bytes(),
        );
        out
    }

    #[test]
    fn parse_budget_unbounded_never_exceeds() {
        // The default (general-purpose) guard imposes no cap: a huge element
        // count must not trip it, so `parse_structure_tree` returns the whole tree.
        let guard = ParseBudget::unbounded();
        assert!(!guard.exceeded(0));
        assert!(!guard.exceeded(MAX_STRUCT_ELEMENTS + 1));
        assert!(!guard.exceeded(usize::MAX));
        // `None` budget is the unbounded guard.
        assert!(!ParseBudget::from_option(None).exceeded(usize::MAX));
    }

    #[test]
    fn parse_budget_bounded_caps_element_count() {
        // A bounded guard (Some(duration)) still applies the companion element
        // cap, deterministically, independent of wall-clock timing.
        let guard = ParseBudget::from_option(Some(Duration::from_secs(3600)));
        assert!(!guard.exceeded(MAX_STRUCT_ELEMENTS));
        assert!(guard.exceeded(MAX_STRUCT_ELEMENTS + 1));
    }

    /// Table 324: an MCR without /Pg is on the page of the element that holds
    /// it, not the first page; with /Pg of its own, that page.
    #[test]
    fn test_mcr_without_pg_takes_its_elements_page() {
        let doc = PdfDocument::from_bytes(minimal_pdf()).expect("open");
        let page_map = HashMap::new();
        let mut d = HashMap::new();
        d.insert("Type".to_string(), Object::Name("MCR".to_string()));
        d.insert("MCID".to_string(), Object::Integer(4));
        let obj = Object::Dictionary(d);
        let mcr = parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), Some(3))
            .unwrap()
            .expect("an MCR");
        assert!(
            matches!(
                mcr,
                StructChild::MarkedContentRef {
                    mcid: 4,
                    page: 3,
                    ..
                }
            ),
            "{mcr:?}"
        );
    }

    /// A tree whose elements name no class has no use for the root's class
    /// map, and a map that cannot be found sends a load through the search of
    /// the whole file.
    #[test]
    fn test_a_tree_whose_elements_name_no_class_leaves_the_class_map_unread() {
        let objects: &[&str] = &[
            "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 5 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>",
            "<< /Length 0 >>\nstream\n\nendstream",
            "<< /Type /StructTreeRoot /ClassMap 99 0 R /K [6 0 R] >>",
            "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 0 >>",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
        );
        for at in &offsets {
            pdf.extend_from_slice(format!("{at:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        CLASS_MAP_RESOLVES.with(|n| n.set(0));
        let tree = doc.structure_tree().expect("tree").expect("a tree");
        assert_eq!(tree.root_elements.len(), 1);
        assert_eq!(CLASS_MAP_RESOLVES.with(std::cell::Cell::get), 0);
    }

    /// The objects of a document, numbered from 1, as a file.
    fn pdf_of(objects: &[String]) -> Vec<u8> {
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
        );
        for at in &offsets {
            pdf.extend_from_slice(format!("{at:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        pdf
    }

    /// A page kept on its own from a longer tagged document: its tree and
    /// parent tree still describe the `missing` pages before it, whose page
    /// objects are no longer in the page tree. Each missing page has three
    /// elements holding MCIDs 0, 1 and 2. The page itself draws three runs
    /// top to bottom with MCIDs 0, 1 and 2, and its tree orders them 2, 0, 1.
    fn page_kept_from_a_longer_document(missing: usize) -> Vec<u8> {
        Shape {
            missing,
            ..Shape::default()
        }
        .pdf()
    }

    /// The variations of [`page_kept_from_a_longer_document`].
    struct Shape {
        missing: usize,
        /// The page's elements are kids of the first left-out page's first
        /// element, while their `/P` still names the document element.
        misfiled: bool,
        /// The type of the page's first element (MCID 2).
        first_role: &'static str,
        /// The first left-out page has a link annotation, which a `Link`
        /// element owns through the parent tree's next key; the kept page
        /// has an empty `Div` element, which owns nothing.
        link: bool,
        /// The link annotation is on the kept page (its `/P`), though the
        /// `Link` element names a left-out page.
        link_on_kept_page: bool,
        /// The first left-out page's first element has a kid on the kept
        /// page (MCID 3) that the parent tree does not list.
        unlisted_kid: bool,
        /// The page's element with MCID 0 names the font as its `/Pg`.
        stale_kid_page: bool,
        /// The document element names the font as its `/Pg`.
        stale_document_page: bool,
        /// The page's element with MCID 1 is listed by the parent tree but
        /// is no element's kid.
        orphan: bool,
        /// The left-out pages' objects are emptied to null, as a tool that
        /// keeps one page of a document may leave them.
        null_pages: bool,
    }

    impl Default for Shape {
        fn default() -> Self {
            Self {
                missing: 0,
                misfiled: false,
                first_role: "P",
                link: false,
                link_on_kept_page: false,
                unlisted_kid: false,
                stale_document_page: false,
                stale_kid_page: false,
                orphan: false,
                null_pages: false,
            }
        }
    }

    impl Shape {
        fn pdf(&self) -> Vec<u8> {
            // 1 catalog, 2 pages, 3 page, 4 content, 5 root, 6 font,
            // 7 document element, 8 parent tree, 9-11 the page's elements,
            // then per missing page: its page object and three elements,
            // then the link's three objects, then the unlisted kid.
            let missing = self.missing;
            let key = missing;
            let first_missing = 12;
            let missing_obj = |i: usize, k: usize| first_missing + i * 4 + k;
            let link_obj = first_missing + missing * 4;
            let unlisted_obj = link_obj + if self.link { 3 } else { 0 };
            let mut doc_kids: Vec<String> = Vec::new();
            let mut nums = String::new();
            for i in 0..missing {
                let owners: Vec<String> = (1..=3)
                    .map(|k| format!("{} 0 R", missing_obj(i, k)))
                    .collect();
                doc_kids.extend(owners.iter().cloned());
                nums.push_str(&format!("{i} [{}] ", owners.join(" ")));
            }
            if !self.misfiled {
                doc_kids.extend(["9 0 R", "10 0 R"].map(String::from));
                if !self.orphan {
                    doc_kids.push("11 0 R".into());
                }
            }
            // The page's MCIDs 0, 1, 2 belong to objects 10, 11, 9.
            nums.push_str(&format!("{key} [10 0 R 11 0 R 9 0 R]"));
            if self.link {
                doc_kids.insert(0, format!("{link_obj} 0 R"));
                doc_kids.push(format!("{} 0 R", link_obj + 2));
                nums.push_str(&format!(" {} {link_obj} 0 R", key + 1));
            }
            let next_key = if self.link { key + 2 } else { key + 1 };
            let content = "BT /F1 12 Tf \
                 /P << /MCID 0 >> BDC 1 0 0 1 40 250 Tm (Alpha) Tj EMC \
                 /P << /MCID 1 >> BDC 1 0 0 1 40 200 Tm (Beta) Tj EMC \
                 /P << /MCID 2 >> BDC 1 0 0 1 40 150 Tm (Gamma) Tj EMC ET";
            let document_page = if self.stale_document_page {
                "/Pg 6 0 R "
            } else {
                ""
            };
            let kid_page = if self.stale_kid_page { 6 } else { 3 };
            let first_role = self.first_role;
            let mut objects: Vec<String> = vec![
                "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> \
                 /StructTreeRoot 5 0 R >>"
                    .into(),
                "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
                     /Resources << /Font << /F1 6 0 R >> >> /StructParents {key} >>"
                ),
                format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
                format!(
                    "<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 8 0 R \
                     /ParentTreeNextKey {next_key} >>"
                ),
                "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into(),
                format!(
                    "<< /Type /StructElem /S /Document /P 5 0 R {document_page}/K [{}] >>",
                    doc_kids.join(" ")
                ),
                format!("<< /Nums [{nums}] >>"),
                format!("<< /Type /StructElem /S /{first_role} /P 7 0 R /Pg 3 0 R /K 2 >>"),
                format!("<< /Type /StructElem /S /P /P 7 0 R /Pg {kid_page} 0 R /K 0 >>"),
                "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 1 >>".into(),
            ];
            for i in 0..missing {
                objects.push(if self.null_pages {
                    "null".into()
                } else {
                    "<< /Type /Page /MediaBox [0 0 300 300] >>".into()
                });
                for mcid in 0..3 {
                    let first = i == 0 && mcid == 0;
                    let kids = if self.misfiled && first {
                        "[0 9 0 R 10 0 R 11 0 R]".to_string()
                    } else if self.unlisted_kid && first {
                        format!("[0 {unlisted_obj} 0 R]")
                    } else {
                        mcid.to_string()
                    };
                    objects.push(format!(
                        "<< /Type /StructElem /S /P /P 7 0 R /Pg {} 0 R /K {kids} >>",
                        missing_obj(i, 0)
                    ));
                }
            }
            if self.link {
                let annot_page = if self.link_on_kept_page {
                    3
                } else {
                    first_missing
                };
                objects.push(format!(
                    "<< /Type /StructElem /S /Link /P 7 0 R /Pg {first_missing} 0 R \
                     /K << /Type /OBJR /Obj {} 0 R >> >>",
                    link_obj + 1
                ));
                objects.push(format!(
                    "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /P {annot_page} 0 R \
                     /StructParent {} >>",
                    key + 1
                ));
                objects.push("<< /Type /StructElem /S /Div /P 7 0 R /Pg 3 0 R >>".into());
            }
            if self.unlisted_kid {
                objects.push(format!(
                    "<< /Type /StructElem /S /Span /P {} 0 R /Pg 3 0 R /K 3 >>",
                    missing_obj(0, 1)
                ));
            }
            pdf_of(&objects)
        }
    }

    /// Every marked-content reference of the tree, depth first: its MCID and
    /// the page it is on.
    fn marked_content_in_tree_order(tree: &StructTreeRoot) -> Vec<(u32, u32)> {
        fn walk(elem: &StructElem, out: &mut Vec<(u32, u32)>) {
            for child in &elem.children {
                match child {
                    StructChild::StructElem(e) => walk(e, out),
                    StructChild::MarkedContentRef { mcid, page, .. } => out.push((*mcid, *page)),
                    _ => {},
                }
            }
        }
        let mut out = Vec::new();
        for root in &tree.root_elements {
            walk(root, &mut out);
        }
        out
    }

    /// Table 323: `/Pg` is the page an element's content is on. An element
    /// whose `/Pg` names a page object that is not one of the document's
    /// pages has its content on no page of this document, not on the first.
    #[test]
    fn test_content_of_an_element_whose_page_is_not_in_the_document_is_on_no_page() {
        let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(2)).expect("open");
        let tree = doc.structure_tree().expect("tree").expect("a tree");
        assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
    }

    /// The tree read for reading order is reached from the document's own
    /// content through the parent tree (§14.7.4.4): the elements that hold
    /// content of pages the document does not have are not read at all.
    #[test]
    fn test_reading_order_tree_reads_only_elements_reached_from_the_documents_content() {
        let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(40)).expect("open");
        STRUCT_ELEMS_READ.with(|n| n.set(0));
        let tree = doc.struct_tree_trustworthy().expect("a tree");
        // The document element and the page's three elements.
        assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 4);
        assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
    }

    /// A tree whose `/K` entries reach the page's elements by another way
    /// than their `/P` chains reads them where `/K` puts them: a left-out
    /// page's element whose kids are on an owner's way is read.
    #[test]
    fn test_reading_order_tree_whose_kids_disagree_with_their_parent_links_reads_them() {
        let pdf = Shape {
            missing: 3,
            misfiled: true,
            ..Shape::default()
        }
        .pdf();
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        STRUCT_ELEMS_READ.with(|n| n.set(0));
        let tree = doc.struct_tree_trustworthy().expect("a tree");
        // The document element, the left-out element holding the page's
        // elements, and those three.
        assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 5);
        let whole = doc.structure_tree().expect("tree").expect("a tree");
        assert_eq!(marked_content_in_tree_order(&tree), marked_content_in_tree_order(&whole));
        assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
    }

    /// A tree whose parent tree lists an owner no `/K` entry reaches is read
    /// in full: the walk that did not meet it gives the whole tree's read.
    #[test]
    fn test_reading_order_tree_with_an_owner_no_kid_reaches_is_read_in_full() {
        let pdf = Shape {
            missing: 3,
            orphan: true,
            ..Shape::default()
        }
        .pdf();
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        STRUCT_ELEMS_READ.with(|n| n.set(0));
        let tree = doc.struct_tree_trustworthy().expect("a tree");
        // The scoped walk (the document element and two of the page's
        // elements), then the whole tree (also the left-out pages' nine).
        assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 3 + (3 + 9));
        let whole = doc.structure_tree().expect("tree").expect("a tree");
        assert_eq!(marked_content_in_tree_order(&tree), marked_content_in_tree_order(&whole));
    }

    /// A tree that describes no more than the document is read as it always
    /// was: every element once.
    #[test]
    fn test_reading_order_tree_of_a_document_with_all_its_pages_reads_every_element_once() {
        let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(0)).expect("open");
        STRUCT_ELEMS_READ.with(|n| n.set(0));
        let tree = doc.struct_tree_trustworthy().expect("a tree");
        assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 4);
        assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
    }

    /// A page whose `forms` forms all share one `/Resources` dictionary, whose
    /// `/XObject` map names `names` objects the file does not hold.
    fn forms_sharing_one_wide_resource_dictionary(forms: usize, names: usize) -> Vec<u8> {
        // 1 catalog, 2 pages, 3 page, 4 page XObject map, 5 shared resources,
        // 6 shared XObject map, then the forms.
        let form_names: Vec<String> = (0..forms).map(|i| format!("/F{i} {} 0 R", 7 + i)).collect();
        let shared: Vec<String> = (0..names)
            .map(|i| format!("/X{i} {} 0 R", 7 + forms + i))
            .collect();
        let mut objects: Vec<String> = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
             /Resources << /XObject 4 0 R >> >>"
                .into(),
            format!("<< {} >>", form_names.join(" ")),
            "<< /XObject 6 0 R >>".into(),
            format!("<< {} >>", shared.join(" ")),
        ];
        for i in 0..forms {
            objects.push(format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /StructParents {i} \
                 /Resources 5 0 R /Length 0 >>\nstream\n\nendstream"
            ));
        }
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
        );
        for at in &offsets {
            pdf.extend_from_slice(format!("{at:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        pdf
    }

    /// The walk for the content streams' keys is bounded by what it holds: a
    /// resource dictionary shared by many forms is opened once, and every
    /// object it puts aside is charged to the budget, so the walk either
    /// finishes or gives up without holding more than the budget allows.
    #[test]
    fn test_content_stream_walk_holds_no_more_than_its_budget() {
        let doc = PdfDocument::from_bytes(forms_sharing_one_wide_resource_dictionary(200, 3000))
            .expect("open");
        CONTENT_WALK_MOST_PENDING.with(|n| n.set(0));
        let mut budget = CONTENT_SCOPE_BUDGET;
        let keys = content_stream_keys(&doc, &mut budget).expect("the walk finishes");
        assert_eq!(keys.len(), 200, "every form's key is found");
        // The page holder, 200 forms and the shared map's 3000 names, once.
        assert!(CONTENT_SCOPE_BUDGET - budget <= 1 + 200 + 3000, "{budget}");
        assert!(CONTENT_WALK_MOST_PENDING.with(std::cell::Cell::get) <= 1 + 200 + 3000);

        // A budget the walk cannot finish within: it gives up, having held
        // no more than that budget.
        CONTENT_WALK_MOST_PENDING.with(|n| n.set(0));
        let mut small = 1000;
        assert!(content_stream_keys(&doc, &mut small).is_none());
        assert!(CONTENT_WALK_MOST_PENDING.with(std::cell::Cell::get) <= 1000);
    }

    /// A tagged page's structure content and table elements are handed out
    /// as the lists the document keeps: two reads of a page give the same
    /// list, not two copies.
    #[test]
    fn test_reads_of_a_tagged_pages_structure_share_one_list() {
        let pdf = Shape {
            first_role: "Table",
            ..Shape::default()
        }
        .pdf();
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        let options = crate::converters::ConversionOptions::default();
        doc.to_markdown(0, &options).expect("markdown");
        let content = doc.page_structure_content(0).expect("the page's content");
        let again = doc.page_structure_content(0).expect("the page's content");
        assert!(std::sync::Arc::ptr_eq(&content, &again));
        let tables = doc.page_table_elements(0).expect("the page's tables");
        let again = doc.page_table_elements(0).expect("the page's tables");
        assert!(std::sync::Arc::ptr_eq(&tables, &again));
    }

    /// A structure element's `/Pg` that names an object that is not a page
    /// at all says nothing of where its content is: the element is on its
    /// parent's page, as an element without `/Pg` is, and the file is
    /// reported.
    #[test]
    fn test_an_element_whose_page_entry_names_no_page_object_takes_its_parents_page() {
        let pdf = Shape {
            stale_kid_page: true,
            ..Shape::default()
        }
        .pdf();
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        let tree = doc.structure_tree().expect("tree").expect("a tree");
        assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
        let warnings = doc.structured_warnings();
        assert_eq!(
            warnings
                .iter()
                .filter(|w| w.message.contains("/Pg"))
                .count(),
            1,
            "{warnings:?}"
        );
    }

    /// An object reference with no `/Pg` under an element of a left-out page
    /// is on the page its annotation is on (Table 168 `/P`), when that page
    /// is the document's.
    #[test]
    fn test_an_object_reference_under_a_left_out_element_keeps_its_annotations_page() {
        let pdf = Shape {
            missing: 1,
            link: true,
            link_on_kept_page: true,
            ..Shape::default()
        }
        .pdf();
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        let tree = doc.structure_tree().expect("tree").expect("a tree");
        let StructChild::StructElem(link) = &tree.root_elements[0].children[0] else {
            panic!("the link element first");
        };
        assert!(
            matches!(link.children[0], StructChild::ObjectReference { page: Some(0), .. }),
            "{:?}",
            link.children
        );
    }

    /// A left-out page's element may hold a kid on the kept page that the
    /// parent tree does not list; the tree read for reading order holds the
    /// same marked content, in the same order, as the whole tree.
    #[test]
    fn test_reading_order_tree_keeps_an_unlisted_kid_on_a_kept_page() {
        let pdf = Shape {
            missing: 2,
            unlisted_kid: true,
            ..Shape::default()
        }
        .pdf();
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        let whole = doc.structure_tree().expect("tree").expect("a tree");
        let read = doc.struct_tree_trustworthy().expect("a tree");
        assert_eq!(marked_content_in_tree_order(&read), marked_content_in_tree_order(&whole));
        assert_eq!(marked_content_in_tree_order(&read)[0], (3, 0));
    }

    /// A walk that falls back to the whole tree reports what the file holds
    /// once, not once for each pass.
    #[test]
    fn test_a_tree_read_twice_by_its_fallback_reports_each_finding_once() {
        let pdf = Shape {
            missing: 3,
            orphan: true,
            stale_document_page: true,
            ..Shape::default()
        }
        .pdf();
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        doc.struct_tree_trustworthy().expect("a tree");
        let warnings = doc.structured_warnings();
        assert_eq!(
            warnings
                .iter()
                .filter(|w| w.message.contains("/Pg"))
                .count(),
            1,
            "{warnings:?}"
        );
    }

    /// The parent tree's walk is bounded by what it holds: a leaf with more
    /// entries than the budget allows ends the walk.
    #[test]
    fn test_parent_tree_walk_holds_no_more_entries_than_its_budget() {
        let nums: String = (0..5000).map(|k| format!("{k} null ")).collect();
        let objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_string(),
            format!("<< /Nums [{nums}] >>"),
        ];
        let doc = PdfDocument::from_bytes(pdf_of(&objects)).expect("open");
        let tree = Object::Reference(ObjectRef::new(4, 0));
        assert!(number_tree_entries(&doc, &tree, &mut 1000).is_none());
        let entries = number_tree_entries(&doc, &tree, &mut 10_000).expect("all of it");
        assert_eq!(entries.len(), 5000);
    }

    /// A tree whose `/ParentTreeNextKey` the pages' keys cover holds no
    /// page the document left out: its parent tree is not read at all.
    #[test]
    fn test_reading_order_tree_whose_next_key_the_pages_cover_reads_no_parent_tree() {
        let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(0)).expect("open");
        doc.struct_tree_trustworthy().expect("a tree");
        assert!(!doc.object_is_cached(ObjectRef::new(8, 0)), "the parent tree was read");
        // A document that left pages out reads it.
        let doc = PdfDocument::from_bytes(page_kept_from_a_longer_document(2)).expect("open");
        doc.struct_tree_trustworthy().expect("a tree");
        assert!(doc.object_is_cached(ObjectRef::new(8, 0)));
    }

    /// An element that owns an annotation of a page the document left out
    /// (a parent-tree entry no annotation of the document names) is not
    /// read either; an element of the kept page that owns nothing still is.
    #[test]
    fn test_reading_order_tree_reads_no_owner_of_a_left_out_pages_annotation() {
        let pdf = Shape {
            missing: 2,
            link: true,
            ..Shape::default()
        }
        .pdf();
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        STRUCT_ELEMS_READ.with(|n| n.set(0));
        let tree = doc.struct_tree_trustworthy().expect("a tree");
        // The document element, the page's three, its empty one.
        assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 5);
        assert_eq!(marked_content_in_tree_order(&tree), vec![(2, 0), (0, 0), (1, 0)]);
        assert!(matches!(
            tree.root_elements[0].children.last(),
            Some(StructChild::StructElem(div)) if div.struct_type == StructType::Div
        ));
        // The whole tree still holds it.
        let whole = doc.structure_tree().expect("tree").expect("a tree");
        assert!(matches!(
            &whole.root_elements[0].children[0],
            StructChild::StructElem(link) if link.struct_type == StructType::Link
        ));
    }

    /// A page left out of the document may leave its object emptied to null
    /// (§7.3.10): an element whose `/Pg` names it is on no page of the
    /// document, and the tree read for reading order does not read it.
    #[test]
    fn test_an_element_whose_page_object_is_emptied_is_on_no_page() {
        let pdf = Shape {
            missing: 3,
            null_pages: true,
            ..Shape::default()
        }
        .pdf();
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        let whole = doc.structure_tree().expect("tree").expect("a tree");
        assert_eq!(marked_content_in_tree_order(&whole), vec![(2, 0), (0, 0), (1, 0)]);
        STRUCT_ELEMS_READ.with(|n| n.set(0));
        let read = doc.struct_tree_trustworthy().expect("a tree");
        assert_eq!(STRUCT_ELEMS_READ.with(std::cell::Cell::get), 4);
        assert_eq!(marked_content_in_tree_order(&read), vec![(2, 0), (0, 0), (1, 0)]);
        assert!(doc
            .structured_warnings()
            .iter()
            .all(|w| !w.message.contains("/Pg")));
    }

    /// An /MCID no `u32` can hold must be dropped, not wrapped onto a real one.
    ///
    /// Table 324 (`docs/spec/pdf.md`:35912) types /MCID as "integer", and a PDF
    /// integer is signed and unbounded, so a file may legally carry values
    /// outside `u32`. `as u32` wraps them: 2^32 becomes **0**, and a real MCID
    /// 0 exists on very nearly every tagged page — so the out-of-range element
    /// silently claims another element's content. -1 wraps to 4294967295.
    ///
    /// Dropping is the correct response rather than clamping: an identifier
    /// outside the range cannot match any marked-content sequence actually
    /// present in the stream, so there is nothing right to attach it to.
    #[test]
    fn test_out_of_range_mcid_is_dropped_not_wrapped() {
        let doc = PdfDocument::from_bytes(minimal_pdf()).expect("open");
        let (role_map, page_map) = (HashMap::new(), HashMap::new());
        let root = HashMap::new();
        let class_map = ClassMap::of(&doc, &root);

        for (label, value) in [
            ("2^32 wraps to 0", 4_294_967_296_i64),
            ("2^32 + 7 wraps to 7", 4_294_967_303_i64),
            ("-1 wraps to u32::MAX", -1_i64),
            ("2^31 is a stand-in id of an owned annotation", 2_147_483_648_i64),
            ("u32::MAX is a stand-in id of an owned annotation", 4_294_967_295_i64),
        ] {
            let mut parent = StructElem::new(StructType::P);
            let mut count = 0usize;
            let mut visited = HashSet::new();
            let mut owners = HashMap::new();
            parse_k_children(
                &doc,
                &Object::Integer(value),
                &mut parent,
                &role_map,
                &class_map,
                &page_map,
                ParseBudget::unbounded(),
                &mut count,
                &mut visited,
                &mut owners,
                Below::default(),
                0,
            )
            .expect("parse");
            assert!(
                parent.children.is_empty(),
                "{label}: an out-of-range /MCID must not become a child ({value})"
            );
        }
    }

    /// The counter-case: identifiers that DO fit are still accepted, including
    /// the boundary value. Without this the fix could be "drop everything".
    #[test]
    fn test_in_range_mcid_is_still_accepted() {
        let doc = PdfDocument::from_bytes(minimal_pdf()).expect("open");
        let (role_map, page_map) = (HashMap::new(), HashMap::new());
        let root = HashMap::new();
        let class_map = ClassMap::of(&doc, &root);

        for value in [0_i64, 1, 2_147_483_647] {
            let mut parent = StructElem::new(StructType::P);
            let mut count = 0usize;
            let mut visited = HashSet::new();
            let mut owners = HashMap::new();
            parse_k_children(
                &doc,
                &Object::Integer(value),
                &mut parent,
                &role_map,
                &class_map,
                &page_map,
                ParseBudget::unbounded(),
                &mut count,
                &mut visited,
                &mut owners,
                Below::default(),
                0,
            )
            .expect("parse");
            assert_eq!(parent.children.len(), 1, "/MCID {value} is representable and must be kept");
            match &parent.children[0] {
                StructChild::MarkedContentRef { mcid, .. } => {
                    assert_eq!(u64::from(*mcid), value as u64, "the identifier must survive intact")
                },
                other => panic!("expected a MarkedContentRef, got {other:?}"),
            }
        }
    }

    #[test]
    fn test_struct_type_mapping() {
        let role_map = {
            let mut map = HashMap::new();
            map.insert("Heading1".to_string(), "H1".to_string());
            map
        };

        let mapped = role_map
            .get("Heading1")
            .map(|s| s.as_str())
            .unwrap_or("Heading1");
        assert_eq!(mapped, "H1");
    }

    #[test]
    fn test_decode_pdf_text_string_utf8() {
        let text = b"Hello World";
        assert_eq!(decode_pdf_text_string(text), "Hello World");
    }

    #[test]
    fn test_decode_pdf_text_string_utf16be() {
        // UTF-16BE BOM + "AB"
        let bytes = vec![0xFE, 0xFF, 0x00, 0x41, 0x00, 0x42];
        assert_eq!(decode_pdf_text_string(&bytes), "AB");
    }

    #[test]
    fn test_decode_pdf_text_string_utf16le() {
        // UTF-16LE BOM + "AB"
        let bytes = vec![0xFF, 0xFE, 0x41, 0x00, 0x42, 0x00];
        assert_eq!(decode_pdf_text_string(&bytes), "AB");
    }

    #[test]
    fn test_decode_pdf_text_string_pdfdoc_encoding() {
        // ASCII subset works as PDFDocEncoding
        let bytes = vec![0x48, 0x65, 0x6C, 0x6C, 0x6F]; // "Hello"
        let result = decode_pdf_text_string(&bytes);
        assert_eq!(result, "Hello");
    }

    #[test]
    fn test_resolve_object_direct() {
        // Direct object should be returned as-is
        let obj = Object::Integer(42);
        let doc = {
            let pdf = build_test_pdf();
            PdfDocument::from_bytes(pdf).unwrap()
        };
        let result = resolve_object(&doc, &obj).unwrap();
        assert_eq!(result, Object::Integer(42));
    }

    fn minimal_test_doc() -> PdfDocument {
        let pdf = build_test_pdf();
        PdfDocument::from_bytes(pdf).unwrap()
    }

    #[test]
    fn test_parse_marked_content_ref_not_dict() {
        let doc = minimal_test_doc();
        let obj = Object::Integer(5);
        let page_map = HashMap::new();
        let result =
            parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_parse_marked_content_ref_wrong_type() {
        let doc = minimal_test_doc();
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("NotMCR".to_string()));
        dict.insert("MCID".to_string(), Object::Integer(5));
        let obj = Object::Dictionary(dict);
        let page_map = HashMap::new();
        let result =
            parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_parse_marked_content_ref_missing_mcid() {
        let doc = minimal_test_doc();
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("MCR".to_string()));
        let obj = Object::Dictionary(dict);
        let page_map = HashMap::new();
        let result =
            parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
        assert!(result.is_none());
    }

    /// The MCR dictionary form of the same defect.
    ///
    /// `parse_k_children` guards the bare-integer `/K` form; this is the other
    /// door into the same association. Table 324 types `/MCID` as "integer",
    /// and a PDF integer is signed and unbounded, so `as u32` wraps 2^32 onto
    /// **0** and -1 onto 4294967295 — both of which are identifiers a real
    /// page is likely to be using. The element would then claim another
    /// element's content, which is worse than carrying no association at all.
    #[test]
    fn test_parse_marked_content_ref_out_of_range_mcid_is_dropped() {
        let doc = minimal_test_doc();
        let page_map = HashMap::new();

        for (label, value) in [
            ("2^32 wraps to 0", 4_294_967_296_i64),
            ("2^32 + 7 wraps to 7", 4_294_967_303_i64),
            ("-1 wraps to u32::MAX", -1_i64),
            ("2^31 is a stand-in id of an owned annotation", 2_147_483_648_i64),
            ("u32::MAX is a stand-in id of an owned annotation", 4_294_967_295_i64),
        ] {
            let mut dict = HashMap::new();
            dict.insert("Type".to_string(), Object::Name("MCR".to_string()));
            dict.insert("MCID".to_string(), Object::Integer(value));
            let obj = Object::Dictionary(dict);
            let result =
                parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
            assert!(
                result.is_none(),
                "{label}: an out-of-range /MCID must not become a reference ({value})"
            );
        }
    }

    /// The counter-case, including the boundary value, so the guard above
    /// cannot be satisfied by rejecting everything.
    #[test]
    fn test_parse_marked_content_ref_boundary_mcid_is_accepted() {
        let doc = minimal_test_doc();
        let page_map = HashMap::new();

        for value in [0_i64, 1, 2_147_483_647] {
            let mut dict = HashMap::new();
            dict.insert("Type".to_string(), Object::Name("MCR".to_string()));
            dict.insert("MCID".to_string(), Object::Integer(value));
            let obj = Object::Dictionary(dict);
            let result =
                parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
            match result {
                Some(StructChild::MarkedContentRef { mcid, .. }) => {
                    assert_eq!(u64::from(mcid), value as u64, "/MCID {value} must survive")
                },
                other => panic!("/MCID {value} must be accepted, got {other:?}"),
            }
        }
    }

    #[test]
    fn test_parse_marked_content_ref_valid() {
        let doc = minimal_test_doc();
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("MCR".to_string()));
        dict.insert("MCID".to_string(), Object::Integer(7));
        let obj = Object::Dictionary(dict);
        let page_map = HashMap::new();
        let result =
            parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
        assert!(result.is_some());
        if let Some(StructChild::MarkedContentRef { mcid, page, scope }) = result {
            assert_eq!(mcid, 7);
            assert_eq!(page, 0); // default
            assert_eq!(scope, crate::structure::McidScope::Page(0));
        }
    }

    #[test]
    fn test_parse_marked_content_ref_with_page() {
        let doc = minimal_test_doc();
        let mut page_map = HashMap::new();
        page_map.insert(10, 2u32); // object 10 -> page 2

        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("MCR".to_string()));
        dict.insert("MCID".to_string(), Object::Integer(3));
        dict.insert(
            "Pg".to_string(),
            Object::Reference(crate::object::ObjectRef { id: 10, gen: 0 }),
        );
        let obj = Object::Dictionary(dict);
        let result =
            parse_marked_content_ref(&doc, &obj, &page_map, &mut HashMap::new(), None).unwrap();
        if let Some(StructChild::MarkedContentRef { mcid, page, scope }) = result {
            assert_eq!(mcid, 3);
            assert_eq!(page, 2);
            assert_eq!(scope, crate::structure::McidScope::Page(2));
        } else {
            panic!("Expected MarkedContentRef");
        }
    }

    #[test]
    fn test_parse_structure_tree_untagged_pdf() {
        let pdf = build_test_pdf();
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let result = parse_structure_tree(&doc).unwrap();
        assert!(result.is_none()); // No StructTreeRoot in minimal PDF
    }

    /// Build a minimal PDF for testing
    fn build_test_pdf() -> Vec<u8> {
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let off1 = pdf.len();
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        let off2 = pdf.len();
        pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
        let off3 = pdf.len();
        pdf.extend_from_slice(
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n",
        );

        let xref_offset = pdf.len();
        pdf.extend_from_slice(b"xref\n0 4\n");
        pdf.extend_from_slice(b"0000000000 65535 f \r\n");
        pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off1).as_bytes());
        pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off2).as_bytes());
        pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off3).as_bytes());
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n", xref_offset)
                .as_bytes(),
        );
        pdf
    }
}
