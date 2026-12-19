//! Path extraction from PDF content streams.
//!
//! This module provides the `PathExtractor` type for extracting vector graphics
//! (paths) from PDF content streams.
//!
//! # PDF Path Operations
//!
//! PDF paths are constructed using a sequence of operators:
//! - `m` (MoveTo): Begin a new subpath
//! - `l` (LineTo): Add a line segment
//! - `c`, `v`, `y` (CurveTo variants): Add Bezier curve segments
//! - `re` (Rectangle): Add a rectangle as a complete subpath
//! - `h` (ClosePath): Close the current subpath
//!
//! Paths are then painted using:
//! - `S` (Stroke): Stroke the path
//! - `f`, `F`, `f*` (Fill): Fill the path
//! - `B`, `B*`, `b`, `b*`: Fill and stroke
//! - `n` (EndPath): End path without painting (used with clipping)
//!
//! # Example
//!
//! ```ignore
//! use pdf_oxide::extractors::paths::PathExtractor;
//!
//! let mut extractor = PathExtractor::new();
//!
//! // Process path construction operators
//! extractor.move_to(100.0, 100.0);
//! extractor.line_to(200.0, 100.0);
//! extractor.line_to(200.0, 200.0);
//! extractor.close_path();
//!
//! // Finalize with a painting operator
//! extractor.stroke();
//!
//! // Get extracted paths
//! let paths = extractor.finish();
//! ```

use crate::content::graphics_state::{GraphicsState, Matrix};
use crate::elements::{LineCap, LineJoin, PathContent, PathOperation};
use crate::geometry::{Point, Rect};
use crate::model::Color;

/// What `cs` and `gs` resolve a resource name to, kept so that a name used
/// again costs a lookup. A name means one thing in one resource scope, so
/// those results leave with the scope; an indirect object is one thing in
/// the document, so results by object stay.
#[derive(Debug)]
pub(crate) struct ResourceResults<T> {
    scope: ScopeResults<T>,
    by_object: std::collections::HashMap<crate::object::ObjectRef, Option<std::sync::Arc<T>>>,
}

/// The part of [`ResourceResults`] that belongs to one resource scope.
#[derive(Debug)]
pub(crate) struct ScopeResults<T> {
    by_name: std::collections::HashMap<String, Option<std::sync::Arc<T>>>,
}

impl<T> Default for ScopeResults<T> {
    fn default() -> Self {
        Self {
            by_name: std::collections::HashMap::new(),
        }
    }
}

impl<T> ResourceResults<T> {
    fn new() -> Self {
        Self {
            scope: ScopeResults::default(),
            by_object: std::collections::HashMap::new(),
        }
    }

    /// The result for `name` in the scope in force: `Some(None)` for a name
    /// tried and found to resolve to nothing.
    pub(crate) fn named(&self, name: &str) -> Option<Option<std::sync::Arc<T>>> {
        self.scope.by_name.get(name).cloned()
    }

    pub(crate) fn keep_named(&mut self, name: &str, result: Option<std::sync::Arc<T>>) {
        self.scope.by_name.insert(name.to_string(), result);
    }

    /// The result for indirect object `object`, from any scope.
    pub(crate) fn object(
        &self,
        object: crate::object::ObjectRef,
    ) -> Option<Option<std::sync::Arc<T>>> {
        self.by_object.get(&object).cloned()
    }

    pub(crate) fn keep_object(
        &mut self,
        object: crate::object::ObjectRef,
        result: Option<std::sync::Arc<T>>,
    ) {
        self.by_object.insert(object, result);
    }

    fn take_scope(&mut self) -> ScopeResults<T> {
        std::mem::take(&mut self.scope)
    }

    fn restore_scope(&mut self, scope: ScopeResults<T>) {
        self.scope = scope;
    }
}

/// A resource scope taken out by `swap_resources`: its resources, its
/// XObject-name cache and what its names resolved to.
pub(crate) type SavedResourceScope = (
    Option<std::sync::Arc<crate::object::Object>>,
    Option<std::collections::HashMap<String, crate::object::ObjectRef>>,
    ScopeResults<crate::extractors::text_color::ColorSpacePlan>,
    ScopeResults<crate::content::ext_gstate::ExtGStateParams>,
    u32,
);

/// Graphics state for path extraction, small and cheap to clone: q/Q
/// save/restore copies it without allocating (the dash array is shared),
/// unlike the full [`GraphicsState`].
#[derive(Debug, Clone)]
pub(crate) struct PathGraphicsState {
    pub ctm: Matrix,
    pub stroke_color_rgb: (f32, f32, f32),
    pub fill_color_rgb: (f32, f32, f32),
    pub line_width: f32,
    pub line_cap: u8,
    pub line_join: u8,
    /// §8.4.3.5: the miter limit, default 10 (Table 52).
    pub miter_limit: f32,
    /// §8.4.3.6: the dash array (empty for a solid line) and phase.
    pub dash: (std::sync::Arc<[f32]>, f32),
    /// The colour space `cs` selected for filling, and for stroking `CS`
    /// (§8.6.8). `None` is a device space, which `g`, `rg` and `k` select:
    /// the components of `sc` then give the colour by their number.
    pub fill_space: Option<std::sync::Arc<crate::extractors::text_color::ColorSpacePlan>>,
    pub stroke_space: Option<std::sync::Arc<crate::extractors::text_color::ColorSpacePlan>>,
    /// How many components a device colour has while `fill_space` is `None`:
    /// 1, 3 or 4 for the device space `g`, `rg` or `k` selected (DeviceGray
    /// until one does), 0 where the space is not known and is read by the
    /// number of components given.
    pub fill_device: u8,
    pub stroke_device: u8,
}

// A path's graphics state goes into the paths handed to callers, who may move
// them to another thread; every shared part of it is an `Arc`.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PathGraphicsState>();
};

impl PathGraphicsState {
    pub fn new() -> Self {
        Self {
            ctm: Matrix::identity(),
            stroke_color_rgb: (0.0, 0.0, 0.0),
            fill_color_rgb: (0.0, 0.0, 0.0),
            line_width: 1.0,
            line_cap: 0,
            line_join: 0,
            miter_limit: 10.0,
            dash: (std::sync::Arc::from([] as [f32; 0]), 0.0),
            fill_space: None,
            stroke_space: None,
            fill_device: 1,
            stroke_device: 1,
        }
    }

    /// Fill with a device colour: `g`, `rg` and `k` select a device space
    /// as they set the colour (§8.6.4).
    pub fn set_device_fill(&mut self, rgb: (f32, f32, f32), components: u8) {
        self.fill_color_rgb = rgb;
        self.fill_space = None;
        self.fill_device = components;
    }

    /// Stroke with a device colour, as [`Self::set_device_fill`].
    pub fn set_device_stroke(&mut self, rgb: (f32, f32, f32), components: u8) {
        self.stroke_color_rgb = rgb;
        self.stroke_space = None;
        self.stroke_device = components;
    }
}

/// Graphics state stack using [`PathGraphicsState`] for allocation-free save/restore.
pub(crate) struct PathGraphicsStateStack {
    stack: Vec<PathGraphicsState>,
}

impl PathGraphicsStateStack {
    pub fn new() -> Self {
        Self {
            stack: vec![PathGraphicsState::new()],
        }
    }

    pub fn current(&self) -> &PathGraphicsState {
        self.stack.last().expect("Stack should never be empty")
    }

    pub fn current_mut(&mut self) -> &mut PathGraphicsState {
        self.stack.last_mut().expect("Stack should never be empty")
    }

    pub fn save(&mut self) {
        let state = self.current().clone();
        self.stack.push(state);
    }

    pub fn restore(&mut self) {
        if self.stack.len() > 1 {
            self.stack.pop();
        }
    }
}

/// The longest dash array path extraction records (see
/// [`PathExtractor::set_dash`]): the graphics state's own bound, so the two
/// cannot drift apart.
pub(crate) use crate::content::graphics_state::MAX_DASH_ENTRIES;

/// Fill rule for path filling operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillRule {
    /// Non-zero winding number rule (f, F operators)
    NonZero,
    /// Even-odd rule (f* operator)
    EvenOdd,
}

/// Path extractor for accumulating path operations from content streams.
///
/// This struct maintains state during content stream processing and accumulates
/// path operations. When a painting operator is encountered, the current path
/// is finalized and added to the extracted paths list.
///
/// # XObject Support (Issue #40)
///
/// The extractor can recursively process Form XObjects by maintaining a reference
/// to page resources and the document. When encountering a `Do` operator with a
/// Form XObject name, it will:
/// 1. Resolve the XObject from resources
/// 2. Check if it's a Form (not Image)
/// 3. Apply coordinate transformations
/// 4. Recursively extract paths from the XObject stream
///
/// XObjects are tracked to prevent infinite loops from circular references.
#[derive(Debug)]
pub struct PathExtractor {
    /// Accumulated complete paths
    paths: Vec<PathContent>,
    /// Current path being constructed
    current_operations: Vec<PathOperation>,
    /// Current point (set by MoveTo, LineTo, CurveTo, etc.)
    current_point: Option<Point>,
    /// Start point of current subpath (for ClosePath)
    subpath_start: Option<Point>,
    /// Current graphics state snapshot (for colors, line style)
    current_stroke_color: Option<Color>,
    current_fill_color: Option<Color>,
    current_line_width: f32,
    current_line_cap: LineCap,
    current_line_join: LineJoin,
    current_miter_limit: f32,
    /// The dash array (empty for a solid line) and phase, in user space.
    current_dash: (std::sync::Arc<[f32]>, f32),
    /// Current transformation matrix for coordinate transformation
    ctm: Matrix,
    /// Page resources for XObject resolution (Issue #40)
    /// Shared with the object cache (or the form it belongs to): swapping a
    /// form's scope in and out copies a pointer, not the dictionary.
    resources: Option<std::sync::Arc<crate::object::Object>>,
    /// The colour-space plans of the resource scope in force, by the name
    /// `cs` gave: a stream that selects one space many times resolves it once.
    pub(crate) color_space_plans: ResourceResults<crate::extractors::text_color::ColorSpacePlan>,
    /// The parameters of the `gs` dictionaries, likewise.
    pub(crate) ext_gstates: ResourceResults<crate::content::ext_gstate::ExtGStateParams>,
    /// How many graphics states written in place have been read in the scope
    /// in force; past a budget they are kept by name for the scope, so a
    /// stream that names one without end cannot make each use cost a read of
    /// the state. A scope that names a few costs nothing for the budget.
    pub(crate) ext_gstate_reads: u32,
    /// Resource category dictionaries (`/ColorSpace`, `/ExtGState`) that are
    /// indirect objects, loaded once: a stream that names many spaces or
    /// states against one would otherwise copy the dictionary for each.
    indirect_categories:
        std::collections::HashMap<crate::object::ObjectRef, std::sync::Arc<crate::object::Object>>,
    /// Stack of XObjects being processed to detect cycles (Issue #40)
    xobject_processing_stack: Vec<crate::object::ObjectRef>,
    /// Set of XObjects already fully processed. Prevents combinatorial
    /// explosion when multiple parent XObjects reference the same children
    /// (e.g., chart/plot pages where 9 top-level Form XObjects each contain
    /// 25-42 nested `Do` operators pointing to the same shared XObjects).
    processed_xobjects: std::collections::HashSet<(crate::object::ObjectRef, [i32; 6])>,
    /// Maximum XObject nesting depth (prevent stack overflow)
    max_xobject_depth: usize,
    /// Cached XObject name → ObjectRef mapping, built on first lookup.
    cached_xobject_dict: Option<std::collections::HashMap<String, crate::object::ObjectRef>>,
    /// Stack of active Optional Content Group (PDF "layer") names. Each
    /// `BDC`/`BMC` operator (any tag) pushes one entry and each `EMC` pops
    /// one, so the depth tracks the marked-content nesting precisely
    /// (ISO 32000-1:2008 §8.11, §14.6). Entries are stored *pre-resolved*
    /// to the effective layer at that level: an `/OC` tag whose property
    /// dict resolves to a named OCG stores that name, while non-`/OC`
    /// marked content (and `/OC` regions whose name did not resolve)
    /// inherits the layer already in effect. The top entry is therefore
    /// always the active layer, making `current_layer` O(1).
    oc_layer_stack: Vec<Option<String>>,
    /// The clipping region in the space of the extracted paths (§8.5.4):
    /// the bounding box of the clipping paths applied so far, `None` while
    /// nothing has clipped. A clip that is not a rectangle is held as its
    /// box, so a path is cut to the box the clip cannot exceed.
    clip: Option<Rect>,
    /// The clips saved by `q`, restored by `Q` (§8.4.2).
    clip_stack: Vec<Option<Rect>>,
    /// Set by `W`/`W*`; the clip takes effect at the painting operator that
    /// ends the path (Table 61).
    pending_clip: bool,
    /// When set, a path that contains a curve is not stored as its curve
    /// points. Text layout only asks whether a path is a straight rule, a
    /// rectangle, or a table primitive (a thin stroke or a mid-size box),
    /// and each of those is decided from the bounding box plus the stroke.
    /// The box is the same one `compute_bbox` would report, control points
    /// included. Callers that need the curve itself leave this off.
    collapse_curves: bool,
    /// The open path has taken a curve while [`collapse_curves`](Self::collapse_curves)
    /// is set, so `current_operations` no longer holds it.
    path_has_curve: bool,
    /// A curve was collapsed at some point, so the stored paths are no longer
    /// the page's full geometry.
    collapsed_any: bool,
    /// The paths painted so far, the ones collapsing curves leaves out
    /// included: what [`Self::path_count`] would be with curves kept.
    painted: usize,
    /// No reader of these paths reads a colour's value, only that the path is
    /// painted. See [`crate::color::space`]'s context flag of the same name.
    colour_values_unread: bool,
    /// A colour's value was left unworked out, so the stored paths are not
    /// fit for a caller who reads colours.
    colour_value_skipped: bool,
    bbox_live: bool,
    bbox_min_x: f32,
    bbox_min_y: f32,
    bbox_max_x: f32,
    bbox_max_y: f32,
}

impl PathExtractor {
    /// Create a new path extractor.
    pub fn new() -> Self {
        Self {
            paths: Vec::new(),
            current_operations: Vec::new(),
            current_point: None,
            subpath_start: None,
            // Table 52: both colours start as DeviceGray black.
            current_stroke_color: Some(Color::black()),
            current_fill_color: Some(Color::black()),
            current_line_width: 1.0,
            current_line_cap: LineCap::Butt,
            current_line_join: LineJoin::Miter,
            current_miter_limit: 10.0,
            current_dash: (std::sync::Arc::from([] as [f32; 0]), 0.0),
            ctm: Matrix::identity(),
            resources: None,
            color_space_plans: ResourceResults::new(),
            ext_gstates: ResourceResults::new(),
            ext_gstate_reads: 0,
            indirect_categories: std::collections::HashMap::new(),
            xobject_processing_stack: Vec::new(),
            processed_xobjects: std::collections::HashSet::new(),
            max_xobject_depth: 100,
            cached_xobject_dict: None,
            oc_layer_stack: Vec::new(),
            clip: None,
            clip_stack: Vec::new(),
            pending_clip: false,
            collapse_curves: false,
            path_has_curve: false,
            collapsed_any: false,
            painted: 0,
            colour_values_unread: false,
            colour_value_skipped: false,
            bbox_live: false,
            bbox_min_x: 0.0,
            bbox_min_y: 0.0,
            bbox_max_x: 0.0,
            bbox_max_y: 0.0,
        }
    }

    /// Keep line and rectangle geometry, and replace any path that contains
    /// a curve with the box that geometry occupies. See [`Self::collapse_curves`].
    pub(crate) fn set_collapse_curves(&mut self, on: bool) {
        self.collapse_curves = on;
    }

    /// Say that no reader of these paths reads a colour's value.
    pub(crate) fn set_colour_values_unread(&mut self, on: bool) {
        self.colour_values_unread = on;
    }

    /// Whether a colour's value may be left unworked out.
    pub(crate) fn colour_values_unread(&self) -> bool {
        self.colour_values_unread
    }

    /// Record that a colour's value was left unworked out, when `skipped`.
    pub(crate) fn note_colour_value_skipped(&mut self, skipped: bool) {
        self.colour_value_skipped |= skipped;
    }

    /// Whether any colour's value was left unworked out.
    pub(crate) fn colour_value_skipped(&self) -> bool {
        self.colour_value_skipped
    }

    /// Save the clipping region (`q`).
    pub fn save_clip(&mut self) {
        self.clip_stack.push(self.clip);
    }

    /// The clip and the depth of its saved stack, for a form XObject to put
    /// back on exit: a form runs inside an implicit `q`/`Q` (§8.10.1), and
    /// an unbalanced `q` inside it must not leave its clip behind.
    pub fn clip_state(&self) -> (Option<Rect>, usize) {
        (self.clip, self.clip_stack.len())
    }

    /// Put back a [`Self::clip_state`].
    pub fn restore_clip_state(&mut self, (clip, depth): (Option<Rect>, usize)) {
        self.clip = clip;
        self.clip_stack.truncate(depth);
        self.pending_clip = false;
    }

    /// Restore the clipping region saved by the matching `q` (`Q`).
    pub fn restore_clip(&mut self) {
        if let Some(clip) = self.clip_stack.pop() {
            self.clip = clip;
        }
    }

    /// Intersect the clip with the path being ended, when `W`/`W*` asked
    /// for it (Table 61: after the painting operator, the new clip is the
    /// intersection of the current one and this path).
    fn apply_pending_clip(&mut self, ops: &[PathOperation]) {
        if !std::mem::take(&mut self.pending_clip) || ops.is_empty() {
            return;
        }
        let path_box = Self::compute_bbox(ops);
        self.clip = Some(match self.clip {
            // An empty intersection clips everything away.
            Some(clip) => intersect_closed(&clip, &path_box)
                .unwrap_or(Rect::new(path_box.x, path_box.y, 0.0, 0.0)),
            None => path_box,
        });
    }

    /// Push an entry onto the marked-content layer stack.
    ///
    /// Pass `Some(name)` for `BDC /OC <<...>>` (or `BDC /OC /MC0`) where
    /// the property dict resolves to a named Optional Content Group. Pass
    /// `None` for any other `BDC`/`BMC` (e.g. `BDC /Span <<...>>`,
    /// `BDC /Artifact`) so the stack stays balanced and outer OCG context
    /// continues to apply to nested non-OC content.
    pub fn push_oc_layer(&mut self, layer: Option<String>) {
        // Store the *effective* layer for this nesting level: an `/OC` tag
        // with a resolved OCG name takes effect; every other entry (non-OC
        // `BDC`/`BMC`, or an `/OC` whose name did not resolve) inherits the
        // layer already in effect. Pre-resolving here keeps `current_layer`
        // O(1) instead of an O(depth) scan on every finalized path.
        let effective = layer.or_else(|| self.oc_layer_stack.last().cloned().flatten());
        self.oc_layer_stack.push(effective);
    }

    /// Pop the most recently pushed marked-content entry (called on `EMC`).
    /// No-op if the stack is empty — keeps extraction robust against PDFs
    /// with unbalanced markers.
    pub fn pop_oc_layer(&mut self) {
        self.oc_layer_stack.pop();
    }

    /// Current marked-content nesting depth. Paired with [`truncate_oc_layers`]
    /// to isolate a Form XObject's marked-content scope from its caller.
    pub(crate) fn oc_layer_depth(&self) -> usize {
        self.oc_layer_stack.len()
    }

    /// Drop any marked-content entries pushed above `depth`. Called when a
    /// Form XObject content stream returns so an unbalanced `BDC` left open
    /// inside the XObject cannot leak its layer onto the caller's subsequent
    /// paths. The spec requires per-stream balance (§14.6), but real-world
    /// PDFs occasionally violate it.
    pub(crate) fn truncate_oc_layers(&mut self, depth: usize) {
        self.oc_layer_stack.truncate(depth);
    }

    /// Return the active Optional Content Group ("layer") name, or `None`
    /// if no `/OC` region is currently in effect. O(1): each stack entry is
    /// pre-resolved to its effective layer by [`push_oc_layer`].
    fn current_layer(&self) -> Option<String> {
        self.oc_layer_stack.last().cloned().flatten()
    }

    /// Set the page resources for XObject resolution (Issue #40).
    pub fn set_resources(&mut self, resources: crate::object::Object) {
        self.resources = Some(std::sync::Arc::new(resources));
    }

    /// [`set_resources`](Self::set_resources) with a dictionary the caller
    /// shares: nothing is copied.
    pub(crate) fn set_resources_shared(
        &mut self,
        resources: std::sync::Arc<crate::object::Object>,
    ) {
        self.resources = Some(resources);
    }

    /// The resource dictionary currently in scope — the page resources, or
    /// the active Form XObject's own `/Resources` after a [`swap_resources`].
    /// Used to resolve `BDC /OC /Name` property references against the
    /// current `/Properties` subdictionary (ISO 32000-1:2008 §14.6.2).
    pub(crate) fn current_resources(&self) -> Option<&crate::object::Object> {
        self.resources.as_deref()
    }

    /// Swap in a new resource scope for `Do` name lookups and return the
    /// previous (resources, cached_dict) pair so the caller can restore it
    /// after descending into a nested Form XObject. Clears the name→ref
    /// cache so the next `resolve_xobject_ref` call rebuilds it against the
    /// new scope.
    ///
    /// Needed because Form XObjects that carry their own /Resources define a
    /// fresh XObject name scope — without swapping, nested `/Name Do`
    /// operators resolve against the parent scope and can trigger pathological
    /// cross-recursion between sibling forms whose local resource names happen
    /// to collide with parent form names.
    pub(crate) fn swap_resources(
        &mut self,
        new_resources: Option<std::sync::Arc<crate::object::Object>>,
    ) -> SavedResourceScope {
        let prev_resources = std::mem::replace(&mut self.resources, new_resources);
        let prev_cache = self.cached_xobject_dict.take();
        // A name means another colour space in another scope.
        let prev_plans = self.color_space_plans.take_scope();
        let prev_gstates = self.ext_gstates.take_scope();
        let prev_reads = std::mem::take(&mut self.ext_gstate_reads);
        (prev_resources, prev_cache, prev_plans, prev_gstates, prev_reads)
    }

    /// Restore a scope previously returned by [`swap_resources`].
    pub(crate) fn restore_resources(&mut self, saved: SavedResourceScope) {
        self.resources = saved.0;
        self.cached_xobject_dict = saved.1;
        self.color_space_plans.restore_scope(saved.2);
        self.ext_gstates.restore_scope(saved.3);
        self.ext_gstate_reads = saved.4;
    }

    /// Pass `read` the entry `name` of resource category `category`
    /// (`ColorSpace`, `ExtGState`, …) of the scope in force, as it is written:
    /// a reference stays one. A dictionary written in place is read in place,
    /// so nothing is copied for a form that carries resources of its own.
    /// `read` cannot reach the extractor, which it borrows from.
    pub(crate) fn with_resource_entry<R>(
        &mut self,
        doc: &crate::document::PdfDocument,
        category: &str,
        name: &str,
        read: impl FnOnce(Option<&crate::object::Object>) -> R,
    ) -> R {
        let loaded_resources;
        let resources = match self.resources.as_deref() {
            Some(r) if r.as_reference().is_some() => {
                loaded_resources = r.as_reference().and_then(|r| doc.load_object(r).ok());
                loaded_resources.as_ref()
            },
            other => other,
        };
        let entries = resources
            .and_then(|r| r.as_dict())
            .and_then(|d| d.get(category));
        let indirect;
        let entries = match entries {
            Some(e) => match e.as_reference() {
                Some(r) => {
                    // Only a category that loaded is kept: a load that failed
                    // (the recursion limit, deep in nested forms) is tried
                    // again where it is asked for, not taken for absent.
                    if let std::collections::hash_map::Entry::Vacant(slot) =
                        self.indirect_categories.entry(r)
                    {
                        if let Ok(loaded) = doc.load_object(r) {
                            slot.insert(std::sync::Arc::new(loaded));
                        }
                    }
                    indirect = self.indirect_categories.get(&r).cloned();
                    indirect.as_deref()
                },
                None => Some(e),
            },
            None => None,
        };
        read(entries.and_then(|e| e.as_dict()).and_then(|d| d.get(name)))
    }

    /// Resolve an XObject name to its ObjectRef, caching the XObject dict on first call.
    pub(crate) fn resolve_xobject_ref<F>(
        &mut self,
        name: &str,
        mut load_object: F,
    ) -> Option<crate::object::ObjectRef>
    where
        F: FnMut(crate::object::ObjectRef) -> crate::error::Result<crate::object::Object>,
    {
        // Build cache on first call
        if self.cached_xobject_dict.is_none() {
            let mut map = std::collections::HashMap::new();

            let resources = self.resources.as_deref()?;
            let resolved_resources = if let Some(ref_obj) = resources.as_reference() {
                load_object(ref_obj).ok()?
            } else {
                resources.clone()
            };
            let resources_dict = resolved_resources.as_dict()?;
            let xobject_obj = resources_dict.get("XObject")?;
            let resolved_xobject_obj = if let Some(ref_obj) = xobject_obj.as_reference() {
                load_object(ref_obj).ok()?
            } else {
                xobject_obj.clone()
            };
            if let Some(xobject_dict) = resolved_xobject_obj.as_dict() {
                #[expect(
                    clippy::iter_over_hash_type,
                    reason = "each entry is inserted into a map under its own name"
                )]
                for (key, val) in xobject_dict.iter() {
                    if let Some(obj_ref) = val.as_reference() {
                        map.insert(key.clone(), obj_ref);
                    }
                }
            }
            self.cached_xobject_dict = Some(map);
        }

        self.cached_xobject_dict.as_ref()?.get(name).copied()
    }

    /// Compute a rounded fingerprint of the current CTM for dedup purposes.
    /// Translation components (e, f) are rounded to 0.1 while scale/rotation
    /// components (a-d) are rounded to 0.01, balancing dedup accuracy with
    /// floating-point tolerance. Uses banker's-style `f32::round` so negative
    /// values round symmetrically rather than truncating toward zero.
    fn ctm_fingerprint(ctm: &Matrix) -> [i32; 6] {
        [
            (ctm.a * 100.0).round() as i32,
            (ctm.b * 100.0).round() as i32,
            (ctm.c * 100.0).round() as i32,
            (ctm.d * 100.0).round() as i32,
            (ctm.e * 10.0).round() as i32,
            (ctm.f * 10.0).round() as i32,
        ]
    }

    pub(crate) fn can_process_xobject(&self, xobject_ref: crate::object::ObjectRef) -> bool {
        let key = (xobject_ref, Self::ctm_fingerprint(&self.ctm));
        if self.processed_xobjects.contains(&key) {
            return false;
        }
        if self.xobject_processing_stack.contains(&xobject_ref) {
            return false;
        }
        // Check if we've exceeded maximum nesting depth
        if self.xobject_processing_stack.len() >= self.max_xobject_depth {
            return false;
        }
        true
    }

    /// Push an XObject onto the processing stack (called before processing).
    pub(crate) fn push_xobject(&mut self, xobject_ref: crate::object::ObjectRef) {
        self.xobject_processing_stack.push(xobject_ref);
    }

    /// Pop an XObject from the processing stack after successful processing.
    /// Marks it as permanently processed to prevent re-processing from
    /// other parent XObjects at the same CTM.
    pub(crate) fn pop_xobject(&mut self) {
        if let Some(ref_obj) = self.xobject_processing_stack.pop() {
            let key = (ref_obj, Self::ctm_fingerprint(&self.ctm));
            self.processed_xobjects.insert(key);
        }
    }

    /// Pop an XObject from the processing stack after a failure.
    /// Does NOT mark it as permanently processed, allowing retry.
    pub(crate) fn pop_xobject_failed(&mut self) {
        self.xobject_processing_stack.pop();
    }

    /// Update the current transformation matrix.
    pub fn set_ctm(&mut self, ctm: Matrix) {
        self.ctm = ctm;
    }

    /// Update graphics state from a GraphicsState snapshot.
    pub fn update_from_state(&mut self, state: &GraphicsState) {
        self.ctm = state.ctm;
        self.current_line_width = state.line_width;

        // Convert line cap (0=butt, 1=round, 2=square)
        self.current_line_cap = match state.line_cap {
            1 => LineCap::Round,
            2 => LineCap::Square,
            _ => LineCap::Butt,
        };

        // Convert line join (0=miter, 1=round, 2=bevel)
        self.current_line_join = match state.line_join {
            1 => LineJoin::Round,
            2 => LineJoin::Bevel,
            _ => LineJoin::Miter,
        };

        // Convert stroke color from RGB
        let (r, g, b) = state.stroke_color_rgb;
        self.current_stroke_color = Some(Color::new(r, g, b));

        // Convert fill color from RGB
        let (r, g, b) = state.fill_color_rgb;
        self.current_fill_color = Some(Color::new(r, g, b));
        self.current_miter_limit = state.miter_limit;
        self.set_dash(&state.dash_pattern.0, state.dash_pattern.1);
    }

    /// Update extractor state from a lightweight path graphics state.
    pub(crate) fn update_from_path_state(&mut self, state: &PathGraphicsState) {
        self.ctm = state.ctm;
        self.current_line_width = state.line_width;
        self.current_line_cap = match state.line_cap {
            1 => LineCap::Round,
            2 => LineCap::Square,
            _ => LineCap::Butt,
        };
        self.current_line_join = match state.line_join {
            1 => LineJoin::Round,
            2 => LineJoin::Bevel,
            _ => LineJoin::Miter,
        };
        let (r, g, b) = state.stroke_color_rgb;
        self.current_stroke_color = Some(Color::new(r, g, b));
        let (r, g, b) = state.fill_color_rgb;
        self.current_fill_color = Some(Color::new(r, g, b));
        self.current_miter_limit = state.miter_limit;
        self.current_dash = state.dash.clone();
    }

    /// Set the miter limit (M operator).
    pub fn set_miter_limit(&mut self, limit: f32) {
        self.current_miter_limit = limit;
    }

    /// Set the dash array and phase (d operator); an empty array is a solid
    /// line.
    ///
    /// Every stroked path carries its own copy of the array, so an array
    /// longer than `MAX_DASH_ENTRIES` — far past any pattern a page draws
    /// — is recorded as a solid line rather than copied onto each of them.
    pub fn set_dash(&mut self, array: &[f32], phase: f32) {
        if array.len() > MAX_DASH_ENTRIES {
            log::warn!(
                "dash array of {} entries exceeds {MAX_DASH_ENTRIES}; recorded as a solid line",
                array.len()
            );
            self.current_dash = (std::sync::Arc::from([] as [f32; 0]), 0.0);
            return;
        }
        self.current_dash = (std::sync::Arc::from(array), phase);
    }

    /// The dash array and phase in force, as the path state saves it.
    pub(crate) fn current_dash(&self) -> (std::sync::Arc<[f32]>, f32) {
        self.current_dash.clone()
    }

    /// Set stroke color.
    pub fn set_stroke_color(&mut self, color: Color) {
        self.current_stroke_color = Some(color);
    }

    /// Set fill color.
    pub fn set_fill_color(&mut self, color: Color) {
        self.current_fill_color = Some(color);
    }

    /// Set line width.
    pub fn set_line_width(&mut self, width: f32) {
        self.current_line_width = width;
    }

    /// Set line cap style.
    pub fn set_line_cap(&mut self, cap: LineCap) {
        self.current_line_cap = cap;
    }

    /// Set line join style.
    pub fn set_line_join(&mut self, join: LineJoin) {
        self.current_line_join = join;
    }

    // === Path Construction Operators ===

    /// Move to a point (m operator).
    ///
    /// Begins a new subpath at the specified point.
    pub fn move_to(&mut self, x: f32, y: f32) {
        let point = self.transform_point(x, y);
        if self.path_has_curve {
            self.include_xy(point.x, point.y);
            self.current_point = Some(point);
            self.subpath_start = Some(point);
            return;
        }
        // §8.5.2.1: a moveto right after another starts the subpath at the
        // second; the first drew nothing and is no part of the path.
        if matches!(self.current_operations.last(), Some(PathOperation::MoveTo(..))) {
            self.current_operations.pop();
        }
        self.current_operations
            .push(PathOperation::MoveTo(point.x, point.y));
        self.current_point = Some(point);
        self.subpath_start = Some(point);
    }

    /// Line to a point (l operator).
    ///
    /// Adds a line segment from the current point to the specified point.
    pub fn line_to(&mut self, x: f32, y: f32) {
        let point = self.transform_point(x, y);
        if self.path_has_curve {
            self.include_xy(point.x, point.y);
            self.current_point = Some(point);
            return;
        }
        self.current_operations
            .push(PathOperation::LineTo(point.x, point.y));
        self.current_point = Some(point);
    }

    /// Cubic Bezier curve (c operator).
    ///
    /// Adds a cubic Bezier curve from the current point to (x3, y3),
    /// using (x1, y1) and (x2, y2) as control points.
    pub fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x3: f32, y3: f32) {
        let p1 = self.transform_point(x1, y1);
        let p2 = self.transform_point(x2, y2);
        let p3 = self.transform_point(x3, y3);
        if self.collapse_curves {
            self.note_curve();
            self.include_xy(p1.x, p1.y);
            self.include_xy(p2.x, p2.y);
            self.include_xy(p3.x, p3.y);
            self.current_point = Some(p3);
            return;
        }
        self.current_operations
            .push(PathOperation::CurveTo(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
        self.current_point = Some(p3);
    }

    /// Cubic Bezier curve with first control point = current point (v operator).
    ///
    /// Adds a cubic Bezier curve from the current point to (x3, y3),
    /// using the current point as the first control point and (x2, y2) as the second.
    pub fn curve_to_v(&mut self, x2: f32, y2: f32, x3: f32, y3: f32) {
        let p1 = self.current_point.unwrap_or(Point::new(0.0, 0.0));
        let p2 = self.transform_point(x2, y2);
        let p3 = self.transform_point(x3, y3);
        if self.collapse_curves {
            self.note_curve();
            self.include_xy(p1.x, p1.y);
            self.include_xy(p2.x, p2.y);
            self.include_xy(p3.x, p3.y);
            self.current_point = Some(p3);
            return;
        }
        self.current_operations
            .push(PathOperation::CurveTo(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y));
        self.current_point = Some(p3);
    }

    /// Cubic Bezier curve with second control point = end point (y operator).
    ///
    /// Adds a cubic Bezier curve from the current point to (x3, y3),
    /// using (x1, y1) as the first control point and (x3, y3) as the second.
    pub fn curve_to_y(&mut self, x1: f32, y1: f32, x3: f32, y3: f32) {
        let p1 = self.transform_point(x1, y1);
        let p3 = self.transform_point(x3, y3);
        if self.collapse_curves {
            self.note_curve();
            self.include_xy(p1.x, p1.y);
            self.include_xy(p3.x, p3.y);
            self.current_point = Some(p3);
            return;
        }
        // Second control point equals end point
        self.current_operations
            .push(PathOperation::CurveTo(p1.x, p1.y, p3.x, p3.y, p3.x, p3.y));
        self.current_point = Some(p3);
    }

    /// Rectangle (re operator).
    ///
    /// Adds a complete rectangle subpath.
    pub fn rectangle(&mut self, x: f32, y: f32, width: f32, height: f32) {
        if self.path_has_curve {
            for (cx, cy) in [
                (x, y),
                (x + width, y),
                (x + width, y + height),
                (x, y + height),
            ] {
                let p = self.transform_point(cx, cy);
                self.include_xy(p.x, p.y);
            }
            let start = self.transform_point(x, y);
            self.current_point = Some(start);
            self.subpath_start = Some(start);
            return;
        }
        // Table 59: `re` is a moveto and three linetos round the corners,
        // closed. Under a matrix that rotates or skews, the corners' images
        // are not an axis-aligned box: record them as that subpath.
        if self.ctm.b != 0.0 || self.ctm.c != 0.0 {
            let corners = [
                (x, y),
                (x + width, y),
                (x + width, y + height),
                (x, y + height),
            ];
            let start = self.transform_point(x, y);
            self.current_operations
                .push(PathOperation::MoveTo(start.x, start.y));
            for &(cx, cy) in &corners[1..] {
                let p = self.transform_point(cx, cy);
                self.current_operations
                    .push(PathOperation::LineTo(p.x, p.y));
            }
            self.current_operations.push(PathOperation::ClosePath);
            self.current_point = Some(start);
            self.subpath_start = Some(start);
            return;
        }
        let p1 = self.transform_point(x, y);
        let p2 = self.transform_point(x + width, y + height);

        // Calculate transformed width and height
        let transformed_width = p2.x - p1.x;
        let transformed_height = p2.y - p1.y;

        self.current_operations.push(PathOperation::Rectangle(
            p1.x,
            p1.y,
            transformed_width,
            transformed_height,
        ));

        // Rectangle implicitly closes the subpath
        self.current_point = Some(p1);
        self.subpath_start = Some(p1);
    }

    /// Close the current subpath (h operator).
    ///
    /// Adds a line segment from the current point to the start of the subpath.
    pub fn close_path(&mut self) {
        if !self.path_has_curve {
            self.current_operations.push(PathOperation::ClosePath);
        }
        // Reset current point to subpath start
        if let Some(start) = self.subpath_start {
            self.current_point = Some(start);
        }
    }

    // === Path Painting Operators ===

    /// Stroke the path (S operator).
    pub fn stroke(&mut self) {
        self.finalize_path(true, false, FillRule::NonZero);
    }

    /// Close and stroke the path (s operator).
    pub fn close_and_stroke(&mut self) {
        self.close_path();
        self.stroke();
    }

    /// Fill the path (f or F operator).
    pub fn fill(&mut self, rule: FillRule) {
        self.finalize_path(false, true, rule);
    }

    /// Fill and stroke the path (B operator).
    pub fn fill_and_stroke(&mut self, rule: FillRule) {
        self.finalize_path(true, true, rule);
    }

    /// Close, fill and stroke the path (b operator).
    pub fn close_fill_and_stroke(&mut self, rule: FillRule) {
        self.close_path();
        self.fill_and_stroke(rule);
    }

    /// End path without painting (n operator).
    ///
    /// Used primarily with clipping paths.
    pub fn end_path(&mut self) {
        // Clear current path without creating a PathContent; a `W n` sets
        // the clip from it first.
        if self.path_has_curve {
            if let Some(op) = self.curve_stand_in() {
                self.apply_pending_clip(std::slice::from_ref(&op));
            }
            self.clear_curve_box();
        } else {
            let ops = std::mem::take(&mut self.current_operations);
            self.apply_pending_clip(&ops);
        }
        self.current_point = None;
        self.subpath_start = None;
    }

    // === Clipping Operators ===

    /// Set clipping path using non-zero winding rule (W operator).
    pub fn clip_non_zero(&mut self) {
        // The clip takes effect at the painting operator that ends the path.
        self.pending_clip = true;
    }

    /// Set clipping path using even-odd rule (W* operator).
    pub fn clip_even_odd(&mut self) {
        self.pending_clip = true;
    }

    // === Helper Methods ===

    /// Transform a point using the current CTM.
    fn transform_point(&self, x: f32, y: f32) -> Point {
        self.ctm.transform_point(x, y)
    }

    /// Finalize the current path and add it to the extracted paths.
    fn finalize_path(&mut self, stroke: bool, fill: bool, rule: FillRule) {
        // With curves kept every path with geometry is stored; a collapsed
        // curve leaves none in `current_operations`, so it is counted by the
        // curve it took.
        if !self.current_operations.is_empty() || self.path_has_curve {
            self.painted += 1;
        }
        // A collapsed curve is one stand-in segment. Text layout keeps it
        // only when the box is a table primitive; a marker or a hatch is
        // not a rule and not a rectangle, so dropping it leaves both
        // decisions unchanged. The clip still sees the box.
        let collapsed = self.path_has_curve;
        if collapsed {
            match self.curve_stand_in() {
                Some(op) => {
                    self.current_operations.clear();
                    self.current_operations.push(op);
                },
                None => {
                    self.clear_curve_box();
                    self.current_point = None;
                    self.subpath_start = None;
                    return;
                },
            }
            self.clear_curve_box();
        }
        if self.current_operations.is_empty() {
            return;
        }

        // Compute bounding box
        let bbox = Self::compute_bbox(&self.current_operations);
        let ops = std::mem::take(&mut self.current_operations);
        // The path is painted under the clip in force before it (§8.5.4);
        // a `W` on it changes the clip for what follows. The clip is
        // recorded on the path, for `clip_paths` to apply.
        let clip = self.clip;
        self.apply_pending_clip(&ops);
        // Create PathContent
        let mut path = PathContent::new(bbox);
        path.operations = ops;
        path.clip_box = clip;

        // Set stroke properties
        if stroke {
            path.stroke_color = self.current_stroke_color;
            // The `w` operand is in user space while the path coordinates
            // above were CTM-transformed (§8.4.3.2: the line width is
            // transformed like all other geometry), so `stroke_width` is the
            // drawn thickness, in the space of `bbox` (see
            // `stroke_and_dash_scale`).
            let (width_scale, dash_scale) =
                Self::stroke_and_dash_scale(&path.operations, &self.ctm);
            path.stroke_width = self.current_line_width * width_scale;
            path.line_cap = self.current_line_cap;
            path.line_join = self.current_line_join;
            path.miter_limit = self.current_miter_limit;
            // The dash lengths are in user space like the line width and run
            // along the stroke, so they scale by the stroke's own direction.
            let (array, phase) = &self.current_dash;
            if !array.is_empty() {
                path.dash_pattern =
                    Some((array.iter().map(|d| d * dash_scale).collect(), phase * dash_scale));
            }
        } else {
            path.stroke_color = None;
        }

        // Set fill properties
        if fill {
            path.fill_color = self.current_fill_color;
            path.even_odd_fill = rule == FillRule::EvenOdd;
        } else {
            path.fill_color = None;
        }

        // Attach the active Optional Content Group (PDF "layer") name, if
        // the path was emitted inside a `BDC /OC … EMC` region.
        path.layer = self.current_layer();

        if !(collapsed && !path.is_table_primitive()) {
            self.paths.push(path);
        }

        // Reset state
        self.current_point = None;
        self.subpath_start = None;
    }

    /// How the CTM scales a stroke's thickness and its dash lengths, for the
    /// path `ops` already in device space.
    ///
    /// §8.4.3.2: the width is in user space, so under a matrix that scales x
    /// and y differently a stroke's drawn thickness depends on its
    /// direction: under `2 0 0 1 0 0 cm`, a horizontal rule stays 1 thick and
    /// a vertical one is 2. A path whose line segments all run one way gets
    /// that exact thickness; for device direction (dx, dy) of unit length it
    /// is `hypot(d·dx − c·dy, a·dy − b·dx)`, and the dash lengths, along the
    /// stroke, scale by `|det|` over that. A uniform scale or rotation, and a
    /// path of curves, rectangles or several directions, keep the single
    /// `sqrt(|det|)` scale, which no one number can improve on.
    fn stroke_and_dash_scale(ops: &[PathOperation], ctm: &Matrix) -> (f32, f32) {
        let uniform = ctm.stroke_scale();
        let (a, b, c, d) = (ctm.a, ctm.b, ctm.c, ctm.d);
        let det = (a * d - b * c).abs();
        let is_uniform = ((a * a + b * b) - (c * c + d * d)).abs()
            <= 1e-4 * (a * a + b * b).max(1e-12)
            && (a * c + b * d).abs() <= 1e-4 * (a * a + b * b).max(1e-12);
        if is_uniform || det <= 0.0 || !det.is_finite() {
            return (uniform, uniform);
        }
        let mut dir: Option<(f32, f32)> = None;
        let mut at: Option<(f32, f32)> = None;
        for op in ops {
            match *op {
                PathOperation::MoveTo(x, y) => at = Some((x, y)),
                PathOperation::LineTo(x, y) => {
                    if let Some((x0, y0)) = at {
                        let (dx, dy) = (x - x0, y - y0);
                        let len = dx.hypot(dy);
                        if len > 1e-6 {
                            let u = (dx / len, dy / len);
                            match dir {
                                None => dir = Some(u),
                                // Parallel either way: |cross| near zero.
                                Some(v) if (u.0 * v.1 - u.1 * v.0).abs() <= 1e-3 => {},
                                Some(_) => return (uniform, uniform),
                            }
                        }
                    }
                    at = Some((x, y));
                },
                PathOperation::ClosePath => {},
                PathOperation::CurveTo(..) | PathOperation::Rectangle(..) => {
                    return (uniform, uniform);
                },
            }
        }
        match dir {
            Some((dx, dy)) => {
                let width = (d * dx - c * dy).hypot(a * dy - b * dx);
                if width > 0.0 && width.is_finite() {
                    (width, det / width)
                } else {
                    (uniform, uniform)
                }
            },
            None => (uniform, uniform),
        }
    }

    /// Compute bounding box from path operations.
    fn compute_bbox(operations: &[PathOperation]) -> Rect {
        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;
        let mut max_x = f32::MIN;
        let mut max_y = f32::MIN;

        for op in operations {
            match op {
                PathOperation::MoveTo(x, y) | PathOperation::LineTo(x, y) => {
                    min_x = min_x.min(*x);
                    min_y = min_y.min(*y);
                    max_x = max_x.max(*x);
                    max_y = max_y.max(*y);
                },
                PathOperation::CurveTo(x1, y1, x2, y2, x3, y3) => {
                    for (x, y) in [(*x1, *y1), (*x2, *y2), (*x3, *y3)] {
                        min_x = min_x.min(x);
                        min_y = min_y.min(y);
                        max_x = max_x.max(x);
                        max_y = max_y.max(y);
                    }
                },
                PathOperation::Rectangle(x, y, w, h) => {
                    min_x = min_x.min(*x);
                    min_y = min_y.min(*y);
                    max_x = max_x.max(*x + *w);
                    max_y = max_y.max(*y + *h);
                },
                PathOperation::ClosePath => {},
            }
        }

        if min_x == f32::MAX {
            Rect::new(0.0, 0.0, 0.0, 0.0)
        } else {
            Rect::new(min_x, min_y, max_x - min_x, max_y - min_y)
        }
    }

    /// Whether any curve was replaced by its box, so the paths differ from
    /// the full geometry.
    pub(crate) fn collapsed_any(&self) -> bool {
        self.collapsed_any
    }

    /// Finish extraction and return all extracted paths.
    pub fn finish(self) -> Vec<PathContent> {
        self.paths
    }

    /// How many paths the page paints, the ones a collapsed curve left out
    /// included: the count a parse that keeps curves would store.
    pub(crate) fn painted_count(&self) -> usize {
        self.painted
    }

    /// Get the number of paths extracted so far.
    pub fn path_count(&self) -> usize {
        self.paths.len()
    }

    /// Check if there's a path currently being constructed.
    pub fn has_current_path(&self) -> bool {
        self.path_has_curve || !self.current_operations.is_empty()
    }

    /// The first curve of a collapsed path. Geometry already recorded as
    /// line or rectangle ops is folded into the running box and dropped, so
    /// the stored ops cannot later look like a straight line the curve was
    /// part of.
    fn note_curve(&mut self) {
        if self.path_has_curve {
            return;
        }
        if !self.current_operations.is_empty() {
            let b = Self::compute_bbox(&self.current_operations);
            self.include_xy(b.x, b.y);
            self.include_xy(b.x + b.width, b.y + b.height);
            self.current_operations.clear();
        }
        self.path_has_curve = true;
        self.collapsed_any = true;
    }

    fn include_xy(&mut self, x: f32, y: f32) {
        if !self.bbox_live {
            self.bbox_min_x = x;
            self.bbox_max_x = x;
            self.bbox_min_y = y;
            self.bbox_max_y = y;
            self.bbox_live = true;
            return;
        }
        self.bbox_min_x = self.bbox_min_x.min(x);
        self.bbox_max_x = self.bbox_max_x.max(x);
        self.bbox_min_y = self.bbox_min_y.min(y);
        self.bbox_max_y = self.bbox_max_y.max(y);
    }

    fn clear_curve_box(&mut self) {
        self.path_has_curve = false;
        self.bbox_live = false;
    }

    /// One curve whose control points are the box corners. It is not a
    /// straight line and not a rectangle, and its bbox is the path's bbox,
    /// which is what `compute_bbox` reports for a curve (the controls, not
    /// the flattened curve).
    fn curve_stand_in(&self) -> Option<PathOperation> {
        if !self.bbox_live {
            return None;
        }
        Some(PathOperation::CurveTo(
            self.bbox_min_x,
            self.bbox_min_y,
            self.bbox_max_x,
            self.bbox_min_y,
            self.bbox_max_x,
            self.bbox_max_y,
        ))
    }
}

impl Default for PathExtractor {
    fn default() -> Self {
        Self::new()
    }
}

/// Apply each path's recorded clip (§8.5.4, Table 61): a path whose ink
/// lies wholly outside the box its clip cannot exceed is not drawn and is
/// left out; a path of rectangles is cut to the box. Any other path is kept
/// whole, its points inside its own `bbox`. A stroke's ink reaches half its
/// width past its geometry, so a rule a tenth of a point outside the clip's
/// edge still shows its inner half.
pub(crate) fn clip_paths(paths: Vec<PathContent>) -> Vec<PathContent> {
    paths
        .into_iter()
        .filter_map(|mut path| {
            let Some(clip) = path.clip_box else {
                return Some(path);
            };
            let half = if path.stroke_color.is_some() {
                path.stroke_width / 2.0
            } else {
                0.0
            };
            let b = path.bbox;
            let ink =
                Rect::new(b.x - half, b.y - half, b.width + 2.0 * half, b.height + 2.0 * half);
            intersect_closed(&clip, &ink)?;
            if path
                .operations
                .iter()
                .all(|op| matches!(op, PathOperation::Rectangle(..)))
            {
                path.bbox = intersect_closed(&clip, &b).unwrap_or(b);
                for op in &mut path.operations {
                    if let PathOperation::Rectangle(x, y, w, h) = *op {
                        let r = Rect::new(x.min(x + w), y.min(y + h), w.abs(), h.abs());
                        if let Some(r) = intersect_closed(&clip, &r) {
                            *op = PathOperation::Rectangle(r.x, r.y, r.width, r.height);
                        }
                    }
                }
            }
            Some(path)
        })
        .collect()
}

/// The intersection of two boxes, edges included: a stroke of no width (a
/// vertical rule) still meets the box it lies in. `None` when they are apart.
fn intersect_closed(a: &Rect, b: &Rect) -> Option<Rect> {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.width).min(b.x + b.width);
    let y1 = (a.y + a.height).min(b.y + b.height);
    (x0 <= x1 && y0 <= y1).then(|| Rect::new(x0, y0, x1 - x0, y1 - y0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Paint a rule, a curved marker, a rectangle, a curve after a line and an
    /// unpainted path, with curves collapsed or kept.
    fn painted_paths(collapse: bool) -> PathExtractor {
        let mut e = PathExtractor::new();
        e.set_collapse_curves(collapse);
        e.move_to(10.0, 10.0);
        e.line_to(200.0, 10.0);
        e.stroke();
        e.move_to(50.0, 50.0);
        e.curve_to(52.0, 55.0, 58.0, 55.0, 60.0, 50.0);
        e.fill(FillRule::NonZero);
        e.rectangle(100.0, 100.0, 40.0, 20.0);
        e.fill(FillRule::NonZero);
        e.move_to(300.0, 300.0);
        e.line_to(310.0, 300.0);
        e.curve_to(312.0, 305.0, 318.0, 305.0, 320.0, 300.0);
        e.stroke();
        e.move_to(400.0, 400.0);
        e.end_path();
        e
    }

    /// The rule parse, which drops curves it collapses, still counts every
    /// path a parse keeping curves stores.
    #[test]
    fn test_collapsing_curves_keeps_the_count_of_painted_paths() {
        let kept = painted_paths(false);
        let collapsed = painted_paths(true);
        assert_eq!(kept.painted_count(), kept.path_count());
        assert_eq!(collapsed.painted_count(), kept.path_count());
        assert!(collapsed.path_count() < kept.path_count(), "a curve was dropped");
    }

    /// §8.4.3.2: under a non-uniform matrix a one-direction path takes
    /// the scale across it for its width and along it for its dashes;
    /// several directions keep `sqrt(|det|)`.
    #[test]
    fn test_stroke_and_dash_scale_follow_the_direction() {
        let m = Matrix {
            a: 2.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 0.0,
            f: 0.0,
        };
        let horizontal = [
            PathOperation::MoveTo(0.0, 0.0),
            PathOperation::LineTo(20.0, 0.0),
        ];
        assert_eq!(PathExtractor::stroke_and_dash_scale(&horizontal, &m), (1.0, 2.0));
        let vertical = [
            PathOperation::MoveTo(0.0, 0.0),
            PathOperation::LineTo(0.0, 10.0),
        ];
        assert_eq!(PathExtractor::stroke_and_dash_scale(&vertical, &m), (2.0, 1.0));
        let corner = [
            PathOperation::MoveTo(0.0, 0.0),
            PathOperation::LineTo(20.0, 0.0),
            PathOperation::LineTo(20.0, 10.0),
        ];
        let r = 2f32.sqrt();
        assert_eq!(PathExtractor::stroke_and_dash_scale(&corner, &m), (r, r));
    }

    #[test]
    fn test_path_extractor_new() {
        let extractor = PathExtractor::new();
        assert_eq!(extractor.path_count(), 0);
        assert!(!extractor.has_current_path());
    }

    /// §8.4.3.5/§8.4.3.6: the miter limit and dash pattern reach the path,
    /// and §8.5.3.3: so does the fill rule.
    #[test]
    fn test_dash_miter_limit_and_fill_rule_are_recorded() {
        let mut extractor = PathExtractor::new();
        extractor.set_dash(&[3.0, 1.0], 0.5);
        extractor.set_miter_limit(2.0);
        extractor.move_to(0.0, 0.0);
        extractor.line_to(10.0, 0.0);
        extractor.stroke();
        extractor.rectangle(0.0, 0.0, 5.0, 5.0);
        extractor.fill(FillRule::EvenOdd);
        let paths = extractor.finish();
        assert_eq!(paths[0].dash_pattern, Some((vec![3.0, 1.0], 0.5)));
        assert_eq!(paths[0].miter_limit, 2.0);
        assert!(paths[1].even_odd_fill);
    }

    /// A dash array past the cap is a solid line, not a copy on every path.
    #[test]
    fn test_overlong_dash_array_is_recorded_as_solid() {
        let mut extractor = PathExtractor::new();
        extractor.set_dash(&vec![1.0; MAX_DASH_ENTRIES + 1], 0.0);
        extractor.move_to(0.0, 0.0);
        extractor.line_to(10.0, 0.0);
        extractor.stroke();
        assert_eq!(extractor.finish()[0].dash_pattern, None);
    }

    /// Table 52: a fill before any colour operator is black.
    #[test]
    fn test_initial_fill_colour_is_black() {
        let mut extractor = PathExtractor::new();
        extractor.rectangle(0.0, 0.0, 50.0, 50.0);
        extractor.fill(FillRule::NonZero);
        let paths = extractor.finish();
        assert_eq!(paths[0].fill_color, Some(Color::black()));
    }

    /// §8.5.2.1: a moveto right after another replaces it.
    #[test]
    fn test_consecutive_movetos_keep_the_last() {
        let mut extractor = PathExtractor::new();
        extractor.move_to(0.0, 0.0);
        extractor.move_to(100.0, 100.0);
        extractor.line_to(110.0, 100.0);
        extractor.stroke();
        let paths = extractor.finish();
        assert_eq!(
            paths[0].operations,
            vec![
                PathOperation::MoveTo(100.0, 100.0),
                PathOperation::LineTo(110.0, 100.0)
            ]
        );
    }

    /// Table 59: under a rotation `re` is its four transformed corners; under
    /// an axis-aligned matrix it stays one rectangle.
    #[test]
    fn test_rectangle_under_a_rotation_is_four_corners() {
        let mut extractor = PathExtractor::new();
        extractor.set_ctm(Matrix {
            a: 0.0,
            b: 1.0,
            c: -1.0,
            d: 0.0,
            e: 0.0,
            f: 0.0,
        });
        extractor.rectangle(0.0, 0.0, 10.0, 5.0);
        extractor.stroke();
        let paths = extractor.finish();
        assert_eq!(
            paths[0].operations,
            vec![
                PathOperation::MoveTo(0.0, 0.0),
                PathOperation::LineTo(0.0, 10.0),
                PathOperation::LineTo(-5.0, 10.0),
                PathOperation::LineTo(-5.0, 0.0),
                PathOperation::ClosePath,
            ]
        );
        let mut extractor = PathExtractor::new();
        extractor.rectangle(1.0, 2.0, 10.0, 5.0);
        extractor.stroke();
        assert_eq!(
            extractor.finish()[0].operations,
            vec![PathOperation::Rectangle(1.0, 2.0, 10.0, 5.0)]
        );
    }

    #[test]
    fn test_simple_line_stroke() {
        let mut extractor = PathExtractor::new();

        extractor.move_to(10.0, 10.0);
        extractor.line_to(100.0, 10.0);
        extractor.stroke();

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].operations.len(), 2);
        assert!(paths[0].has_stroke());
        assert!(!paths[0].has_fill());
    }

    #[test]
    fn test_rectangle_fill() {
        let mut extractor = PathExtractor::new();
        extractor.set_fill_color(Color::new(1.0, 0.0, 0.0));

        extractor.rectangle(50.0, 50.0, 100.0, 80.0);
        extractor.fill(FillRule::NonZero);

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].operations.len(), 1);
        assert!(!paths[0].has_stroke());
        assert!(paths[0].has_fill());

        // Check bbox
        assert_eq!(paths[0].bbox.x, 50.0);
        assert_eq!(paths[0].bbox.y, 50.0);
        assert_eq!(paths[0].bbox.width, 100.0);
        assert_eq!(paths[0].bbox.height, 80.0);
    }

    #[test]
    fn test_closed_path() {
        let mut extractor = PathExtractor::new();
        // Set fill color for fill_and_stroke to work
        extractor.set_fill_color(Color::new(0.5, 0.5, 0.5));

        extractor.move_to(0.0, 0.0);
        extractor.line_to(100.0, 0.0);
        extractor.line_to(100.0, 100.0);
        extractor.line_to(0.0, 100.0);
        extractor.close_path();
        extractor.fill_and_stroke(FillRule::NonZero);

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].operations.len(), 5); // MoveTo, 3x LineTo, ClosePath
        assert!(paths[0].has_stroke());
        assert!(paths[0].has_fill());
    }

    #[test]
    fn test_bezier_curve() {
        let mut extractor = PathExtractor::new();

        extractor.move_to(0.0, 0.0);
        extractor.curve_to(25.0, 100.0, 75.0, 100.0, 100.0, 0.0);
        extractor.stroke();

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].operations.len(), 2);
        assert!(matches!(paths[0].operations[1], PathOperation::CurveTo(_, _, _, _, _, _)));
    }

    #[test]
    fn test_multiple_paths() {
        let mut extractor = PathExtractor::new();

        // First path: horizontal line
        extractor.move_to(0.0, 0.0);
        extractor.line_to(100.0, 0.0);
        extractor.stroke();

        // Second path: vertical line
        extractor.move_to(50.0, 0.0);
        extractor.line_to(50.0, 100.0);
        extractor.stroke();

        let paths = extractor.finish();
        assert_eq!(paths.len(), 2);
    }

    #[test]
    fn test_end_path_clears_operations() {
        let mut extractor = PathExtractor::new();

        extractor.move_to(0.0, 0.0);
        extractor.line_to(100.0, 100.0);
        extractor.end_path(); // Should discard the path

        let paths = extractor.finish();
        assert_eq!(paths.len(), 0);
    }

    #[test]
    fn test_line_style_properties() {
        let mut extractor = PathExtractor::new();
        extractor.set_line_width(3.0);
        extractor.set_line_cap(LineCap::Round);
        extractor.set_line_join(LineJoin::Bevel);
        extractor.set_stroke_color(Color::new(0.0, 0.0, 1.0));

        extractor.move_to(0.0, 0.0);
        extractor.line_to(100.0, 100.0);
        extractor.stroke();

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].stroke_width, 3.0);
        assert_eq!(paths[0].line_cap, LineCap::Round);
        assert_eq!(paths[0].line_join, LineJoin::Bevel);
    }

    #[test]
    fn test_ctm_transformation() {
        let mut extractor = PathExtractor::new();

        // Set a translation matrix (move everything by 50, 50)
        extractor.set_ctm(Matrix::translation(50.0, 50.0));

        extractor.move_to(0.0, 0.0);
        extractor.line_to(100.0, 0.0);
        extractor.stroke();

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);

        // Check that the first operation was transformed
        if let PathOperation::MoveTo(x, y) = paths[0].operations[0] {
            assert_eq!(x, 50.0);
            assert_eq!(y, 50.0);
        } else {
            panic!("Expected MoveTo operation");
        }
    }

    #[test]
    fn test_bbox_calculation() {
        let mut extractor = PathExtractor::new();

        // Create a path with known bounds
        extractor.move_to(10.0, 20.0);
        extractor.line_to(110.0, 20.0);
        extractor.line_to(110.0, 120.0);
        extractor.line_to(10.0, 120.0);
        extractor.close_path();
        extractor.stroke();

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);

        let bbox = &paths[0].bbox;
        assert_eq!(bbox.x, 10.0);
        assert_eq!(bbox.y, 20.0);
        assert_eq!(bbox.width, 100.0);
        assert_eq!(bbox.height, 100.0);
    }

    #[test]
    fn test_curve_to_v() {
        let mut extractor = PathExtractor::new();

        extractor.move_to(0.0, 0.0);
        extractor.curve_to_v(50.0, 100.0, 100.0, 0.0);
        extractor.stroke();

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);

        // The v operator uses current point as first control point
        if let PathOperation::CurveTo(x1, y1, _, _, _, _) = paths[0].operations[1] {
            assert_eq!(x1, 0.0);
            assert_eq!(y1, 0.0);
        }
    }

    #[test]
    fn test_curve_to_y() {
        let mut extractor = PathExtractor::new();

        extractor.move_to(0.0, 0.0);
        extractor.curve_to_y(50.0, 100.0, 100.0, 0.0);
        extractor.stroke();

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);

        // The y operator uses end point as second control point
        if let PathOperation::CurveTo(_, _, x2, y2, x3, y3) = paths[0].operations[1] {
            assert_eq!(x2, x3);
            assert_eq!(y2, y3);
        }
    }

    #[test]
    fn test_fill_even_odd() {
        let mut extractor = PathExtractor::new();
        extractor.set_fill_color(Color::new(0.0, 1.0, 0.0));

        extractor.rectangle(0.0, 0.0, 100.0, 100.0);
        extractor.fill(FillRule::EvenOdd);

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);
        assert!(paths[0].has_fill());
    }

    #[test]
    fn test_close_and_stroke() {
        let mut extractor = PathExtractor::new();

        extractor.move_to(0.0, 0.0);
        extractor.line_to(100.0, 0.0);
        extractor.line_to(50.0, 100.0);
        extractor.close_and_stroke(); // Should add ClosePath and stroke

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);
        // Operations: MoveTo, LineTo, LineTo, ClosePath
        assert_eq!(paths[0].operations.len(), 4);
        assert!(matches!(paths[0].operations[3], PathOperation::ClosePath));
    }

    #[test]
    fn test_update_from_state() {
        let mut extractor = PathExtractor::new();

        let mut state = GraphicsState::new();
        state.line_width = 5.0;
        state.line_cap = 1; // Round
        state.line_join = 2; // Bevel
        state.stroke_color_rgb = (1.0, 0.0, 0.0);
        state.fill_color_rgb = (0.0, 1.0, 0.0);

        extractor.update_from_state(&state);

        extractor.rectangle(0.0, 0.0, 100.0, 100.0);
        extractor.fill_and_stroke(FillRule::NonZero);

        let paths = extractor.finish();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].stroke_width, 5.0);
        assert_eq!(paths[0].line_cap, LineCap::Round);
        assert_eq!(paths[0].line_join, LineJoin::Bevel);
    }

    #[test]
    fn test_pop_xobject_marks_as_processed() {
        let mut ext = PathExtractor::new();
        let r = crate::object::ObjectRef::new(42, 0);

        assert!(ext.can_process_xobject(r));
        ext.push_xobject(r);
        ext.pop_xobject(); // success path
        assert!(
            !ext.can_process_xobject(r),
            "Successfully processed XObject should be permanently skipped"
        );
    }

    #[test]
    fn test_pop_xobject_failed_allows_retry() {
        let mut ext = PathExtractor::new();
        let r = crate::object::ObjectRef::new(42, 0);

        assert!(ext.can_process_xobject(r));
        ext.push_xobject(r);
        ext.pop_xobject_failed(); // failure path
        assert!(ext.can_process_xobject(r), "Failed XObject should be retryable");
    }

    #[test]
    fn test_oc_layer_truncate_isolates_unbalanced_xobject() {
        // A page-level `/OC` region is active; we then descend into a Form
        // XObject that opens a `/OC` marker but (malformed) never closes it.
        // `truncate_oc_layers` back to the entry depth must drop the leaked
        // entry so the caller's next path keeps the page-level layer rather
        // than inheriting the XObject's.
        let mut ext = PathExtractor::new();
        ext.set_stroke_color(Color::black());

        ext.push_oc_layer(Some("A-GRID".to_string())); // page-level BDC /OC
        let base = ext.oc_layer_depth();

        // Inside the XObject: opens its own region but leaves it dangling.
        ext.push_oc_layer(Some("S-COLS".to_string()));
        ext.move_to(0.0, 0.0);
        ext.line_to(10.0, 0.0);
        ext.stroke(); // belongs to the XObject's S-COLS
                      // (no matching EMC — simulates a malformed XObject stream)
        ext.truncate_oc_layers(base); // XObject returns

        ext.move_to(0.0, 20.0);
        ext.line_to(10.0, 20.0);
        ext.stroke(); // back at page scope → A-GRID, not S-COLS

        let paths = ext.finish();
        assert_eq!(paths.len(), 2);
        assert_eq!(paths[0].layer.as_deref(), Some("S-COLS"));
        assert_eq!(paths[1].layer.as_deref(), Some("A-GRID"));
    }

    #[test]
    fn test_oc_layer_effective_is_o1_top_of_stack() {
        // push_oc_layer pre-resolves the effective layer, so a non-OC `BMC`
        // nested inside an `/OC` region inherits the OCG name and the top of
        // the stack is always the active layer.
        let mut ext = PathExtractor::new();
        ext.push_oc_layer(Some("A-WALL".to_string())); // BDC /OC
        ext.push_oc_layer(None); // BMC /Span (non-OC) inherits A-WALL
        assert_eq!(ext.current_layer().as_deref(), Some("A-WALL"));
        ext.pop_oc_layer();
        ext.pop_oc_layer();
        assert_eq!(ext.current_layer(), None);
    }

    /// A curve path kept for text layout is judged by the same line, rectangle,
    /// and table-primitive predicates as the full geometry. A small marker is
    /// none of those and is dropped. A move, a curve, and a line stay a curve:
    /// the line segment must not become the whole path.
    #[test]
    fn test_collapsed_curves_match_rule_and_box_predicates() {
        fn paint(collapse: bool, draw: &impl Fn(&mut PathExtractor)) -> Vec<PathContent> {
            let mut extractor = PathExtractor::new();
            extractor.set_collapse_curves(collapse);
            draw(&mut extractor);
            extractor.finish()
        }

        fn flags(path: &PathContent) -> (bool, bool, bool, bool, bool) {
            (
                path.is_straight_line(),
                path.is_horizontal_line(2.0),
                path.is_vertical_line(2.0),
                path.is_rectangle(),
                path.is_table_primitive(),
            )
        }

        fn assert_same(draw: &impl Fn(&mut PathExtractor)) {
            let full = paint(false, draw);
            let collapsed = paint(true, draw);
            assert_eq!(full.len(), collapsed.len());
            for (full_path, collapsed_path) in full.iter().zip(collapsed.iter()) {
                assert_eq!(flags(full_path), flags(collapsed_path));
                assert_eq!(full_path.rendered_bbox(), collapsed_path.rendered_bbox());
            }
        }

        assert_same(&|extractor| {
            extractor.move_to(10.0, 20.0);
            extractor.line_to(90.0, 20.0);
            extractor.stroke();
        });
        assert_same(&|extractor| {
            extractor.rectangle(10.0, 30.0, 40.0, 25.0);
            extractor.fill(FillRule::NonZero);
        });

        // Control points span 100 by 80. The box is a table primitive; the
        // path is not a line and not a rectangle.
        let blob_draw = |extractor: &mut PathExtractor| {
            extractor.move_to(0.0, 0.0);
            extractor.curve_to(25.0, 80.0, 75.0, 80.0, 100.0, 40.0);
            extractor.curve_to(75.0, 0.0, 25.0, 0.0, 0.0, 0.0);
            extractor.fill(FillRule::NonZero);
        };
        assert_same(&blob_draw);
        let blob = paint(true, &blob_draw);
        assert_eq!(blob.len(), 1);
        assert!(!blob[0].is_straight_line());
        assert!(!blob[0].is_rectangle());
        assert!(blob[0].is_table_primitive());

        // A 2 by 2 filled marker is not a ruling and not a mid-size box.
        let marker = |extractor: &mut PathExtractor| {
            extractor.move_to(10.0, 10.0);
            extractor.curve_to(10.5, 11.0, 11.5, 11.0, 12.0, 10.0);
            extractor.curve_to(11.5, 9.0, 10.5, 9.0, 10.0, 10.0);
            extractor.fill(FillRule::NonZero);
        };
        let full_marker = paint(false, &marker);
        let collapsed_marker = paint(true, &marker);
        assert_eq!(full_marker.len(), 1);
        assert!(!full_marker[0].is_straight_line());
        assert!(!full_marker[0].is_horizontal_line(2.0));
        assert!(!full_marker[0].is_vertical_line(2.0));
        assert!(!full_marker[0].is_rectangle());
        assert!(!full_marker[0].is_table_primitive());
        assert!(collapsed_marker.is_empty());

        // The marker is dropped; the rule that follows it is kept whole.
        let mixed = |extractor: &mut PathExtractor| {
            marker(extractor);
            extractor.move_to(10.0, 40.0);
            extractor.line_to(90.0, 40.0);
            extractor.stroke();
        };
        let full_mixed = paint(false, &mixed);
        let collapsed_mixed = paint(true, &mixed);
        assert_eq!(full_mixed.len(), 2);
        assert_eq!(collapsed_mixed.len(), 1);
        assert_eq!(flags(&full_mixed[1]), flags(&collapsed_mixed[0]));
        assert_eq!(full_mixed[1].rendered_bbox(), collapsed_mixed[0].rendered_bbox());

        // `m c l` must stay a curve. Keeping the line ops alone would invent
        // a straight rule the page did not draw.
        let seam = |extractor: &mut PathExtractor| {
            extractor.move_to(0.0, 50.0);
            extractor.curve_to(10.0, 80.0, 20.0, 80.0, 30.0, 50.0);
            extractor.line_to(120.0, 50.0);
            extractor.stroke();
        };
        assert_same(&seam);
        let collapsed_seam = paint(true, &seam);
        assert_eq!(collapsed_seam.len(), 1);
        assert!(!collapsed_seam[0].is_straight_line());
        assert!(!collapsed_seam[0].is_rectangle());
        assert!(collapsed_seam[0]
            .operations
            .iter()
            .any(|op| matches!(op, PathOperation::CurveTo(..))));
    }
}
