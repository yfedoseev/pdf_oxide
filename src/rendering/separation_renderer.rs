//! Separation plate renderer.
//!
//! Renders individual ink separation plates as grayscale images where
//! pixel intensity represents the tint percentage of that ink at each point.
//! Used in prepress workflows, ink coverage analysis, and ML pipelines
//! that process packaging/label PDFs.
//!
//! # ICCBased heuristic
//!
//! When a fill color space resolves to an `ICCBased` array, this renderer
//! does **not** parse the embedded ICC profile. Instead it inspects the
//! component count of the current fill/stroke color: a 4-component
//! `ICCBased` space is treated as CMYK (component order C, M, Y, K), a
//! 3-component space as DeviceRGB and a 1-component space as DeviceGray,
//! which separate into process ink (§10.3.3, §10.3.4). This matches
//! the convention used by Adobe Illustrator and InDesign when exporting
//! to PDF/X-1a and PDF/X-4 with CMYK working spaces. PDFs that rely on
//! lab-CMYK profile interpretation for separation routing are out of
//! scope for this renderer; they are rare in prepress workflows that
//! ship separated artwork.
//!
//! # Images
//!
//! Raster image XObjects (`Do` with `Subtype /Image`) are routed into
//! separation plates per ISO 32000-1 §8.9:
//!
//! - **DeviceCMYK** and **ICCBased N=4** images: per-pixel C / M / Y / K
//!   samples route to the Cyan / Magenta / Yellow / Black plates. JPEG-
//!   encoded streams decode through `PdfImage::jpeg_samples`, which
//!   preserves the Adobe APP14 inversion semantics so plate values are
//!   physical ink coverage (0 = no ink, 255 = full).
//! - **Separation /\<spot-ink\>**: the single sample channel routes to
//!   the named spot plate.
//! - **DeviceN [\<ink1\> \<ink2\> …]**: each sample channel routes to its
//!   named plate; the `tintTransform` function is not consulted —
//!   samples go directly to plates, which is the standard prepress
//!   per-plate routing convention.
//! - **Image masks** (`/ImageMask true`): the 1-bpc samples are a
//!   stencil through which the current non-stroking colour is painted.
//!   Per-plate routing uses the same `resolve_side` decision tree as
//!   vector fills, so `/All`, `/None`, and spot/process semantics match
//!   the rest of the renderer.
//! - **DeviceRGB / DeviceGray / ICCBased N∈{1,3}** images: separated into
//!   process ink as paints in these spaces are.
//! - **Indexed** images: each sample as the palette's entry, in the space of
//!   the palette.
//! - **JPX (JPEG 2000)** images need the `jpeg2000` feature; without it they
//!   are reported and left off.
//!
//! An image takes away the inks it has no samples of, unless it overprints
//! (§11.7.4.3, Table 149), and leaves every plate as it is where its own
//! `/Mask` or `/SMask` hides it.
//!
//! ICC profiles (per-image and document `/OutputIntents`) and TRC /
//! BG / UCR functions are **not** consulted when routing image samples
//! to plates; samples are written verbatim. The plate is an absolute
//! ink-coverage measurement independent of any colour-management
//! transform.
//!
//! Spot / DeviceN ink *declarations* in nested Form XObject `/Resources`
//! are surfaced as plates via
//! [`crate::document::PdfDocument::get_page_inks_deep`] even when the
//! form's local content stream doesn't paint them.
//!
//! # Limitations
//!
//! These are left out, and all but annotations reported:
//!
//! - **Images that cannot be decoded.**
//! - Inside a Type 3 glyph of a page made the first way of "Transparency"
//!   below: **shadings, patterns, inline images, and images whose space is
//!   CalGray, CalRGB or Lab**.
//! - **Page annotations.** [`render_separations`] renders only the
//!   page's content stream, in contrast to [`super::page_renderer`], which
//!   composites annotation appearances on top of the page.
//!
//! On a composited page a shading in inks has its tints, and one in another
//! space, a tiling pattern, or an image that has no inks the process ink of the
//! colours it shows. One given in inks all the same, as a tiling pattern may
//! be, is reported.
//!
//! These are intentional v1 omissions: the primary use case is
//! vector and image-based prepress artwork (dielines, varnish layers,
//! spot-PMS text and shapes, CMYK photographs, spot-ink-tinted images).
//!
//! # Transparency
//!
//! A page whose content sets an alpha, a blend mode other than `Normal` or a
//! soft mask, or overprints around an isolated or a knockout group, is
//! composited ink by ink (`render_plates_via_composite`, §11.3, §11.7.3,
//! §11.7.4), and so is one that shows a shading, a pattern, an inline image or
//! an image in a space without inks. Any other page takes the per-plate walker, where every paint is opaque ink coverage.
//!
//! # Overprint
//!
//! The renderer implements the per-plate overprint model defined in
//! ISO 32000-1 §11.7.4 ("Overprint Control"). The ExtGState entries
//! `/OP` (stroke), `/op` (non-stroke), and `/OPM` (overprint mode) are
//! parsed and applied to the graphics state.
//!
//! - **Default (`OP = false`):** for every plate, the spec rule "areas
//!   of unspecified colorants are erased (painted with a tint value of
//!   0.0)" applies. A DeviceCMYK fill knocks out underlying Cyan,
//!   Magenta, Yellow, Black, *and* any spot inks within its shape; a
//!   Separation `/Pantone-185` fill knocks out underlying process and
//!   other-spot plates within its shape. This is the standard
//!   per-plate prepress convention.
//! - **`OP = true`:** plates outside the source's colorant set are left
//!   untouched. Designers use this to overlay spot inks on process
//!   backgrounds without knocking them out (the typical packaging /
//!   label authoring workflow).
//! - **`OPM = 1` (Adobe nonzero overprint):** when the source colour
//!   space is DeviceCMYK and overprint is enabled, a component value of
//!   exactly `0.0` is treated as "colorant not specified" — the
//!   matching plate is left untouched. Per §11.7.4.3, OPM applies only
//!   to DeviceCMYK sources; Separation and DeviceN content is
//!   unaffected by OPM and routes through OP/op alone.
//!
//! Overprint state participates in `q`/`Q` save/restore via the existing
//! graphics-state stack and propagates into Form XObjects per §8.10.1.
//! The decision happens in `resolve_side`, which returns either
//! `PaintAction::Paint(tint)` (write tint into the plate; 0.0 = knockout)
//! or `PaintAction::Skip` (leave the plate untouched). Spot/DeviceN
//! sources route to their named plates regardless of overprint, matching
//! the inherent behavior of real separation devices.
#![allow(
    clippy::field_reassign_with_default,
    clippy::ptr_arg,
    clippy::only_used_in_recursion
)]

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use tiny_skia::{FillRule, Mask, PathBuilder, Pixmap, Transform};

use crate::content::graphics_state::{GraphicsState, GraphicsStateStack, Matrix};
use crate::content::operators::{Operator, TextElement};
use crate::content::parser::parse_content_stream;
use crate::document::{InksFound, PdfDocument};
use crate::error::{Error, Result};
use crate::fonts::FontInfo;
use crate::object::{Object, ObjectRef};

use super::ext_gstate::{parse_ext_g_state_inner, ParsedExtGState};
use super::page_renderer::page_group_is_knockout;
use super::resolution::{
    InkName, PaintBackend, PaintIntent, PaintKind, PaintSide, ResolutionContext,
    ResolutionPipeline, SeparationBackend, SeparationSurface,
};
use super::text_rasterizer::TextRasterizer;
use super::{device_bounds_rasterizable, guarded_fill_path, guarded_stroke_path};
use crate::rendering::resolution::{DeviceColor, LogicalColor};
use smallvec::SmallVec;

/// A rendered separation plate for a single ink.
///
/// The pixel convention is **ML/QC-friendly**: `value == ink coverage`.
/// 0 means no ink on paper at that pixel, 255 means full tint coverage.
/// To display the plate as black ink on white paper (prepress viewer
/// convention) invert before showing: `display = 255 - value`.
#[derive(Debug, Clone)]
pub struct SeparationPlate {
    /// Ink name (e.g., "Cyan", "PANTONE 185 C", "Dieline").
    pub ink_name: String,
    /// Grayscale pixel data, row-major, top-left origin.
    /// 0 = no ink, 255 = full tint. `data.len() == width * height`.
    pub data: Vec<u8>,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
}

/// Plates [`render_separations`] makes for one page.
const MAX_SEPARATION_PLATES: usize = 256;

/// Render all separation plates for a page.
///
/// Returns one [`SeparationPlate`] per ink. Process inks (Cyan, Magenta,
/// Yellow, Black) are always emitted; if the page uses no CMYK content
/// those plates will be all-zero. Spot inks are emitted only when the
/// page's resource dictionary declares a `Separation` or `DeviceN` colour
/// space that names them.
///
/// Each plate is a grayscale image where pixel intensity equals the
/// tint percentage of that ink (255 = full tint, 0 = no ink).
///
/// # Performance
///
/// The content stream is parsed **once** and the operator walk dispatches
/// paint operations to all referenced plates in parallel. Form XObjects
/// are also recursed into once per page. Unreferenced inks short-circuit
/// to an all-zero plate before any pixmap is allocated.
pub fn render_separations(
    doc: &PdfDocument,
    page_num: usize,
    dpi: u32,
) -> Result<Vec<SeparationPlate>> {
    let _sink = doc.sink_scope();
    let _page = doc.page_warning_scope(page_num);
    let found = doc.find_page_inks(page_num)?;
    let mut inks = page_inks(&found);
    if inks.is_empty() {
        return Ok(Vec::new());
    }
    // With overprint off, painting in one ink erases the painted area on
    // every other plate (§11.7.4), so a page costs its paint operators times
    // its inks. Annex C limits `DeviceN` to 32 colorants and a press prints a
    // handful; the plates past `MAX_SEPARATION_PLATES` are left out, loudly.
    if inks.len() > MAX_SEPARATION_PLATES {
        // The process plates are kept whatever their place in the list; the
        // spot plates past the limit are the ones left out.
        let is_process =
            |ink: &String| matches!(ink.as_str(), "Cyan" | "Magenta" | "Yellow" | "Black");
        let process = inks.iter().filter(|i| is_process(i)).count();
        let mut spots_kept = 0;
        let mut dropped = Vec::new();
        inks.retain(|ink| {
            if is_process(ink) {
                return true;
            }
            spots_kept += 1;
            let keep = process + spots_kept <= MAX_SEPARATION_PLATES;
            if !keep {
                dropped.push(ink.clone());
            }
            keep
        });
        let message = format!(
            "page {page_num} names {} inks; plates are made for the first \
             {MAX_SEPARATION_PLATES}, and these are left out: {}",
            MAX_SEPARATION_PLATES + dropped.len(),
            dropped.join(", ")
        );
        log::warn!("{message}");
        doc.push_structured_warning(crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::ContentSkipped,
            page: Some(page_num),
            message,
            spec_section: Some("11.7.4"),
        });
    }

    // Pre-parse the content stream once to detect which inks are actually
    // referenced. Plates for unreferenced inks short-circuit to an empty
    // pixmap and skip the per-plate operator walk entirely (O6).
    let referenced = collect_referenced_inks(doc, page_num, &found)?;

    render_plates_for_inks(doc, page_num, dpi, &inks, &referenced)
}

/// Render a single ink separation plate for a page.
///
/// Returns a grayscale image where pixel intensity = tint percentage
/// of the named ink. If the ink is not present on the page, the plate
/// is all zeros.
///
/// This is a thin wrapper over the multi-ink path; if you need every
/// plate on a page, call [`render_separations`] instead — it walks the
/// content stream once for all inks together.
pub fn render_separation(
    doc: &PdfDocument,
    page_num: usize,
    ink_name: &str,
    dpi: u32,
) -> Result<SeparationPlate> {
    // Always walk operators for the requested ink — the per-page short-circuit
    // in [`render_separations`] is an optimisation that scans the resource
    // declarations to skip inks that are *definitely* unused. For the single-ink
    // entry point the caller has already named the ink they want, and the
    // scanner can miss inks reached via DefaultRGB/DefaultGray remapping
    // through colour operators like `rg`/`g`. Treat the named ink as referenced
    // and let the operator walk produce an honest plate.
    let inks = vec![ink_name.to_string()];
    let referenced = inks.clone();
    let mut plates = render_plates_for_inks(doc, page_num, dpi, &inks, &referenced)?;
    plates
        .pop()
        .ok_or_else(|| Error::InvalidPdf("render_separation: no plate produced".to_string()))
}

/// Core multi-ink rendering: allocate one pixmap per referenced ink,
/// walk the content stream once, and extract grayscale data from each.
///
/// A page that [`page_applies_transparency`] finds must be composited is made
/// ink by ink with the page renderer (§11.7.3, §11.7.4.2); on any other each
/// paint is opaque and is drawn onto the plates themselves.
fn render_plates_for_inks(
    doc: &PdfDocument,
    page_num: usize,
    dpi: u32,
    inks: &[String],
    referenced: &[String],
) -> Result<Vec<SeparationPlate>> {
    let _sink = doc.sink_scope();
    let _page = doc.page_warning_scope(page_num);
    let _plate_work = PlateWorkScope::begin();
    // The walker below knows opaque paints only, and not all of them.
    let resources = doc.get_page_resources(page_num)?;
    if page_applies_transparency(doc, page_num, &resources) {
        return render_plates_via_composite(doc, page_num, dpi, inks, referenced);
    }

    let (width, height, base_transform) = compute_page_extent(doc, page_num, dpi, inks.len())?;

    // Partition inks into "needs rendering" vs "short-circuit to empty plate".
    // We track the original index so the output order matches `inks`.
    let mut render_indices: Vec<usize> = Vec::new();
    let mut empty_indices: Vec<usize> = Vec::new();
    for (i, ink) in inks.iter().enumerate() {
        if referenced.iter().any(|r| r == ink) {
            render_indices.push(i);
        } else {
            empty_indices.push(i);
        }
    }

    // Build pixmaps and a parallel `target_inks` slice for the inks we
    // actually need to walk operators for.
    let mut pixmaps: Vec<Pixmap> = Vec::with_capacity(render_indices.len());
    for _ in &render_indices {
        let pixmap = Pixmap::new(width, height)
            .ok_or_else(|| Error::InvalidPdf("Failed to create separation pixmap".to_string()))?;
        pixmaps.push(pixmap);
    }
    let target_inks: Vec<&str> = render_indices.iter().map(|&i| inks[i].as_str()).collect();

    if !pixmaps.is_empty() {
        let color_spaces = load_color_spaces(doc, &resources)?;
        let mut fonts = FontsInReach::default();
        fonts.add(doc, &resources);
        let text_rasterizer = TextRasterizer::new();

        let content_data = doc.cached_page_content(page_num)?;
        let operators = parse_content_stream(&content_data)?;

        // Same baseline the composite renderer uses (§8.11.4): the document's
        // own /OCProperties /D BaseState//ON//OFF configuration. Computed here
        // rather than passed in, because the separation entry points take no
        // render options — and the defect this closes is a layer the *document*
        // hides being counted as ink.
        let excluded_layers = crate::optional_content::default_off_groups(doc);

        let mut ctx = SeparationContext {
            doc,
            text_rasterizer: &text_rasterizer,
            fonts: Arc::new(fonts),
            excluded_layers: &excluded_layers,
            text_clip: None,
            clip_levels: 0,
            form_depth: 0,
            forms_drawn: 0,
            active_forms: Vec::new(),
            form_skip_reported: false,
            type3_depth: 0,
            type3_glyphs_drawn: 0,
            type3_budget_reported: false,
            type3_depth_reported: false,
            type3_dicts: HashMap::new(),
        };

        execute_separation_operators(
            &mut pixmaps,
            base_transform,
            &operators,
            &mut ctx,
            &resources,
            &color_spaces,
            None,
            &target_inks,
            None,
        )?;
    }

    // Re-assemble in original ink order: empty plates for unreferenced
    // inks, extracted R channel for rendered ones.
    let pixel_count = (width as usize) * (height as usize);
    let mut result: Vec<Option<SeparationPlate>> = (0..inks.len()).map(|_| None).collect();

    for (k, &i) in render_indices.iter().enumerate() {
        let mut data = vec![0u8; pixel_count];
        let rgba = pixmaps[k].data();
        for j in 0..pixel_count {
            data[j] = rgba[j * 4];
        }
        result[i] = Some(SeparationPlate {
            ink_name: inks[i].clone(),
            data,
            width,
            height,
        });
    }
    for &i in &empty_indices {
        result[i] = Some(SeparationPlate {
            ink_name: inks[i].clone(),
            data: vec![0u8; pixel_count],
            width,
            height,
        });
    }

    Ok(result
        .into_iter()
        .map(|o| o.expect("plate filled"))
        .collect())
}

/// Composite-then-separate path, for the pages that
/// [`page_applies_transparency`] picks.
///
/// ISO 32000-1 §11.7.3 — composite the §11.4 transparency model in the
/// process blend space (CMYK), with spot lanes riding alongside per
/// §11.7.3 / §11.7.4.2, then extract per-plate output for the
/// requested ink set per §10.5. Concretely:
///
/// 1. Drive the page renderer's composite path with
///    `force_cmyk_sidecar = true` so the §11.4 buffer survives the
///    render regardless of `OutputIntent` presence.
/// 2. Harvest the populated sidecar
///    ([`PageRenderer::take_cmyk_sidecar`]).
/// 3. For each requested ink: if it matches a process colorant
///    ("Cyan", "Magenta", "Yellow", "Black") read the CMYK channel
///    from `process_plate`; otherwise look up the spot plane from
///    `spot_plate`. Inks neither named in the sidecar's spot set nor
///    matching a process colorant produce an all-zero plate (the
///    §8.6.6.3 "no plate" semantic).
///
/// The `referenced` set is honoured for the same short-circuit the
/// per-plate path uses — an ink that is not referenced on the page
/// produces an all-zero plate without consulting the sidecar.
fn render_plates_via_composite(
    doc: &PdfDocument,
    page_num: usize,
    dpi: u32,
    inks: &[String],
    referenced: &[String],
) -> Result<Vec<SeparationPlate>> {
    use crate::rendering::page_renderer::{PageRenderer, RenderOptions};

    // Every ink becomes a plate the size of the raster, so the raster budget
    // is shared among them, as on the per-plate path.
    let mut options = RenderOptions::with_dpi(dpi).as_raw();
    options.max_output_pixels =
        crate::rendering::page_renderer::DEFAULT_MAX_OUTPUT_PIXELS / inks.len().max(1) as u64;
    // The plates hold the page's content, on either route.
    options.render_annotations = false;
    // A plate holds the ink of a line as it is, also on an opaque page; the
    // floor is there to keep it readable on a screen.
    options.thin_lines_at_least_one_pixel = false;
    let mut renderer = PageRenderer::new(options);
    renderer.force_cmyk_sidecar = true;
    let rendered = renderer.render_page(doc, page_num)?;
    let width = rendered.width;
    let height = rendered.height;
    let pixel_count = (width as usize) * (height as usize);

    // Without a sidecar the plates are bare.
    let sidecar = renderer.take_cmyk_sidecar();
    let mut plates: Vec<SeparationPlate> = Vec::with_capacity(inks.len());
    for ink in inks {
        let mut data = vec![0u8; pixel_count];
        // §8.6.6.3 "no plate" branch — unreferenced inks short-circuit.
        if !referenced.iter().any(|r| r == ink) {
            plates.push(SeparationPlate {
                ink_name: ink.clone(),
                data,
                width,
                height,
            });
            continue;
        }
        if let Some(s) = sidecar.as_ref() {
            if matches!(ink.as_str(), "Cyan" | "Magenta" | "Yellow" | "Black") {
                if let Some(plate) = s.process_plate(ink) {
                    data = plate;
                }
            } else if let Some(lane) = s.spot_plate(ink) {
                data = lane.to_vec();
            }
        }
        plates.push(SeparationPlate {
            ink_name: ink.clone(),
            data,
            width,
            height,
        });
    }
    Ok(plates)
}

/// Collect all ink names present on a page.
///
/// CMYK is always returned regardless of whether the page actually uses
/// CMYK content; unused process plates are filtered out by the per-plate
/// short-circuit in [`render_separations`].
///
/// Spot inks come from [`PdfDocument::get_page_inks_deep`], which walks
/// the page's content stream into nested Form XObjects (§8.10) so spots
/// declared in form-local resources are discovered.
fn page_inks(found: &InksFound) -> Vec<String> {
    let mut inks = vec![
        "Cyan".to_string(),
        "Magenta".to_string(),
        "Yellow".to_string(),
        "Black".to_string(),
    ];

    for ink in &found.names {
        if !inks.contains(ink) {
            inks.push(ink.clone());
        }
    }

    inks
}

/// Walk the content stream (and any Form XObjects it references) and
/// collect every ink name that could possibly appear on the page.
fn collect_referenced_inks(
    doc: &PdfDocument,
    page_num: usize,
    found: &InksFound,
) -> Result<Vec<String>> {
    let resources = doc.get_page_resources(page_num)?;
    let color_spaces = load_color_spaces(doc, &resources)?;
    let content_data = doc.cached_page_content(page_num)?;
    let operators = parse_content_stream(&content_data)?;
    let mut referenced: Vec<String> = Vec::new();
    let mut visited = HashSet::new();
    let mut colour_set = vec![ColourSet::default()];
    scan_operators_for_inks(
        &operators,
        doc,
        &resources,
        &color_spaces,
        &mut referenced,
        &mut visited,
        &mut colour_set,
    )?;
    // §9.6.5: a glyph description may set any colour its resources have.
    if found.has_drawn_fonts {
        push_process_inks(&mut referenced);
        found
            .names
            .iter()
            .for_each(|ink| push_ink(ink, &mut referenced));
    }
    Ok(referenced)
}

/// Whether the page's content must be composited to know its ink: it sets a
/// graphics state that makes a paint transparent; or overprints with an isolated
/// or a knockout group on the page, whose paints have only the group, or what
/// is under it, under them (§11.4.5, §11.4.6); or has an image with an opacity
/// of its own beside a knockout group, in which it replaces what it does not
/// hide; or shows what the walker leaves out, a shading, a pattern or an image
/// in a space without inks, or an inline image, whose space is not looked at.
/// Otherwise its groups, opaque and Normal, show what their paints show drawn
/// straight onto the page, and an image's own mask is the walker's to apply.
/// Content that cannot be read is composited; a form nested too deep to be drawn
/// on either route is not looked at.
fn page_applies_transparency(doc: &PdfDocument, page_num: usize, resources: &Object) -> bool {
    let mut search = TransparencySearch::default();
    let content = doc
        .cached_page_content(page_num)
        .and_then(|content| parse_content_stream(&content));
    match content {
        Ok(operators) => search.look_at(&operators, doc, resources, 0),
        Err(_) => search.is_transparent = true,
    }
    let is_knockout = search.is_knockout || page_group_is_knockout(doc, page_num);
    search.is_transparent
        || (search.overprints && (search.is_isolated || is_knockout))
        || (search.has_soft_image && is_knockout)
}

/// What [`page_applies_transparency`] has found in the content streams it has
/// looked at.
#[derive(Default)]
struct TransparencySearch {
    is_transparent: bool,
    overprints: bool,
    is_isolated: bool,
    is_knockout: bool,
    has_soft_image: bool,
    /// The forms looked into, each with the least depth it was reached at: one
    /// first met too deep to follow all it draws is looked into again.
    visited: HashMap<ObjectRef, u32>,
}

impl TransparencySearch {
    fn look_at(
        &mut self,
        operators: &[Operator],
        doc: &PdfDocument,
        resources: &Object,
        depth: u32,
    ) {
        // A form deeper than this is not drawn on either route.
        if depth > super::page_renderer::MAX_FORM_DEPTH {
            return;
        }
        let category = |key: &str| {
            let stored = resources.as_dict()?.get(key)?;
            doc.resolve_object(stored).ok()
        };
        let (states, xobjects) = (category("ExtGState"), category("XObject"));
        let spaces = load_color_spaces(doc, resources).unwrap_or_default();
        let named = |all: &Option<Object>, name: &str| all.as_ref()?.as_dict()?.get(name).cloned();
        for operator in operators {
            if self.is_transparent {
                return;
            }
            match operator {
                Operator::SetExtGState { dict_name } => {
                    let state = named(&states, dict_name).and_then(|s| doc.resolve_object(&s).ok());
                    if let Some(state) = state.as_ref().and_then(Object::as_dict) {
                        self.is_transparent =
                            crate::rendering::sidecar::state_signals_transparency(doc, state);
                        self.overprints |= ["OP", "op"].iter().any(|key| {
                            let set = state.get(*key).and_then(|v| doc.resolve_object(v).ok());
                            set.and_then(|v| v.as_bool()) == Some(true)
                        });
                    }
                },
                Operator::Do { name } => {
                    let xobject =
                        named(&xobjects, name).and_then(|stored| doc.resolve_object(&stored).ok());
                    if let Some(image) = xobject.as_ref().and_then(Object::as_dict) {
                        self.is_transparent |= is_left_out(image, &spaces, doc, resources);
                        self.has_soft_image |= has_opacity_of_its_own(image, doc);
                    }
                    let form = named(&xobjects, name).and_then(|xobject| xobject.as_reference());
                    let is_nearer = |form: &ObjectRef| {
                        self.visited.get(form).is_none_or(|&before| depth < before)
                    };
                    if let Some(form) = form.filter(is_nearer) {
                        self.visited.insert(form, depth);
                        self.look_into(form, doc, resources, depth);
                    }
                },
                Operator::PaintShading { .. }
                | Operator::InlineImage { .. }
                | Operator::SetFillColorN { name: Some(_), .. }
                | Operator::SetStrokeColorN { name: Some(_), .. } => self.is_transparent = true,
                _ => {},
            }
        }
    }

    /// Look at the content of an XObject, if it is a form.
    fn look_into(
        &mut self,
        reference: ObjectRef,
        doc: &PdfDocument,
        resources: &Object,
        depth: u32,
    ) {
        let Ok(form) = doc.load_object(reference) else {
            return;
        };
        let entry = |dict: &HashMap<String, Object>, key: &str| {
            dict.get(key).and_then(|v| doc.resolve_object(v).ok())
        };
        let Some(dict) = form.as_dict().filter(|dict| {
            entry(dict, "Subtype").is_some_and(|subtype| subtype.as_name() == Some("Form"))
        }) else {
            return;
        };
        let group = entry(dict, "Group");
        let is_set = |key: &str| {
            let group = group.as_ref().and_then(Object::as_dict);
            group.and_then(|group| entry(group, key)?.as_bool()) == Some(true)
        };
        self.is_isolated |= is_set("I");
        self.is_knockout |= is_set("K");
        let own = entry(dict, "Resources");
        let content = doc
            .decode_stream_with_encryption(&form, reference)
            .and_then(|content| parse_content_stream(&content));
        match content {
            Ok(operators) => {
                self.look_at(&operators, doc, own.as_ref().unwrap_or(resources), depth + 1);
            },
            Err(_) => self.is_transparent = true,
        }
    }
}

/// Whether an XObject is an image that the walker cannot ink a plate with.
fn is_left_out(
    xobject: &HashMap<String, Object>,
    color_spaces: &HashMap<String, Object>,
    doc: &PdfDocument,
    resources: &Object,
) -> bool {
    xobject.get("Subtype").and_then(Object::as_name) == Some("Image")
        && xobject.get("ImageMask").and_then(Object::as_bool) != Some(true)
        && ink_space_of_image(
            xobject,
            &resolve_image_color_space(xobject, color_spaces, resources, doc),
        )
        .is_none()
}

/// Whether an image has a soft mask, an object of its own or in its JPEG 2000
/// data (Table 89): an opacity, where a `/Mask` is a shape (§11.6.4.3).
fn has_opacity_of_its_own(xobject: &HashMap<String, Object>, doc: &PdfDocument) -> bool {
    let entry = |key: &str| doc.resolve_object(xobject.get(key)?).ok();
    entry("SMask").is_some_and(|mask| !matches!(mask, Object::Null))
        || entry("SMaskInData")
            .and_then(|kind| kind.as_integer())
            .unwrap_or(0)
            != 0
}

/// Whether the fill and the stroke colour have been set since the page
/// began. Until one is, it is the initial DeviceGray black (Table 52), which
/// separates into process ink.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct ColourSet {
    fill: bool,
    stroke: bool,
}

const PROCESS_INKS: [&str; 4] = ["Cyan", "Magenta", "Yellow", "Black"];

/// The inks `operators` could paint with. `visited` holds the XObjects seen,
/// each with the colours it was drawn under: one drawn in the initial black
/// can ink a plate that it does not otherwise.
fn scan_operators_for_inks(
    operators: &[Operator],
    doc: &PdfDocument,
    resources: &Object,
    color_spaces: &HashMap<String, Object>,
    referenced: &mut Vec<String>,
    visited: &mut HashSet<(ObjectRef, ColourSet)>,
    colour_set: &mut Vec<ColourSet>,
) -> Result<()> {
    let xobjects = match resources {
        Object::Dictionary(rd) => rd.get("XObject").and_then(|o| doc.resolve_object(o).ok()),
        _ => None,
    };

    for op in operators {
        // A paint in a colour still the initial black lays process ink.
        let (fills, strokes) = match op {
            Operator::Fill
            | Operator::FillEvenOdd
            | Operator::Tj { .. }
            | Operator::TJ { .. }
            | Operator::Quote { .. }
            | Operator::DoubleQuote { .. } => (true, false),
            Operator::Stroke | Operator::CloseAndStroke => (false, true),
            Operator::FillStroke
            | Operator::FillStrokeEvenOdd
            | Operator::CloseFillStroke
            | Operator::CloseFillStrokeEvenOdd => (true, true),
            _ => (false, false),
        };
        if let Some(set) = colour_set.last() {
            if (fills && !set.fill) || (strokes && !set.stroke) {
                push_process_inks(referenced);
            }
        }
        if let Some(set) = colour_set.last_mut() {
            match op {
                Operator::SetFillRgb { .. }
                | Operator::SetFillGray { .. }
                | Operator::SetFillCmyk { .. }
                | Operator::SetFillColorSpace { .. } => set.fill = true,
                Operator::SetStrokeRgb { .. }
                | Operator::SetStrokeGray { .. }
                | Operator::SetStrokeCmyk { .. }
                | Operator::SetStrokeColorSpace { .. } => set.stroke = true,
                _ => {},
            }
        }
        match op {
            Operator::SaveState => {
                let top = colour_set.last().copied().unwrap_or_default();
                colour_set.push(top);
            },
            Operator::RestoreState => {
                if colour_set.len() > 1 {
                    colour_set.pop();
                }
            },
            Operator::SetFillCmyk { .. }
            | Operator::SetStrokeCmyk { .. }
            // §10.3.4–§10.3.5: an RGB or gray colour separates into process
            // ink.
            | Operator::SetFillRgb { .. }
            | Operator::SetStrokeRgb { .. }
            | Operator::SetFillGray { .. }
            | Operator::SetStrokeGray { .. } => {
                push_process_inks(referenced);
            },
            Operator::SetFillColorSpace { name } | Operator::SetStrokeColorSpace { name } => {
                inks_from_space(name, color_spaces, resources, doc, referenced);
            },
            // §8.7.4.3: a shading carries its colour space itself.
            Operator::PaintShading { name } => {
                let shading = resource_of(resources, "Shading", name, doc);
                push_inks_of_shading(shading, color_spaces, resources, doc, referenced);
            },
            // §8.7.4.1: and so does one used as a colour.
            Operator::SetFillColorN {
                name: Some(name), ..
            }
            | Operator::SetStrokeColorN {
                name: Some(name), ..
            } => {
                let pattern = resource_of(resources, "Pattern", name, doc);
                let shading = pattern
                    .as_ref()
                    .and_then(|pattern| doc.resolve_object(pattern.as_dict()?.get("Shading")?).ok());
                if shading.is_some() {
                    push_inks_of_shading(shading, color_spaces, resources, doc, referenced);
                }
            },
            // §8.9.7: as an image XObject.
            Operator::InlineImage { dict, .. } => {
                let dict = crate::extractors::images::expand_inline_image_dict((**dict).clone());
                let set = colour_set.last().copied().unwrap_or_default();
                push_inks_of_image(&dict, set, color_spaces, resources, doc, referenced);
            },
            Operator::Do { name } => {
                let set = colour_set.last().copied().unwrap_or_default();
                let Some(reference) = xobjects
                    .as_ref()
                    .and_then(|o| o.as_dict()?.get(name)?.as_reference())
                    .filter(|reference| visited.insert((*reference, set)))
                else {
                    continue;
                };
                let Ok(xobj) = doc.resolve_object(&Object::Reference(reference)) else {
                    continue;
                };
                let Object::Stream { dict, .. } = &xobj else {
                    continue;
                };
                match dict.get("Subtype").and_then(|o| o.as_name()) {
                    Some("Form") => {
                        let stream_data = doc.decode_stream_with_encryption(&xobj, reference)?;
                        let form_resources = match dict.get("Resources") {
                            Some(res) => doc.resolve_object(res)?,
                            None => resources.clone(),
                        };
                        let mut merged_cs = color_spaces.clone();
                        merged_cs.extend(load_color_spaces(doc, &form_resources)?);
                        if let Ok(form_ops) = parse_content_stream(&stream_data) {
                            // `Do` saves and restores the state around the
                            // form (§8.10.1).
                            scan_operators_for_inks(
                                &form_ops,
                                doc,
                                &form_resources,
                                &merged_cs,
                                referenced,
                                visited,
                                &mut vec![set],
                            )?;
                        }
                    },
                    Some("Image") => {
                        push_inks_of_image(dict, set, color_spaces, resources, doc, referenced);
                    },
                    _ => {},
                }
            },
            _ => {},
        }
    }
    Ok(())
}

/// The entry `name` of the category `key` of `resources`.
fn resource_of(resources: &Object, key: &str, name: &str, doc: &PdfDocument) -> Option<Object> {
    let all = doc.resolve_object(resources.as_dict()?.get(key)?).ok()?;
    doc.resolve_object(all.as_dict()?.get(name)?).ok()
}

/// The inks of an image drawn where the colours `set` have been set.
fn push_inks_of_image(
    dict: &HashMap<String, Object>,
    set: ColourSet,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
    out: &mut Vec<String>,
) {
    if matches!(dict.get("ImageMask"), Some(Object::Boolean(true))) {
        // §8.9.6.2: a stencil mask is painted in the fill colour.
        if !set.fill {
            push_process_inks(out);
        }
    } else {
        // §8.9: an image carries its colour space itself; no operator of the
        // content stream names its inks.
        push_inks_of(&resolve_image_color_space(dict, color_spaces, resources, doc), out);
    }
}

fn push_inks_of_shading(
    shading: Option<Object>,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
    out: &mut Vec<String>,
) {
    match shading.as_ref().and_then(Object::as_dict) {
        Some(dict) => {
            push_inks_of(&resolve_image_color_space(dict, color_spaces, resources, doc), out);
        },
        None => push_process_inks(out),
    }
}

fn inks_from_space(
    space_name: &str,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
    out: &mut Vec<String>,
) {
    // Honour DefaultCMYK/RGB/Gray remap (RED #2 — see resolve_color_space).
    push_inks_of(&resolve_color_space(space_name, color_spaces, resources, doc), out);
}

fn push_ink(ink: &str, out: &mut Vec<String>) {
    if !out.iter().any(|s| s == ink) {
        out.push(ink.to_string());
    }
}

fn push_process_inks(out: &mut Vec<String>) {
    for ink in PROCESS_INKS {
        push_ink(ink, out);
    }
}

/// The plates a colour in `space` reaches.
fn push_inks_of(space: &ResolvedSpace, out: &mut Vec<String>) {
    // §8.6.6.4: /All marks every plate, and /None none.
    let mut push_colorant = |name: &str| match name {
        "All" => push_process_inks(out),
        "None" | "" => {},
        name => push_ink(name, out),
    };
    match space {
        ResolvedSpace::Separation(name) => push_colorant(name),
        ResolvedSpace::DeviceN(names) => names.iter().for_each(|name| push_colorant(name)),
        // An Indexed colour inks what its base inks.
        ResolvedSpace::Indexed { base, .. } => push_inks_of(base, out),
        // §10.3.4–§10.3.5: the others are separated into process ink. A space
        // whose inks are not known counts as process ink too: the page is then
        // walked, and the walk says what it leaves out.
        _ => push_process_inks(out),
    }
}

/// Page extent computation (width/height in pixels and the base
/// transform that maps PDF user space into the pixmap).
///
/// Every plate is a raster of this size, so the page renderer's pixel budget
/// is shared among the `plates`: a large page, or many inks, otherwise asked
/// for the budget once per plate.
fn compute_page_extent(
    doc: &PdfDocument,
    page_num: usize,
    dpi: u32,
    plates: usize,
) -> Result<(u32, u32, Transform)> {
    let page_info = doc.get_page_info(page_num)?;
    // Same page rectangle the composite renderer uses — §14.11.2 crop box
    // intersected with the media box — so plates and composite stay the same
    // size and origin.
    let media_box = super::page_render_box(&page_info.media_box, page_info.crop_box.as_ref());

    // Shared with the composite renderer, so the two cannot disagree about
    // which way a rotated page faces — see `page_base_transform`.
    let rotation = page_info.rotation;
    let (page_w, page_h) = super::rotated_page_extent(&media_box, rotation);
    let scale = super::page_renderer::fit_scale_to_budget(
        page_w,
        page_h,
        dpi as f32 / 72.0 * doc.page_user_unit(page_num)?,
        super::page_renderer::DEFAULT_MAX_OUTPUT_PIXELS / plates.max(1) as u64,
    );
    let width = (page_w * scale).ceil() as u32;
    let height = (page_h * scale).ceil() as u32;
    let base_transform = super::page_base_transform(&media_box, rotation, scale);

    Ok((width, height, base_transform))
}

/// Resolved colour-space classification used by the separation pipeline.
#[derive(Debug, Clone)]
enum ResolvedSpace {
    Cmyk,
    Rgb,
    Gray,
    Separation(String),
    DeviceN(Vec<String>),
    /// ICCBased with a 4-component profile (treated as CMYK by heuristic).
    IccCmyk,
    /// ICCBased with 3 components (RGB).
    IccRgb,
    /// ICCBased with 1 component (Gray).
    IccGray,
    /// `CalGray` (§8.6.5.2): its A component is the gray level.
    CalGray,
    /// `CalRGB` (§8.6.5.3): separated as RGB.
    CalRgb,
    /// `Lab` (§8.6.5.4): its white point and the a*, b* range.
    Lab {
        white: [f32; 3],
        range: [f32; 4],
    },
    /// `Indexed` (§8.6.6.3): a component is an index into `lookup`, `hival`
    /// the highest, each entry the base space's components as bytes.
    Indexed {
        base: Box<ResolvedSpace>,
        hival: usize,
        lookup: Vec<u8>,
    },
    Unknown,
}

impl ResolvedSpace {
    /// The number of colour components of the space, where it is known.
    fn components(&self) -> Option<usize> {
        Some(match self {
            Self::Cmyk | Self::IccCmyk => 4,
            Self::Rgb | Self::IccRgb | Self::CalRgb | Self::Lab { .. } => 3,
            Self::Gray
            | Self::IccGray
            | Self::CalGray
            | Self::Separation(_)
            | Self::Indexed { .. } => 1,
            Self::DeviceN(names) => names.len(),
            Self::Unknown => return None,
        })
    }

    /// A colour in a space the plates take as it is (process, spot or
    /// device) for one given in a calibrated, Lab or Indexed space: CalGray
    /// as its gray level, CalRGB as RGB, Lab through CIE XYZ to sRGB, an
    /// index through its lookup table to its base. `None` when the colour
    /// cannot be resolved (a short lookup table, an unknown base).
    fn to_plate_space(
        &self,
        components: &[f32],
        depth: usize,
    ) -> Option<(ResolvedSpace, Vec<f32>)> {
        if depth > 8 {
            return None;
        }
        match self {
            Self::CalGray => Some((Self::Gray, vec![components.first().copied()?.clamp(0.0, 1.0)])),
            Self::CalRgb => {
                let c = |i: usize| components.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                Some((Self::Rgb, vec![c(0), c(1), c(2)]))
            },
            Self::Lab { white, range } => {
                // §8.6.5.4: a* and b* are clipped to the space's /Range; the
                // colour is carried from its own white point to sRGB's.
                let l = components.first().copied().unwrap_or(0.0).clamp(0.0, 100.0);
                let a = components
                    .get(1)
                    .copied()
                    .unwrap_or(0.0)
                    .max(range[0])
                    .min(range[1]);
                let b = components
                    .get(2)
                    .copied()
                    .unwrap_or(0.0)
                    .max(range[2])
                    .min(range[3]);
                let rgb = crate::extractors::images::lab_star_to_rgb(
                    f64::from(l),
                    f64::from(a),
                    f64::from(b),
                    white.map(f64::from),
                    [0.0; 3],
                );
                Some((Self::Rgb, rgb.iter().map(|&c| f32::from(c) / 255.0).collect()))
            },
            Self::Indexed {
                base,
                hival,
                lookup,
            } => {
                let n = base.components()?;
                let index = (components.first().copied()?.round().max(0.0) as usize).min(*hival);
                let bytes = lookup.get(index * n..index * n + n)?;
                // §8.6.6.3: each byte maps linearly onto the base component's
                // range; Lab's are L 0..100 and its a*, b* range.
                let comps: Vec<f32> = bytes
                    .iter()
                    .enumerate()
                    .map(|(i, &b)| {
                        let t = b as f32 / 255.0;
                        match (&**base, i) {
                            (Self::Lab { .. }, 0) => t * 100.0,
                            (Self::Lab { range, .. }, 1) => range[0] + t * (range[1] - range[0]),
                            (Self::Lab { range, .. }, 2) => range[2] + t * (range[3] - range[2]),
                            _ => t,
                        }
                    })
                    .collect();
                match base.to_plate_space(&comps, depth + 1) {
                    Some(resolved) => Some(resolved),
                    None => Some(((**base).clone(), comps)),
                }
            },
            _ => None,
        }
    }
}

/// Resolve a colour-space name to a known classification.
///
/// Handles ISO 32000-1 §8.6.5.6: when the named space is one of the
/// Device families and the resource dictionary defines a corresponding
/// `Default*` entry, the Default mapping is consulted instead.
fn resolve_color_space(
    space_name: &str,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
) -> ResolvedSpace {
    // Direct Device* names — try DefaultCMYK / DefaultRGB / DefaultGray remap first.
    let default_key = match space_name {
        "DeviceCMYK" | "CMYK" => Some("DefaultCMYK"),
        "DeviceRGB" | "RGB" => Some("DefaultRGB"),
        "DeviceGray" | "G" => Some("DefaultGray"),
        _ => None,
    };
    if let Some(key) = default_key {
        if let Some(default) = color_spaces.get(key) {
            // Walk into the default array as a fresh classification.
            return classify_resolved(default, color_spaces, resources, doc);
        }
        return match key {
            "DefaultCMYK" => ResolvedSpace::Cmyk,
            "DefaultRGB" => ResolvedSpace::Rgb,
            _ => ResolvedSpace::Gray,
        };
    }

    if let Some(cs_obj) = color_spaces.get(space_name) {
        classify_resolved(cs_obj, color_spaces, resources, doc)
    } else {
        ResolvedSpace::Unknown
    }
}

/// Classify a colour-space object (either an array or a name) into a
/// [`ResolvedSpace`]. Used both as the entry point from a resource-dict
/// lookup and recursively when an array starts with a name that is
/// itself a device alias.
fn classify_resolved(
    cs_obj: &Object,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
) -> ResolvedSpace {
    // A colour space may name another (a Default* remap, a Pattern's or an
    // Indexed space's base); a file whose names refer to one another in a
    // ring is cut off rather than followed until the stack runs out.
    thread_local! {
        static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }
    if DEPTH.with(|d| {
        d.set(d.get() + 1);
        d.get() > 16
    }) {
        DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        return ResolvedSpace::Unknown;
    }
    let _guard = Guard;
    classify_resolved_inner(cs_obj, color_spaces, resources, doc)
}

fn classify_resolved_inner(
    cs_obj: &Object,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
) -> ResolvedSpace {
    // Plain name (e.g. /DeviceCMYK as the array's tail target).
    if let Some(name) = cs_obj.as_name() {
        return match name {
            "DeviceCMYK" | "CMYK" => ResolvedSpace::Cmyk,
            "DeviceRGB" | "RGB" => ResolvedSpace::Rgb,
            "DeviceGray" | "G" => ResolvedSpace::Gray,
            _ => resolve_color_space(name, color_spaces, resources, doc),
        };
    }

    let arr = match cs_obj.as_array() {
        Some(a) => a,
        None => return ResolvedSpace::Unknown,
    };
    let type_name = match arr.first().and_then(|o| o.as_name()) {
        Some(n) => n,
        None => return ResolvedSpace::Unknown,
    };
    match type_name {
        "DeviceCMYK" | "CMYK" => ResolvedSpace::Cmyk,
        "DeviceRGB" | "RGB" => ResolvedSpace::Rgb,
        "DeviceGray" | "G" => ResolvedSpace::Gray,
        "Pattern" => {
            // ISO 32000-1 §8.7.3.1: Pattern colour space's optional
            // index-1 element is the underlying colour space
            // (uncoloured Tiling carries the underlying space's
            // tints). For separation-ink scanning, recurse so a
            // Pattern[/Separation /Foo] marks /Foo as referenced.
            // Brings this into parity with the sidecar extractor's
            // Pattern arm.
            //
            // Real-world PDFs commonly share a Pattern's underlying
            // colour space via an indirect reference
            // (`/Pattern [<obj> <gen> R]`). Dereference before
            // recursing so the indirect form classifies identically
            // to an inline-array underlying. The sidecar's analogous
            // arm performs the same deref via its `deref` closure.
            match arr.get(1) {
                Some(underlying) => {
                    let resolved = doc
                        .resolve_object(underlying)
                        .unwrap_or_else(|_| underlying.clone());
                    classify_resolved(&resolved, color_spaces, resources, doc)
                },
                None => ResolvedSpace::Unknown,
            }
        },
        "Separation" => {
            let ink = arr
                .get(1)
                .and_then(|o| o.as_name())
                .map(|s| s.to_string())
                .unwrap_or_default();
            ResolvedSpace::Separation(ink)
        },
        "DeviceN" => {
            if let Some(Object::Array(ink_names)) = arr.get(1) {
                let names = ink_names
                    .iter()
                    .filter_map(|o| o.as_name().map(|s| s.to_string()))
                    .collect();
                ResolvedSpace::DeviceN(names)
            } else {
                ResolvedSpace::Unknown
            }
        },
        "CalGray" => ResolvedSpace::CalGray,
        "CalRGB" => ResolvedSpace::CalRgb,
        "Lab" => {
            let dict = arr.get(1).and_then(|o| doc.resolve_object(o).ok());
            let nums = |key: &str, n: usize| -> Option<Vec<f32>> {
                let a = dict.as_ref()?.as_dict()?.get(key)?.as_array()?.clone();
                let v: Vec<f32> = a
                    .iter()
                    .filter_map(|o| {
                        o.as_real()
                            .map(|r| r as f32)
                            .or_else(|| o.as_integer().map(|i| i as f32))
                    })
                    .collect();
                (v.len() == n).then_some(v)
            };
            let white = nums("WhitePoint", 3).map_or([0.9505, 1.0, 1.089], |v| [v[0], v[1], v[2]]);
            let range = nums("Range", 4)
                .map_or([-100.0, 100.0, -100.0, 100.0], |v| [v[0], v[1], v[2], v[3]]);
            ResolvedSpace::Lab { white, range }
        },
        "Indexed" | "I" => {
            let base = match arr.get(1) {
                Some(b) => {
                    let b = doc.resolve_object(b).unwrap_or_else(|_| b.clone());
                    classify_resolved(&b, color_spaces, resources, doc)
                },
                None => return ResolvedSpace::Unknown,
            };
            let hival = arr
                .get(2)
                .and_then(|o| o.as_integer())
                .unwrap_or(0)
                .clamp(0, 255) as usize;
            let lookup = match arr
                .get(3)
                .map(|o| doc.resolve_object(o).unwrap_or_else(|_| o.clone()))
            {
                Some(Object::String(bytes)) => bytes,
                Some(stream @ Object::Stream { .. }) => match stream.decode_stream_data() {
                    Ok(bytes) => bytes,
                    Err(_) => return ResolvedSpace::Unknown,
                },
                _ => return ResolvedSpace::Unknown,
            };
            ResolvedSpace::Indexed {
                base: Box::new(base),
                hival,
                lookup,
            }
        },
        "ICCBased" => {
            // ICCBased: read /N from the stream dict to pick the component-count
            // interpretation. Unknown / unreachable / unsupported N → Unknown,
            // since fabricating CMYK plate values from an N=2 or N=5 profile
            // would silently corrupt output. resolve_side skips Unknown spaces.
            if let Some(stream_obj) = arr.get(1) {
                if let Ok(resolved) = doc.resolve_object(stream_obj) {
                    if let Object::Stream { ref dict, .. } = resolved {
                        // /N is required; a profile without it still says by
                        // its /Alternate how many components a colour has.
                        let alternate = || {
                            let space = doc.resolve_object(dict.get("Alternate")?).ok()?;
                            let name = match space.as_array() {
                                Some(array) => array.first()?.as_name()?,
                                None => space.as_name()?,
                            };
                            match name {
                                "DeviceCMYK" => Some(4),
                                "DeviceRGB" => Some(3),
                                "DeviceGray" => Some(1),
                                _ => None,
                            }
                        };
                        let declared = dict.get("N").and_then(Object::as_integer);
                        return match declared.or_else(alternate) {
                            Some(4) => ResolvedSpace::IccCmyk,
                            Some(3) => ResolvedSpace::IccRgb,
                            Some(1) => ResolvedSpace::IccGray,
                            _ => ResolvedSpace::Unknown,
                        };
                    }
                }
            }
            ResolvedSpace::Unknown
        },
        _ => ResolvedSpace::Unknown,
    }
}

/// Load color space definitions from page resources.
fn load_color_spaces(doc: &PdfDocument, resources: &Object) -> Result<HashMap<String, Object>> {
    let mut color_spaces = HashMap::new();
    if let Object::Dictionary(res_dict) = resources {
        if let Some(cs_obj) = res_dict.get("ColorSpace") {
            let cs_dict_obj = doc.resolve_object(cs_obj)?;
            if let Some(cs_dict) = cs_dict_obj.as_dict() {
                #[expect(
                    clippy::iter_over_hash_type,
                    reason = "each colour space is inserted into a map under its own name"
                )]
                for (name, o) in cs_dict {
                    if let Ok(resolved_cs) = doc.resolve_object(o) {
                        color_spaces.insert(name.clone(), resolved_cs);
                    }
                }
            }
        }
    }
    Ok(color_spaces)
}

/// The fonts a content stream can show text in, by resource name.
#[derive(Clone, Default)]
struct FontsInReach {
    infos: HashMap<String, Arc<FontInfo>>,
    /// The font object of each, as the resources give it (mostly a reference).
    objects: HashMap<String, Object>,
}

impl FontsInReach {
    /// Take in the fonts `resources` name, each in place of one already held
    /// under its name. A font that cannot be read is left out, as the page
    /// renderer leaves it out.
    fn add(&mut self, doc: &PdfDocument, resources: &Object) {
        let fonts = resources
            .as_dict()
            .and_then(|resources| resources.get("Font"))
            .and_then(|fonts| doc.resolve_object(fonts).ok());
        let Some(fonts) = fonts.as_ref().and_then(Object::as_dict) else {
            return;
        };
        #[expect(
            clippy::iter_over_hash_type,
            reason = "each font is inserted into a map under its own name"
        )]
        for (name, font) in fonts {
            self.add_font(doc, name, font);
        }
    }

    fn add_font(&mut self, doc: &PdfDocument, name: &str, font: &Object) {
        if let Ok(info) = doc.get_or_load_font_for_rendering(font) {
            self.infos.insert(name.to_string(), info);
            self.objects.insert(name.to_string(), font.clone());
        }
    }

    /// Take in the fonts of a form that starts in the state `gs`. The font in
    /// force there stays the one it is (§8.10.1), whatever font the form gives
    /// its name to: it is held under a name no resource has.
    fn add_those_of_a_form(
        &mut self,
        doc: &PdfDocument,
        resources: &Object,
        gs: &mut GraphicsState,
    ) {
        if let Some(name) = gs.font_name.as_mut() {
            let held = (self.infos.get(name), self.objects.get(name));
            if let (Some(info), Some(object)) = held {
                let (info, object) = (Arc::clone(info), object.clone());
                *name = "\u{1}in force".to_string();
                self.infos.insert(name.clone(), info);
                self.objects.insert(name.clone(), object);
            }
        }
        self.add(doc, resources);
    }
}

/// Per-plate routing decision for a single paint operation, after applying
/// the overprint rules of ISO 32000-1 §11.7.4.
///
/// - [`PaintAction::Paint`] writes the given tint into the plate. A tint
///   of 0.0 is the spec-default "knockout" — the existing
///   [`fill_separation`] / [`stroke_separation`] use opaque source-over,
///   so writing 0.0 erases any underlying ink at the touched pixels.
/// - [`PaintAction::Skip`] leaves the plate completely untouched. Used
///   when (a) the source colour space doesn't reference this plate and
///   overprint is enabled, or (b) the source is DeviceCMYK with OPM=1
///   and the component is exactly 0.0 (the "Adobe nonzero overprint"
///   rule, §11.7.4).
#[derive(Debug, Clone, Copy)]
enum PaintAction {
    Paint(f32),
    Skip,
}

/// Knockouts over ink one plate render may draw per paint operation on
/// average, past the first [`KNOCKOUT_ALLOWANCE`]. A paint erases every plate
/// its colour does not name (§11.7.4); where such a plate is bare the knockout
/// is skipped as the no-op it is ([`plate_visit`]), so only knockouts over ink
/// count. A press page has a handful of plates, and separating engines keep
/// about this many colorants, so no page of up to this many plates reaches the
/// budget. A page that asks for more (up to [`MAX_SEPARATION_PLATES`] plates,
/// each inked across the page, then thousands of paints) has the knockouts
/// past it left undrawn and the render says so once: its cost stays linear in
/// its paints, at most one visit per plate per paint.
const KNOCKOUTS_PER_PAINT: u64 = 64;
/// Knockouts any plate render may draw before [`KNOCKOUTS_PER_PAINT`] applies.
const KNOCKOUT_ALLOWANCE: u64 = 65_536;

/// The plate work of the render on this thread: paints and knockouts drawn,
/// and whether the budget's report was made.
#[derive(Default)]
struct PlateWork {
    paints: u64,
    knockouts: u64,
    reported: bool,
    /// Each plate's inked device box so far, by ink: outside it the plate is
    /// bare, so a knockout there changes nothing.
    inked: HashMap<String, (f32, f32, f32, f32)>,
}

thread_local! {
    static PLATE_WORK: std::cell::RefCell<PlateWork> = std::cell::RefCell::new(PlateWork::default());
}

/// While alive, the plate work on this thread is one render's; it starts
/// from zero and is cleared when the render ends.
struct PlateWorkScope;

impl PlateWorkScope {
    fn begin() -> Self {
        PLATE_WORK.with(|w| *w.borrow_mut() = PlateWork::default());
        Self
    }
}

impl Drop for PlateWorkScope {
    fn drop(&mut self) {
        PLATE_WORK.with(|w| *w.borrow_mut() = PlateWork::default());
    }
}

/// A paint operation is about to visit the plates.
pub(crate) fn plate_paint_begins() {
    PLATE_WORK.with(|w| w.borrow_mut().paints += 1);
}

/// The device box a paint of `path` under `transform` can touch: its bounds,
/// widened by the stroke's reach for a stroke (half the width at most, up to
/// the miter limit at a join) and two pixels for anti-aliasing. `None` when
/// it is not finite (the paint may reach anywhere).
pub(crate) fn paint_box(
    path: &tiny_skia::Path,
    transform: tiny_skia::Transform,
    stroke: Option<(f32, f32)>,
) -> Option<(f32, f32, f32, f32)> {
    let reach = stroke.map_or(0.0, |(width, miter)| {
        width.abs().max(1.0) * crate::rendering::device_stretch(transform) * miter.max(1.0)
    });
    crate::rendering::device_box(path.bounds(), transform, 2.0 + reach)
}

/// Record that something other than a routed paint (an image's samples)
/// may have inked `ink`'s plate anywhere.
fn mark_plate_inked(ink: &str) {
    plate_visit(ink, 1.0, None);
}

/// Whether a visit of `ink`'s plate at `tint` is drawn. An inking paint
/// always is, and widens the plate's inked box by `bbox` (`None`: anywhere).
/// A knockout (tint 0) whose box misses the plate's inked box is not drawn:
/// the plate is bare there, so erasing it changes nothing (§11.7.4). Any
/// other knockout is drawn while the render is within its knockout budget.
pub(crate) fn plate_visit(ink: &str, tint: f32, bbox: Option<(f32, f32, f32, f32)>) -> bool {
    const EVERYWHERE: (f32, f32, f32, f32) =
        (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::INFINITY);
    let allowed = PLATE_WORK.with(|w| {
        let mut w = w.borrow_mut();
        let b = bbox.unwrap_or(EVERYWHERE);
        if tint != 0.0 {
            let grown = match w.inked.get(ink) {
                Some(&(x0, y0, x1, y1)) => (x0.min(b.0), y0.min(b.1), x1.max(b.2), y1.max(b.3)),
                None => b,
            };
            w.inked.insert(ink.to_string(), grown);
            return true;
        }
        let touches_ink = w
            .inked
            .get(ink)
            .is_some_and(|&(x0, y0, x1, y1)| b.0 < x1 && x0 < b.2 && b.1 < y1 && y0 < b.3);
        if !touches_ink {
            return false;
        }
        if w.knockouts < KNOCKOUT_ALLOWANCE + KNOCKOUTS_PER_PAINT * w.paints {
            w.knockouts += 1;
            return true;
        }
        if !w.reported {
            w.reported = true;
            super::page_renderer::report_skipped(format!(
                "a separation render past {} knockouts over ink for {} paints left the further \
                 knockouts undrawn: the page asks every paint to erase more inked plates than a \
                 plate render draws",
                w.knockouts, w.paints
            ));
        }
        false
    });
    if allowed {
        crate::work::add(crate::work::Work::SeparationPlateVisits, 1);
    }
    allowed
}

thread_local! {
    /// The sRGB-to-OutputIntent transforms the plate walker converts RGB and
    /// gray paints with, built once per profile on each thread.
    static PLATE_ICC_TRANSFORMS: crate::rendering::resolution::IccTransformCache =
        crate::rendering::resolution::IccTransformCache::new();
}

/// One side of a paint's colour, resolved for the plates once per paint:
/// what each plate takes is then a match on its ink name
/// ([`ResolvedSide::route`]), however many plates the page has.
struct ResolvedSide {
    plates: SidePlates,
    /// What a plate the colour does not name takes: under overprint, it is
    /// left alone; without (the spec default), erased to 0.0 ("areas of
    /// unspecified colorants are erased" — §11.7.4).
    other: PaintAction,
}

/// [`ResolvedSide`]'s colour, by the plates it reaches.
enum SidePlates {
    /// No plate is painted.
    Nothing,
    /// Process colorants (DeviceCMYK, or gray or RGB converted to them);
    /// with `zero_untouched`, a zero component leaves its plate alone (§11.7.4
    /// OPM 1 nonzero overprint on a DeviceCMYK source).
    Process {
        cmyk: [f32; 4],
        zero_untouched: bool,
    },
    /// Every plate takes this tint (`/All`, §8.6.6.4).
    All(f32),
    /// One named ink.
    Separation(String, f32),
    /// Named inks and their tints (§8.6.6.5), in the space's order.
    DeviceN(Vec<String>, Vec<f32>),
}

impl PaintAction {
    /// The tint painted, if the plate is painted.
    fn tint(self) -> Option<f32> {
        match self {
            PaintAction::Paint(t) => Some(t),
            PaintAction::Skip => None,
        }
    }
}

impl ResolvedSide {
    /// How the paint contributes to `target_ink`'s plate.
    fn route(&self, target_ink: &str) -> PaintAction {
        match &self.plates {
            SidePlates::Nothing => PaintAction::Skip,
            SidePlates::Process {
                cmyk,
                zero_untouched,
            } => {
                let tint = match target_ink {
                    "Cyan" => cmyk[0],
                    "Magenta" => cmyk[1],
                    "Yellow" => cmyk[2],
                    "Black" => cmyk[3],
                    // Spot plate — not a process colorant.
                    _ => return self.other,
                };
                if *zero_untouched && tint == 0.0 {
                    PaintAction::Skip
                } else {
                    PaintAction::Paint(tint)
                }
            },
            SidePlates::All(tint) => PaintAction::Paint(*tint),
            SidePlates::Separation(ink, tint) => {
                if ink == target_ink {
                    PaintAction::Paint(*tint)
                } else {
                    self.other
                }
            },
            SidePlates::DeviceN(names, components) => {
                for (i, n) in names.iter().enumerate() {
                    if n == "None" {
                        continue;
                    }
                    if (n == "All" || n == target_ink) && i < components.len() {
                        return PaintAction::Paint(components[i]);
                    }
                }
                self.other
            },
        }
    }
}

/// Resolve one side of the current paint for the plates, honoring
/// honoring ISO 32000-1 §11.7.4 (Overprint Control).
///
/// The decision tree:
///
/// ```text
/// For each plate P, source colour space S with component vector c[]:
///
///   if S = Separation(/All):                              Paint(c[0])
///   if S = Separation(/None) or empty components:         Skip
///   if S = Separation(name) and name == P:                Paint(c[0])
///   if S = Separation(name) and name != P:
///         overprint? Skip : Paint(0.0)                    // §11.7.4 default knockout
///
///   if S = DeviceN(names) and P in names:                 Paint(c[index_of_P])
///   if S = DeviceN(names) and P not in names:
///         overprint? Skip : Paint(0.0)
///
///   if S = DeviceCMYK / IccCmyk:
///         if P in {C, M, Y, K}:
///             overprint && opm == 1 && tint == 0.0 ? Skip : Paint(tint)
///         else:                                            // spot plate
///             overprint? Skip : Paint(0.0)                 // §11.7.4 default knockout
///
///   if S = RGB/Gray/IccRgb/IccGray:
///         if P in {C, M, Y, K}: Paint(process colorant P of the colour)
///         else:                  overprint? Skip : Paint(0.0)
/// ```
fn resolve_side(
    fill: bool,
    gs: &GraphicsState,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
    fill_components: &[f32],
    stroke_components: &[f32],
) -> ResolvedSide {
    let space_name = if fill {
        &gs.fill_color_space
    } else {
        &gs.stroke_color_space
    };
    let components = if fill {
        fill_components
    } else {
        stroke_components
    };
    let overprint = if fill {
        gs.fill_overprint
    } else {
        gs.stroke_overprint
    };
    // §11.7.4.3: OPM applies only when the source is DeviceCMYK (or implicit
    // conversion thereto). The match arms below check this where relevant.
    let opm = gs.overprint_mode;

    // Default action when the source colour space doesn't name the
    // target plate: under OP=true, leave it alone; under OP=false (the
    // spec default), erase it to 0.0 ("areas of unspecified colorants
    // are erased" — §11.7.4).
    let other_plate_action = if overprint {
        PaintAction::Skip
    } else {
        PaintAction::Paint(0.0)
    };

    let space = resolve_color_space(space_name, color_spaces, resources, doc);
    let is_direct = matches!(space, ResolvedSpace::Cmyk);
    // A calibrated, Lab or Indexed colour takes the plates as the colour it
    // resolves to (§8.6.5.2-4, §8.6.6.3); the graphics state's device
    // colours describe the original, not it.
    let normalised = space.to_plate_space(components, 0);
    let from_device = normalised.is_none();
    let (resolved, owned) = match normalised {
        Some((plate_space, comps)) => (plate_space, comps),
        None => (space, components.to_vec()),
    };
    let components: &[f32] = &owned;
    let plates = match resolved {
        ResolvedSpace::Cmyk | ResolvedSpace::IccCmyk => {
            // `scn` in a space with a profile is not kept as device colour.
            let cmyk_state = if !from_device || (!is_direct && components.len() >= 4) {
                None
            } else if fill {
                gs.fill_color_cmyk
            } else {
                gs.stroke_color_cmyk
            };
            let cmyk = if let Some((c, m, y, k)) = cmyk_state {
                Some([c, m, y, k])
            } else if components.len() >= 4 {
                Some([components[0], components[1], components[2], components[3]])
            } else {
                None
            };
            match cmyk {
                // §11.7.4 OPM=1 nonzero overprint: zero source components on
                // DeviceCMYK are treated as "not specified" — leave the
                // matching plate untouched. OPM=0 (default) paints zero,
                // which erases (knocks out) the plate.
                Some(cmyk) => SidePlates::Process {
                    cmyk,
                    // §8.6.7: OPM 1 is not for "conversions from some other
                    // colour space", an entry of a palette among them. One
                    // with a profile counts as /DeviceCMYK (§8.6.5.7).
                    zero_untouched: overprint && opm == 1 && from_device,
                },
                None => SidePlates::Nothing,
            }
        },
        ResolvedSpace::Gray => {
            // §10.3.3: a gray level "shall be" the CMYK colour c = m = y = 0,
            // k = 1.0 - gray: gray ink is black ink only, as the composite
            // path's sidecar separates it. Converting it as RGB made a rich
            // black that inked the cyan, magenta and yellow plates too.
            let gray = match components {
                [g, ..] => *g,
                _ => {
                    let (r, g, b) = if fill {
                        gs.fill_color_rgb
                    } else {
                        gs.stroke_color_rgb
                    };
                    (r + g + b) / 3.0
                },
            };
            SidePlates::Process {
                cmyk: [0.0, 0.0, 0.0, (1.0 - gray).clamp(0.0, 1.0)],
                zero_untouched: false,
            }
        },
        ResolvedSpace::Rgb | ResolvedSpace::IccRgb | ResolvedSpace::IccGray => {
            // §10.3.4–§10.3.5: an RGB colour painted on a CMYK device is
            // converted to process colorants — the conversion the composite
            // path takes, so a page separates alike with or without
            // transparency. A calibrated (ICCBased) gray goes the same way,
            // through colour management, as RGB with equal components.
            let rgb = match components {
                [r, g, b, ..] => (*r, *g, *b),
                [g] => (*g, *g, *g),
                _ if fill => gs.fill_color_rgb,
                _ => gs.stroke_color_rgb,
            };
            let (c, m, y, k) = PLATE_ICC_TRANSFORMS.with(|icc| {
                crate::rendering::page_renderer::device_rgb_to_process(rgb, gs, doc, icc)
            });
            SidePlates::Process {
                cmyk: [c, m, y, k],
                zero_untouched: false,
            }
        },
        ResolvedSpace::Separation(ink) => {
            // §8.6.6.4: /All paints to every plate; /None paints nothing.
            if components.is_empty() || ink == "None" {
                SidePlates::Nothing
            } else if ink == "All" {
                SidePlates::All(components[0])
            } else {
                SidePlates::Separation(ink, components[0])
            }
        },
        ResolvedSpace::DeviceN(names) => SidePlates::DeviceN(names, components.to_vec()),
        ResolvedSpace::CalGray
        | ResolvedSpace::CalRgb
        | ResolvedSpace::Lab { .. }
        | ResolvedSpace::Indexed { .. }
        | ResolvedSpace::Unknown => {
            super::page_renderer::report_skipped(format!(
                "a paint in a pattern or in a colour space that cannot be read \
                 (`{space_name}`) is not drawn on the separation plates"
            ));
            SidePlates::Nothing
        },
    };
    ResolvedSide {
        plates,
        other: other_plate_action,
    }
}

/// The ink of a paint in the current colour, on every plate.
pub(crate) enum PaintInk {
    /// It marks none.
    Nothing,
    /// It has this tint on every plate (`/All`).
    EveryPlate(f32),
    /// Its tint of cyan, magenta, yellow and black, `None` for one it leaves as
    /// it is. The spot inks its space names are not among them.
    Process([Option<f32>; 4]),
}

/// The ink the current fill (or stroke) colour has on the process plates, by
/// the rules of the plates of opaque pages ([`resolve_side`]).
pub(crate) fn paint_ink(
    fill: bool,
    gs: &GraphicsState,
    color_spaces: &HashMap<String, Object>,
    doc: &PdfDocument,
) -> PaintInk {
    let side = resolve_side(
        fill,
        gs,
        color_spaces,
        &Object::Null,
        doc,
        &gs.fill_color_components,
        &gs.stroke_color_components,
    );
    let unnamed = side.other.tint();
    match side.plates {
        SidePlates::Nothing => PaintInk::Nothing,
        SidePlates::All(tint) => PaintInk::EveryPlate(tint),
        SidePlates::Process {
            cmyk,
            zero_untouched,
        } => PaintInk::Process(cmyk.map(|t| Some(t).filter(|&t| t != 0.0 || !zero_untouched))),
        SidePlates::Separation(name, tint) => {
            PaintInk::Process(
                PROCESS_INKS.map(|ink| if ink == name { Some(tint) } else { unnamed }),
            )
        },
        SidePlates::DeviceN(names, _) if names.iter().all(|name| name == "None") => {
            PaintInk::Nothing
        },
        SidePlates::DeviceN(names, tints) => {
            // §8.6.6.5: the tints of a /Process space's components are in the
            // state already, whatever the space calls them.
            let own = if fill {
                gs.fill_color_cmyk
            } else {
                gs.stroke_color_cmyk
            };
            if let Some((c, m, y, k)) = own {
                return PaintInk::Process([c, m, y, k].map(Some));
            }
            PaintInk::Process(PROCESS_INKS.map(|ink| {
                let at = names.iter().position(|name| name == ink);
                at.map_or(unnamed, |at| tints.get(at).copied())
            }))
        },
    }
}

/// The inks the components of `space` are tints of, in their order; `None` for
/// a space of another kind.
pub(crate) fn inks_of_space(
    space: &Object,
    color_spaces: &HashMap<String, Object>,
    doc: &PdfDocument,
) -> Option<Vec<String>> {
    match classify_resolved(space, color_spaces, &Object::Null, doc) {
        ResolvedSpace::Cmyk | ResolvedSpace::IccCmyk => {
            Some(PROCESS_INKS.map(str::to_string).to_vec())
        },
        ResolvedSpace::Separation(ink) => Some(vec![ink]),
        ResolvedSpace::DeviceN(inks) => Some(inks),
        _ => None,
    }
}

/// Whether the content of `pattern`, a tiling pattern, may paint in inks: it
/// uses a colour other than gray or RGB, or shows something with its own.
pub(crate) fn content_holds_inks(
    pattern: &Object,
    reference: Option<ObjectRef>,
    doc: &PdfDocument,
) -> bool {
    let content = match reference {
        Some(reference) => doc.decode_stream_with_encryption(pattern, reference),
        None => pattern.decode_stream_data(),
    };
    content
        .and_then(|content| parse_content_stream(&content))
        .map_or(true, |operators| {
            operators.iter().any(|operator| {
                matches!(
                    operator,
                    Operator::SetFillCmyk { .. }
                        | Operator::SetStrokeCmyk { .. }
                        | Operator::SetFillColorSpace { .. }
                        | Operator::SetStrokeColorSpace { .. }
                        | Operator::PaintShading { .. }
                        | Operator::InlineImage { .. }
                        | Operator::Do { .. }
                )
            })
        })
}

/// Build a [`LogicalColor`] for the per-plate path from the current
/// graphics-state colour space and component values. Mirrors the
/// resolution the composite-side `build_logical_color` does, but
/// keyed on the separation walker's `gs.fill_color_space` /
/// `gs.stroke_color_space` strings and the parallel
/// `SeparationColorState` components vectors.
///
/// Returns `None` when the colour space can't be resolved or is empty.
fn logical_color_for_side<'a>(
    fill: bool,
    gs: &'a GraphicsState,
    cs: &'a SeparationColorState,
    color_spaces: &'a HashMap<String, Object>,
) -> Option<LogicalColor<'a>> {
    let space_name = if fill {
        &gs.fill_color_space
    } else {
        &gs.stroke_color_space
    };
    let components = if fill {
        &cs.fill_components
    } else {
        &cs.stroke_components
    };
    let cmyk_state = if fill {
        gs.fill_color_cmyk
    } else {
        gs.stroke_color_cmyk
    };

    // Device-family aliases: emit the operator-side LogicalColor::Device
    // so the resolver passes straight through to the right channel
    // decomposition.
    match space_name.as_str() {
        "DeviceCMYK" | "CMYK" => {
            let (c, m, y, k) = cmyk_state.or_else(|| {
                if components.len() >= 4 {
                    Some((components[0], components[1], components[2], components[3]))
                } else {
                    None
                }
            })?;
            return Some(LogicalColor::Device(DeviceColor::Cmyk(c, m, y, k)));
        },
        "DeviceRGB" | "RGB" => {
            if components.len() >= 3 {
                return Some(LogicalColor::Device(DeviceColor::Rgb(
                    components[0],
                    components[1],
                    components[2],
                )));
            }
            return None;
        },
        "DeviceGray" | "G" => {
            if !components.is_empty() {
                return Some(LogicalColor::Device(DeviceColor::Gray(components[0])));
            }
            return None;
        },
        _ => {},
    }

    // Spaced: needs a borrow into the page-resource colour-space map.
    let space = color_spaces.get(space_name)?;
    let comps: SmallVec<[f32; 8]> = components.iter().copied().collect();
    Some(LogicalColor::Spaced {
        space,
        components: comps,
    })
}

/// Dispatch a single paint operation through the resolution pipeline
/// and the [`SeparationBackend`]. Used for the spot / DeviceN / ICCBased
/// cases the inline `resolve_side` path can't resolve (notably Type-4
/// tint transforms on Separation/DeviceN sources). Returns `true` on a
/// successful pipeline dispatch; `false` if the colour can't be made
/// into a logical colour (caller falls back to the inline path).
#[allow(clippy::too_many_arguments)]
fn paint_through_pipeline(
    fill: bool,
    fill_rule: Option<FillRule>,
    path: &tiny_skia::Path,
    pixmaps: &mut [Pixmap],
    target_inks: &[InkName],
    base_transform: Transform,
    gs: &GraphicsState,
    cs: &SeparationColorState,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
    clip: Option<&Mask>,
    pipeline: &ResolutionPipeline,
    backend: &mut SeparationBackend,
) -> Result<()> {
    let _ = resources; // ResolutionContext consumes (doc, color_spaces); kept for future audits.
    let Some(logical) = logical_color_for_side(fill, gs, cs, color_spaces) else {
        return Ok(());
    };
    let side = if fill {
        PaintSide::Fill
    } else {
        PaintSide::Stroke
    };
    let intent = PaintIntent {
        kind: PaintKind::Path {
            path,
            fill_rule: fill_rule.unwrap_or(FillRule::Winding),
        },
        side,
        gs,
        color: logical,
        ctm: gs.ctm,
    };
    // Thread the same colour-policy borrows as the composite path
    // (page_renderer's run_pipeline_for_logical). The per-plate backend
    // consumes ResolvedColor::Cmyk channel-by-channel for plate routing
    // and never projects to RGBA, so the document /OutputIntents CMYK
    // profile carried here is effectively no-op for separations — the
    // plates ARE the press-target ink coverage. Threading it uniformly
    // keeps the resolver call surface symmetric with the composite path
    // so a single ColorResolver change can't silently diverge between
    // the two renderers.
    //
    // HONEST_GAP: the per-page `IccTransformCache` that amortises qcms
    // transform construction across paint operators lives on
    // `PageRenderer`. The separation walker is a free function — it
    // would need a SeparationRendererState struct to hold the cache
    // across paint operators within a page. That's a separate refactor;
    // the per-plate path doesn't actually invoke `cmyk_to_rgb_via_intent`
    // (the per-plate router consumes `ResolvedColor::Cmyk` directly),
    // so the only Transform construction here is on `/ICCBased` N=4
    // paint, and only when the embedded profile has a working CMM —
    // which is the design's expected (cold-path) case.
    let output_intent = doc.output_intent_cmyk_profile();
    let ctx = ResolutionContext::new(doc, color_spaces)
        .with_output_intent(output_intent.as_ref())
        .with_rendering_intent(crate::color::RenderingIntent::from_pdf_name(&gs.rendering_intent))
        .with_defaults(
            color_spaces.get("DefaultGray"),
            color_spaces.get("DefaultRGB"),
            color_spaces.get("DefaultCMYK"),
        );
    let cmd = pipeline.resolve(&intent, &ctx, None)?;
    // Wrap the clip mask back into a borrowed ClipPlan-equivalent via
    // the SeparationSurface's externally-visible state. The
    // SeparationBackend reads cmd.clip; build the cmd with an Arc-wrapped
    // mask only when one is present.
    let surface = SeparationSurface {
        pixmaps,
        inks: target_inks,
        base_transform,
        line: gs,
    };
    // The pipeline currently produces ClipPlan::None because we passed
    // None into resolve(); for the separation walker the active clip
    // lives on `clip_stack` and is the same mask for every plate. Hand
    // it through by rebuilding the cmd with a wrapped Arc when present.
    let cmd = if let Some(mask) = clip {
        let mut new = cmd;
        new.clip = crate::rendering::resolution::ClipPlan::Mask(std::sync::Arc::new(mask.clone()));
        new
    } else {
        cmd
    };
    backend.paint(&cmd, surface)?;
    Ok(())
}

/// Decide whether the current paint at `gs.{fill,stroke}_color_space`
/// should route through the [`ResolutionPipeline`] or stay on the
/// inline `resolve_side` fast path.
///
/// The pipeline is the only path that handles Type-4 tint transforms,
/// Separation reserved colorant names (`/All`, `/None`), and the OPM=1
/// zero-component rule via [`InkRouter`]. Process colour direct
/// (`DeviceCMYK`, `DeviceGray`), `DeviceRGB` and an ICCBased gray or RGB
/// take the inline path, which separates them into process ink; the
/// pipeline resolves RGB to a colour with no inks, and would paint nothing.
fn side_uses_pipeline(
    fill: bool,
    gs: &GraphicsState,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
) -> bool {
    let space_name = if fill {
        &gs.fill_color_space
    } else {
        &gs.stroke_color_space
    };
    // Plain Device-* names take the inline path.
    if matches!(
        space_name.as_str(),
        "DeviceCMYK" | "CMYK" | "DeviceRGB" | "RGB" | "DeviceGray" | "G"
    ) {
        return false;
    }
    // Anything else: classify, and route compound spaces through the
    // pipeline so Type-4 / DeviceN / ICCBased N=4 evaluations land.
    matches!(
        resolve_color_space(space_name, color_spaces, resources, doc),
        ResolvedSpace::Separation(_) | ResolvedSpace::DeviceN(_) | ResolvedSpace::IccCmyk
    )
}

/// Per-render shared context (read-only) passed through the operator
/// walk and into recursive Form XObject invocations.
///
/// The set of target inks is **not** stored here; instead it is passed
/// as a separate `target_inks: &[&str]` slice alongside the `&mut [Pixmap]`
/// to [`execute_separation_operators`]. This keeps the borrow checker
/// happy: the pixmaps slice is the only `&mut` in play, while everything
/// in `SeparationContext` is `&`.
struct SeparationContext<'a> {
    doc: &'a PdfDocument,
    text_rasterizer: &'a TextRasterizer,
    /// The fonts of the stream being walked, then those of the streams that
    /// invoked it.
    fonts: Arc<FontsInReach>,
    /// OCGs hidden by the document's own `/OCProperties /D` configuration
    /// (ISO 32000-1:2008 §8.11.4), computed exactly as the composite renderer
    /// computes its baseline. Without this the plates counted ink for layers
    /// the page render omits, so the two disagreed about the same page.
    excluded_layers: &'a HashSet<String>,
    /// The glyph silhouettes shown in a clipping render mode (Tr 4-7) since
    /// `BT`, as alpha coverage; intersected into the clip at `ET` (§9.3.6).
    text_clip: Option<Pixmap>,
    /// The clip levels alive across all frames of the walk: a Form XObject starts
    /// a stack of its own, so the cap on how many masks are kept is counted here,
    /// over the whole render, and not per frame.
    clip_levels: usize,
    /// How many Form XObjects the walk is inside of at this moment.
    form_depth: u32,
    /// Forms drawn so far in this render, against [`MAX_FORMS_DRAWN`].
    forms_drawn: u32,
    /// The forms being drawn now, innermost last: a form already on this stack is
    /// not drawn inside itself (ISO 32000-1 8.10.1: a form shall not invoke itself).
    active_forms: Vec<ObjectRef>,
    /// Whether a skipped form has been reported: one report per render.
    form_skip_reported: bool,
    /// How many Type 3 glyph descriptions the walk is inside of at this moment.
    type3_depth: u32,
    /// Type 3 glyph descriptions run so far in this render, against
    /// [`MAX_TYPE3_GLYPHS_DRAWN`](super::page_renderer::MAX_TYPE3_GLYPHS_DRAWN).
    type3_glyphs_drawn: u32,
    /// Whether the spent Type 3 budget has been reported: once per render.
    type3_budget_reported: bool,
    /// Whether a Type 3 glyph nested past the depth bound has been reported.
    type3_depth_reported: bool,
    /// The dictionaries of the Type 3 fonts text was shown in, by object.
    type3_dicts: HashMap<ObjectRef, Arc<Object>>,
}

/// How many Form XObject invocations one plate render draws in all (ours; ISO
/// 32000-1 Annex C sets none). Depth alone does not bound the work: a form that
/// invokes two others, to a depth of sixteen, is 2^16 invocations of the deepest
/// one. Each invocation costs a clip mask of the page's size for its /BBox (about
/// 4 ms in a debug build), so the bound is a few seconds of work in a release
/// build; a page of map symbols or icons draws a few thousand forms.
const MAX_FORMS_DRAWN: u32 = 10_000;

/// Color state tracked alongside the graphics state for separation rendering.
#[derive(Clone, Debug)]
struct SeparationColorState {
    fill_components: Vec<f32>,
    stroke_components: Vec<f32>,
}

impl SeparationColorState {
    fn new() -> Self {
        Self {
            fill_components: Vec::new(),
            stroke_components: Vec::new(),
        }
    }
}

/// Compute the initial colour components for a colour space per
/// ISO 32000-1 §8.6.4.2. `cs`/`CS` resets the current colour to these
/// values when entering the space.
fn initial_components_for_space(
    space_name: &str,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
) -> (Vec<f32>, Option<(f32, f32, f32, f32)>) {
    let resolved = resolve_color_space(space_name, color_spaces, resources, doc);
    match resolved {
        ResolvedSpace::Cmyk | ResolvedSpace::IccCmyk => {
            (vec![0.0, 0.0, 0.0, 1.0], Some((0.0, 0.0, 0.0, 1.0)))
        },
        ResolvedSpace::Rgb | ResolvedSpace::IccRgb => (vec![0.0, 0.0, 0.0], None),
        ResolvedSpace::Gray | ResolvedSpace::IccGray => (vec![0.0], None),
        ResolvedSpace::Separation(_) => (vec![1.0], None),
        ResolvedSpace::DeviceN(names) => {
            let n = names.len().max(1);
            (vec![1.0; n], None)
        },
        // §8.6.4.2: CalGray, Lab and Indexed start at 0 in each component (Lab's a*, b* at 0 too); CalRGB at 0 0 0.
        ResolvedSpace::CalGray | ResolvedSpace::Indexed { .. } => (vec![0.0], None),
        ResolvedSpace::CalRgb | ResolvedSpace::Lab { .. } => (vec![0.0, 0.0, 0.0], None),
        ResolvedSpace::Unknown => (Vec::new(), None),
    }
}

/// The state a form or a Type 3 glyph description starts in.
struct InheritedState {
    graphics: GraphicsState,
    components: SeparationColorState,
}

impl InheritedState {
    /// §8.10.1: a form starts in the state in force where it is invoked. The
    /// matrix is not in it: the transform its content is walked under holds it.
    fn of_a_form(gs: &GraphicsState, components: SeparationColorState) -> Self {
        let mut graphics = gs.clone();
        graphics.ctm = Matrix::identity();
        graphics.text_matrix = Matrix::identity();
        graphics.text_line_matrix = Matrix::identity();
        graphics.smask = None;
        Self {
            graphics,
            components,
        }
    }
}

/// Execute operators for separation plate rendering, dispatching paint
/// operations to **all** target inks in parallel.
///
/// `pixmaps` and `target_inks` are parallel slices: `pixmaps[i]` receives
/// paint for ink `target_inks[i]`. The operator stream is walked exactly
/// once; every paint site (fill, stroke, text, Form XObject) iterates the
/// pair list and contributes to each plate whose ink the current colour
/// touches.
#[allow(clippy::too_many_arguments)]
fn execute_separation_operators(
    pixmaps: &mut [Pixmap],
    base_transform: Transform,
    operators: &[Operator],
    ctx: &mut SeparationContext<'_>,
    resources: &Object,
    color_spaces: &HashMap<String, Object>,
    inherited: Option<&InheritedState>,
    target_inks: &[&str],
    initial_clip: Option<Arc<Mask>>,
) -> Result<()> {
    debug_assert_eq!(pixmaps.len(), target_inks.len());
    let mut gs_stack = GraphicsStateStack::new();
    {
        let gs = gs_stack.current_mut();
        if let Some(inherited) = inherited {
            *gs = inherited.graphics.clone();
        } else {
            gs.fill_color_space = "DeviceGray".to_string();
            gs.stroke_color_space = "DeviceGray".to_string();
            gs.fill_color_rgb = (0.0, 0.0, 0.0);
            gs.stroke_color_rgb = (0.0, 0.0, 0.0);
        }
    }

    let initial_cs = inherited
        .map(|inherited| inherited.components.clone())
        .unwrap_or_else(SeparationColorState::new);
    let mut color_state_stack: Vec<SeparationColorState> = vec![initial_cs];
    let mut current_path = PathBuilder::new();
    let mut pending_clip: Option<(tiny_skia::Path, FillRule)> = None;
    // §8.10.1: a form (or a Type 3 glyph) is painted under the clip in force
    // where it is invoked; its own clips intersect that one.
    let mut clip_stack: Vec<Option<std::sync::Arc<Mask>>> = vec![initial_clip];
    let mut in_text_object = false;

    // Pre-resolve ExtGState for the gs cache.
    let ext_g_state_resolved: Option<Object> = match resources {
        Object::Dictionary(rd) => rd
            .get("ExtGState")
            .and_then(|o| ctx.doc.resolve_object(o).ok()),
        _ => None,
    };
    let ext_g_states: Option<&HashMap<String, Object>> =
        ext_g_state_resolved.as_ref().and_then(|o| o.as_dict());
    let mut ext_g_state_cache: HashMap<String, ParsedExtGState> = HashMap::new();

    let xobjects_resolved: Option<Object> = match resources {
        Object::Dictionary(rd) => rd
            .get("XObject")
            .and_then(|o| ctx.doc.resolve_object(o).ok()),
        _ => None,
    };

    // Pixmap extent — every plate shares the same dimensions because they
    // all originate from a single allocation in `render_plates_for_inks`.
    // If `pixmaps` is empty (no inks to render), use a zero extent; the
    // operator walk still progresses for graphics-state tracking but
    // paint loops are no-ops because there are no targets.
    let pixmap_width = pixmaps.first().map(|p| p.width()).unwrap_or(0);
    let pixmap_height = pixmaps.first().map(|p| p.height()).unwrap_or(0);

    // Pipeline-driven dispatch state. The pipeline replaces the inline
    // `resolve_side` decision tree for Separation / DeviceN / ICCBased
    // sources — it's the only path that evaluates Type-4 tint
    // transforms, honours §8.6.6.3 `/All` and `/None`, and routes via
    // the §11.7.4 / §11.7.4.3 InkRouter rules. Process colour direct
    // (DeviceCMYK / DeviceGray) and DeviceRGB keep the inline fast
    // path because the inline arms are already correct for those.
    let pipeline = ResolutionPipeline::new();
    let mut backend = SeparationBackend::new();
    let target_inks_owned: Vec<InkName> = target_inks.iter().map(|s| InkName::new(*s)).collect();

    // Optional-content exclusion, mirroring the composite renderer.
    //
    // The separation renderer had no marked-content arms at all, so the /OC
    // hidden-layer exclusion the composite render applies never reached the ink
    // plates: a layer excluded from the page was still counted in the
    // separations, and two renderers of one page gave contradictory answers.
    //
    // `excluded_layer_depth` counts nested BDC/OC scopes that resolve to an
    // excluded layer; `marked_content_is_excluded` lets EMC decrement only the
    // entries that incremented.
    let mut excluded_layer_depth: u32 = 0;
    let mut marked_content_is_excluded: Vec<bool> = Vec::new();
    let excluded_layers: &HashSet<String> = ctx.excluded_layers;

    for op in operators {
        // ISO 32000-1:2008 §8.11.3: when optional content is hidden "the
        // content shall not be drawn" while "graphics state operations ...
        // shall still be applied". So suppression replaces each painting
        // operator with the path-clearing `n` rather than skipping the
        // operator loop — the path bookkeeping and every state change still
        // happen, exactly as they would if the content were visible.
        let op = if excluded_layer_depth > 0 {
            match op {
                Operator::Fill
                | Operator::FillEvenOdd
                | Operator::Stroke
                | Operator::CloseAndStroke
                | Operator::FillStroke
                | Operator::CloseFillStroke
                | Operator::FillStrokeEvenOdd
                | Operator::CloseFillStrokeEvenOdd => &Operator::EndPath,
                other => other,
            }
        } else {
            op
        };

        // Drawing an XObject or showing text inside a hidden scope marks the
        // page just as a fill would, and neither has a path-clearing
        // equivalent, so those are skipped outright.
        if excluded_layer_depth > 0
            && matches!(
                op,
                Operator::Do { .. }
                    | Operator::Tj { .. }
                    | Operator::TJ { .. }
                    | Operator::Quote { .. }
                    | Operator::DoubleQuote { .. }
                    | Operator::PaintShading { .. }
                    | Operator::InlineImage { .. }
            )
        {
            continue;
        }

        match op {
            Operator::BeginMarkedContent { .. } => {
                marked_content_is_excluded.push(false);
            },
            Operator::BeginMarkedContentDict { tag, properties } => {
                let mut is_excluded = false;
                if tag == "OC" {
                    is_excluded = crate::optional_content::resolve_and_check_ocg_excluded(
                        properties,
                        Some(resources),
                        Some(ctx.doc),
                        excluded_layers,
                    );
                }
                if is_excluded {
                    excluded_layer_depth += 1;
                }
                marked_content_is_excluded.push(is_excluded);
            },
            Operator::EndMarkedContent => {
                if let Some(was_excluded) = marked_content_is_excluded.pop() {
                    if was_excluded && excluded_layer_depth > 0 {
                        excluded_layer_depth -= 1;
                    }
                }
            },
            Operator::SaveState => {
                gs_stack.save();
                let cs = color_state_stack
                    .last()
                    .cloned()
                    .unwrap_or_else(SeparationColorState::new);
                color_state_stack.push(cs);
                clip_stack.push(clip_stack.last().cloned().unwrap_or(None));
                ctx.clip_levels += 1;
            },
            Operator::RestoreState => {
                gs_stack.restore();
                if color_state_stack.len() > 1 {
                    color_state_stack.pop();
                }
                if clip_stack.len() > 1 {
                    clip_stack.pop();
                    ctx.clip_levels = ctx.clip_levels.saturating_sub(1);
                }
            },

            Operator::Cm { a, b, c, d, e, f } => {
                let current = gs_stack.current_mut();
                let new_matrix = Matrix {
                    a: *a,
                    b: *b,
                    c: *c,
                    d: *d,
                    e: *e,
                    f: *f,
                };
                current.ctm = new_matrix.multiply(&current.ctm);
            },

            Operator::SetFillRgb { r, g, b } => {
                let gs = gs_stack.current_mut();
                gs.fill_color_rgb = (*r, *g, *b);
                gs.fill_color_space = "DeviceRGB".to_string();
                gs.fill_color_cmyk = None;
                if let Some(cs) = color_state_stack.last_mut() {
                    cs.fill_components = vec![*r, *g, *b];
                }
            },
            Operator::SetStrokeRgb { r, g, b } => {
                let gs = gs_stack.current_mut();
                gs.stroke_color_rgb = (*r, *g, *b);
                gs.stroke_color_space = "DeviceRGB".to_string();
                gs.stroke_color_cmyk = None;
                if let Some(cs) = color_state_stack.last_mut() {
                    cs.stroke_components = vec![*r, *g, *b];
                }
            },
            Operator::SetFillGray { gray } => {
                let g = *gray;
                let gs = gs_stack.current_mut();
                gs.fill_color_rgb = (g, g, g);
                gs.fill_color_space = "DeviceGray".to_string();
                gs.fill_color_cmyk = None;
                if let Some(cs) = color_state_stack.last_mut() {
                    cs.fill_components = vec![g];
                }
            },
            Operator::SetStrokeGray { gray } => {
                let g = *gray;
                let gs = gs_stack.current_mut();
                gs.stroke_color_rgb = (g, g, g);
                gs.stroke_color_space = "DeviceGray".to_string();
                gs.stroke_color_cmyk = None;
                if let Some(cs) = color_state_stack.last_mut() {
                    cs.stroke_components = vec![g];
                }
            },
            Operator::SetFillCmyk { c, m, y, k } => {
                let gs = gs_stack.current_mut();
                gs.fill_color_cmyk = Some((*c, *m, *y, *k));
                gs.fill_color_space = "DeviceCMYK".to_string();
                if let Some(cs) = color_state_stack.last_mut() {
                    cs.fill_components = vec![*c, *m, *y, *k];
                }
            },
            Operator::SetStrokeCmyk { c, m, y, k } => {
                let gs = gs_stack.current_mut();
                gs.stroke_color_cmyk = Some((*c, *m, *y, *k));
                gs.stroke_color_space = "DeviceCMYK".to_string();
                if let Some(cs) = color_state_stack.last_mut() {
                    cs.stroke_components = vec![*c, *m, *y, *k];
                }
            },
            Operator::SetFillColorSpace { name } => {
                let (components, cmyk) =
                    initial_components_for_space(name, color_spaces, resources, ctx.doc);
                let gs = gs_stack.current_mut();
                gs.fill_color_space = name.clone();
                gs.fill_color_cmyk = cmyk;
                if let Some(cs) = color_state_stack.last_mut() {
                    cs.fill_components = components;
                }
            },
            Operator::SetStrokeColorSpace { name } => {
                let (components, cmyk) =
                    initial_components_for_space(name, color_spaces, resources, ctx.doc);
                let gs = gs_stack.current_mut();
                gs.stroke_color_space = name.clone();
                gs.stroke_color_cmyk = cmyk;
                if let Some(cs) = color_state_stack.last_mut() {
                    cs.stroke_components = components;
                }
            },
            Operator::SetFillColor { components } | Operator::SetFillColorN { components, .. } => {
                let gs = gs_stack.current_mut();
                let space = gs.fill_color_space.clone();
                match space.as_str() {
                    "DeviceCMYK" | "CMYK" if components.len() >= 4 => {
                        gs.fill_color_cmyk =
                            Some((components[0], components[1], components[2], components[3]));
                    },
                    _ => {},
                }
                if let Some(cs) = color_state_stack.last_mut() {
                    cs.fill_components = components.clone();
                }
            },
            Operator::SetStrokeColor { components }
            | Operator::SetStrokeColorN { components, .. } => {
                let gs = gs_stack.current_mut();
                let space = gs.stroke_color_space.clone();
                match space.as_str() {
                    "DeviceCMYK" | "CMYK" if components.len() >= 4 => {
                        gs.stroke_color_cmyk =
                            Some((components[0], components[1], components[2], components[3]));
                    },
                    _ => {},
                }
                if let Some(cs) = color_state_stack.last_mut() {
                    cs.stroke_components = components.clone();
                }
            },

            // §8.4.3.2: a width below 0 is forced into range (Annex C).
            Operator::SetLineWidth { width } => {
                gs_stack.current_mut().line_width = width.max(0.0);
            },
            Operator::SetLineCap { cap_style } => {
                gs_stack.current_mut().line_cap = *cap_style;
            },
            Operator::SetLineJoin { join_style } => {
                gs_stack.current_mut().line_join = *join_style;
            },
            Operator::SetMiterLimit { limit } => {
                gs_stack.current_mut().miter_limit = *limit;
            },
            Operator::SetDash { array, phase } => {
                gs_stack.current_mut().set_dash_pattern(array, *phase);
            },
            Operator::SetRenderingIntent { intent } => {
                // §10.7.3 — mirror the composite renderer's dispatch.
                // The per-plate path doesn't consult OutputIntent for
                // its CMYK channels (the plates ARE the press target),
                // but `gs.rendering_intent` still flows through the
                // resolver's ICCBased N=4 path, so keeping it current
                // matches the composite path's behaviour.
                gs_stack.current_mut().rendering_intent = intent.clone();
            },

            Operator::MoveTo { x, y } => {
                current_path.move_to(*x, *y);
            },
            Operator::LineTo { x, y } => {
                current_path.line_to(*x, *y);
            },
            Operator::CurveTo {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            } => {
                current_path.cubic_to(*x1, *y1, *x2, *y2, *x3, *y3);
            },
            Operator::CurveToV { x2, y2, x3, y3 } => {
                if let Some(last) = current_path.last_point() {
                    current_path.cubic_to(last.x, last.y, *x2, *y2, *x3, *y3);
                }
            },
            Operator::CurveToY { x1, y1, x3, y3 } => {
                current_path.cubic_to(*x1, *y1, *x3, *y3, *x3, *y3);
            },
            Operator::Rectangle {
                x,
                y,
                width,
                height,
            } => {
                super::page_renderer::append_rectangle(
                    &mut current_path,
                    [*x, *y, *width, *height],
                );
            },
            Operator::ClosePath => {
                current_path.close();
            },

            Operator::Stroke | Operator::CloseAndStroke => {
                // `s` closes the subpath first (Table 60).
                if matches!(op, Operator::CloseAndStroke) {
                    current_path.close();
                }
                if let Some(path) = current_path.finish() {
                    let gs = gs_stack.current();
                    let empty = SeparationColorState::new();
                    let cs = color_state_stack.last().unwrap_or(&empty);
                    let transform = combine_transforms(base_transform, &gs.ctm);
                    let clip = clip_stack.last().and_then(|c| c.as_deref());
                    if side_uses_pipeline(false, gs, color_spaces, resources, ctx.doc) {
                        paint_through_pipeline(
                            false,
                            None,
                            &path,
                            pixmaps,
                            &target_inks_owned,
                            base_transform,
                            gs,
                            cs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            clip,
                            &pipeline,
                            &mut backend,
                        )?;
                    } else {
                        let side = resolve_side(
                            false,
                            gs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            &cs.fill_components,
                            &cs.stroke_components,
                        );
                        let bbox =
                            paint_box(&path, transform, Some((gs.line_width, gs.miter_limit)));
                        plate_paint_begins();
                        for (i, &ink) in target_inks.iter().enumerate() {
                            if let Some(tint) = side
                                .route(ink)
                                .tint()
                                .filter(|&t| plate_visit(ink, t, bbox))
                            {
                                stroke_separation(
                                    &mut pixmaps[i],
                                    &path,
                                    transform,
                                    gs,
                                    tint,
                                    clip,
                                );
                            }
                        }
                    }
                }
                // ISO 32000-1 §8.5.4: `W` / `W*` take effect once the painting
                // operator has painted, so the new clip is applied after the
                // paint above used the clip that was in force before it.
                apply_separation_clip(
                    &mut pending_clip,
                    &mut clip_stack,
                    ctx.clip_levels + 1,
                    pixmap_width,
                    pixmap_height,
                    base_transform,
                    &gs_stack,
                );
                current_path = PathBuilder::new();
            },
            Operator::Fill => {
                if let Some(path) = current_path.finish() {
                    let gs = gs_stack.current();
                    let empty = SeparationColorState::new();
                    let cs = color_state_stack.last().unwrap_or(&empty);
                    let transform = combine_transforms(base_transform, &gs.ctm);
                    let clip = clip_stack.last().and_then(|c| c.as_deref());
                    if side_uses_pipeline(true, gs, color_spaces, resources, ctx.doc) {
                        paint_through_pipeline(
                            true,
                            Some(FillRule::Winding),
                            &path,
                            pixmaps,
                            &target_inks_owned,
                            base_transform,
                            gs,
                            cs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            clip,
                            &pipeline,
                            &mut backend,
                        )?;
                    } else {
                        let side = resolve_side(
                            true,
                            gs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            &cs.fill_components,
                            &cs.stroke_components,
                        );
                        let bbox = paint_box(&path, transform, None);
                        plate_paint_begins();
                        for (i, &ink) in target_inks.iter().enumerate() {
                            if let Some(tint) = side
                                .route(ink)
                                .tint()
                                .filter(|&t| plate_visit(ink, t, bbox))
                            {
                                fill_separation(
                                    &mut pixmaps[i],
                                    &path,
                                    transform,
                                    tint,
                                    FillRule::Winding,
                                    clip,
                                );
                            }
                        }
                    }
                }
                // ISO 32000-1 §8.5.4: `W` / `W*` take effect once the painting
                // operator has painted, so the new clip is applied after the
                // paint above used the clip that was in force before it.
                apply_separation_clip(
                    &mut pending_clip,
                    &mut clip_stack,
                    ctx.clip_levels + 1,
                    pixmap_width,
                    pixmap_height,
                    base_transform,
                    &gs_stack,
                );
                current_path = PathBuilder::new();
            },
            Operator::FillEvenOdd => {
                if let Some(path) = current_path.finish() {
                    let gs = gs_stack.current();
                    let empty = SeparationColorState::new();
                    let cs = color_state_stack.last().unwrap_or(&empty);
                    let transform = combine_transforms(base_transform, &gs.ctm);
                    let clip = clip_stack.last().and_then(|c| c.as_deref());
                    if side_uses_pipeline(true, gs, color_spaces, resources, ctx.doc) {
                        paint_through_pipeline(
                            true,
                            Some(FillRule::EvenOdd),
                            &path,
                            pixmaps,
                            &target_inks_owned,
                            base_transform,
                            gs,
                            cs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            clip,
                            &pipeline,
                            &mut backend,
                        )?;
                    } else {
                        let side = resolve_side(
                            true,
                            gs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            &cs.fill_components,
                            &cs.stroke_components,
                        );
                        let bbox = paint_box(&path, transform, None);
                        plate_paint_begins();
                        for (i, &ink) in target_inks.iter().enumerate() {
                            if let Some(tint) = side
                                .route(ink)
                                .tint()
                                .filter(|&t| plate_visit(ink, t, bbox))
                            {
                                fill_separation(
                                    &mut pixmaps[i],
                                    &path,
                                    transform,
                                    tint,
                                    FillRule::EvenOdd,
                                    clip,
                                );
                            }
                        }
                    }
                }
                // ISO 32000-1 §8.5.4: `W` / `W*` take effect once the painting
                // operator has painted, so the new clip is applied after the
                // paint above used the clip that was in force before it.
                apply_separation_clip(
                    &mut pending_clip,
                    &mut clip_stack,
                    ctx.clip_levels + 1,
                    pixmap_width,
                    pixmap_height,
                    base_transform,
                    &gs_stack,
                );
                current_path = PathBuilder::new();
            },
            Operator::FillStroke | Operator::CloseFillStroke => {
                // `b` closes the subpath first (Table 60).
                if matches!(op, Operator::CloseFillStroke) {
                    current_path.close();
                }
                if let Some(path) = current_path.finish() {
                    let gs = gs_stack.current();
                    let empty = SeparationColorState::new();
                    let cs = color_state_stack.last().unwrap_or(&empty);
                    let transform = combine_transforms(base_transform, &gs.ctm);
                    let clip = clip_stack.last().and_then(|c| c.as_deref());
                    // Fill side.
                    if side_uses_pipeline(true, gs, color_spaces, resources, ctx.doc) {
                        paint_through_pipeline(
                            true,
                            Some(FillRule::Winding),
                            &path,
                            pixmaps,
                            &target_inks_owned,
                            base_transform,
                            gs,
                            cs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            clip,
                            &pipeline,
                            &mut backend,
                        )?;
                    } else {
                        let side = resolve_side(
                            true,
                            gs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            &cs.fill_components,
                            &cs.stroke_components,
                        );
                        let bbox = paint_box(&path, transform, None);
                        plate_paint_begins();
                        for (i, &ink) in target_inks.iter().enumerate() {
                            if let Some(tint) = side
                                .route(ink)
                                .tint()
                                .filter(|&t| plate_visit(ink, t, bbox))
                            {
                                fill_separation(
                                    &mut pixmaps[i],
                                    &path,
                                    transform,
                                    tint,
                                    FillRule::Winding,
                                    clip,
                                );
                            }
                        }
                    }
                    // Stroke side.
                    if side_uses_pipeline(false, gs, color_spaces, resources, ctx.doc) {
                        paint_through_pipeline(
                            false,
                            None,
                            &path,
                            pixmaps,
                            &target_inks_owned,
                            base_transform,
                            gs,
                            cs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            clip,
                            &pipeline,
                            &mut backend,
                        )?;
                    } else {
                        let side = resolve_side(
                            false,
                            gs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            &cs.fill_components,
                            &cs.stroke_components,
                        );
                        let bbox =
                            paint_box(&path, transform, Some((gs.line_width, gs.miter_limit)));
                        plate_paint_begins();
                        for (i, &ink) in target_inks.iter().enumerate() {
                            if let Some(tint) = side
                                .route(ink)
                                .tint()
                                .filter(|&t| plate_visit(ink, t, bbox))
                            {
                                stroke_separation(
                                    &mut pixmaps[i],
                                    &path,
                                    transform,
                                    gs,
                                    tint,
                                    clip,
                                );
                            }
                        }
                    }
                }
                // ISO 32000-1 §8.5.4: `W` / `W*` take effect once the painting
                // operator has painted, so the new clip is applied after the
                // paint above used the clip that was in force before it.
                apply_separation_clip(
                    &mut pending_clip,
                    &mut clip_stack,
                    ctx.clip_levels + 1,
                    pixmap_width,
                    pixmap_height,
                    base_transform,
                    &gs_stack,
                );
                current_path = PathBuilder::new();
            },
            Operator::FillStrokeEvenOdd | Operator::CloseFillStrokeEvenOdd => {
                // `b*` closes the subpath first (Table 60).
                if matches!(op, Operator::CloseFillStrokeEvenOdd) {
                    current_path.close();
                }
                if let Some(path) = current_path.finish() {
                    let gs = gs_stack.current();
                    let empty = SeparationColorState::new();
                    let cs = color_state_stack.last().unwrap_or(&empty);
                    let transform = combine_transforms(base_transform, &gs.ctm);
                    let clip = clip_stack.last().and_then(|c| c.as_deref());
                    // Fill side.
                    if side_uses_pipeline(true, gs, color_spaces, resources, ctx.doc) {
                        paint_through_pipeline(
                            true,
                            Some(FillRule::EvenOdd),
                            &path,
                            pixmaps,
                            &target_inks_owned,
                            base_transform,
                            gs,
                            cs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            clip,
                            &pipeline,
                            &mut backend,
                        )?;
                    } else {
                        let side = resolve_side(
                            true,
                            gs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            &cs.fill_components,
                            &cs.stroke_components,
                        );
                        let bbox = paint_box(&path, transform, None);
                        plate_paint_begins();
                        for (i, &ink) in target_inks.iter().enumerate() {
                            if let Some(tint) = side
                                .route(ink)
                                .tint()
                                .filter(|&t| plate_visit(ink, t, bbox))
                            {
                                fill_separation(
                                    &mut pixmaps[i],
                                    &path,
                                    transform,
                                    tint,
                                    FillRule::EvenOdd,
                                    clip,
                                );
                            }
                        }
                    }
                    // Stroke side.
                    if side_uses_pipeline(false, gs, color_spaces, resources, ctx.doc) {
                        paint_through_pipeline(
                            false,
                            None,
                            &path,
                            pixmaps,
                            &target_inks_owned,
                            base_transform,
                            gs,
                            cs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            clip,
                            &pipeline,
                            &mut backend,
                        )?;
                    } else {
                        let side = resolve_side(
                            false,
                            gs,
                            color_spaces,
                            resources,
                            ctx.doc,
                            &cs.fill_components,
                            &cs.stroke_components,
                        );
                        let bbox =
                            paint_box(&path, transform, Some((gs.line_width, gs.miter_limit)));
                        plate_paint_begins();
                        for (i, &ink) in target_inks.iter().enumerate() {
                            if let Some(tint) = side
                                .route(ink)
                                .tint()
                                .filter(|&t| plate_visit(ink, t, bbox))
                            {
                                stroke_separation(
                                    &mut pixmaps[i],
                                    &path,
                                    transform,
                                    gs,
                                    tint,
                                    clip,
                                );
                            }
                        }
                    }
                }
                // ISO 32000-1 §8.5.4: `W` / `W*` take effect once the painting
                // operator has painted, so the new clip is applied after the
                // paint above used the clip that was in force before it.
                apply_separation_clip(
                    &mut pending_clip,
                    &mut clip_stack,
                    ctx.clip_levels + 1,
                    pixmap_width,
                    pixmap_height,
                    base_transform,
                    &gs_stack,
                );
                current_path = PathBuilder::new();
            },
            Operator::EndPath => {
                apply_separation_clip(
                    &mut pending_clip,
                    &mut clip_stack,
                    ctx.clip_levels + 1,
                    pixmap_width,
                    pixmap_height,
                    base_transform,
                    &gs_stack,
                );
                current_path = PathBuilder::new();
            },

            // A clipping path made of a single `m` is empty, not absent.
            //
            // ISO 32000-1:2008 §8.5.3.3.1: "A single-point open subpath
            // (specified by a trailing m operator) shall produce no output",
            // and §8.5.4 sets the clip to the *intersection* of the current
            // clip with the new path — an intersection with an empty region is
            // empty, never "leave the old clip alone". `PathBuilder::finish`
            // rejects a lone move-to and returns `None`, and reading that as
            // "no clip was asked for" leaves the previous, far larger clip in
            // force; a following unbounded `sh` then floods it.
            //
            // The RGB renderer received this in an earlier report and this one did not, so
            // the ink plates disagreed with the page on every document
            // carrying such a clip — 66 of 3,485 in the measurement that issue
            // recorded. Same helper, so the two cannot diverge again.
            Operator::ClipNonZero => {
                if let Some(path) = current_path.clone().finish() {
                    pending_clip = Some((path, FillRule::Winding));
                } else if let Some(empty) =
                    crate::rendering::page_renderer::degenerate_clip_path(&current_path)
                {
                    pending_clip = Some((empty, FillRule::Winding));
                }
            },
            Operator::ClipEvenOdd => {
                if let Some(path) = current_path.clone().finish() {
                    pending_clip = Some((path, FillRule::EvenOdd));
                } else if let Some(empty) =
                    crate::rendering::page_renderer::degenerate_clip_path(&current_path)
                {
                    pending_clip = Some((empty, FillRule::EvenOdd));
                }
            },

            // Text object
            Operator::BeginText => {
                in_text_object = true;
                ctx.text_clip = None;
                let gs = gs_stack.current_mut();
                gs.text_matrix = Matrix::identity();
                gs.text_line_matrix = Matrix::identity();
            },
            Operator::EndText => {
                in_text_object = false;
                // §9.3.6: the outlines shown in modes 4-7 become the clip, the
                // intersection with the clip in force. Glyphs with no outline
                // leave it unchanged.
                if let Some(coverage) = ctx.text_clip.take() {
                    let data = coverage.data();
                    let depth = ctx.clip_levels + 1;
                    let may_clip = match clip_stack.last_mut() {
                        Some(slot) => {
                            may_take_new_clip_mask(slot, depth, coverage.width(), coverage.height())
                        },
                        None => false,
                    };
                    if may_clip && data.as_chunks::<4>().0.iter().any(|px| px[3] != 0) {
                        if let Some(mut mask) = Mask::new(coverage.width(), coverage.height()) {
                            let current = clip_stack.last().and_then(|c| c.as_deref());
                            for (i, d) in mask.data_mut().iter_mut().enumerate() {
                                let text = u16::from(data[i * 4 + 3]);
                                let clip = current.map_or(255, |c| u16::from(c.data()[i]));
                                *d = (text * clip / 255) as u8;
                            }
                            if let Some(slot) = clip_stack.last_mut() {
                                *slot = Some(std::sync::Arc::new(mask));
                            }
                        }
                    }
                }
            },

            // Text state
            Operator::Tc { char_space } => {
                gs_stack.current_mut().char_space = *char_space;
            },
            Operator::Tw { word_space } => {
                gs_stack.current_mut().word_space = *word_space;
            },
            Operator::Tz { scale } => {
                gs_stack.current_mut().horizontal_scaling = *scale;
            },
            Operator::TL { leading } => {
                gs_stack.current_mut().leading = *leading;
            },
            Operator::Ts { rise } => {
                gs_stack.current_mut().text_rise = *rise;
            },
            Operator::Tr { render } => {
                gs_stack.current_mut().render_mode = *render;
            },
            Operator::Tf { font, size } => {
                let wmode = ctx.fonts.infos.get(font).map(|f| f.wmode).unwrap_or(0);
                let gs = gs_stack.current_mut();
                gs.font_name = Some(font.clone());
                gs.font_size = *size;
                gs.text_wmode = wmode;
            },

            // Text positioning
            Operator::Td { tx, ty } => {
                if in_text_object {
                    let gs = gs_stack.current_mut();
                    let translation = Matrix::translation(*tx, *ty);
                    gs.text_line_matrix = translation.multiply(&gs.text_line_matrix);
                    gs.text_matrix = gs.text_line_matrix;
                }
            },
            Operator::TD { tx, ty } => {
                if in_text_object {
                    let gs = gs_stack.current_mut();
                    gs.leading = -(*ty);
                    let translation = Matrix::translation(*tx, *ty);
                    gs.text_line_matrix = translation.multiply(&gs.text_line_matrix);
                    gs.text_matrix = gs.text_line_matrix;
                }
            },
            Operator::Tm { a, b, c, d, e, f } => {
                if in_text_object {
                    let gs = gs_stack.current_mut();
                    gs.text_matrix = Matrix {
                        a: *a,
                        b: *b,
                        c: *c,
                        d: *d,
                        e: *e,
                        f: *f,
                    };
                    gs.text_line_matrix = gs.text_matrix;
                }
            },
            Operator::TStar => {
                if in_text_object {
                    let gs = gs_stack.current_mut();
                    let leading = gs.leading;
                    let translation = Matrix::translation(0.0, -leading);
                    gs.text_line_matrix = translation.multiply(&gs.text_line_matrix);
                    gs.text_matrix = gs.text_line_matrix;
                }
            },

            // Text showing. Each `render_*_to_plate` returns a scalar
            // advance along the active writing axis; the caller routes it
            // into the text matrix through `advance_text_matrix`, which
            // performs the H/V axis swap in one place.
            Operator::Tj { text } => {
                if in_text_object {
                    let advance = render_text_to_plate(
                        pixmaps,
                        text,
                        base_transform,
                        &mut gs_stack,
                        &color_state_stack,
                        color_spaces,
                        resources,
                        ctx,
                        clip_stack.last().and_then(|c| c.as_ref()),
                        target_inks,
                    )?;
                    gs_stack.current_mut().advance_text_matrix(advance);
                }
            },
            Operator::TJ { array } => {
                if in_text_object {
                    // `render_tj_to_plate` moves the text matrix element by
                    // element; applying its total again advanced every TJ
                    // twice.
                    render_tj_to_plate(
                        pixmaps,
                        array,
                        base_transform,
                        &mut gs_stack,
                        &color_state_stack,
                        color_spaces,
                        resources,
                        ctx,
                        clip_stack.last().and_then(|c| c.as_ref()),
                        target_inks,
                    )?;
                }
            },
            Operator::Quote { text } => {
                if in_text_object {
                    let gs_mut = gs_stack.current_mut();
                    let leading = gs_mut.leading;
                    let translation = Matrix::translation(0.0, -leading);
                    gs_mut.text_line_matrix = translation.multiply(&gs_mut.text_line_matrix);
                    gs_mut.text_matrix = gs_mut.text_line_matrix;

                    let advance = render_text_to_plate(
                        pixmaps,
                        text,
                        base_transform,
                        &mut gs_stack,
                        &color_state_stack,
                        color_spaces,
                        resources,
                        ctx,
                        clip_stack.last().and_then(|c| c.as_ref()),
                        target_inks,
                    )?;
                    gs_stack.current_mut().advance_text_matrix(advance);
                }
            },
            Operator::DoubleQuote {
                word_space,
                char_space,
                text,
            } => {
                if in_text_object {
                    let gs_mut = gs_stack.current_mut();
                    gs_mut.word_space = *word_space;
                    gs_mut.char_space = *char_space;
                    let leading = gs_mut.leading;
                    let translation = Matrix::translation(0.0, -leading);
                    gs_mut.text_line_matrix = translation.multiply(&gs_mut.text_line_matrix);
                    gs_mut.text_matrix = gs_mut.text_line_matrix;

                    let advance = render_text_to_plate(
                        pixmaps,
                        text,
                        base_transform,
                        &mut gs_stack,
                        &color_state_stack,
                        color_spaces,
                        resources,
                        ctx,
                        clip_stack.last().and_then(|c| c.as_ref()),
                        target_inks,
                    )?;
                    gs_stack.current_mut().advance_text_matrix(advance);
                }
            },

            // ExtGState
            Operator::SetExtGState { dict_name } => {
                let entry = ext_g_state_cache
                    .entry(dict_name.clone())
                    .or_insert_with(|| {
                        if let Some(states) = ext_g_states {
                            if let Some(state_obj) = states.get(dict_name) {
                                let state =
                                    parse_ext_g_state_inner(state_obj, ctx.doc).unwrap_or_default();
                                if matches!(state.transfer, Some(Some(_))) {
                                    super::page_renderer::report_skipped(
                                        "a transfer function (`/TR`) is not applied on the \
                                         separation plates"
                                            .to_string(),
                                    );
                                }
                                return state;
                            }
                        }
                        ParsedExtGState::default()
                    });
                entry.apply(gs_stack.current_mut());
                // Table 58: `/Font [font size]` is `Tf`, the font given by its
                // object and held here under a key no resource can have.
                if let Some((font, size)) = entry.params.font {
                    let key = super::page_renderer::font_object_key(font);
                    if !ctx.fonts.infos.contains_key(&key) {
                        let font = Object::Reference(font);
                        Arc::make_mut(&mut ctx.fonts).add_font(ctx.doc, &key, &font);
                    }
                    let gs = gs_stack.current_mut();
                    gs.text_wmode = ctx.fonts.infos.get(&key).map_or(0, |info| info.wmode);
                    gs.font_name = Some(key);
                    gs.font_size = size;
                }
            },

            // XObject — Form XObjects recurse into their content stream;
            // Image XObjects route per-channel samples to the matching ink
            // plates (§8.9, §11.7.4 default routing).
            Operator::PaintShading { .. } => super::page_renderer::report_skipped(
                "a shading (`sh`) is not drawn on the separation plates".to_string(),
            ),
            // §8.9.7: as the image XObject its dictionary, written in full,
            // describes. Bitmap fonts have one in each glyph description.
            Operator::InlineImage { dict, data } => {
                let image = Object::Stream {
                    dict: crate::extractors::images::expand_inline_image_dict((**dict).clone()),
                    data: bytes::Bytes::from(data.clone()),
                };
                paint_image_to_plates(
                    pixmaps,
                    "(inline)",
                    &image,
                    None,
                    base_transform,
                    &gs_stack,
                    color_state_stack.last(),
                    color_spaces,
                    resources,
                    ctx,
                    clip_stack.last().and_then(|c| c.as_deref()),
                    target_inks,
                )?;
            },
            Operator::Do { name } => {
                if let Some(xobjects) = xobjects_resolved.as_ref().and_then(|o| o.as_dict()) {
                    if let Some(xobj_ref_obj) = xobjects.get(name) {
                        if let Ok(xobj) = ctx.doc.resolve_object(xobj_ref_obj) {
                            if let Object::Stream { ref dict, .. } = xobj {
                                // §8.11.3.3: a hidden XObject is as if there
                                // were no `Do`. The entry is passed on as it
                                // stands: its reference names the group.
                                if dict.get("OC").is_some_and(|oc| {
                                    crate::optional_content::resolve_and_check_ocg_excluded(
                                        oc,
                                        Some(resources),
                                        Some(ctx.doc),
                                        excluded_layers,
                                    )
                                }) {
                                    continue;
                                }
                                if let Some(subtype) = dict.get("Subtype").and_then(|o| o.as_name())
                                {
                                    if subtype == "Image" {
                                        let xobj_ref = xobj_ref_obj.as_reference();
                                        paint_image_to_plates(
                                            pixmaps,
                                            name,
                                            &xobj,
                                            xobj_ref,
                                            base_transform,
                                            &gs_stack,
                                            color_state_stack.last(),
                                            color_spaces,
                                            resources,
                                            ctx,
                                            clip_stack.last().and_then(|c| c.as_deref()),
                                            target_inks,
                                        )?;
                                    } else if subtype == "Form" {
                                        let xobj_ref = xobj_ref_obj.as_reference();
                                        // A form that reaches itself, one nested too deep, or
                                        // one past the render's budget is not drawn, and the
                                        // render says so once. Decided before the stream is
                                        // decoded or parsed.
                                        let refusal = if xobj_ref
                                            .is_some_and(|r| ctx.active_forms.contains(&r))
                                        {
                                            Some("a form XObject that invokes itself is not drawn inside itself")
                                        } else if ctx.form_depth
                                            >= super::page_renderer::MAX_FORM_DEPTH
                                        {
                                            Some("a form XObject nested past the depth that is drawn is not drawn")
                                        } else if ctx.forms_drawn >= MAX_FORMS_DRAWN {
                                            Some("a form XObject past the number a plate render draws is not drawn")
                                        } else {
                                            None
                                        };
                                        if let Some(why) = refusal {
                                            if !ctx.form_skip_reported {
                                                ctx.form_skip_reported = true;
                                                super::page_renderer::report_skipped(
                                                    why.to_string(),
                                                );
                                            }
                                            continue;
                                        }
                                        ctx.forms_drawn += 1;
                                        let stream_data = if let Some(r) = xobj_ref {
                                            ctx.doc.decode_stream_with_encryption(&xobj, r)?
                                        } else {
                                            xobj.decode_stream_data()?
                                        };

                                        let form_resources =
                                            if let Some(res) = dict.get("Resources") {
                                                ctx.doc.resolve_object(res)?
                                            } else {
                                                resources.clone()
                                            };

                                        let form_cs = load_color_spaces(ctx.doc, &form_resources)?;
                                        let mut merged_cs = color_spaces.clone();
                                        merged_cs.extend(form_cs);

                                        let form_matrix = parse_form_matrix(dict, ctx.doc);
                                        let gs = gs_stack.current();
                                        let combined = combine_transforms(base_transform, &gs.ctm)
                                            .pre_concat(form_matrix);

                                        let empty = SeparationColorState::new();
                                        let cs = color_state_stack.last().unwrap_or(&empty);
                                        let mut inherited =
                                            InheritedState::of_a_form(gs, cs.clone());

                                        // Table 95: after /Matrix, the form is
                                        // clipped to /BBox (§7.3.10: it may be
                                        // indirect) — the box as a `re W n` clip
                                        // ahead of the form's own operators.
                                        let mut form_ops = form_bbox_clip_ops(dict, ctx.doc);
                                        form_ops.extend(parse_content_stream(&stream_data)?);
                                        let invoking_fonts = Arc::clone(&ctx.fonts);
                                        if dict.contains_key("Resources") {
                                            Arc::make_mut(&mut ctx.fonts).add_those_of_a_form(
                                                ctx.doc,
                                                &form_resources,
                                                &mut inherited.graphics,
                                            );
                                        }
                                        ctx.form_depth += 1;
                                        ctx.active_forms.extend(xobj_ref);
                                        let drawn = execute_separation_operators(
                                            pixmaps,
                                            combined,
                                            &form_ops,
                                            ctx,
                                            &form_resources,
                                            &merged_cs,
                                            Some(&inherited),
                                            target_inks,
                                            clip_stack.last().cloned().flatten(),
                                        );
                                        ctx.fonts = invoking_fonts;
                                        ctx.form_depth -= 1;
                                        if xobj_ref.is_some() {
                                            ctx.active_forms.pop();
                                        }
                                        drawn?;
                                    }
                                }
                            }
                        }
                    }
                }
            },

            _ => {},
        }
    }
    // Levels this frame left open (a stream may end inside `q`).
    ctx.clip_levels = ctx.clip_levels.saturating_sub(clip_stack.len() - 1);
    Ok(())
}

/// Render text into every target separation pixmap, routing each glyph
/// through the per-ink tint. The strategy is to clone the GraphicsState,
/// replace its fill colour with a grayscale paint equal to the tint, and
/// reuse the standard [`TextRasterizer`]. This preserves glyph shape,
/// kerning, and anti-aliasing — the same fidelity as the page renderer.
///
/// The returned advance is the string's §9.4.4 displacement, measured from
/// the font metrics and the text state, the same whichever plates paint.
#[allow(clippy::too_many_arguments)]
fn render_text_to_plate(
    pixmaps: &mut [Pixmap],
    text: &[u8],
    base_transform: Transform,
    gs_stack: &mut GraphicsStateStack,
    color_state_stack: &[SeparationColorState],
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    ctx: &mut SeparationContext<'_>,
    clip: Option<&Arc<Mask>>,
    target_inks: &[&str],
) -> Result<f32> {
    let gs = gs_stack.current();
    let empty = SeparationColorState::new();
    let cs = color_state_stack.last().unwrap_or(&empty);
    let transform = combine_transforms(base_transform, &gs.ctm);

    // §9.6.5: a Type 3 glyph is a content stream, run here as the page
    // renderer runs it; the text rasteriser has no outline for it.
    if let Some((font_info, font_dict)) = type3_font_of(gs, ctx) {
        let gs = gs.clone();
        let cs = cs.clone();
        let invoking_fonts = Arc::clone(&ctx.fonts);
        let own = font_dict
            .as_dict()
            .and_then(|font| font.get("Resources"))
            .and_then(|own| ctx.doc.resolve_object(own).ok());
        if let Some(own) = own {
            Arc::make_mut(&mut ctx.fonts).add(ctx.doc, &own);
        }
        let drawn = render_type3_to_plates(
            pixmaps,
            text,
            base_transform,
            &gs,
            &cs,
            color_spaces,
            resources,
            ctx,
            target_inks,
            clip.cloned(),
            &font_info,
            &font_dict,
        );
        ctx.fonts = invoking_fonts;
        drawn?;
        return Ok(super::text_rasterizer::measure_text_bytes(text, &gs, Some(&font_info)));
    }

    // §9.3.6: modes 4-7 add the glyph outlines to the clip applied at ET,
    // whatever the plates paint; the coverage is the glyphs filled opaque.
    if gs.render_mode >= 4 {
        if let Some(first) = pixmaps.first() {
            if ctx.text_clip.is_none() {
                ctx.text_clip = Pixmap::new(first.width(), first.height());
            }
            if let Some(scratch) = ctx.text_clip.as_mut() {
                let mut cov = gs.clone();
                cov.render_mode = 0;
                cov.fill_alpha = 1.0;
                cov.fill_color_rgb = (0.0, 0.0, 0.0);
                cov.blend_mode = "Normal".to_string();
                let _ = ctx.text_rasterizer.render_text(
                    scratch,
                    text,
                    transform,
                    &cov,
                    None,
                    resources,
                    ctx.doc,
                    None,
                    &ctx.fonts.infos,
                );
            }
        }
    }

    // Render mode 3 = invisible text; mode 7 = clip-only, no paint (§9.3.6,
    // WS1.5). Both advance the text matrix but skip painting.
    if gs.render_mode == 3 || gs.render_mode == 7 {
        return Ok(ctx.text_rasterizer.measure_text(text, gs, &ctx.fonts.infos));
    }

    // §9.3.6: the render mode says which sides paint; each side reaches a
    // plate with its own colour's share of that plate's ink (§11.7.4).
    let fills = matches!(gs.render_mode, 0 | 2 | 4 | 6);
    let strokes = matches!(gs.render_mode, 1 | 2 | 5 | 6);
    let clips = gs.render_mode >= 4;
    let resolve = |fill: bool| {
        resolve_side(
            fill,
            gs,
            color_spaces,
            resources,
            ctx.doc,
            &cs.fill_components,
            &cs.stroke_components,
        )
    };
    let fill_side = fills.then(|| resolve(true));
    let stroke_side = strokes.then(|| resolve(false));
    let tint_of = |side: &Option<ResolvedSide>, ink: &str| match side.as_ref().map(|s| s.route(ink))
    {
        Some(PaintAction::Paint(t)) => Some(t),
        _ => None,
    };
    plate_paint_begins();
    for (i, &ink) in target_inks.iter().enumerate() {
        let fill_tint = tint_of(&fill_side, ink);
        let stroke_tint = tint_of(&stroke_side, ink);
        // A knockout on both sides is one visit, as a paint on either is.
        let visit = fill_tint
            .into_iter()
            .chain(stroke_tint)
            .fold(None, |a: Option<f32>, t| Some(a.map_or(t, |a| a.max(t))));
        if visit.is_some_and(|t| !plate_visit(ink, t, None)) {
            continue;
        }
        // The sides that reach this plate, as a render mode of their own.
        let mode = match (fill_tint.is_some(), stroke_tint.is_some()) {
            (true, true) => 2,
            (true, false) => 0,
            (false, true) => 1,
            (false, false) => continue,
        } + if clips { 4 } else { 0 };

        // Build a faked-grayscale GraphicsState so the rasteriser paints in
        // (tint, tint, tint) which becomes the plate value in the R channel.
        let mut faux = gs.clone();
        faux.render_mode = mode;
        if let Some(tint) = fill_tint {
            faux.fill_color_rgb = (tint, tint, tint);
        }
        if let Some(tint) = stroke_tint {
            faux.stroke_color_rgb = (tint, tint, tint);
        }
        faux.fill_alpha = 1.0;
        faux.stroke_alpha = 1.0;
        faux.blend_mode = "Normal".to_string();

        ctx.text_rasterizer.render_text(
            &mut pixmaps[i],
            text,
            transform,
            &faux,
            // The separation backend bakes its own faux grayscale into
            // `faux.fill_color_rgb`; the composite-side resolution pipeline
            // is not in play here, so no colour override is needed.
            None,
            resources,
            ctx.doc,
            clip.map(|c| c.as_ref()),
            &ctx.fonts.infos,
        )?;
    }

    // §9.4.4: the text position moves by the string's displacement whatever
    // the plates paint. The painter's own advance does not follow a Type 3
    // font's glyph widths, so a run that inked some plate put the next
    // string short of its place.
    Ok(ctx.text_rasterizer.measure_text(text, gs, &ctx.fonts.infos))
}

/// Run the glyph description of each code of `text`, in the Type 3 font of
/// `gs`, into every target plate (ISO 32000-1:2008 §9.6.5), each glyph placed
/// by §9.4.4's text rendering matrix and the font's `/FontMatrix`, as the
/// composite renderer places it.
///
/// A `d1` glyph is a mask for the text's colour: it inherits the text's paint
/// (the stroke colour for text that is only stroked, Tr 1 and 5; the fill
/// colour otherwise) on both sides and its own colour operators are dropped,
/// so each plate takes that colour's tint. A `d0` glyph starts from the text's
/// colours and may set its own. Only render mode 3 hides a Type 3 glyph
/// (§9.3.6). A glyph description nested past [`MAX_TYPE3_DEPTH`] levels is not
/// run, and the render says so once.
///
/// [`MAX_TYPE3_DEPTH`]: super::page_renderer::MAX_TYPE3_DEPTH
#[allow(clippy::too_many_arguments)]
fn render_type3_to_plates(
    pixmaps: &mut [Pixmap],
    text: &[u8],
    base_transform: Transform,
    gs: &GraphicsState,
    cs: &SeparationColorState,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    ctx: &mut SeparationContext<'_>,
    target_inks: &[&str],
    clip: Option<Arc<Mask>>,
    font_info: &FontInfo,
    font_dict: &Object,
) -> Result<()> {
    if gs.render_mode == 3 {
        return Ok(());
    }
    let doc = ctx.doc;
    let Some(font_dict) = font_dict.as_dict() else {
        return Ok(());
    };
    let char_procs_obj = font_dict
        .get("CharProcs")
        .and_then(|o| doc.resolve_object(o).ok());
    let Some(char_procs) = char_procs_obj.as_ref().and_then(|o| o.as_dict()) else {
        return Ok(());
    };
    if ctx.type3_depth >= super::page_renderer::MAX_TYPE3_DEPTH {
        if !ctx.type3_depth_reported {
            ctx.type3_depth_reported = true;
            super::page_renderer::report_skipped(
                "a Type 3 glyph nested past the depth that is drawn is not drawn on the plates"
                    .to_string(),
            );
        }
        return Ok(());
    }
    let font_matrix = super::page_renderer::type3_font_matrix(font_dict);
    let font_resources = font_dict
        .get("Resources")
        .and_then(|o| doc.resolve_object(o).ok())
        .unwrap_or_else(|| resources.clone());
    let mut glyph_cs = color_spaces.clone();
    glyph_cs.extend(load_color_spaces(doc, &font_resources)?);

    let tm = &gs.text_matrix;
    let combined_base = combine_transforms(base_transform, &gs.ctm)
        .pre_concat(Transform::from_row(tm.a, tm.b, tm.c, tm.d, tm.e, tm.f));
    let h_scale = gs.horizontal_scaling / 100.0;
    // The text's paint, for a d1 glyph's fills and strokes alike.
    let stroked_only = matches!(gs.render_mode, 1 | 5);
    let (paint_space, paint_cmyk, paint_components) = if stroked_only {
        (
            gs.stroke_color_space.clone(),
            gs.stroke_color_cmyk,
            cs.stroke_components.clone(),
        )
    } else {
        (gs.fill_color_space.clone(), gs.fill_color_cmyk, cs.fill_components.clone())
    };

    let mut x_cursor = 0.0f32;
    for &code in text {
        let glyph_adv =
            font_info.get_glyph_width(u16::from(code)) * gs.font_size * font_info.font_matrix_a;
        let budget = super::page_renderer::MAX_TYPE3_GLYPHS_DRAWN;
        let stream = font_info
            .diff_glyph_names
            .get(&code)
            .and_then(|name| char_procs.get(name));
        // The budget is charged before the description is decoded or parsed.
        let stream = stream.filter(|_| {
            if ctx.type3_glyphs_drawn < budget {
                ctx.type3_glyphs_drawn += 1;
                return true;
            }
            if !ctx.type3_budget_reported {
                ctx.type3_budget_reported = true;
                super::page_renderer::report_skipped(format!(
                    "the plate render's budget of {budget} Type 3 glyph descriptions is \
                     spent; the remaining Type 3 glyphs are not drawn"
                ));
            }
            false
        });
        let data =
            stream.and_then(|stream| super::page_renderer::decode_type3_charproc(doc, stream));
        if let Some(data) = data {
            // A malformed description is left out, as on the composite page;
            // its advance is still taken.
            if let Ok(mut ops) = parse_content_stream(&data) {
                let is_d1 = ops
                    .iter()
                    .find_map(|op| match op {
                        Operator::Other { name, .. } if name == "d1" => Some(true),
                        Operator::Other { name, .. } if name == "d0" => Some(false),
                        _ => None,
                    })
                    .unwrap_or(false);
                let mut graphics = GraphicsState::new();
                graphics.fill_overprint = gs.fill_overprint;
                graphics.stroke_overprint = gs.stroke_overprint;
                graphics.overprint_mode = gs.overprint_mode;
                let components = if is_d1 {
                    ops.retain(|op| !is_colour_operator(op));
                    graphics.fill_color_space.clone_from(&paint_space);
                    graphics.stroke_color_space.clone_from(&paint_space);
                    graphics.fill_color_cmyk = paint_cmyk;
                    graphics.stroke_color_cmyk = paint_cmyk;
                    SeparationColorState {
                        fill_components: paint_components.clone(),
                        stroke_components: paint_components.clone(),
                    }
                } else {
                    graphics.fill_color_space.clone_from(&gs.fill_color_space);
                    graphics
                        .stroke_color_space
                        .clone_from(&gs.stroke_color_space);
                    graphics.fill_color_cmyk = gs.fill_color_cmyk;
                    graphics.stroke_color_cmyk = gs.stroke_color_cmyk;
                    cs.clone()
                };
                let inherited = InheritedState {
                    graphics,
                    components,
                };
                let glyph_transform = combined_base
                    .pre_translate(x_cursor * h_scale, gs.text_rise)
                    .pre_scale(gs.font_size * h_scale, gs.font_size)
                    .pre_concat(font_matrix);
                ctx.type3_depth += 1;
                let drawn = execute_separation_operators(
                    pixmaps,
                    glyph_transform,
                    &ops,
                    ctx,
                    &font_resources,
                    &glyph_cs,
                    Some(&inherited),
                    target_inks,
                    clip.clone(),
                );
                ctx.type3_depth -= 1;
                drawn?;
            }
        }
        x_cursor += glyph_adv + gs.char_space;
        if code == 0x20 {
            x_cursor += gs.word_space;
        }
    }
    Ok(())
}

/// The Type 3 font `gs` shows text in, and its dictionary.
fn type3_font_of(
    gs: &GraphicsState,
    ctx: &mut SeparationContext<'_>,
) -> Option<(Arc<FontInfo>, Arc<Object>)> {
    let name = gs.font_name.as_deref()?;
    let info = ctx.fonts.infos.get(name)?;
    if info.subtype != "Type3" {
        return None;
    }
    let object = ctx.fonts.objects.get(name)?;
    let reference = object.as_reference();
    let known = reference.and_then(|r| ctx.type3_dicts.get(&r)).cloned();
    let dict = match known {
        Some(dict) => dict,
        None => Arc::new(ctx.doc.resolve_object(object).ok()?),
    };
    let info = Arc::clone(info);
    if let Some(r) = reference {
        ctx.type3_dicts.insert(r, Arc::clone(&dict));
    }
    Some((info, dict))
}

/// Whether `op` sets a colour or a colour space (§8.6.8, Table 74): the
/// operators a `d1` glyph description's colour is not taken from (§9.6.5).
fn is_colour_operator(op: &Operator) -> bool {
    matches!(
        op,
        Operator::SetFillRgb { .. }
            | Operator::SetStrokeRgb { .. }
            | Operator::SetFillGray { .. }
            | Operator::SetStrokeGray { .. }
            | Operator::SetFillCmyk { .. }
            | Operator::SetStrokeCmyk { .. }
            | Operator::SetFillColorSpace { .. }
            | Operator::SetStrokeColorSpace { .. }
            | Operator::SetFillColor { .. }
            | Operator::SetStrokeColor { .. }
            | Operator::SetFillColorN { .. }
            | Operator::SetStrokeColorN { .. }
    )
}

/// Render a TJ array (sequence of strings + offsets) into all target
/// plates. Walks the array applying offsets between strings, painting
/// each string component via [`render_text_to_plate`]. The text matrix in
/// `gs_stack` is advanced here, element by element; the returned total is
/// informational and must not be applied again.
#[allow(clippy::too_many_arguments)]
fn render_tj_to_plate(
    pixmaps: &mut [Pixmap],
    array: &[TextElement],
    base_transform: Transform,
    gs_stack: &mut GraphicsStateStack,
    color_state_stack: &[SeparationColorState],
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    ctx: &mut SeparationContext<'_>,
    clip: Option<&Arc<Mask>>,
    target_inks: &[&str],
) -> Result<f32> {
    let mut total_advance = 0.0;
    for element in array {
        match element {
            TextElement::String(text) => {
                let advance = render_text_to_plate(
                    pixmaps,
                    text,
                    base_transform,
                    gs_stack,
                    color_state_stack,
                    color_spaces,
                    resources,
                    ctx,
                    clip,
                    target_inks,
                )?;
                gs_stack.current_mut().advance_text_matrix(advance);
                total_advance += advance;
            },
            TextElement::Offset(offset) => {
                let shift = gs_stack.current().tj_adjustment(*offset);
                gs_stack.current_mut().advance_text_matrix(shift);
                total_advance += shift;
            },
        }
    }
    Ok(total_advance)
}

/// Fill a path into the separation pixmap with the given tint value.
///
/// `pub(crate)` so the resolution pipeline's [`super::resolution::SeparationBackend`]
/// can take it as a parity reference in its byte-for-byte equivalence test.
/// The shipping per-plate walker calls it directly; production callers
/// outside the renderer should not.
pub(crate) fn fill_separation(
    pixmap: &mut Pixmap,
    path: &tiny_skia::Path,
    transform: Transform,
    tint: f32,
    fill_rule: FillRule,
    clip: Option<&Mask>,
) {
    let gray = (tint.clamp(0.0, 1.0) * 255.0).round() as u8;
    let color = tiny_skia::Color::from_rgba8(gray, gray, gray, 255);
    let mut paint = tiny_skia::Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    // SourceOver with opaque (alpha=255) source = replacement; this matches
    // PDF's opaque painting model where each new fill overwrites the pixels
    // under it within the path. Overlapping fills are *not* accumulated —
    // PDF separation semantics dictate last-writer-wins per ink at the
    // overlapping pixels, which SourceOver gives us for free.
    paint.blend_mode = tiny_skia::BlendMode::SourceOver;

    if gray == 0 && plate_has_no_ink_under(pixmap, path, transform, 0.0) {
        return;
    }
    guarded_fill_path(pixmap, path, &paint, fill_rule, transform, clip);
}

/// Whether the plate holds no ink anywhere a paint of `path` under
/// `transform`, widened by `reach` device pixels (half a stroke's width and
/// its joins), could touch.
///
/// With overprint off, painting in one ink paints every other plate with
/// tint 0 over the same area (§11.7.4), so a page of many inks paints each
/// plate once per paint operator in any ink. Where the plate is still bare,
/// a tint-0 paint leaves its tint where it was — the plate is the red
/// channel, and painting black over black composites to black whatever the
/// coverage — and costs the whole rasterisation for nothing. This holds
/// because every plate paint composites with `SourceOver`, under which the
/// red channel does not depend on the plate's alpha; a plate blend mode
/// that reads the destination would need this check revisited. The box is the
/// path's bounds mapped to device space, so a plate whose ink lies outside
/// it is left as it is either way.
pub(crate) fn plate_has_no_ink_under(
    pixmap: &Pixmap,
    path: &tiny_skia::Path,
    transform: Transform,
    reach: f32,
) -> bool {
    // A pixel of anti-aliasing on every side.
    let Some((x0, y0, x1, y1)) = super::device_box(path.bounds(), transform, reach + 2.0) else {
        return false;
    };
    let (w, h) = (pixmap.width(), pixmap.height());
    let clamp = |v: f32, hi: u32| v.clamp(0.0, hi as f32) as usize;
    let (cx0, cy0, cx1, cy1) = (
        clamp(x0.floor(), w),
        clamp(y0.floor(), h),
        clamp(x1.ceil(), w),
        clamp(y1.ceil(), h),
    );
    let data = pixmap.data();
    let stride = w as usize * 4;
    (cy0..cy1).all(|y| {
        let row = &data[y * stride + cx0 * 4..y * stride + cx1 * 4];
        row.iter().step_by(4).all(|&v| v == 0)
    })
}

/// Stroke a path into the separation pixmap with the given tint value.
pub(crate) fn stroke_separation(
    pixmap: &mut Pixmap,
    path: &tiny_skia::Path,
    transform: Transform,
    gs: &GraphicsState,
    tint: f32,
    clip: Option<&Mask>,
) {
    let gray = (tint.clamp(0.0, 1.0) * 255.0).round() as u8;
    let color = tiny_skia::Color::from_rgba8(gray, gray, gray, 255);
    let mut paint = tiny_skia::Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;

    // The same stroke the composite draws (§10.6.5 under /SA true), so a plate
    // and the page it separates agree on a line's thickness.
    let adjusted = super::path_rasterizer::adjusted_stroke(path, transform, gs);
    let (draw_path, draw_transform, width, dash) = match &adjusted {
        Some((p, w, scale)) => {
            (p, Transform::identity(), *w, super::path_rasterizer::stroke_dash(gs, *scale))
        },
        None => (path, transform, gs.line_width, super::path_rasterizer::stroke_dash(gs, 1.0)),
    };
    let mut stroke = tiny_skia::Stroke::default();
    stroke.width = width;
    stroke.line_cap = match gs.line_cap {
        1 => tiny_skia::LineCap::Round,
        2 => tiny_skia::LineCap::Square,
        _ => tiny_skia::LineCap::Butt,
    };
    stroke.line_join = match gs.line_join {
        1 => tiny_skia::LineJoin::Round,
        2 => tiny_skia::LineJoin::Bevel,
        _ => tiny_skia::LineJoin::Miter,
    };
    stroke.miter_limit = gs.miter_limit;

    stroke.dash = dash;

    // Half the width, times the miter limit for the joins (§8.4.3.5), in
    // device pixels.
    let reach =
        gs.line_width.abs().max(1.0) * gs.miter_limit.max(1.0) * super::device_stretch(transform);
    if gray == 0 && plate_has_no_ink_under(pixmap, path, transform, reach) {
        return;
    }
    guarded_stroke_path(pixmap, draw_path, &paint, &stroke, draw_transform, clip, false);
}

/// Apply a pending clip path to the clip stack.
///
/// The clip mask is identical across all plates — it depends only on the
/// path, fill rule, current transform, and pixmap dimensions (which are
/// shared). So we build it once and store it on the shared clip stack.
fn apply_separation_clip(
    pending: &mut Option<(tiny_skia::Path, FillRule)>,
    clip_stack: &mut Vec<Option<std::sync::Arc<Mask>>>,
    depth: usize,
    pixmap_width: u32,
    pixmap_height: u32,
    base_transform: Transform,
    gs_stack: &GraphicsStateStack,
) {
    if let Some((path, fill_rule)) = pending.take() {
        // No pixmaps means no plates to clip — bail out early. Width/height
        // would be zero and Mask::new would refuse them anyway.
        if pixmap_width == 0 || pixmap_height == 0 {
            return;
        }
        let gs = gs_stack.current();
        let transform = combine_transforms(base_transform, &gs.ctm);

        // See `apply_pending_clip` in page_renderer: a clip path beyond f32
        // device precision is dropped, not materialized as an empty mask.
        if !device_bounds_rasterizable(&path, transform) {
            log::debug!("skipping clip beyond f32 device precision: {:?}", path.bounds());
            return;
        }

        // Each saved level whose clip narrows keeps a page-sized mask so that
        // `Q` restores the enclosing one; a stream nesting hundreds of levels
        // held hundreds of them (about 295 MB for 600). `q` now shares the
        // enclosing mask instead of copying it, and past the depth the page
        // renderer keeps a clip that would need a new mask gets one shared empty
        // mask: nothing deeper is painted (a limit errs towards painting less)
        // and the loss is reported.
        let Some(slot) = clip_stack.last_mut() else {
            return;
        };
        if !may_take_new_clip_mask(slot, depth, pixmap_width, pixmap_height) {
            return;
        }

        if let Some(path_transformed) = path.transform(transform) {
            // A rectangle over the whole plate clips nothing: its mask is
            // opaque everywhere, so intersecting with it leaves the clip as it
            // is. A form's bounding box usually is one, and building a
            // page-sized mask for each of thousands of forms only to keep the
            // clip unchanged was most of the cost of drawing them.
            if rect_covers_plate(&path_transformed, pixmap_width, pixmap_height) {
                return;
            }
            let Some(mut new_mask) = Mask::new(pixmap_width, pixmap_height) else {
                return;
            };
            new_mask.fill_path(&path_transformed, fill_rule, true, Transform::identity());

            // The result is a fresh mask, never a write through the handle: the
            // handle may still be the enclosing level's.
            if let Some(current_mask) = slot.as_deref() {
                let mut combined = current_mask.clone();
                let combined_data = combined.data_mut();
                let new_data = new_mask.data();
                for i in 0..combined_data.len() {
                    combined_data[i] = ((combined_data[i] as u32 * new_data[i] as u32) / 255) as u8;
                }
                *slot = Some(std::sync::Arc::new(combined));
            } else {
                *slot = Some(std::sync::Arc::new(new_mask));
            }
        }
    }
}

/// Whether `path` (in device space) is one axis-aligned rectangle that covers
/// every pixel of a `width` × `height` plate: four corners, joined by lines,
/// at or beyond the plate's edges. Filled under either rule, such a path
/// covers each pixel fully.
fn rect_covers_plate(path: &tiny_skia::Path, width: u32, height: u32) -> bool {
    use tiny_skia::PathSegment;
    let mut corners: Vec<tiny_skia::Point> = Vec::with_capacity(5);
    let mut moves = 0;
    for segment in path.segments() {
        match segment {
            PathSegment::MoveTo(p) => {
                moves += 1;
                if moves > 1 {
                    return false;
                }
                corners.push(p);
            },
            PathSegment::LineTo(p) => corners.push(p),
            PathSegment::Close => {},
            _ => return false,
        }
    }
    // A closing line back to the first corner is the same rectangle.
    if corners.len() == 5 && corners[4] == corners[0] {
        corners.pop();
    }
    if corners.len() != 4 {
        return false;
    }
    let b = path.bounds();
    let on_corner = |p: &tiny_skia::Point| {
        (p.x == b.left() || p.x == b.right()) && (p.y == b.top() || p.y == b.bottom())
    };
    // Four distinct corners of the bounds, each side axis-aligned.
    let axis_aligned = (0..4).all(|i| {
        let (a, c) = (corners[i], corners[(i + 1) % 4]);
        (a.x == c.x) != (a.y == c.y)
    });
    corners.iter().all(on_corner)
        && axis_aligned
        && b.left() <= 0.0
        && b.top() <= 0.0
        && b.right() >= width as f32
        && b.bottom() >= height as f32
}

/// Whether the clip level `slot` may take a mask of its own at graphics-state
/// `depth` (counted over every frame of the walk). Past the depth the page
/// renderer keeps, a clip that would need a new mask gets one shared empty mask
/// instead: nothing deeper is painted (a limit errs towards painting less) and
/// the loss is reported. Returns `false` in that case; the slot is then set.
fn may_take_new_clip_mask(
    slot: &mut Option<std::sync::Arc<Mask>>,
    depth: usize,
    width: u32,
    height: u32,
) -> bool {
    let max_depth = super::page_renderer::max_clip_mask_depth(width, height);
    let needs_new_mask = slot
        .as_ref()
        .is_none_or(|m| std::sync::Arc::strong_count(m) > 1);
    if depth <= max_depth || !needs_new_mask {
        return true;
    }
    let empty = super::page_renderer::shared_empty_mask(width, height);
    if !slot
        .as_ref()
        .zip(empty.as_ref())
        .is_some_and(|(a, b)| std::sync::Arc::ptr_eq(a, b))
    {
        super::page_renderer::report_skipped(format!(
            "a clipping path nested {depth} graphics states deep, past the \
             {max_depth} that are kept, is not applied; what it encloses is \
             not painted"
        ));
    }
    *slot = empty;
    false
}

/// The operators that clip a form to its `/BBox` (`x y w h re W n`), empty
/// when the box is missing or malformed.
fn form_bbox_clip_ops(dict: &HashMap<String, Object>, doc: &PdfDocument) -> Vec<Operator> {
    let Some(Object::Array(arr)) = dict.get("BBox").and_then(|b| doc.resolve_object(b).ok()) else {
        return Vec::new();
    };
    let n: Vec<f32> = arr
        .iter()
        .filter_map(|o| {
            let o = doc.resolve_object(o).ok()?;
            o.as_real()
                .map(|r| r as f32)
                .or_else(|| o.as_integer().map(|i| i as f32))
        })
        .collect();
    let [x0, y0, x1, y1] = n[..] else {
        return Vec::new();
    };
    vec![
        Operator::Rectangle {
            x: x0.min(x1),
            y: y0.min(y1),
            width: (x1 - x0).abs(),
            height: (y1 - y0).abs(),
        },
        Operator::ClipNonZero,
        Operator::EndPath,
    ]
}

/// Parse a form XObject matrix from its dictionary; an indirect `/Matrix`
/// (§7.3.10) is the same value.
fn parse_form_matrix(dict: &HashMap<String, Object>, doc: &PdfDocument) -> Transform {
    let matrix = dict.get("Matrix").and_then(|m| doc.resolve_object(m).ok());
    if let Some(Object::Array(arr)) = matrix {
        let get_f32 = |i: usize| -> f32 {
            match arr.get(i) {
                Some(Object::Real(v)) => *v as f32,
                Some(Object::Integer(v)) => *v as f32,
                _ => {
                    if i == 0 || i == 3 {
                        1.0
                    } else {
                        0.0
                    }
                },
            }
        };
        Transform::from_row(get_f32(0), get_f32(1), get_f32(2), get_f32(3), get_f32(4), get_f32(5))
    } else {
        Transform::identity()
    }
}

/// Combine two transformations (base + CTM).
fn combine_transforms(base: Transform, ctm: &Matrix) -> Transform {
    base.pre_concat(Transform::from_row(ctm.a, ctm.b, ctm.c, ctm.d, ctm.e, ctm.f))
}

/// Resolve the image XObject's declared `/ColorSpace` to a [`ResolvedSpace`].
///
/// Handles all three syntactic shapes the spec allows:
/// - `/DeviceCMYK` (a name) — direct, honouring `Default*` remap from the
///   page's `/Resources/ColorSpace` per §8.6.5.6.
/// - `[/Separation /InkName /Alt /Tint]` (inline array) — classified directly.
/// - An indirect reference to either of the above — resolved first.
fn resolve_image_color_space(
    image_dict: &HashMap<String, Object>,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
) -> ResolvedSpace {
    let cs_obj = match image_dict.get("ColorSpace") {
        Some(o) => o,
        None => return ResolvedSpace::Unknown,
    };
    let resolved_obj = match cs_obj.as_reference() {
        Some(r) => match doc.load_object(r) {
            Ok(o) => o,
            Err(_) => return ResolvedSpace::Unknown,
        },
        None => cs_obj.clone(),
    };
    if let Some(name) = resolved_obj.as_name() {
        return resolve_color_space(name, color_spaces, resources, doc);
    }
    classify_resolved(&resolved_obj, color_spaces, resources, doc)
}

/// For a given source colour space and target ink, return the index of the
/// channel that contributes to that ink, or `None` when the ink is outside
/// the source's colorant set.
///
/// Matching mirrors `resolve_side`:
/// - DeviceCMYK / IccCmyk: Cyan/Magenta/Yellow/Black → 0/1/2/3, spots → None
/// - Separation(name): match against the named ink (and `/All`); else None
/// - DeviceN(names): position of the matching name (or `/All`)
/// - RGB / Gray / Unknown: None (no plate intent)
fn image_channel_for_ink(space: &ResolvedSpace, ink: &str) -> Option<usize> {
    match space {
        ResolvedSpace::Cmyk | ResolvedSpace::IccCmyk => match ink {
            "Cyan" => Some(0),
            "Magenta" => Some(1),
            "Yellow" => Some(2),
            "Black" => Some(3),
            _ => None,
        },
        ResolvedSpace::Separation(name) => {
            if name == "None" {
                None
            } else if name == "All" || name == ink {
                Some(0)
            } else {
                None
            }
        },
        ResolvedSpace::DeviceN(names) => names
            .iter()
            .position(|n| n.as_str() != "None" && (n == "All" || n == ink)),
        ResolvedSpace::Rgb
        | ResolvedSpace::Gray
        | ResolvedSpace::IccRgb
        | ResolvedSpace::IccGray
        | ResolvedSpace::CalGray
        | ResolvedSpace::CalRgb
        | ResolvedSpace::Lab { .. }
        | ResolvedSpace::Indexed { .. }
        | ResolvedSpace::Unknown => None,
    }
}

/// Pull samples for `target_channel` out of an interleaved 8-bpc image buffer
/// (`stride` bytes per pixel). Returns a `W*H` byte plane suitable for blitting
/// as the R channel of an opaque grayscale RGBA pixmap.
fn extract_image_channel(
    samples: &[u8],
    pixel_count: usize,
    stride: usize,
    target_channel: usize,
) -> Vec<u8> {
    let mut plane = Vec::with_capacity(pixel_count);
    for p in 0..pixel_count {
        let off = p * stride + target_channel;
        plane.push(samples.get(off).copied().unwrap_or(0));
    }
    plane
}

/// Blit a single-channel ink-coverage plane (`W*H` bytes, 0 = no ink, 255 =
/// full ink) into the destination separation pixmap at the image's
/// CTM-derived transform. The image is treated as occupying the PDF unit
/// square in user space; the formula mirrors `page_renderer.rs:2146-2148`
/// (pre-translate y by 1, pre-scale 1/w by -1/h to flip the row order).
fn blit_image_plane_to_plate(
    dst: &mut Pixmap,
    plane: &[u8],
    (src_w, src_h): (u32, u32),
    carried: (u32, u32),
    masks: &[image::GrayImage],
    transform: Transform,
    clip: Option<&Mask>,
    interpolate: bool,
) {
    // Build an RGBA buffer where every channel carries the plane
    // value. `Pixmap::draw_pixmap` then composites with SourceOver at
    // alpha 255 (opaque replacement), so the R channel at the destination
    // ends up equal to the source value — the same convention as
    // `fill_separation`. Outside `carried`, and where a mask hides the image
    // (§8.9.6), it is transparent, and the plate keeps what it has.
    let n = (src_w as usize) * (src_h as usize);
    if plane.len() < n {
        return;
    }
    let mut rgba = Vec::with_capacity(n * 4);
    for (y, row) in (0..).zip(plane[..n].chunks_exact(src_w.max(1) as usize)) {
        for (x, &v) in (0..).zip(row) {
            let is_carried = x < carried.0 && y < carried.1;
            rgba.extend_from_slice(&if is_carried { [v, v, v, 255] } else { [0; 4] });
        }
    }
    let Some(mut image) = image::RgbaImage::from_raw(src_w, src_h, rgba) else {
        return;
    };
    if !masks.is_empty() {
        let cap = (dst.width(), dst.height());
        let target = super::page_renderer::PageRenderer::unit_square_footprint(transform, cap);
        for mask in masks {
            // Put on the finer of the two grids, so `image` may grow.
            if !super::page_renderer::fold_mask_into_alpha(&mut image, mask, target) {
                log::warn!("an image's mask carries no sample; the plate takes the whole image");
            }
        }
        super::page_renderer::premultiply_rgba_in_place(&mut image);
    }
    let (src_w, src_h) = image.dimensions();
    let Some(size) = tiny_skia::IntSize::from_wh(src_w, src_h) else {
        return;
    };
    let Some(src) = Pixmap::from_vec(image.into_raw(), size) else {
        return;
    };
    let image_transform = transform
        .pre_translate(0.0, 1.0)
        .pre_scale(1.0 / src_w as f32, -1.0 / src_h as f32);
    let mut paint = tiny_skia::PixmapPaint::default();
    paint.blend_mode = tiny_skia::BlendMode::SourceOver;
    // §8.9.5.3: the page renderer's resampling, so a plate shows an upscaled
    // image's samples as the composite does.
    paint.quality =
        crate::rendering::page_renderer::image_blit_quality(image_transform, interpolate);
    dst.draw_pixmap(0, 0, src.as_ref(), &paint, image_transform, clip);
}

/// Returns true if the image XObject's `/Filter` chain contains a filter we
/// can't decode. `/JPXDecode` (JPEG 2000) is decodable only when the `jpeg2000`
/// feature is built in; without it, JPX images are still skipped here.
fn image_has_unsupported_filter(image_dict: &HashMap<String, Object>) -> bool {
    let filter = match image_dict.get("Filter") {
        Some(f) => f,
        None => return false,
    };
    let names: Vec<&str> = match filter {
        Object::Name(n) => vec![n.as_str()],
        Object::Array(arr) => arr.iter().filter_map(|o| o.as_name()).collect(),
        _ => vec![],
    };
    #[cfg(feature = "jpeg2000")]
    {
        let _ = &names;
        false
    }
    #[cfg(not(feature = "jpeg2000"))]
    {
        names.iter().any(|f| matches!(*f, "JPXDecode" | "J2"))
    }
}

/// Paint an image XObject into the separation plates.
///
/// Per ISO 32000-1 §11.7.4 image samples are routed channel-by-channel to
/// the matching ink plates. §11.7.4.3 explicitly carves images out of the
/// `OPM` rule — this function never consults `gs.overprint_mode`.
///
/// Currently in scope:
/// - DeviceCMYK / ICCBased(N=4) images → C/M/Y/K plates
/// - Separation images → the named spot plate
/// - DeviceN images → per-channel routing by colorant name
/// - Gray and RGB images → the process plates (§10.3.3, §10.3.4)
/// - An image's own `/SMask` or `/Mask` hides it from every plate alike
/// - Image masks (`/ImageMask true`) → paint the current fill colour through
///   the 1-bit stencil (delegates to `resolve_side` for spot/process logic)
/// - Indexed images → the ink of the palette's entries
/// - JPX images without the `jpeg2000` feature: reported and left off
///
/// A page that shows a calibrated, Lab or inline image is composited instead
/// ([`page_applies_transparency`]).
#[allow(clippy::too_many_arguments)]
fn paint_image_to_plates(
    pixmaps: &mut [Pixmap],
    name: &str,
    xobject: &Object,
    obj_ref: Option<crate::object::ObjectRef>,
    base_transform: Transform,
    gs_stack: &GraphicsStateStack,
    color_state: Option<&SeparationColorState>,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    ctx: &SeparationContext<'_>,
    clip: Option<&Mask>,
    target_inks: &[&str],
) -> Result<()> {
    let dict = match xobject {
        Object::Stream { dict, .. } => dict,
        _ => return Ok(()),
    };
    // §8.9.6.2: image masks are 1-bpc stencils painted with the current
    // non-stroking colour, not channel-bearing images. Route through the
    // same per-plate logic as a vector fill.
    let is_image_mask = dict
        .get("ImageMask")
        .map(|o| matches!(o, Object::Boolean(true)))
        .unwrap_or(false);
    if is_image_mask {
        return paint_image_mask_to_plates(
            pixmaps,
            name,
            xobject,
            obj_ref,
            base_transform,
            gs_stack,
            color_state,
            color_spaces,
            resources,
            ctx,
            clip,
            target_inks,
        );
    }

    let transform = combine_transforms(base_transform, &gs_stack.current().ctm);
    paint_sampled_image_to_plates(
        pixmaps,
        (name, xobject, obj_ref),
        transform,
        gs_stack.current(),
        color_spaces,
        resources,
        ctx.doc,
        clip,
        target_inks,
    )
    .map(|_| ())
}

/// The planes a sampled image inks: a tint per pixel for each of the process
/// inks and then of `spots`, `None` for an ink the image has no samples of;
/// and where the image covers the page. `None` when its colour space has no
/// inks or none that has a plane, or it cannot be decoded for them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn image_ink_planes(
    doc: &PdfDocument,
    image: (&str, &Object, Option<ObjectRef>),
    transform: Transform,
    gs: &GraphicsState,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    clip: Option<&Mask>,
    spots: &[String],
    (width, height): (u32, u32),
) -> Option<(Vec<Option<Vec<u8>>>, Vec<u8>)> {
    let dict = image.1.as_dict()?;
    let space = resolve_image_color_space(dict, color_spaces, resources, doc);
    let inked = ink_space_of_image(dict, &space)?;
    if image_has_unsupported_filter(dict) {
        return None;
    }
    if matches!(inked, ResolvedSpace::Separation(ink) if ink == "None") {
        let nowhere = vec![0; width as usize * height as usize];
        return Some((vec![None; PROCESS_INKS.len() + spots.len()], nowhere));
    }
    let mut inks = PROCESS_INKS.to_vec();
    inks.extend(spots.iter().map(String::as_str));
    // §8.6.6.4: an ink there is no plate of shows as its alternate colour.
    let has_a_plane = |ink: &String| ink == "All" || inks.contains(&ink.as_str());
    let is_shown_in_ink = match inked {
        ResolvedSpace::Separation(ink) => has_a_plane(ink),
        ResolvedSpace::DeviceN(names) => names.iter().any(has_a_plane),
        _ => true,
    };
    if !is_shown_in_ink {
        return None;
    }
    let mut pixmaps = Vec::with_capacity(inks.len());
    for _ in &inks {
        pixmaps.push(Pixmap::new(width, height)?);
    }
    paint_sampled_image_to_plates(
        &mut pixmaps,
        image,
        transform,
        gs,
        color_spaces,
        resources,
        doc,
        clip,
        &inks,
    )
    .ok()
    .filter(|&is_laid| is_laid)?;
    let mut coverage = vec![0; width as usize * height as usize];
    let planes = pixmaps.iter().map(|pixmap| {
        let mut is_inked = false;
        let mut plane = Vec::with_capacity(coverage.len());
        for (px, covered) in pixmap.pixels().iter().zip(&mut coverage) {
            is_inked |= px.alpha() > 0;
            *covered = px.alpha().max(*covered);
            plane.push(px.demultiply().red());
        }
        is_inked.then_some(plane)
    });
    let planes = planes.collect();
    Some((planes, coverage))
}

/// Whether an image that is drawn in the colours it shows is given in inks: in
/// a palette of them, or in samples that are not read as tints.
pub(crate) fn image_holds_inks(
    image: &Object,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
) -> bool {
    let Some(dict) = image.as_dict() else {
        return false;
    };
    let mut space = resolve_image_color_space(dict, color_spaces, resources, doc);
    if let ResolvedSpace::Indexed { base, .. } = space {
        space = *base;
    }
    matches!(
        space,
        ResolvedSpace::Cmyk
            | ResolvedSpace::IccCmyk
            | ResolvedSpace::Separation(_)
            | ResolvedSpace::DeviceN(_)
    )
}

/// The space whose ink an image in `space` has: the base of a palette whose
/// samples can be looked up (§8.6.6.3), and the space itself of any other.
/// `None` for an image whose samples have no ink, or are not read as such.
fn ink_space_of_image<'a>(
    dict: &HashMap<String, Object>,
    space: &'a ResolvedSpace,
) -> Option<&'a ResolvedSpace> {
    let ResolvedSpace::Indexed { base, .. } = space else {
        return Some(space).filter(|space| is_separated(space));
    };
    // The other filters decode to levels of gray, not to samples.
    let filter = dict.get("Filter");
    let is_lossless = match filter {
        Some(Object::Array(filters)) => filters.iter().all(keeps_samples),
        Some(filter) => keeps_samples(filter),
        None => true,
    };
    (is_lossless && is_separated(base)).then_some(&**base)
}

/// Whether a filter gives the samples of an image just as they were coded.
fn keeps_samples(filter: &Object) -> bool {
    matches!(
        filter.as_name(),
        Some(
            "FlateDecode"
                | "Fl"
                | "LZWDecode"
                | "LZW"
                | "RunLengthDecode"
                | "RL"
                | "ASCII85Decode"
                | "A85"
                | "ASCIIHexDecode"
                | "AHx"
                | "Crypt"
        )
    )
}

/// `image` with its samples as levels of gray, of which 255 is the highest.
fn as_plain_gray(image: &Object) -> Object {
    let mut plain = image.clone();
    if let Object::Stream { dict, .. } = &mut plain {
        dict.insert("ColorSpace".to_string(), Object::Name("DeviceGray".to_string()));
        dict.remove("Decode");
    }
    plain
}

/// The colours that `indices`, samples of `bits` bits scaled to 0..=255, have
/// in the palette `lookup` of `components` a colour: `hival` is the highest
/// index, and `decode` the image's /Decode (§8.9.5.2, Table 90).
fn look_up_palette(
    indices: &[u8],
    bits: u8,
    decode: Option<(f32, f32)>,
    (hival, lookup): (usize, &[u8]),
    components: usize,
) -> Vec<u8> {
    let highest = f32::from((1u16 << bits.min(8)) - 1);
    let (first, last) = decode.unwrap_or((0.0, highest));
    let mut colours = Vec::with_capacity(indices.len() * components);
    for &index in indices {
        let index = first + f32::from(index) / 255.0 * (last - first);
        let at = (index.round().max(0.0) as usize).min(hival) * components;
        // An entry the palette is too short for is 0 throughout.
        colours.extend((at..at + components).map(|at| lookup.get(at).copied().unwrap_or(0)));
    }
    colours
}

/// Whether the samples of an image in `space` are, or separate into, ink.
fn is_separated(space: &ResolvedSpace) -> bool {
    matches!(
        space,
        ResolvedSpace::Cmyk
            | ResolvedSpace::IccCmyk
            | ResolvedSpace::Separation(_)
            | ResolvedSpace::DeviceN(_)
            | ResolvedSpace::Gray
            | ResolvedSpace::IccGray
            | ResolvedSpace::Rgb
            | ResolvedSpace::IccRgb
    )
}

/// [`paint_image_to_plates`] of an image that is not a stencil, given by its
/// name, stream and reference. Whether its samples could be laid; what keeps
/// them off the plates is reported.
#[allow(clippy::too_many_arguments)]
fn paint_sampled_image_to_plates(
    pixmaps: &mut [Pixmap],
    (name, xobject, obj_ref): (&str, &Object, Option<ObjectRef>),
    transform: Transform,
    gs: &GraphicsState,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    doc: &PdfDocument,
    clip: Option<&Mask>,
    target_inks: &[&str],
) -> Result<bool> {
    use crate::extractors::images::{
        extract_image_ink_tints, ColorSpace as PdfCs, ImageData, PixelFormat,
    };

    let Some(dict) = xobject.as_dict() else {
        return Ok(false);
    };
    let interpolate = crate::rendering::page_renderer::PageRenderer::image_interpolate(dict, doc);

    // §D3: JPX images get a debug log and are dropped — no pure-Rust JP2
    // decoder is bundled.
    if image_has_unsupported_filter(dict) {
        super::page_renderer::report_skipped(format!(
            "Skipping image XObject '{name}' on separation plates: \
             unsupported filter (JPXDecode — JPEG 2000 decoder not bundled)"
        ));
        return Ok(false);
    }

    // Resolve the image's declared colour space, honouring DefaultCMYK etc.
    let resolved_space = resolve_image_color_space(dict, color_spaces, resources, doc);

    let Some(inked) = ink_space_of_image(dict, &resolved_space).cloned() else {
        super::page_renderer::report_skipped(format!(
            "Skipping image XObject '{name}' on separation plates: \
             its colour space is not separated"
        ));
        return Ok(false);
    };
    // A gray or RGB image is separated into process ink as its paint is
    // (§10.3.3, §10.3.4): gray as black alone, RGB by black generation and
    // undercolour removal.
    let to_process = matches!(
        inked,
        ResolvedSpace::Gray | ResolvedSpace::IccGray | ResolvedSpace::Rgb | ResolvedSpace::IccRgb
    );
    // The samples of an Indexed image are read as gray, then looked up.
    let (palette, resolved_space, plain) = match resolved_space {
        ResolvedSpace::Indexed { hival, lookup, .. } => {
            (Some((hival, lookup)), ResolvedSpace::Gray, Some(as_plain_gray(xobject)))
        },
        space => (None, space, None),
    };

    // The plates want the stream's ink tints, not the tint transform's
    // colour: each plate is one ink and the sample is its coverage.
    let sampled = plain.as_ref().unwrap_or(xobject);
    let known_spaces = palette.is_none().then_some(color_spaces);
    let pdf_image = match extract_image_ink_tints(Some(doc), sampled, obj_ref, known_spaces) {
        Ok(img) => img,
        Err(e) => {
            super::page_renderer::report_skipped(format!("Skipping image XObject '{name}': {e}"));
            return Ok(false);
        },
    };
    let w = pdf_image.width() as usize;
    let h = pdf_image.height() as usize;
    let pixel_count = w * h;
    if pixel_count == 0 {
        return Ok(false);
    }

    // §8.9.5: BitsPerComponent ∈ {1, 2, 4, 8, 16}. The routing below reads
    // one byte per channel per pixel; samples the extractor kept packed are
    // expanded to that first (`expand_packed_samples`).
    let bpc = pdf_image.bits_per_component();
    if !matches!(bpc, 1 | 2 | 4 | 8 | 16) {
        super::page_renderer::report_skipped(format!(
            "Skipping image XObject '{name}' on separation plates: \
             BitsPerComponent={bpc} is not one §8.9.5 allows"
        ));
        return Ok(false);
    }

    let extractor_cs = pdf_image.color_space();

    // Extract interleaved raw samples in the source colour space. The
    // extractor exposes RGB after Indexed expansion; for separation
    // routing we only consume CMYK / Separation / DeviceN paths (the
    // shapes above), so anything else falls through to skip.
    // `decode_pre_applied`: whether /Decode is ALREADY mapped into these
    // samples (ISO 32000-1 §8.9.5.2), in which case re-applying it here would
    // double-invert. For extractor-provided Raw buffers this is exactly what
    // the extractor recorded — notably it is false when the extractor could
    // not interpret the array (e.g. a DeviceN whose ink count differs from
    // the colour space's declared component count), so this path still owes
    // the image its /Decode. JPEG samples are decoded locally and always do.
    // Deliberately not `!samples_are_raw()`: that is the wider "were these
    // samples rescaled at all" fact, true for every sub-byte and 16-bit
    // image, and reading it here drops the /Decode those images are owed.
    let extractor_decode_applied = pdf_image.decode_folded_in();
    let ccitt_samples = match pdf_image.ccitt_samples().transpose() {
        Ok(samples) => samples,
        Err(e) => {
            super::page_renderer::report_skipped(format!(
                "image '{name}' left off the separation plates: {e}"
            ));
            return Ok(false);
        },
    };
    let is_ccitt = ccitt_samples.is_some();
    // The columns and rows that are painted: all, but of a JPEG with fewer.
    let mut carried = (pdf_image.width(), pdf_image.height());
    let (samples, stride, decode_pre_applied) =
        match (resolved_space.clone(), extractor_cs, pdf_image.data()) {
            // A fax codes one component, already decoded with its /Decode.
            (ResolvedSpace::Gray | ResolvedSpace::IccGray | ResolvedSpace::Separation(_), ..)
                if is_ccitt =>
            {
                (ccitt_samples.unwrap_or_default(), 1, true)
            },
            // Raw CMYK pixel buffer (Flate / CCITT / etc. on a DeviceCMYK image).
            (
                ResolvedSpace::Cmyk | ResolvedSpace::IccCmyk,
                PdfCs::DeviceCMYK | PdfCs::ICCBased(4),
                ImageData::Raw {
                    pixels,
                    format: PixelFormat::CMYK,
                },
            ) => (pixels.clone(), 4usize, extractor_decode_applied),
            // Separation: 1 channel.
            (ResolvedSpace::Separation(_), PdfCs::Separation, ImageData::Raw { pixels, .. }) => {
                (pixels.clone(), 1, extractor_decode_applied)
            },
            // DeviceN: N channels (extractor reports DeviceN with N components).
            (ResolvedSpace::DeviceN(ref names), PdfCs::DeviceN, ImageData::Raw { pixels, .. }) => {
                (pixels.clone(), names.len().max(1), extractor_decode_applied)
            },
            // Gray and RGB samples, separated into process ink below.
            (
                ResolvedSpace::Gray | ResolvedSpace::IccGray,
                _,
                ImageData::Raw {
                    pixels,
                    format: PixelFormat::Grayscale,
                },
            ) => (pixels.clone(), 1, extractor_decode_applied),
            (
                ResolvedSpace::Rgb | ResolvedSpace::IccRgb,
                _,
                ImageData::Raw {
                    pixels,
                    format: PixelFormat::RGB,
                },
            ) => (pixels.clone(), 3, extractor_decode_applied),
            // A JPEG of gray, RGB or CMYK samples, or of the tints of as many inks.
            (_, _, ImageData::Jpeg(_)) => {
                let fits = |channels: usize| match &resolved_space {
                    ResolvedSpace::DeviceN(names) => names.len() == channels,
                    ResolvedSpace::Separation(_) => channels == 1,
                    ResolvedSpace::Cmyk | ResolvedSpace::IccCmyk => channels == 4,
                    _ => to_process && channels != 4,
                };
                match pdf_image.jpeg_samples() {
                    Ok(jpeg) if fits(jpeg.components) => {
                        carried = jpeg.carried;
                        (jpeg.samples, jpeg.components, extractor_decode_applied)
                    },
                    other => {
                        let why = match other {
                            Ok(jpeg) => format!("its JPEG has {} component(s)", jpeg.components),
                            Err(e) => e.to_string(),
                        };
                        super::page_renderer::report_skipped(format!(
                            "image '{name}' left off the separation plates: {why}"
                        ));
                        return Ok(false);
                    },
                }
            },
            // The samples came out in another space than the dictionary's. The
            // resolver result wins for routing, and channels that are not there
            // are not made up.
            _ => {
                super::page_renderer::report_skipped(format!(
                    "image '{name}' left off the separation plates: its samples are not in \
                     its colour space"
                ));
                return Ok(false);
            },
        };

    // Samples still packed at the stream's depth are expanded to one byte per
    // channel, each scaled to 0..255 (16-bit samples keep their high byte).
    let samples = if bpc != 8 && !is_ccitt && pdf_image.samples_are_raw() {
        match expand_packed_samples(&samples, w, h, stride, bpc) {
            Some(expanded) => expanded,
            None => {
                super::page_renderer::report_skipped(format!(
                    "Skipping image XObject '{name}' on separation plates: its data is \
                     shorter than {w}x{h} samples of {stride} channels at {bpc} bits"
                ));
                return Ok(false);
            },
        }
    } else {
        samples
    };

    // §8.9.5.2: /Decode maps raw sample values into the colour space's range.
    // For per-plate routing the colour space is treated as identity, so the
    // only effect that matters is inversion (`/Decode [1 0]` on a Separation
    // image, etc.). Default identity is `[0 1]` per channel. Only consulted
    // for sample sources the extractor has not already mapped.
    let decode = if decode_pre_applied && palette.is_none() {
        None
    } else {
        read_decode_array(dict, stride)
    };

    // §8.9.6, §11.6.5.3: what the image's own mask hides is not painted on
    // any plate.
    let footprint = pixmaps.first().and_then(|plate| {
        let cap = (plate.width(), plate.height());
        crate::rendering::page_renderer::PageRenderer::unit_square_footprint(transform, cap)
    });
    let masks = crate::rendering::page_renderer::image_opacity_masks(
        doc,
        xobject,
        obj_ref,
        &pdf_image,
        stride,
        color_spaces,
        footprint,
    );

    let (samples, stride, decode, resolved_space) = match palette {
        Some((hival, lookup)) => {
            let decode = decode.and_then(|pairs| pairs.first().copied());
            let bits = dict
                .get("BitsPerComponent")
                .and_then(|bits| doc.resolve_object(bits).ok()?.as_integer())
                .and_then(|bits| u8::try_from(bits).ok())
                .unwrap_or(8);
            let components = inked.components().unwrap_or(1);
            if let Err(e) = crate::limits::sample_buffer_len(
                pdf_image.width(),
                pdf_image.height(),
                components,
                "the colours of a palette",
            ) {
                super::page_renderer::report_skipped(format!(
                    "image '{name}' left off the separation plates: {e}"
                ));
                return Ok(false);
            }
            let colours = look_up_palette(&samples, bits, decode, (hival, &lookup), components);
            (colours, components, None, inked)
        },
        None => (samples, stride, decode, resolved_space),
    };

    // Gray and RGB samples, their /Decode applied, become process ink: gray
    // as black alone (§10.3.3), RGB by black generation and undercolour
    // removal (§10.3.4, the graphics state's functions or the nominal ones).
    let (samples, stride, decode, resolved_space) = if to_process {
        let mut src = samples;
        if let Some(pairs) = decode.as_ref() {
            for p in 0..pixel_count {
                for (c, &(dmin, dmax)) in pairs.iter().enumerate().take(stride) {
                    if let Some(v) = src.get_mut(p * stride + c) {
                        let raw = *v as f32 / 255.0;
                        *v = ((dmin + raw * (dmax - dmin)).clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
            }
        }
        let mut cmyk = Vec::with_capacity(pixel_count * 4);
        for p in 0..pixel_count {
            let at = |c: usize| src.get(p * stride + c).copied().unwrap_or(255) as f32 / 255.0;
            let (c, m, y, k) = if stride == 1 {
                (0.0, 0.0, 0.0, 1.0 - at(0))
            } else {
                crate::content::graphics_state::separate_rgb(
                    (at(0), at(1), at(2)),
                    gs.black_generation.as_deref(),
                    gs.undercolor_removal.as_deref(),
                )
            };
            for v in [c, m, y, k] {
                cmyk.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        (cmyk, 4usize, None, ResolvedSpace::Cmyk)
    } else {
        (samples, stride, decode, resolved_space)
    };

    // §11.7.4.3, Table 149: an ink the image has no samples of has a tint of 0
    // under it, unless it overprints. /None marks nothing at all.
    let marks = match &resolved_space {
        ResolvedSpace::Separation(name) => name != "None",
        ResolvedSpace::DeviceN(names) => names.iter().any(|name| name != "None"),
        _ => true,
    };
    let knocks_out = marks && !gs.fill_overprint;
    plate_paint_begins();
    for (i, &ink) in target_inks.iter().enumerate() {
        let channel = image_channel_for_ink(&resolved_space, ink).filter(|&c| c < stride);
        let plane = if let Some(channel) = channel {
            let mut plane = extract_image_channel(&samples, pixel_count, stride, channel);
            if let Some(&(dmin, dmax)) = decode.as_ref().and_then(|pairs| pairs.get(channel)) {
                apply_decode_to_plane(&mut plane, dmin, dmax);
            }
            // The image may ink the plate anywhere: a later knockout there is
            // no longer a no-op.
            mark_plate_inked(ink);
            plane
        } else if knocks_out && plate_visit(ink, 0.0, None) {
            vec![0; pixel_count]
        } else {
            continue;
        };
        blit_image_plane_to_plate(
            &mut pixmaps[i],
            &plane,
            (w as u32, h as u32),
            carried,
            &masks,
            transform,
            clip,
            interpolate,
        );
    }
    Ok(true)
}

/// Expand a 1-bpc packed bitmap into one byte per pixel (0 or 255).
///
/// Per §8.9.5.1 each row is packed MSB-first into `ceil(width / 8)` bytes;
/// trailing bits in the final byte of each row are padding. Used to
/// normalise `/ImageMask true` stencils before they're blitted onto plates.
fn expand_1bpc_to_8bpc(packed: &[u8], width: u32, height: u32) -> Vec<u8> {
    let row_bytes = width.div_ceil(8) as usize;
    let w = width as usize;
    let h = height as usize;
    let mut out = Vec::with_capacity(w * h);
    for row in 0..h {
        let row_start = row * row_bytes;
        for col in 0..w {
            let byte_idx = row_start + col / 8;
            let bit_idx = 7 - (col % 8);
            let bit = packed
                .get(byte_idx)
                .map(|b| (*b >> bit_idx) & 1)
                .unwrap_or(0);
            out.push(if bit == 1 { 255 } else { 0 });
        }
    }
    out
}

/// Read the image's `/Decode` array as per-channel `(dmin, dmax)` pairs.
/// Returns `None` if the entry is absent or malformed; callers fall back
/// to the identity mapping (no remap).
fn read_decode_array(
    dict: &HashMap<String, Object>,
    num_components: usize,
) -> Option<Vec<(f32, f32)>> {
    let decode = dict.get("Decode")?;
    let arr = decode.as_array()?;
    if arr.len() < num_components * 2 {
        return None;
    }
    let to_f32 = |o: &Object| -> Option<f32> {
        match o {
            Object::Real(r) => Some(*r as f32),
            Object::Integer(i) => Some(*i as f32),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(num_components);
    for i in 0..num_components {
        let dmin = to_f32(&arr[i * 2])?;
        let dmax = to_f32(&arr[i * 2 + 1])?;
        out.push((dmin, dmax));
    }
    Some(out)
}

/// Apply a single channel's `/Decode` pair to an extracted 8-bpc plane.
///
/// For the identity mapping (`dmin = 0`, `dmax = 1`) this is a no-op. For
/// `[1 0]` this inverts the plane (raw 0 → 1.0 → 255, raw 255 → 0.0 → 0).
fn apply_decode_to_plane(plane: &mut [u8], dmin: f32, dmax: f32) {
    if dmin == 0.0 && dmax == 1.0 {
        return;
    }
    for byte in plane.iter_mut() {
        let raw = *byte as f32 / 255.0;
        let decoded = (dmin + raw * (dmax - dmin)).clamp(0.0, 1.0);
        *byte = (decoded * 255.0).round() as u8;
    }
}

/// Paint an image mask (`/ImageMask true`) into the separation plates.
///
/// §8.9.6.2: the image samples are a 1-bpc stencil. The colour comes from
/// the current non-stroking graphics state, exactly as a vector fill would.
/// Each plate's tint comes from `resolve_side` for the current fill colour;
/// the stencil's alpha multiplies the paint into the destination.
#[allow(clippy::too_many_arguments)]
fn paint_image_mask_to_plates(
    pixmaps: &mut [Pixmap],
    name: &str,
    xobject: &Object,
    obj_ref: Option<crate::object::ObjectRef>,
    base_transform: Transform,
    gs_stack: &GraphicsStateStack,
    color_state: Option<&SeparationColorState>,
    color_spaces: &HashMap<String, Object>,
    resources: &Object,
    ctx: &SeparationContext<'_>,
    clip: Option<&Mask>,
    target_inks: &[&str],
) -> Result<()> {
    // §8.9.6.2 ImageMask: the dict has no /ColorSpace, so the standard
    // image-extraction path rejects it. Read width/height/bpc directly from
    // the dict and decode the stream ourselves.
    let dict = match xobject {
        Object::Stream { dict, .. } => dict,
        _ => return Ok(()),
    };
    // Same geometry contract as the stencil path in `page_renderer`, which
    // already rejects non-positive and unbacked dimensions before allocating.
    let layout = crate::rendering::page_renderer::PageRenderer::image_mask_layout(dict);
    let Ok((w32, h32, _row_bytes, packed_len, _rgba_len)) = layout else {
        super::page_renderer::report_skipped(format!(
            "Skipping image mask '{name}': {}",
            layout.unwrap_err()
        ));
        return Ok(());
    };
    let (w, h) = (w32 as usize, h32 as usize);
    let pixel_count = w * h;
    // Compared as the integer the file wrote, not narrowed first: `as u8`
    // read 257 and 513 as 1 and walked them through this gate.
    let bpc = dict
        .get("BitsPerComponent")
        .and_then(|o| o.as_integer())
        .unwrap_or(1);
    if bpc != 1 {
        super::page_renderer::report_skipped(format!(
            "Skipping image mask '{name}': BitsPerComponent={bpc} out of spec \
             (§8.9.6.2 mandates 1-bpc)"
        ));
        return Ok(());
    }

    let decode = read_decode_array(dict, 1).and_then(|pairs| pairs.first().copied());
    let is_inverted = decode.is_some_and(|(dmin, _)| dmin > 0.5);
    let size = (w32, h32);
    let samples = crate::rendering::page_renderer::PageRenderer::image_mask_samples(
        xobject,
        obj_ref,
        dict,
        size,
        is_inverted,
        ctx.doc,
    );
    let packed = match samples {
        Ok(packed) => packed,
        Err(e) => {
            super::page_renderer::report_skipped(format!("Skipping image mask '{name}': {e}"));
            return Ok(());
        },
    };
    // Checked before expanding, because `expand_1bpc_to_8bpc` zero-pads and
    // would size the buffer from the declaration: `/Width 2147483648 /Height
    // 2147483648` is representable and asks for 2^62 bytes.
    if packed.len() < packed_len {
        super::page_renderer::report_skipped(format!(
            "Skipping image mask '{name}': {w}x{h} needs {packed_len} bytes, the stream \
             carries {}",
            packed.len()
        ));
        return Ok(());
    }
    // The stream bounds the packed bits, not the unpacked bytes, which are
    // eight times as many.
    if let Err(e) = crate::limits::sample_buffer_len(w32, h32, 1, "separation stencil") {
        super::page_renderer::report_skipped(format!("Skipping image mask '{name}': {e}"));
        return Ok(());
    }
    let mut stencil = expand_1bpc_to_8bpc(&packed, w32, h32);
    let interpolate =
        crate::rendering::page_renderer::PageRenderer::image_interpolate(dict, ctx.doc);

    // §8.9.6.2: decoded sample value 0 marks the pixel with the current
    // colour; value 1 leaves it transparent. /Decode defaults to [0 1] —
    // applied here so /Decode [1 0] correctly inverts the stencil — then we
    // map decoded → alpha as `255 - decoded` so the existing SourceOver
    // composite paints where the spec says to paint.
    if let Some((dmin, dmax)) = decode {
        apply_decode_to_plane(&mut stencil, dmin, dmax);
    }
    for byte in stencil.iter_mut() {
        *byte = 255 - *byte;
    }

    let gs = gs_stack.current();
    let transform = combine_transforms(base_transform, &gs.ctm);
    let empty = SeparationColorState::new();
    let cs = color_state.unwrap_or(&empty);

    let side = resolve_side(
        true,
        gs,
        color_spaces,
        resources,
        ctx.doc,
        &cs.fill_components,
        &cs.stroke_components,
    );
    plate_paint_begins();
    for (i, &ink) in target_inks.iter().enumerate() {
        let Some(tint) = side
            .route(ink)
            .tint()
            .filter(|&t| plate_visit(ink, t, None))
        else {
            continue;
        };
        let gray = (tint.clamp(0.0, 1.0) * 255.0).round() as u8;

        // R=G=B=gray under A=stencil_byte, premultiplied as a `Pixmap` holds
        // its samples: SourceOver replaces the plate value where the stencil
        // marks and leaves it alone elsewhere.
        let mut rgba = Vec::with_capacity(pixel_count * 4);
        for &alpha in &stencil[..pixel_count] {
            let marked = tiny_skia::ColorU8::from_rgba(gray, gray, gray, alpha).premultiply();
            rgba.extend_from_slice(&[marked.red(), marked.red(), marked.red(), alpha]);
        }
        let Some(size) = tiny_skia::IntSize::from_wh(w as u32, h as u32) else {
            continue;
        };
        let Some(src) = Pixmap::from_vec(rgba, size) else {
            continue;
        };
        let image_transform = transform
            .pre_translate(0.0, 1.0)
            .pre_scale(1.0 / w as f32, -1.0 / h as f32);
        let mut paint = tiny_skia::PixmapPaint::default();
        paint.blend_mode = tiny_skia::BlendMode::SourceOver;
        // The page renderer's resampling, as for the samples of an image.
        paint.quality =
            crate::rendering::page_renderer::image_blit_quality(image_transform, interpolate);
        pixmaps[i].draw_pixmap(0, 0, src.as_ref(), &paint, image_transform, clip);
    }
    Ok(())
}

/// Expand `w × h` pixels of `channels` samples packed at `bpc` bits, each row
/// starting on a byte (§8.9.5), to one byte per sample scaled to 0..255; a
/// 16-bit sample keeps its high byte. `None` when the data is short.
fn expand_packed_samples(
    data: &[u8],
    w: usize,
    h: usize,
    channels: usize,
    bpc: u8,
) -> Option<Vec<u8>> {
    let bits = usize::from(bpc);
    let samples_per_row = w.checked_mul(channels)?;
    let row_bytes = samples_per_row.checked_mul(bits)?.div_ceil(8);
    if row_bytes == 0 || data.len() < row_bytes.checked_mul(h)? {
        return None;
    }
    // The output is a byte per sample, held to the decode limit; the data
    // check above already bounds it by the stream's own length.
    let total = samples_per_row.checked_mul(h)?;
    if total > crate::limits::MAX_SAMPLE_BUFFER_BYTES {
        return None;
    }
    let max = (1u32 << bits.min(16)) - 1;
    let mut out = Vec::with_capacity(total);
    for row in data.chunks(row_bytes).take(h) {
        for i in 0..w * channels {
            let value = match bpc {
                16 => u32::from(row[2 * i]),
                _ => {
                    let bit = i * bits;
                    let byte = u32::from(row[bit / 8]);
                    let shift = 8 - bits - bit % 8;
                    (byte >> shift) & max
                },
            };
            let scaled = if bpc == 16 { value } else { value * 255 / max };
            out.push(u8::try_from(scaled).unwrap_or(u8::MAX));
        }
    }
    Some(out)
}

#[cfg(test)]
#[path = "_tests/separation_renderer__zero_paint_tests.rs"]
mod zero_paint_tests;

#[cfg(test)]
#[path = "_tests/separation_renderer__tests.rs"]
mod tests;

#[cfg(test)]
#[path = "_tests/separation_renderer__plate_covering_clip_tests.rs"]
mod plate_covering_clip_tests;

#[cfg(test)]
#[path = "_tests/separation_renderer__plate_work_tests.rs"]
mod plate_work_tests;

#[cfg(test)]
#[path = "_tests/separation_renderer__knockout_over_image_tests.rs"]
mod knockout_over_image_tests;
