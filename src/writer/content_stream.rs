//! PDF content stream builder.
//!
//! Builds PDF content streams containing graphics and text operators
//! according to PDF specification ISO 32000-1:2008 Section 8-9.

use crate::elements::{
    ContentElement, ImageContent, PathContent, PathOperation, StructureElement, TableCellAlign,
    TableContent, TextContent,
};
use crate::error::Result;
use crate::fonts::GlyphRemapper;
use crate::model::Color;
use std::collections::HashMap;
use std::io::Write;

/// Map an arbitrary requested font name (+ bold flag) to the Standard-14
/// PostScript base-font name actually emitted by the `Tf` operator.
///
/// This is the single source of truth for the name that ends up in a
/// content stream, so any code that must *register* that font in a page's
/// `/Resources/Font` (see `DocumentEditor`'s overlay-additions path) keys
/// off this same function — otherwise the registered name and the emitted
/// `Tf` name diverge for styled / generic / Symbol requests, leaving a
/// dangling font tag.
///
/// Symbol and ZapfDingbats are deliberately NOT routed to their own faces:
/// they use built-in encodings (not WinAnsi) and are not pre-registered in
/// the page `/Font` dict, so emitting their names would produce a dangling
/// `Tf` and the wrong encoding. They fall through to the Helvetica
/// fallback — the markdown / text / HTML renderers never request them, and
/// any caller who genuinely needs them should use the embedded-font path.
pub(crate) fn map_base14_font_name(name: &str, bold: bool) -> String {
    let lower = name.to_lowercase();

    // Resolve the family. `sans` must be tested before `serif`
    // because "sans-serif" contains "serif". Unknown names keep the
    // historical Helvetica fallback — embedded fonts never reach this
    // path (they are emitted as ShowEmbeddedText), so this only
    // governs Base-14 substitution for generic family names.
    enum Family {
        Helvetica,
        Times,
        Courier,
    }
    let family = if lower.contains("courier") || lower.contains("mono") {
        Family::Courier
    } else if lower.contains("sans") || lower.contains("helvetica") || lower.contains("arial") {
        Family::Helvetica
    } else if lower.contains("times") || lower.contains("serif") {
        Family::Times
    } else {
        Family::Helvetica
    };

    // Weight/slant come from the caller's flag *or* an explicit
    // Standard-14 PostScript name (e.g. "Helvetica-Bold",
    // "Times-Italic"), so callers can request a styled face by name
    // without also threading a style struct through every layer.
    let want_bold = bold || lower.contains("bold");
    let want_italic = lower.contains("italic") || lower.contains("oblique");

    match family {
        Family::Helvetica => match (want_bold, want_italic) {
            (false, false) => "Helvetica",
            (true, false) => "Helvetica-Bold",
            (false, true) => "Helvetica-Oblique",
            (true, true) => "Helvetica-BoldOblique",
        },
        Family::Times => match (want_bold, want_italic) {
            (false, false) => "Times-Roman",
            (true, false) => "Times-Bold",
            (false, true) => "Times-Italic",
            (true, true) => "Times-BoldItalic",
        },
        Family::Courier => match (want_bold, want_italic) {
            (false, false) => "Courier",
            (true, false) => "Courier-Bold",
            (false, true) => "Courier-Oblique",
            (true, true) => "Courier-BoldOblique",
        },
    }
    .to_string()
}

/// Operations that can be added to a content stream.
#[derive(Debug, Clone)]
pub enum ContentStreamOp {
    /// Save graphics state (q)
    SaveState,
    /// Restore graphics state (Q)
    RestoreState,
    /// Set transformation matrix (cm)
    Transform(f32, f32, f32, f32, f32, f32),
    /// Begin text object (BT)
    BeginText,
    /// End text object (ET)
    EndText,
    /// Set font and size (Tf)
    SetFont(String, f32),
    /// Move text position (Td)
    MoveText(f32, f32),
    /// Set text matrix (Tm)
    SetTextMatrix(f32, f32, f32, f32, f32, f32),
    /// Show text (Tj) - literal string
    ShowText(String),
    /// Show hex-encoded text (Tj) - for CIDFonts/Unicode
    ShowHexText(String),
    /// Show text from a registered embedded font, carrying *original-face*
    /// glyph IDs together with the font's PDF resource name (e.g. `"EF1"`).
    ///
    /// The concrete hex bytes emitted into the content stream are computed
    /// at serialization time ([`ContentStreamBuilder::build_with_remappers`])
    /// so that every GID can be remapped through the font's subset
    /// [`GlyphRemapper`]. This is what makes FONT-3b — real font subsetting
    /// with GID remapping in already-emitted content streams — possible.
    ShowEmbeddedText {
        /// PDF resource name of the embedded font (e.g. `"EF1"`).
        font_name: String,
        /// Original-face glyph IDs in logical text order.
        glyph_ids: Vec<u16>,
    },
    /// Show text with positioning (TJ)
    ShowTextArray(Vec<TextArrayItem>),
    /// Set character spacing (Tc)
    SetCharacterSpacing(f32),
    /// Set text rendering mode (Tr), ISO 32000-1:2008 §9.3.6 Table 106
    SetTextRenderMode(u8),
    /// Set word spacing (Tw)
    SetWordSpacing(f32),
    /// Set text leading (TL)
    SetTextLeading(f32),
    /// Move to next line (T*)
    NextLine,
    /// Set fill color RGB (rg)
    SetFillColorRGB(f32, f32, f32),
    /// Set stroke color RGB (RG)
    SetStrokeColorRGB(f32, f32, f32),
    /// Set fill color gray (g)
    SetFillColorGray(f32),
    /// Set stroke color gray (G)
    SetStrokeColorGray(f32),
    /// Set line width (w)
    SetLineWidth(f32),
    /// Move to (m)
    MoveTo(f32, f32),
    /// Line to (l)
    LineTo(f32, f32),
    /// Curve to (c)
    CurveTo(f32, f32, f32, f32, f32, f32),
    /// Rectangle (re)
    Rectangle(f32, f32, f32, f32),
    /// Close path (h)
    ClosePath,
    /// Stroke (S)
    Stroke,
    /// Fill (f)
    Fill,
    /// Fill and stroke (B)
    FillStroke,
    /// Close and stroke (s)
    CloseStroke,
    /// End path without filling/stroking (n)
    EndPath,
    /// Paint XObject (Do)
    PaintXObject(String),

    // === Marked Content Operations ===
    /// Begin marked content with dictionary (BDC) - for tagged PDF structure
    BeginMarkedContentDict {
        /// The tag/structure type (e.g., "P" for paragraph, "H1" for heading)
        tag: String,
        /// Marked Content ID for linking to structure tree
        mcid: u32,
    },
    /// End marked content (EMC)
    EndMarkedContent,

    /// Begin an Artifact marked-content section (BDC /Artifact).
    /// Used for pagination artifacts (headers, footers, page numbers) that
    /// should be ignored by AT (Assistive Technology). F-3.
    BeginArtifact {
        /// Artifact type, e.g. "Pagination", "Layout", "Page".
        artifact_type: String,
        /// Optional subtype, e.g. "Header", "Footer".
        subtype: Option<String>,
        /// `/BBox [l b r t]` in default user space. Table 330 requires it
        /// for background artifacts.
        bbox: Option<[f32; 4]>,
    },
    /// End an Artifact marked-content section (EMC).
    EndArtifact,

    // === Clipping Operations ===
    /// Clip using non-zero winding rule (W)
    Clip,
    /// Clip using even-odd rule (W*)
    ClipEvenOdd,

    // === Extended Graphics State ===
    /// Set graphics state from ExtGState dictionary (gs)
    SetExtGState(String),

    // === Color Space Operations ===
    /// Set fill color space (cs)
    SetFillColorSpace(String),
    /// Set stroke color space (CS)
    SetStrokeColorSpace(String),
    /// Set fill color in current color space (sc/scn)
    SetFillColorN(Vec<f32>),
    /// Set stroke color in current color space (SC/SCN)
    SetStrokeColorN(Vec<f32>),
    /// Set fill color with pattern (scn with pattern name)
    SetFillPattern(String, Vec<f32>),
    /// Set stroke color with pattern (SCN with pattern name)
    SetStrokePattern(String, Vec<f32>),

    // === Shading Operations ===
    /// Paint shading (sh)
    PaintShading(String),

    // === Additional Path Operations ===
    /// Curve with first control point on current point (v)
    CurveToV(f32, f32, f32, f32),
    /// Curve with second control point on end point (y)
    CurveToY(f32, f32, f32, f32),
    /// Fill using even-odd rule (f*)
    FillEvenOdd,
    /// Fill and stroke using even-odd rule (B*)
    FillStrokeEvenOdd,
    /// Close, fill and stroke (b)
    CloseFillStroke,
    /// Close, fill and stroke using even-odd rule (b*)
    CloseFillStrokeEvenOdd,

    // === Line Style Operations ===
    /// Set line cap style (J)
    SetLineCap(LineCap),
    /// Set line join style (j)
    SetLineJoin(LineJoin),
    /// Set miter limit (M)
    SetMiterLimit(f32),
    /// Set dash pattern (d)
    SetDashPattern(Vec<f32>, f32),

    // === CMYK Color Operations ===
    /// Set fill color CMYK (k)
    SetFillColorCMYK(f32, f32, f32, f32),
    /// Set stroke color CMYK (K)
    SetStrokeColorCMYK(f32, f32, f32, f32),

    /// Raw operator (for extensibility)
    Raw(String),
}

/// Line cap styles for path stroking.
#[derive(Debug, Clone, Copy, Default)]
pub enum LineCap {
    /// Square butt cap (default)
    #[default]
    Butt = 0,
    /// Round cap
    Round = 1,
    /// Projecting square cap
    Square = 2,
}

/// Line join styles for path stroking.
#[derive(Debug, Clone, Copy, Default)]
pub enum LineJoin {
    /// Miter join (default)
    #[default]
    Miter = 0,
    /// Round join
    Round = 1,
    /// Bevel join
    Bevel = 2,
}

/// Blend modes for transparency.
#[derive(Debug, Clone, Copy, Default)]
pub enum BlendMode {
    /// Normal blend (default)
    #[default]
    Normal,
    /// Multiply
    Multiply,
    /// Screen
    Screen,
    /// Overlay
    Overlay,
    /// Darken
    Darken,
    /// Lighten
    Lighten,
    /// Color dodge
    ColorDodge,
    /// Color burn
    ColorBurn,
    /// Hard light
    HardLight,
    /// Soft light
    SoftLight,
    /// Difference
    Difference,
    /// Exclusion
    Exclusion,
}

impl BlendMode {
    /// Get the PDF name for this blend mode.
    pub fn as_pdf_name(&self) -> &'static str {
        match self {
            BlendMode::Normal => "Normal",
            BlendMode::Multiply => "Multiply",
            BlendMode::Screen => "Screen",
            BlendMode::Overlay => "Overlay",
            BlendMode::Darken => "Darken",
            BlendMode::Lighten => "Lighten",
            BlendMode::ColorDodge => "ColorDodge",
            BlendMode::ColorBurn => "ColorBurn",
            BlendMode::HardLight => "HardLight",
            BlendMode::SoftLight => "SoftLight",
            BlendMode::Difference => "Difference",
            BlendMode::Exclusion => "Exclusion",
        }
    }
}

/// Item in a TJ array (text or positioning adjustment).
#[derive(Debug, Clone)]
pub enum TextArrayItem {
    /// Text string (literal)
    Text(String),
    /// Hex-encoded text string (for CIDFonts/Unicode)
    HexText(String),
    /// Positioning adjustment (negative = move right, positive = move left)
    Adjustment(f32),
}

/// A record of a structure element and its marked-content IDs, collected
/// during content-stream construction for StructTreeRoot emission.
///
/// Each `StructElemRecord` corresponds to one `StructureElement` that was
/// added via `add_element` / `add_structure_element`. The `mcid` field
/// is the Marked Content ID emitted for this element's BDC bracket;
/// `children` holds nested records from child `StructureElement`s.
#[derive(Debug, Clone)]
pub struct StructElemRecord {
    /// The PDF structure type tag (e.g. "P", "H1", "Figure").
    pub structure_type: String,
    /// Marked Content ID emitted for this element's BDC operator.
    pub mcid: u32,
    /// Alternate text for accessibility (/Alt in StructElem dict).
    pub alt_text: Option<String>,
    /// Language override for this element (/Lang in StructElem dict).
    pub language: Option<String>,
    /// Nested structure records from child StructureElements.
    pub children: Vec<StructElemRecord>,
}

/// An image that needs to be registered as an XObject.
///
/// When ContentStreamBuilder encounters an ImageContent, it generates
/// the content stream operators but also tracks the image data so it
/// can be registered as an XObject when the PDF is saved.
#[derive(Debug, Clone)]
pub struct PendingImage {
    /// The image content
    pub image: ImageContent,
    /// The resource ID assigned to this image (e.g., "Im1")
    pub resource_id: String,
}

/// Builder for PDF content streams.
///
/// Creates the byte sequence for a PDF content stream from operations
/// or ContentElements.
#[derive(Debug, Default)]
pub struct ContentStreamBuilder {
    /// Operations in the stream
    operations: Vec<ContentStreamOp>,
    /// Current font name
    current_font: Option<String>,
    /// Current font size
    current_font_size: f32,
    /// Whether we're in a text object
    in_text_object: bool,
    /// MCID (Marked Content ID) counter for tagged PDF structure
    mcid_counter: u32,
    /// Images that need to be registered as XObjects
    pending_images: Vec<PendingImage>,
    /// Shadings painted by `paint_shading_in_rect`, as (resource name,
    /// shading dictionary), to be registered under the page's `/Shading`.
    pending_shadings: Vec<(String, crate::object::Object)>,
    /// Layers (by index into the document's layer list) this content marks
    /// into, for the writer to place under the page's `/Properties`.
    pending_layers: Vec<usize>,
    /// Layer combinations this content marks into, as (resource name, layer
    /// indices, policy), for the writer to place under `/Properties`.
    pending_memberships: Vec<(String, Vec<usize>, crate::writer::layers::VisibilityPolicy)>,
    /// Next image resource ID counter
    next_image_id: u32,
    /// Structure element records accumulated from add_element(Structure(...))
    /// calls. Used by PdfWriter::finish to build the StructTreeRoot when
    /// tagged PDF mode is enabled.
    struct_records: Vec<StructElemRecord>,
}

impl ContentStreamBuilder {
    /// Create a new content stream builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an operation to the stream.
    pub fn op(&mut self, op: ContentStreamOp) -> &mut Self {
        self.operations.push(op);
        self
    }

    /// Add multiple operations.
    pub fn ops(&mut self, ops: impl IntoIterator<Item = ContentStreamOp>) -> &mut Self {
        self.operations.extend(ops);
        self
    }

    /// Begin a text object.
    pub fn begin_text(&mut self) -> &mut Self {
        if !self.in_text_object {
            self.op(ContentStreamOp::BeginText);
            self.in_text_object = true;
        }
        self
    }

    /// End a text object.
    pub fn end_text(&mut self) -> &mut Self {
        if self.in_text_object {
            self.op(ContentStreamOp::EndText);
            self.in_text_object = false;
        }
        self
    }

    /// Set font for text operations.
    pub fn set_font(&mut self, font_name: &str, size: f32) -> &mut Self {
        if self.current_font.as_deref() != Some(font_name) || self.current_font_size != size {
            self.op(ContentStreamOp::SetFont(font_name.to_string(), size));
            self.current_font = Some(font_name.to_string());
            self.current_font_size = size;
        }
        self
    }

    /// Add text at a position (literal string for Base-14 fonts).
    pub fn text(&mut self, text: &str, x: f32, y: f32) -> &mut Self {
        self.begin_text();
        self.op(ContentStreamOp::SetTextMatrix(1.0, 0.0, 0.0, 1.0, x, y));
        self.op(ContentStreamOp::ShowText(text.to_string()));
        self
    }

    /// Add hex-encoded text at a position (for CIDFonts/Unicode).
    ///
    /// The hex_string should already be formatted as "<XXXX...>" where each
    /// 4-digit hex value is a glyph ID.
    pub fn hex_text(&mut self, hex_string: &str, x: f32, y: f32) -> &mut Self {
        self.begin_text();
        self.op(ContentStreamOp::SetTextMatrix(1.0, 0.0, 0.0, 1.0, x, y));
        self.op(ContentStreamOp::ShowHexText(hex_string.to_string()));
        self
    }

    /// Add text from a registered embedded font at a position, deferring
    /// hex encoding to serialization time so that subsetting can remap
    /// GIDs into subset-local indices.
    ///
    /// `font_name` is the PDF resource name of the font (e.g. `"EF1"`).
    /// `glyph_ids` are *original-face* glyph IDs; the remapper paired
    /// with the same resource name in
    /// [`ContentStreamBuilder::build_with_remappers`] maps them to the
    /// subset-local IDs actually emitted as hex.
    pub fn embedded_text(
        &mut self,
        font_name: &str,
        glyph_ids: Vec<u16>,
        x: f32,
        y: f32,
    ) -> &mut Self {
        self.begin_text();
        self.op(ContentStreamOp::SetTextMatrix(1.0, 0.0, 0.0, 1.0, x, y));
        self.op(ContentStreamOp::ShowEmbeddedText {
            font_name: font_name.to_string(),
            glyph_ids,
        });
        self
    }

    /// Set fill color.
    pub fn fill_color(&mut self, color: Color) -> &mut Self {
        self.op(ContentStreamOp::SetFillColorRGB(color.r, color.g, color.b))
    }

    /// Draw an image XObject at the specified position and size.
    ///
    /// # Arguments
    /// * `resource_id` - The XObject resource ID (e.g., "Im1")
    /// * `x` - X position (left edge)
    /// * `y` - Y position (bottom edge)
    /// * `width` - Display width
    /// * `height` - Display height
    pub fn draw_image(
        &mut self,
        resource_id: &str,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    ) -> &mut Self {
        // End any open text object
        self.end_text();

        // Save graphics state, apply transform, draw image, restore state
        self.op(ContentStreamOp::SaveState);
        self.op(ContentStreamOp::Transform(width, 0.0, 0.0, height, x, y));
        self.op(ContentStreamOp::PaintXObject(resource_id.to_string()));
        self.op(ContentStreamOp::RestoreState);
        self
    }

    /// Draw an image using an ImagePlacement specification.
    pub fn draw_image_at(
        &mut self,
        resource_id: &str,
        placement: &super::image_handler::ImagePlacement,
    ) -> &mut Self {
        self.draw_image(resource_id, placement.x, placement.y, placement.width, placement.height)
    }

    /// Set stroke color.
    pub fn stroke_color(&mut self, color: Color) -> &mut Self {
        self.op(ContentStreamOp::SetStrokeColorRGB(color.r, color.g, color.b))
    }

    /// Set fill color with RGB values.
    pub fn set_fill_color(&mut self, r: f32, g: f32, b: f32) -> &mut Self {
        self.op(ContentStreamOp::SetFillColorRGB(r, g, b))
    }

    /// Set stroke color with RGB values.
    pub fn set_stroke_color(&mut self, r: f32, g: f32, b: f32) -> &mut Self {
        self.op(ContentStreamOp::SetStrokeColorRGB(r, g, b))
    }

    /// Set line width.
    pub fn set_line_width(&mut self, width: f32) -> &mut Self {
        self.op(ContentStreamOp::SetLineWidth(width))
    }

    /// Set the text rendering mode (`Tr`, §9.3.6): 0 fills, 1 strokes,
    /// 2 fills then strokes, …, 7 adds to the clip.
    pub fn set_text_render_mode(&mut self, mode: u8) -> &mut Self {
        self.op(ContentStreamOp::SetTextRenderMode(mode))
    }

    /// Move to a point (start a new subpath).
    pub fn move_to(&mut self, x: f32, y: f32) -> &mut Self {
        self.op(ContentStreamOp::MoveTo(x, y))
    }

    /// Draw a line to a point.
    pub fn line_to(&mut self, x: f32, y: f32) -> &mut Self {
        self.op(ContentStreamOp::LineTo(x, y))
    }

    /// Draw a rectangle.
    pub fn rect(&mut self, x: f32, y: f32, width: f32, height: f32) -> &mut Self {
        self.op(ContentStreamOp::Rectangle(x, y, width, height))
    }

    /// Stroke the current path.
    pub fn stroke(&mut self) -> &mut Self {
        self.op(ContentStreamOp::Stroke)
    }

    /// Fill the current path.
    pub fn fill(&mut self) -> &mut Self {
        self.op(ContentStreamOp::Fill)
    }

    /// Fill using even-odd rule.
    pub fn fill_even_odd(&mut self) -> &mut Self {
        self.op(ContentStreamOp::FillEvenOdd)
    }

    /// Fill and stroke the current path.
    pub fn fill_stroke(&mut self) -> &mut Self {
        self.op(ContentStreamOp::FillStroke)
    }

    /// Fill and stroke using even-odd rule.
    pub fn fill_stroke_even_odd(&mut self) -> &mut Self {
        self.op(ContentStreamOp::FillStrokeEvenOdd)
    }

    /// Close, fill, and stroke the path.
    pub fn close_fill_stroke(&mut self) -> &mut Self {
        self.op(ContentStreamOp::CloseFillStroke)
    }

    /// Close path.
    pub fn close_path(&mut self) -> &mut Self {
        self.op(ContentStreamOp::ClosePath)
    }

    // === Clipping Path Methods ===

    /// Clip to the current path using non-zero winding rule.
    ///
    /// After calling this, use `end_path()` to consume the path without painting,
    /// or combine with stroke/fill operations.
    pub fn clip(&mut self) -> &mut Self {
        self.op(ContentStreamOp::Clip)
    }

    /// Clip to the current path using even-odd rule.
    pub fn clip_even_odd(&mut self) -> &mut Self {
        self.op(ContentStreamOp::ClipEvenOdd)
    }

    /// End path without painting (use after clip).
    pub fn end_path(&mut self) -> &mut Self {
        self.op(ContentStreamOp::EndPath)
    }

    /// Create a rectangular clipping region.
    ///
    /// This is a convenience method that creates a rectangle path and clips to it.
    pub fn clip_rect(&mut self, x: f32, y: f32, width: f32, height: f32) -> &mut Self {
        self.rect(x, y, width, height).clip().end_path()
    }

    // === Graphics State Methods ===

    /// Save the current graphics state.
    pub fn save_state(&mut self) -> &mut Self {
        self.op(ContentStreamOp::SaveState)
    }

    /// Restore the previous graphics state.
    pub fn restore_state(&mut self) -> &mut Self {
        self.op(ContentStreamOp::RestoreState)
    }

    /// Set extended graphics state (for transparency, blend modes, etc.).
    ///
    /// The `gs_name` should reference an ExtGState resource defined in the page.
    pub fn set_ext_gstate(&mut self, gs_name: &str) -> &mut Self {
        self.op(ContentStreamOp::SetExtGState(gs_name.to_string()))
    }

    // === Transform Methods ===

    /// Apply a transformation matrix.
    ///
    /// Matrix is specified as [a b c d e f] where:
    /// - a, d: scaling
    /// - b, c: rotation/skewing
    /// - e, f: translation
    pub fn transform(&mut self, a: f32, b: f32, c: f32, d: f32, e: f32, f: f32) -> &mut Self {
        self.op(ContentStreamOp::Transform(a, b, c, d, e, f))
    }

    /// Translate (move) the coordinate system.
    pub fn translate(&mut self, tx: f32, ty: f32) -> &mut Self {
        self.transform(1.0, 0.0, 0.0, 1.0, tx, ty)
    }

    /// Scale the coordinate system.
    pub fn scale(&mut self, sx: f32, sy: f32) -> &mut Self {
        self.transform(sx, 0.0, 0.0, sy, 0.0, 0.0)
    }

    /// Rotate the coordinate system by angle in radians.
    pub fn rotate(&mut self, angle: f32) -> &mut Self {
        let cos = angle.cos();
        let sin = angle.sin();
        self.transform(cos, sin, -sin, cos, 0.0, 0.0)
    }

    /// Rotate the coordinate system by angle in degrees.
    pub fn rotate_degrees(&mut self, degrees: f32) -> &mut Self {
        self.rotate(degrees * std::f32::consts::PI / 180.0)
    }

    // === Line Style Methods ===

    /// Set line cap style.
    pub fn set_line_cap(&mut self, cap: LineCap) -> &mut Self {
        self.op(ContentStreamOp::SetLineCap(cap))
    }

    /// Set line join style.
    pub fn set_line_join(&mut self, join: LineJoin) -> &mut Self {
        self.op(ContentStreamOp::SetLineJoin(join))
    }

    /// Set miter limit.
    pub fn set_miter_limit(&mut self, limit: f32) -> &mut Self {
        self.op(ContentStreamOp::SetMiterLimit(limit))
    }

    /// Set dash pattern.
    ///
    /// # Arguments
    /// * `pattern` - Array of dash lengths (e.g., [3.0, 2.0] for 3pt dash, 2pt gap)
    /// * `phase` - Starting offset into the pattern
    pub fn set_dash_pattern(&mut self, pattern: Vec<f32>, phase: f32) -> &mut Self {
        self.op(ContentStreamOp::SetDashPattern(pattern, phase))
    }

    /// Set solid line (no dashing).
    pub fn set_solid_line(&mut self) -> &mut Self {
        self.set_dash_pattern(vec![], 0.0)
    }

    // === Color Space Methods ===

    /// Set fill color space.
    pub fn set_fill_color_space(&mut self, name: &str) -> &mut Self {
        self.op(ContentStreamOp::SetFillColorSpace(name.to_string()))
    }

    /// Set stroke color space.
    pub fn set_stroke_color_space(&mut self, name: &str) -> &mut Self {
        self.op(ContentStreamOp::SetStrokeColorSpace(name.to_string()))
    }

    /// Set fill color in current color space.
    pub fn set_fill_color_n(&mut self, components: Vec<f32>) -> &mut Self {
        self.op(ContentStreamOp::SetFillColorN(components))
    }

    /// Set stroke color in current color space.
    pub fn set_stroke_color_n(&mut self, components: Vec<f32>) -> &mut Self {
        self.op(ContentStreamOp::SetStrokeColorN(components))
    }

    /// Set fill color with CMYK values.
    pub fn set_fill_color_cmyk(&mut self, c: f32, m: f32, y: f32, k: f32) -> &mut Self {
        self.op(ContentStreamOp::SetFillColorCMYK(c, m, y, k))
    }

    /// Set stroke color with CMYK values.
    pub fn set_stroke_color_cmyk(&mut self, c: f32, m: f32, y: f32, k: f32) -> &mut Self {
        self.op(ContentStreamOp::SetStrokeColorCMYK(c, m, y, k))
    }

    // === Pattern Methods ===

    /// Set fill pattern.
    ///
    /// # Arguments
    /// * `pattern_name` - Name of the pattern resource
    /// * `components` - Additional color components (empty for colored patterns)
    pub fn set_fill_pattern(&mut self, pattern_name: &str, components: Vec<f32>) -> &mut Self {
        self.op(ContentStreamOp::SetFillPattern(pattern_name.to_string(), components))
    }

    /// Set stroke pattern.
    pub fn set_stroke_pattern(&mut self, pattern_name: &str, components: Vec<f32>) -> &mut Self {
        self.op(ContentStreamOp::SetStrokePattern(pattern_name.to_string(), components))
    }

    // === Shading Methods ===

    /// Paint a shading (gradient).
    ///
    /// The shading fills the current clipping path. Use with `save_state()`,
    /// `clip_rect()`, and `restore_state()` to control the painted area.
    pub fn paint_shading(&mut self, shading_name: &str) -> &mut Self {
        self.op(ContentStreamOp::PaintShading(shading_name.to_string()))
    }

    /// Draw a linear gradient within a rectangle.
    ///
    /// This is a convenience method that clips to the rectangle and paints the shading.
    /// The shading resource must be defined separately.
    pub fn draw_gradient_rect(
        &mut self,
        shading_name: &str,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    ) -> &mut Self {
        self.save_state()
            .rect(x, y, width, height)
            .clip()
            .end_path()
            .paint_shading(shading_name)
            .restore_state()
    }

    // === Additional Path Methods ===

    /// Draw a Bézier curve (full control).
    pub fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x3: f32, y3: f32) -> &mut Self {
        self.op(ContentStreamOp::CurveTo(x1, y1, x2, y2, x3, y3))
    }

    /// Draw a Bézier curve with first control point at current position.
    pub fn curve_to_v(&mut self, x2: f32, y2: f32, x3: f32, y3: f32) -> &mut Self {
        self.op(ContentStreamOp::CurveToV(x2, y2, x3, y3))
    }

    /// Draw a Bézier curve with second control point at end point.
    pub fn curve_to_y(&mut self, x1: f32, y1: f32, x3: f32, y3: f32) -> &mut Self {
        self.op(ContentStreamOp::CurveToY(x1, y1, x3, y3))
    }

    /// Draw a circle.
    ///
    /// Uses Bézier curves to approximate a circle.
    pub fn circle(&mut self, cx: f32, cy: f32, radius: f32) -> &mut Self {
        // Bézier approximation constant for circles
        let k = 0.552_284_8; // 4/3 * (sqrt(2) - 1)
        let c = radius * k;

        self.move_to(cx + radius, cy)
            .curve_to(cx + radius, cy + c, cx + c, cy + radius, cx, cy + radius)
            .curve_to(cx - c, cy + radius, cx - radius, cy + c, cx - radius, cy)
            .curve_to(cx - radius, cy - c, cx - c, cy - radius, cx, cy - radius)
            .curve_to(cx + c, cy - radius, cx + radius, cy - c, cx + radius, cy)
            .close_path()
    }

    /// Draw an ellipse.
    pub fn ellipse(&mut self, cx: f32, cy: f32, rx: f32, ry: f32) -> &mut Self {
        let kx = rx * 0.552_284_8;
        let ky = ry * 0.552_284_8;

        self.move_to(cx + rx, cy)
            .curve_to(cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry)
            .curve_to(cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy)
            .curve_to(cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry)
            .curve_to(cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy)
            .close_path()
    }

    /// Draw a rounded rectangle.
    pub fn rounded_rect(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        radius: f32,
    ) -> &mut Self {
        let r = radius.min(width / 2.0).min(height / 2.0);
        let k = r * 0.552_284_8;

        // Start at top-left corner (after radius)
        self.move_to(x + r, y)
            // Top edge
            .line_to(x + width - r, y)
            // Top-right corner
            .curve_to(x + width - r + k, y, x + width, y + k, x + width, y + r)
            // Right edge
            .line_to(x + width, y + height - r)
            // Bottom-right corner
            .curve_to(
                x + width,
                y + height - r + k,
                x + width - k,
                y + height,
                x + width - r,
                y + height,
            )
            // Bottom edge
            .line_to(x + r, y + height)
            // Bottom-left corner
            .curve_to(x + r - k, y + height, x, y + height - k, x, y + height - r)
            // Left edge
            .line_to(x, y + r)
            // Top-left corner
            .curve_to(x, y + r - k, x + r - k, y, x + r, y)
            .close_path()
    }

    /// Add a ContentElement to the stream.
    pub fn add_element(&mut self, element: &ContentElement) -> &mut Self {
        match element {
            ContentElement::Text(text) => self.add_text_content(text),
            ContentElement::Path(path) => self.add_path_content(path),
            ContentElement::Image(image) => self.add_image_content(image),
            ContentElement::Structure(s) => {
                // Build the BDC/EMC brackets and collect the StructElemRecord
                // so PdfWriter::finish can build the StructTreeRoot.
                let record = self.add_structure_element_impl(s);
                self.struct_records.push(record);
                self
            },
            ContentElement::Table(table) => self.add_table_content(table),
        }
    }

    /// Add text content element.
    fn add_text_content(&mut self, text: &TextContent) -> &mut Self {
        // F-3: If this text has an artifact type, wrap it in /Artifact BDC/EMC
        // so Assistive Technology skips it.
        let is_artifact = text.artifact_type.is_some();
        if is_artifact {
            // End any open text object before BDC (BDC must be outside BT/ET).
            self.end_text();
            let (artifact_type, subtype, bbox) = match &text.artifact_type {
                Some(artifact) => artifact_properties(artifact, &text.bbox, None),
                None => unreachable!(),
            };
            self.op(ContentStreamOp::BeginArtifact {
                artifact_type,
                subtype,
                bbox,
            });
        }

        self.begin_text();

        // Always set the fill colour explicitly. Without this, a previous
        // `rg` operation in the content stream (e.g. a table cell's gray
        // background fill before the text is drawn) bleeds into the text
        // and renders body content in pale gray instead of black —
        // exactly the "no text at all" symptom we hit on XLSX→PDF tables.
        self.fill_color(text.style.color);

        // Set font
        let font_name = self.map_font_name(&text.font.name, text.style.weight.is_bold());
        self.set_font(&font_name, text.font.size);

        // Position and show text
        self.op(ContentStreamOp::SetTextMatrix(1.0, 0.0, 0.0, 1.0, text.bbox.x, text.bbox.y));
        self.op(ContentStreamOp::ShowText(text.text.clone()));

        if is_artifact {
            self.end_text();
            self.op(ContentStreamOp::EndArtifact);
        }

        self
    }

    /// Map a font name to a PDF base font name.
    fn map_font_name(&self, name: &str, bold: bool) -> String {
        map_base14_font_name(name, bold)
    }

    /// Add path content element.
    fn add_path_content(&mut self, path: &PathContent) -> &mut Self {
        // End any text object first
        self.end_text();

        // Artifact wrapping (e.g. footnote separator line).
        let is_artifact = path.artifact_type.is_some();
        if is_artifact {
            let (artifact_type, subtype, bbox) = match &path.artifact_type {
                Some(artifact) => artifact_properties(artifact, &path.bbox, path.matrix),
                None => unreachable!(),
            };
            self.op(ContentStreamOp::BeginArtifact {
                artifact_type,
                subtype,
                bbox,
            });
        }

        // If the path carries a 2D affine transform, bracket it in
        // `q cm ... Q` so graphics state stays scoped to this path
        // (Bundle A-2 follow-up). The `had_matrix` flag drives
        // the matching `Q` after the stroke/fill op below.
        let had_matrix = if let Some(m) = path.matrix {
            self.op(ContentStreamOp::SaveState);
            self.op(ContentStreamOp::Transform(m[0], m[1], m[2], m[3], m[4], m[5]));
            true
        } else {
            false
        };

        // Set stroke properties
        if let Some(color) = path.stroke_color {
            self.stroke_color(color);
        }
        if let Some(color) = path.fill_color {
            self.fill_color(color);
        }
        self.op(ContentStreamOp::SetLineWidth(path.stroke_width));

        // Dash pattern (if any) must come before stroke ops. Reset to
        // solid afterwards so subsequent paths don't inherit a stale
        // pattern. (PDF graphics state bleeds across uncontained
        // operations; this is safer than assuming a surrounding q/Q.)
        let had_dash = if let Some((dashes, phase)) = path.dash_pattern.as_ref() {
            self.set_dash_pattern(dashes.clone(), *phase);
            true
        } else {
            false
        };

        // Add path operations
        for op in &path.operations {
            match op {
                PathOperation::MoveTo(x, y) => {
                    self.op(ContentStreamOp::MoveTo(*x, *y));
                },
                PathOperation::LineTo(x, y) => {
                    self.op(ContentStreamOp::LineTo(*x, *y));
                },
                PathOperation::CurveTo(x1, y1, x2, y2, x3, y3) => {
                    self.op(ContentStreamOp::CurveTo(*x1, *y1, *x2, *y2, *x3, *y3));
                },
                PathOperation::Rectangle(x, y, w, h) => {
                    self.op(ContentStreamOp::Rectangle(*x, *y, *w, *h));
                },
                PathOperation::ClosePath => {
                    self.op(ContentStreamOp::ClosePath);
                },
            }
        }

        // Apply stroke/fill
        match (path.stroke_color.is_some(), path.fill_color.is_some()) {
            (true, true) if path.even_odd_fill => self.op(ContentStreamOp::FillStrokeEvenOdd),
            (true, true) => self.op(ContentStreamOp::FillStroke),
            (true, false) => self.op(ContentStreamOp::Stroke),
            (false, true) if path.even_odd_fill => self.op(ContentStreamOp::FillEvenOdd),
            (false, true) => self.op(ContentStreamOp::Fill),
            (false, false) => self.op(ContentStreamOp::EndPath),
        };

        // Restore solid strokes for subsequent paths.
        if had_dash {
            self.set_dash_pattern(Vec::new(), 0.0);
        }

        // Close the `q cm` bracket if we opened one above. RestoreState
        // also rolls back the line-width + colours + dash pattern, so
        // the explicit `set_dash_pattern([], 0)` above is redundant in
        // the had_matrix case — harmless, but documented here so a
        // reader doesn't think we're leaking dash state on transforms.
        if had_matrix {
            self.op(ContentStreamOp::RestoreState);
        }

        if is_artifact {
            self.op(ContentStreamOp::EndArtifact);
        }

        self
    }

    /// Add table content element.
    ///
    /// Renders the table directly to the content stream using:
    /// - Rectangle operations for cell backgrounds
    /// - Line operations for borders
    /// - Text operations for cell content
    fn add_table_content(&mut self, table: &TableContent) -> &mut Self {
        // End any text object first
        self.end_text();

        let style = &table.style;
        let padding = style.cell_padding;

        // Save graphics state for table rendering
        self.op(ContentStreamOp::SaveState);

        // Calculate row positions based on bounding boxes
        let mut current_y = table.bbox.y + table.bbox.height;

        for (row_idx, row) in table.rows.iter().enumerate() {
            let row_height = row
                .height
                .unwrap_or_else(|| table.bbox.height / table.rows.len() as f32);
            current_y -= row_height;

            let mut current_x = table.bbox.x;

            // Draw row background if specified
            if let Some((r, g, b)) = row.background {
                self.op(ContentStreamOp::SetFillColorRGB(r, g, b));
                self.op(ContentStreamOp::Rectangle(
                    table.bbox.x,
                    current_y,
                    table.bbox.width,
                    row_height,
                ));
                self.op(ContentStreamOp::Fill);
            }

            // Draw stripe background for alternating rows
            if row_idx % 2 == 1 {
                if let Some((r, g, b)) = style.stripe_background {
                    self.op(ContentStreamOp::SetFillColorRGB(r, g, b));
                    self.op(ContentStreamOp::Rectangle(
                        table.bbox.x,
                        current_y,
                        table.bbox.width,
                        row_height,
                    ));
                    self.op(ContentStreamOp::Fill);
                }
            }

            // Draw header background if this is a header row
            if row.is_header {
                if let Some((r, g, b)) = style.header_background {
                    self.op(ContentStreamOp::SetFillColorRGB(r, g, b));
                    self.op(ContentStreamOp::Rectangle(
                        table.bbox.x,
                        current_y,
                        table.bbox.width,
                        row_height,
                    ));
                    self.op(ContentStreamOp::Fill);
                }
            }

            for (col_idx, cell) in row.cells.iter().enumerate() {
                // Calculate cell width
                let cell_width = if col_idx < table.column_widths.len() {
                    table.column_widths[col_idx] * cell.colspan as f32
                } else if !table.column_widths.is_empty() {
                    table.column_widths[0]
                } else {
                    table.bbox.width / row.cells.len() as f32
                };

                // Draw cell background if specified
                if let Some((r, g, b)) = cell.background {
                    self.op(ContentStreamOp::SetFillColorRGB(r, g, b));
                    self.op(ContentStreamOp::Rectangle(
                        current_x, current_y, cell_width, row_height,
                    ));
                    self.op(ContentStreamOp::Fill);
                }

                // Draw cell text
                if !cell.text.is_empty() {
                    let font_size = cell.font_size.unwrap_or(10.0);
                    let font_name = if cell.bold {
                        "Helvetica-Bold"
                    } else {
                        "Helvetica"
                    };

                    // Calculate text position based on alignment
                    let text_x = match cell.align {
                        TableCellAlign::Left => current_x + padding,
                        TableCellAlign::Center => current_x + cell_width / 2.0,
                        TableCellAlign::Right => current_x + cell_width - padding,
                    };

                    // Position text at top of cell with padding
                    let text_y = current_y + row_height - padding - font_size;

                    self.begin_text();
                    self.op(ContentStreamOp::SetFillColorRGB(0.0, 0.0, 0.0)); // Black text
                    self.set_font(font_name, font_size);
                    self.op(ContentStreamOp::SetTextMatrix(1.0, 0.0, 0.0, 1.0, text_x, text_y));
                    self.op(ContentStreamOp::ShowText(cell.text.clone()));
                    self.end_text();
                }

                current_x += cell_width;
            }
        }

        // Draw borders
        if style.border_width > 0.0 {
            let (r, g, b) = style.border_color;
            self.op(ContentStreamOp::SetStrokeColorRGB(r, g, b));
            self.op(ContentStreamOp::SetLineWidth(style.border_width));

            // Outer border
            if style.outer_border {
                self.op(ContentStreamOp::Rectangle(
                    table.bbox.x,
                    table.bbox.y,
                    table.bbox.width,
                    table.bbox.height,
                ));
                self.op(ContentStreamOp::Stroke);
            }

            // Horizontal borders
            if style.horizontal_borders {
                let mut y = table.bbox.y + table.bbox.height;
                for row in &table.rows {
                    let row_height = row
                        .height
                        .unwrap_or_else(|| table.bbox.height / table.rows.len() as f32);
                    y -= row_height;
                    if y > table.bbox.y {
                        self.op(ContentStreamOp::MoveTo(table.bbox.x, y));
                        self.op(ContentStreamOp::LineTo(table.bbox.x + table.bbox.width, y));
                        self.op(ContentStreamOp::Stroke);
                    }
                }
            }

            // Vertical borders
            if style.vertical_borders && !table.column_widths.is_empty() {
                let mut x = table.bbox.x;
                for (i, &width) in table.column_widths.iter().enumerate() {
                    x += width;
                    if i < table.column_widths.len() - 1 {
                        self.op(ContentStreamOp::MoveTo(x, table.bbox.y));
                        self.op(ContentStreamOp::LineTo(x, table.bbox.y + table.bbox.height));
                        self.op(ContentStreamOp::Stroke);
                    }
                }
            }
        }

        // Restore graphics state
        self.op(ContentStreamOp::RestoreState);

        self
    }

    /// Add image content element.
    ///
    /// Registers the image for XObject creation and emits a Do operator
    /// to paint the image at its specified position.
    ///
    /// After calling `build()`, use `take_pending_images()` to retrieve
    /// the images that need to be registered as XObjects.
    fn add_image_content(&mut self, image: &ImageContent) -> &mut Self {
        // End any text object first
        self.end_text();

        // PDF/UA-1 F-3: decorative images → /Artifact BDC/EMC.
        // PDF/UA-1 F-1: images with alt text → /Figure BDC/EMC + StructElemRecord.
        let is_artifact = image.is_artifact;
        let has_alt = image.alt_text.is_some() && !is_artifact;

        let mcid = if has_alt {
            let mcid = self.next_mcid();
            self.op(ContentStreamOp::BeginMarkedContentDict {
                tag: "Figure".to_string(),
                mcid,
            });
            Some(mcid)
        } else if is_artifact {
            self.op(ContentStreamOp::BeginArtifact {
                artifact_type: "Layout".to_string(),
                subtype: None,
                bbox: None,
            });
            None
        } else {
            None
        };

        // If the image carries a 2D affine transform, bracket it in
        // `q cm ... Q`. Bundle A-2 follow-up.
        let had_matrix = if let Some(m) = image.matrix {
            self.op(ContentStreamOp::SaveState);
            self.op(ContentStreamOp::Transform(m[0], m[1], m[2], m[3], m[4], m[5]));
            true
        } else {
            false
        };

        // Allocate resource ID for this image
        self.next_image_id += 1;
        let resource_id = format!("Im{}", self.next_image_id);

        // Track the image for XObject registration
        self.pending_images.push(PendingImage {
            image: image.clone(),
            resource_id: resource_id.clone(),
        });

        // Draw the image using the transformation matrix
        self.draw_image(
            &resource_id,
            image.bbox.x,
            image.bbox.y,
            image.bbox.width,
            image.bbox.height,
        );

        if had_matrix {
            self.op(ContentStreamOp::RestoreState);
        }

        if has_alt {
            self.op(ContentStreamOp::EndMarkedContent);
            // Push a StructElemRecord so pdf_writer.rs builds the /Figure
            // StructElem with /Alt when assembling the StructTreeRoot.
            self.struct_records.push(StructElemRecord {
                structure_type: "Figure".to_string(),
                mcid: mcid.unwrap(),
                alt_text: image.alt_text.clone(),
                language: None,
                children: Vec::new(),
            });
        } else if is_artifact {
            self.op(ContentStreamOp::EndArtifact);
        }

        self
    }

    /// Take the pending images that need to be registered as XObjects.
    ///
    /// This should be called after `build()` to retrieve images that
    /// need to be added to the page's Resources dictionary.
    pub fn take_pending_images(&mut self) -> Vec<PendingImage> {
        std::mem::take(&mut self.pending_images)
    }

    /// Get a reference to pending images without removing them.
    pub fn pending_images(&self) -> &[PendingImage] {
        &self.pending_images
    }

    /// Build multiple elements into the stream.
    pub fn add_elements(&mut self, elements: &[ContentElement]) -> &mut Self {
        for element in elements {
            self.add_element(element);
        }
        // Make sure to end any open text object
        self.end_text();
        self
    }

    /// Get the next MCID value and increment the counter.
    pub fn next_mcid(&mut self) -> u32 {
        let mcid = self.mcid_counter;
        self.mcid_counter += 1;
        mcid
    }

    /// Add a StructureElement with marked content wrapping.
    ///
    /// This wraps the structure element's children in BDC/EMC (Begin/End Marked Content)
    /// operators to enable tagged PDF support. Each content element gets a unique MCID.
    ///
    /// # Arguments
    ///
    /// * `elem` - The structure element to add, containing the hierarchy and content
    ///
    /// # PDF Spec Compliance
    ///
    /// - ISO 32000-1:2008, Section 14.7.4 - Marked Content Sequences
    /// - BDC operator with tag and MCID property dictionary
    /// - EMC operator for proper nesting
    pub fn add_structure_element(&mut self, elem: &StructureElement) -> &mut Self {
        let record = self.add_structure_element_impl(elem);
        self.struct_records.push(record);
        self
    }

    /// Internal recursive implementation for adding structure elements.
    ///
    /// Returns a [`StructElemRecord`] capturing the allocated MCID and any
    /// nested records from child `StructureElement`s. The caller is
    /// responsible for storing or discarding the record.
    fn add_structure_element_impl(&mut self, elem: &StructureElement) -> StructElemRecord {
        // Allocate MCID for this structure element
        let mcid = self.next_mcid();

        // Begin marked content with structure type as tag and MCID property
        self.op(ContentStreamOp::BeginMarkedContentDict {
            tag: elem.structure_type.clone(),
            mcid,
        });

        // Add children (recursively for nested structures), accumulating records
        let mut child_records: Vec<StructElemRecord> = Vec::new();
        for child in &elem.children {
            match child {
                ContentElement::Structure(nested_elem) => {
                    // Recursively add nested structure element and collect record
                    let child_record = self.add_structure_element_impl(nested_elem);
                    child_records.push(child_record);
                },
                _ => {
                    // Add regular content element (no MCID record for leaf content)
                    self.add_element(child);
                },
            }
        }

        // End marked content
        self.op(ContentStreamOp::EndMarkedContent);

        StructElemRecord {
            structure_type: elem.structure_type.clone(),
            mcid,
            alt_text: elem.alt_text.clone(),
            language: elem.language.clone(),
            children: child_records,
        }
    }

    /// Take the accumulated structure element records from this page's content stream.
    ///
    /// Called by `PdfWriter::finish` after processing each page to collect
    /// the structure records needed to build the StructTreeRoot dict.
    pub fn take_struct_records(&mut self) -> Vec<StructElemRecord> {
        std::mem::take(&mut self.struct_records)
    }

    /// Paint `shading` — a shading dictionary (ISO 32000-1:2008 §8.7.4.3),
    /// such as `LinearGradientBuilder::build` produces — clipped to the
    /// rectangle `(x, y, width, height)`: `q x y w h re W n /ShN sh Q`.
    /// `sh` fills the current clip with the shading (§8.7.4.2), so the clip
    /// is what bounds it. The dictionary is registered under the page's
    /// `/Shading` resources by the writer; see [`Self::take_pending_shadings`].
    pub fn paint_shading_in_rect(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        shading: crate::object::Object,
    ) -> &mut Self {
        let name = format!("Sh{}", self.pending_shadings.len() + 1);
        self.op(ContentStreamOp::SaveState);
        self.op(ContentStreamOp::Rectangle(x, y, width, height));
        self.op(ContentStreamOp::Clip);
        self.op(ContentStreamOp::EndPath);
        self.op(ContentStreamOp::Raw(format!("{} sh", crate::lexer::name_token(&name))));
        self.op(ContentStreamOp::RestoreState);
        self.pending_shadings.push((name, shading));
        self
    }

    /// Begin marked content belonging to layer `index` of the document's
    /// layers: `/OC /OCn BDC` (ISO 32000-1:2008 §8.11.3.2), `n` = `index + 1`,
    /// resolved through the page's `/Properties`.
    pub fn begin_optional_content(&mut self, index: usize) -> &mut Self {
        self.op(ContentStreamOp::Raw(format!("/OC /OC{} BDC", index + 1)));
        if !self.pending_layers.contains(&index) {
            self.pending_layers.push(index);
        }
        self
    }

    /// Begin marked content belonging to a combination of layers:
    /// `/OC /MCn BDC` against an optional-content membership dictionary
    /// (§8.11.2.2) the writer builds from `layers` and `policy`.
    pub fn begin_membership(
        &mut self,
        layers: Vec<usize>,
        policy: crate::writer::layers::VisibilityPolicy,
    ) -> &mut Self {
        let name = format!("MC{}", self.pending_memberships.len() + 1);
        self.op(ContentStreamOp::Raw(format!("/OC /{name} BDC")));
        self.pending_memberships.push((name, layers, policy));
        self
    }

    /// Take the layer combinations marked into since the last call.
    pub fn take_pending_memberships(
        &mut self,
    ) -> Vec<(String, Vec<usize>, crate::writer::layers::VisibilityPolicy)> {
        std::mem::take(&mut self.pending_memberships)
    }

    /// End the innermost optional-content section (`EMC`).
    pub fn end_optional_content(&mut self) -> &mut Self {
        self.op(ContentStreamOp::Raw("EMC".to_string()));
        self
    }

    /// Take the layer indices marked into since the last call.
    pub fn take_pending_layers(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.pending_layers)
    }

    /// Take the shadings painted since the last call, as (resource name,
    /// shading dictionary), for the writer to place under `/Shading`.
    pub fn take_pending_shadings(&mut self) -> Vec<(String, crate::object::Object)> {
        std::mem::take(&mut self.pending_shadings)
    }

    /// Build the content stream to bytes.
    ///
    /// Any [`ContentStreamOp::ShowEmbeddedText`] ops are serialized as-is
    /// with *original-face* GIDs. For correct subset-indexed output,
    /// use [`ContentStreamBuilder::build_with_remappers`] instead — the
    /// production writer pipeline ([`crate::writer::PdfWriter::finish`])
    /// always goes through the remapper-aware path.
    pub fn build(&self) -> Result<Vec<u8>> {
        self.build_with_remappers(&HashMap::new())
    }

    /// Build the content stream to bytes, remapping every embedded-font
    /// glyph ID through its per-font [`GlyphRemapper`].
    ///
    /// `remappers` is keyed by the PDF resource name (e.g. `"EF1"`) used
    /// in the matching [`ContentStreamOp::ShowEmbeddedText::font_name`].
    /// Missing remappers fall back to emitting the original GID unchanged
    /// — a defensive path; in practice `PdfWriter::finish` always
    /// supplies a remapper for every embedded font it has registered.
    pub fn build_with_remappers(
        &self,
        remappers: &HashMap<String, GlyphRemapper>,
    ) -> Result<Vec<u8>> {
        let mut buf = Vec::new();

        for op in &self.operations {
            let start = buf.len();
            self.write_op(&mut buf, op, remappers)?;
            // An operand that is not a finite number is not a number in a
            // content stream (§7.3.3): refuse it here rather than write
            // `inf` or `NaN` for a reader to guess at. An operation with a
            // string in it is not scanned, as the text may say anything.
            let written = &buf[start..];
            if !written.contains(&b'(')
                && !written.contains(&b'<')
                && written
                    .split(|b| b.is_ascii_whitespace())
                    .any(|t| matches!(t, b"inf" | b"-inf" | b"NaN" | b"-NaN"))
            {
                return Err(crate::error::Error::InvalidOperation(format!(
                    "content stream operand is not a finite number: {}",
                    String::from_utf8_lossy(written)
                )));
            }
            writeln!(buf)?;
        }

        // Close an open text object here, where the bytes are produced, rather
        // than relying on the caller to have said `finish()`.
        //
        // §9.4 (`pdf.md:17209`): "A text object begins with the BT operator and
        // ends with the ET operator." Table 107 (`pdf.md:17220`) makes an
        // unterminated one actively harmful rather than untidy: **"Text objects
        // shall not be nested; a second BT shall not appear before an ET."** So
        // the next BT a consumer meets — from an appended stream, or the next
        // member of the page's /Contents array — is a nested BT, which the spec
        // forbids outright. §14.7 (`pdf.md:35354`) says the same for every
        // matched pair: they "shall be properly (separately) nested".
        //
        // `begin_text`/`end_text` maintain `in_text_object` correctly and are
        // each idempotent; the defect was that serialisation never consulted
        // it, so the invariant lived at the convenience layer
        // (`FluentPageBuilder::finish`) instead of the layer that owns the
        // bytes. `finish()` still works and still cannot double-emit, because
        // `end_text()` no-ops when the flag is already clear.
        if self.in_text_object {
            self.write_op(&mut buf, &ContentStreamOp::EndText, remappers)?;
            writeln!(buf)?;
        }

        Ok(buf)
    }

    /// Write a single operation to the buffer.
    fn write_op<W: Write>(
        &self,
        w: &mut W,
        op: &ContentStreamOp,
        remappers: &HashMap<String, GlyphRemapper>,
    ) -> std::io::Result<()> {
        match op {
            ContentStreamOp::SaveState => write!(w, "q"),
            ContentStreamOp::RestoreState => write!(w, "Q"),
            ContentStreamOp::Transform(a, b, c, d, e, f) => {
                write!(w, "{} {} {} {} {} {} cm", a, b, c, d, e, f)
            },
            ContentStreamOp::BeginText => write!(w, "BT"),
            ContentStreamOp::EndText => write!(w, "ET"),
            ContentStreamOp::SetFont(name, size) => {
                write!(w, "{} {} Tf", crate::lexer::name_token(name), size)
            },
            ContentStreamOp::MoveText(tx, ty) => write!(w, "{} {} Td", tx, ty),
            ContentStreamOp::SetTextMatrix(a, b, c, d, e, f) => {
                write!(w, "{} {} {} {} {} {} Tm", a, b, c, d, e, f)
            },
            ContentStreamOp::ShowText(text) => {
                write!(w, "(")?;
                self.write_escaped_string(w, text)?;
                write!(w, ") Tj")
            },
            ContentStreamOp::ShowHexText(hex) => {
                // Hex string already formatted as <XXXX...>
                write!(w, "{} Tj", hex)
            },
            ContentStreamOp::ShowEmbeddedText {
                font_name,
                glyph_ids,
            } => {
                // Resolve original GIDs through the font's subset remapper.
                // Missing remapper is a defensive fallback — production
                // writer always supplies one.
                let remapper = remappers.get(font_name);
                write!(w, "<")?;
                for &orig in glyph_ids {
                    let emitted = remapper.and_then(|r| r.get(orig)).unwrap_or(orig);
                    write!(w, "{:04X}", emitted)?;
                }
                write!(w, "> Tj")
            },
            ContentStreamOp::ShowTextArray(items) => {
                write!(w, "[")?;
                for item in items {
                    match item {
                        TextArrayItem::Text(t) => {
                            write!(w, "(")?;
                            self.write_escaped_string(w, t)?;
                            write!(w, ")")?;
                        },
                        TextArrayItem::HexText(hex) => {
                            // Hex string already formatted as <XXXX...>
                            write!(w, "{}", hex)?;
                        },
                        TextArrayItem::Adjustment(adj) => {
                            write!(w, "{}", adj)?;
                        },
                    }
                    write!(w, " ")?;
                }
                write!(w, "] TJ")
            },
            ContentStreamOp::SetCharacterSpacing(spacing) => write!(w, "{} Tc", spacing),
            ContentStreamOp::SetTextRenderMode(mode) => write!(w, "{} Tr", mode),
            ContentStreamOp::SetWordSpacing(spacing) => write!(w, "{} Tw", spacing),
            ContentStreamOp::SetTextLeading(leading) => write!(w, "{} TL", leading),
            ContentStreamOp::NextLine => write!(w, "T*"),
            ContentStreamOp::SetFillColorRGB(r, g, b) => write!(w, "{} {} {} rg", r, g, b),
            ContentStreamOp::SetStrokeColorRGB(r, g, b) => write!(w, "{} {} {} RG", r, g, b),
            ContentStreamOp::SetFillColorGray(g) => write!(w, "{} g", g),
            ContentStreamOp::SetStrokeColorGray(g) => write!(w, "{} G", g),
            ContentStreamOp::SetLineWidth(width) => write!(w, "{} w", width),
            ContentStreamOp::MoveTo(x, y) => write!(w, "{} {} m", x, y),
            ContentStreamOp::LineTo(x, y) => write!(w, "{} {} l", x, y),
            ContentStreamOp::CurveTo(x1, y1, x2, y2, x3, y3) => {
                write!(w, "{} {} {} {} {} {} c", x1, y1, x2, y2, x3, y3)
            },
            ContentStreamOp::Rectangle(x, y, w_val, h) => {
                write!(w, "{} {} {} {} re", x, y, w_val, h)
            },
            ContentStreamOp::ClosePath => write!(w, "h"),
            ContentStreamOp::Stroke => write!(w, "S"),
            ContentStreamOp::Fill => write!(w, "f"),
            ContentStreamOp::FillStroke => write!(w, "B"),
            ContentStreamOp::CloseStroke => write!(w, "s"),
            ContentStreamOp::EndPath => write!(w, "n"),
            ContentStreamOp::PaintXObject(name) => {
                write!(w, "{} Do", crate::lexer::name_token(name))
            },

            // Marked content operations
            ContentStreamOp::BeginMarkedContentDict { tag, mcid } => {
                write!(w, "{} <</MCID {}>> BDC", crate::lexer::name_token(tag), mcid)
            },
            ContentStreamOp::EndMarkedContent => write!(w, "EMC"),

            // Artifact marked content (F-3)
            ContentStreamOp::BeginArtifact {
                artifact_type,
                subtype,
                bbox,
            } => {
                // A generic artifact names no type (§14.8.2.2.2): a bare BMC.
                if artifact_type.is_empty() {
                    return write!(w, "/Artifact BMC");
                }
                write!(w, "/Artifact <<")?;
                write!(w, "/Type /{}", artifact_type)?;
                if let Some(sub) = subtype {
                    write!(w, " /Subtype /{}", sub)?;
                }
                if let Some([l, b, r, t]) = bbox {
                    write!(w, " /BBox [{} {} {} {}]", l, b, r, t)?;
                }
                write!(w, ">> BDC")
            },
            ContentStreamOp::EndArtifact => write!(w, "EMC"),

            // Clipping operations
            ContentStreamOp::Clip => write!(w, "W"),
            ContentStreamOp::ClipEvenOdd => write!(w, "W*"),

            // Extended graphics state
            ContentStreamOp::SetExtGState(name) => {
                write!(w, "{} gs", crate::lexer::name_token(name))
            },

            // Color space operations
            ContentStreamOp::SetFillColorSpace(name) => {
                write!(w, "{} cs", crate::lexer::name_token(name))
            },
            ContentStreamOp::SetStrokeColorSpace(name) => {
                write!(w, "{} CS", crate::lexer::name_token(name))
            },
            ContentStreamOp::SetFillColorN(components) => {
                for c in components {
                    write!(w, "{} ", c)?;
                }
                write!(w, "scn")
            },
            ContentStreamOp::SetStrokeColorN(components) => {
                for c in components {
                    write!(w, "{} ", c)?;
                }
                write!(w, "SCN")
            },
            ContentStreamOp::SetFillPattern(name, components) => {
                for c in components {
                    write!(w, "{} ", c)?;
                }
                write!(w, "{} scn", crate::lexer::name_token(name))
            },
            ContentStreamOp::SetStrokePattern(name, components) => {
                for c in components {
                    write!(w, "{} ", c)?;
                }
                write!(w, "{} SCN", crate::lexer::name_token(name))
            },

            // Shading
            ContentStreamOp::PaintShading(name) => {
                write!(w, "{} sh", crate::lexer::name_token(name))
            },

            // Additional path operations
            ContentStreamOp::CurveToV(x2, y2, x3, y3) => {
                write!(w, "{} {} {} {} v", x2, y2, x3, y3)
            },
            ContentStreamOp::CurveToY(x1, y1, x3, y3) => {
                write!(w, "{} {} {} {} y", x1, y1, x3, y3)
            },
            ContentStreamOp::FillEvenOdd => write!(w, "f*"),
            ContentStreamOp::FillStrokeEvenOdd => write!(w, "B*"),
            ContentStreamOp::CloseFillStroke => write!(w, "b"),
            ContentStreamOp::CloseFillStrokeEvenOdd => write!(w, "b*"),

            // Line style operations
            ContentStreamOp::SetLineCap(cap) => write!(w, "{} J", *cap as u8),
            ContentStreamOp::SetLineJoin(join) => write!(w, "{} j", *join as u8),
            ContentStreamOp::SetMiterLimit(limit) => write!(w, "{} M", limit),
            ContentStreamOp::SetDashPattern(pattern, phase) => {
                write!(w, "[")?;
                for (i, p) in pattern.iter().enumerate() {
                    if i > 0 {
                        write!(w, " ")?;
                    }
                    write!(w, "{}", p)?;
                }
                write!(w, "] {} d", phase)
            },

            // CMYK colors
            ContentStreamOp::SetFillColorCMYK(c, m, y, k) => {
                write!(w, "{} {} {} {} k", c, m, y, k)
            },
            ContentStreamOp::SetStrokeColorCMYK(c, m, y, k) => {
                write!(w, "{} {} {} {} K", c, m, y, k)
            },

            ContentStreamOp::Raw(raw) => write!(w, "{}", raw),
        }
    }

    /// Write an escaped PDF string for Base-14 font content streams (WinAnsiEncoding).
    ///
    /// Iterates Unicode scalar values and maps each to its WinAnsi/Latin-1 byte
    /// (code-point value for U+0000–U+00FF).  Characters above U+00FF cannot be
    /// represented in WinAnsiEncoding and are replaced with '?'; those require an
    /// embedded font with Identity-H encoding.
    fn write_escaped_string<W: Write>(&self, w: &mut W, text: &str) -> std::io::Result<()> {
        // Whether this string has already reported a substitution; see the
        // `None` arm below.
        let mut substituted = false;
        for ch in text.chars() {
            let cp = ch as u32;
            // First, collapse Mathematical Alphanumeric Symbols (U+1D400-1D7FF)
            // — italic/bold/script/etc. styled letters used in formulae — to
            // their plain Latin/Greek base. None of these have glyphs in the
            // standard 14 fonts, but `𝑥`→`x`, `𝛽`→`β`, `𝟗`→`9` is lossless
            // for word-level text recovery and only loses the styling.
            let cp = crate::fonts::encoding::math_alphanumeric_base(cp).unwrap_or(cp);
            // Then map to WinAnsi. Most chars below 0xFF map directly; chars
            // in 0x80-0x9F (smart quotes, em-dash, ellipsis, bullet, …) and
            // a handful above 0xFF (Euro, OE-ligature, …) go through
            // `unicode_to_winansi`. Genuine non-WinAnsi (Greek, CJK, …)
            // degrades to `?` — those need an embedded Unicode font.
            let b = match crate::fonts::encoding::unicode_to_winansi(cp) {
                Some(b) => b,
                None => {
                    // The caller's own character, replaced with a question
                    // mark and no signal. Every other silent-loss site in this
                    // crate loses content it FAILED TO READ; this one destroys
                    // content it was GIVEN, and the caller cannot tell from
                    // the returned `Ok(())` that their text is not what was
                    // written.
                    //
                    // Substituting is the right behaviour — ISO 32000-1:2008
                    // §9.6.6.4 (`docs/spec/pdf.md`:18466) ties a simple font's
                    // codes to WinAnsiEncoding, and a code point outside it
                    // genuinely has no encoding here; §9.7 composite fonts are
                    // what carry the rest, and choosing one is the caller's
                    // decision, not something a writer can make for them.
                    // What was wrong is doing it in silence.
                    //
                    // Reported once per string rather than per character: a
                    // paragraph of Greek would otherwise raise hundreds of
                    // identical diagnostics.
                    if !substituted {
                        substituted = true;
                        crate::extractors::warnings::push_global_warning(
                            crate::extractors::warnings::Warning {
                                category:
                                    crate::extractors::warnings::WarningCategory::GlyphDropped,
                                page: None,
                                message: format!(
                                    "character U+{cp:04X} has no WinAnsiEncoding code and was \
                                     written as '?'; an embedded Unicode font is needed to \
                                     carry it"
                                ),
                                spec_section: Some("9.6.6.4"),
                            },
                        );
                    }
                    w.write_all(b"?")?;
                    continue;
                },
            };
            match b {
                b'(' => write!(w, "\\(")?,
                b')' => write!(w, "\\)")?,
                b'\\' => write!(w, "\\\\")?,
                b'\n' => write!(w, "\\n")?,
                b'\r' => write!(w, "\\r")?,
                b'\t' => write!(w, "\\t")?,
                _ => w.write_all(&[b])?,
            }
        }
        Ok(())
    }
}

/// The `/Type`, `/Subtype` and `/BBox` of an `/Artifact` property list for
/// `artifact` painted inside `bbox` (ISO 32000-1 Table 330).
///
/// `/Subtype` is limited to the registered `Header`, `Footer` and
/// `Watermark`; a page number is a pagination artifact with no subtype,
/// because the standard has no value for it and any other second-class name
/// needs a registered prefix. A background artifact must carry its `/BBox`,
/// in default user space; the marked-content bracket opens before the
/// element's own `cm`, so `matrix` carries the box into that space.
fn artifact_properties(
    artifact: &crate::model::ArtifactType,
    bbox: &crate::geometry::Rect,
    matrix: Option<[f32; 6]>,
) -> (String, Option<String>, Option<[f32; 4]>) {
    use crate::model::{ArtifactType, PaginationSubtype};
    match artifact {
        ArtifactType::Pagination(sub) => {
            let sub = match sub {
                PaginationSubtype::Header => Some("Header".to_string()),
                PaginationSubtype::Footer => Some("Footer".to_string()),
                PaginationSubtype::Watermark => Some("Watermark".to_string()),
                PaginationSubtype::PageNumber | PaginationSubtype::Other => None,
            };
            ("Pagination".to_string(), sub, None)
        },
        ArtifactType::Layout => ("Layout".to_string(), None, None),
        // A generic artifact names no type; the empty type is written as a
        // bare `/Artifact BMC`.
        ArtifactType::Generic
        | ArtifactType::InferredRunningLine
        | ArtifactType::InferredOverlay => (String::new(), None, None),
        ArtifactType::Page => ("Page".to_string(), None, None),
        ArtifactType::Background => {
            ("Background".to_string(), None, Some(transformed_box(bbox, matrix)))
        },
    }
}

/// The box `[l b r t]` that encloses `bbox` after the transform `matrix`
/// (ISO 32000-1 §8.3.4: x' = a x + c y + e, y' = b x + d y + f).
fn transformed_box(bbox: &crate::geometry::Rect, matrix: Option<[f32; 6]>) -> [f32; 4] {
    let (x0, y0, x1, y1) = (bbox.x, bbox.y, bbox.x + bbox.width, bbox.y + bbox.height);
    let Some([a, b, c, d, e, f]) = matrix else {
        return [x0, y0, x1, y1];
    };
    let corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
        .map(|(x, y)| (a * x + c * y + e, b * x + d * y + f));
    let mut out = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for (x, y) in corners {
        out = [out[0].min(x), out[1].min(y), out[2].max(x), out[3].max(y)];
    }
    out
}

#[cfg(test)]
#[path = "_tests/content_stream__tests.rs"]
mod tests;
