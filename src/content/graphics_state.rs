//! Graphics state management for content stream execution.
//!
//! This module provides the graphics state machine that tracks transformations,
//! text positioning, colors, and other parameters as operators are executed.

use crate::geometry::Point;

/// A 2D transformation matrix.
///
/// PDF uses matrices of the form:
/// ```text
/// [ a  b  0 ]
/// [ c  d  0 ]
/// [ e  f  1 ]
/// ```
///
/// Where (a,b,c,d) define scaling/rotation/skewing and (e,f) define translation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matrix {
    /// Horizontal scaling component
    pub a: f32,
    /// Rotation/skew component
    pub b: f32,
    /// Rotation/skew component
    pub c: f32,
    /// Vertical scaling component
    pub d: f32,
    /// Horizontal translation
    pub e: f32,
    /// Vertical translation
    pub f: f32,
}

impl Matrix {
    /// Create an identity matrix.
    ///
    /// The identity matrix represents no transformation.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::Matrix;
    ///
    /// let m = Matrix::identity();
    /// assert_eq!(m.a, 1.0);
    /// assert_eq!(m.d, 1.0);
    /// assert_eq!(m.e, 0.0);
    /// assert_eq!(m.f, 0.0);
    /// ```
    pub fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 0.0,
            f: 0.0,
        }
    }

    /// Whether this matrix is the identity (applies no transform).
    ///
    /// Callers that cache CTM-transformed coordinates use this to decide
    /// whether the cache is safe to reuse across invocations — non-identity
    /// matrices mean coordinates differ per call.
    pub fn is_identity(&self) -> bool {
        self.a == 1.0
            && self.b == 0.0
            && self.c == 0.0
            && self.d == 1.0
            && self.e == 0.0
            && self.f == 0.0
    }

    /// Effective scale this matrix applies to a stroked line width.
    ///
    /// Per ISO 32000-1:2008 §8.4.3.2 the line width is expressed in user
    /// space and transformed by the CTM like all other geometry. A
    /// non-uniform matrix has no single width scale, so this returns the
    /// standard `sqrt(|det|)` (area-preserving) approximation used by PDF
    /// rasterizers; it is exact for uniform scaling and rotation, and `1.0`
    /// for translation-only matrices.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::Matrix;
    ///
    /// assert_eq!(Matrix::identity().stroke_scale(), 1.0);
    /// assert_eq!(Matrix::scaling(3.0, 3.0).stroke_scale(), 3.0);
    /// assert_eq!(Matrix::translation(10.0, 20.0).stroke_scale(), 1.0);
    /// ```
    pub fn stroke_scale(&self) -> f32 {
        (self.a * self.d - self.b * self.c).abs().sqrt()
    }

    /// The scale this matrix applies along the writing axis: the length of
    /// the image of the unit x vector, `hypot(a, b)`.
    ///
    /// ISO 32000-1:2008 §9.4.4 transforms a horizontal displacement
    /// `(tx, 0)` by the text matrix, so a run advances `tx` times this on
    /// the page whatever the matrix's rotation. For an upright matrix it is
    /// `|a|`.
    ///
    /// ```
    /// use pdf_oxide::content::Matrix;
    ///
    /// assert_eq!(Matrix::scaling(10.0, 17.0).writing_axis_scale(), 10.0);
    /// // Rotated a quarter turn: x advances up the page by 10 per unit.
    /// let rotated = Matrix { a: 0.0, b: 10.0, c: -17.0, d: 0.0, e: 0.0, f: 0.0 };
    /// assert_eq!(rotated.writing_axis_scale(), 10.0);
    /// ```
    pub fn writing_axis_scale(&self) -> f32 {
        self.a.hypot(self.b)
    }

    /// The scale this matrix applies across the writing axis — the height a
    /// unit-tall glyph stands on the page, measured perpendicular to the
    /// direction it advances in: `|ad − bc| / hypot(a, b)`.
    ///
    /// A shear leaves it alone (an obliqued glyph is as tall as an upright
    /// one), and it is `|d|` for an upright matrix. When the writing axis
    /// has no length it falls back to `hypot(c, d)`, the across axis' own
    /// length.
    ///
    /// ```
    /// use pdf_oxide::content::Matrix;
    ///
    /// assert_eq!(Matrix::scaling(10.0, 17.0).across_axis_scale(), 17.0);
    /// let rotated = Matrix { a: 0.0, b: 10.0, c: -17.0, d: 0.0, e: 0.0, f: 0.0 };
    /// assert_eq!(rotated.across_axis_scale(), 17.0);
    /// let sheared = Matrix { a: 10.0, b: 0.0, c: 3.0, d: 10.0, e: 0.0, f: 0.0 };
    /// assert_eq!(sheared.across_axis_scale(), 10.0);
    /// ```
    pub fn across_axis_scale(&self) -> f32 {
        let along = self.writing_axis_scale();
        if along > 0.0 {
            self.determinant().abs() / along
        } else {
            self.c.hypot(self.d)
        }
    }

    /// The angle of the matrix's x axis, in degrees in [-180, 180]:
    /// `atan2(b, a)`, the direction a horizontal run is drawn in.
    ///
    /// ```
    /// use pdf_oxide::content::Matrix;
    ///
    /// assert_eq!(Matrix::identity().rotation_degrees(), 0.0);
    /// let turned = Matrix { a: 0.0, b: 1.0, c: -1.0, d: 0.0, e: 0.0, f: 0.0 };
    /// assert_eq!(turned.rotation_degrees(), 90.0);
    /// ```
    pub fn rotation_degrees(&self) -> f32 {
        self.b.atan2(self.a).to_degrees()
    }

    /// Create a translation matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::Matrix;
    ///
    /// let m = Matrix::translation(10.0, 20.0);
    /// assert_eq!(m.e, 10.0);
    /// assert_eq!(m.f, 20.0);
    /// ```
    pub fn translation(tx: f32, ty: f32) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: tx,
            f: ty,
        }
    }

    /// Create a scaling matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::Matrix;
    ///
    /// let m = Matrix::scaling(2.0, 3.0);
    /// assert_eq!(m.a, 2.0);
    /// assert_eq!(m.d, 3.0);
    /// ```
    pub fn scaling(sx: f32, sy: f32) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            e: 0.0,
            f: 0.0,
        }
    }

    /// Multiply this matrix with another matrix.
    ///
    /// Matrix multiplication is not commutative: A * B ≠ B * A.
    /// The result represents first applying `other`, then applying `self`.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::Matrix;
    ///
    /// let m1 = Matrix::translation(10.0, 0.0);
    /// let m2 = Matrix::scaling(2.0, 2.0);
    /// let result = m1.multiply(&m2);
    /// ```
    pub fn multiply(&self, other: &Matrix) -> Matrix {
        Matrix {
            a: self.a * other.a + self.b * other.c,
            b: self.a * other.b + self.b * other.d,
            c: self.c * other.a + self.d * other.c,
            d: self.c * other.b + self.d * other.d,
            e: self.e * other.a + self.f * other.c + other.e,
            f: self.e * other.b + self.f * other.d + other.f,
        }
    }

    /// Transform a point using this matrix.
    ///
    /// Applies the transformation defined by this matrix to the given point.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::Matrix;
    /// use pdf_oxide::geometry::Point;
    ///
    /// let m = Matrix::translation(10.0, 20.0);
    /// let p = m.transform_point(5.0, 10.0);
    /// assert_eq!(p.x, 15.0);
    /// assert_eq!(p.y, 30.0);
    /// ```
    pub fn transform_point(&self, x: f32, y: f32) -> Point {
        Point {
            x: self.a * x + self.c * y + self.e,
            y: self.b * x + self.d * y + self.f,
        }
    }

    /// Get the determinant of this matrix.
    ///
    /// The determinant indicates if the matrix is invertible (non-zero)
    /// and the scaling factor it applies to areas.
    pub fn determinant(&self) -> f32 {
        self.a * self.d - self.b * self.c
    }

    /// Check if this matrix is invertible.
    ///
    /// A matrix is invertible if its determinant is non-zero.
    pub fn is_invertible(&self) -> bool {
        self.determinant().abs() > f32::EPSILON
    }
}

impl Default for Matrix {
    fn default() -> Self {
        Self::identity()
    }
}

/// A transfer function tabulated for the red, green and blue output
/// components, each at 256 evenly spaced inputs in [0, 1].
#[derive(Debug, Clone, PartialEq)]
pub struct TransferTables(pub [Vec<f32>; 3]);

impl TransferTables {
    /// `(r, g, b)` in [0, 1] through the tables, interpolating between
    /// entries.
    pub fn map(&self, (r, g, b): (f32, f32, f32)) -> (f32, f32, f32) {
        let at = |table: &Vec<f32>, v: f32| {
            let last = table.len().saturating_sub(1);
            if last == 0 {
                return v;
            }
            let x = v.clamp(0.0, 1.0) * last as f32;
            let i = (x.floor() as usize).min(last);
            let j = (i + 1).min(last);
            table[i] + (table[j] - table[i]) * (x - i as f32)
        };
        let [tr, tg, tb] = &self.0;
        (at(tr, r), at(tg, g), at(tb, b))
    }

    /// An 8-bit `(r, g, b)` through the tables.
    pub fn map_bytes(&self, rgb: [u8; 3]) -> [u8; 3] {
        let f = |v: u8| f32::from(v) / 255.0;
        let (r, g, b) = self.map((f(rgb[0]), f(rgb[1]), f(rgb[2])));
        let to = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        [to(r), to(g), to(b)]
    }
}

/// A one-input function — black generation or undercolour removal (ISO
/// 32000-1:2008 §10.3.4) — tabulated at evenly spaced inputs in [0, 1].
#[derive(Debug, Clone, PartialEq)]
pub struct ToneTable(pub Vec<f32>);

impl ToneTable {
    /// The function at `v` in [0, 1], interpolating between entries.
    pub fn eval(&self, v: f32) -> f32 {
        let last = self.0.len().saturating_sub(1);
        if last == 0 {
            return self.0.first().copied().unwrap_or(v);
        }
        let x = v.clamp(0.0, 1.0) * last as f32;
        let i = (x.floor() as usize).min(last);
        let j = (i + 1).min(last);
        self.0[i] + (self.0[j] - self.0[i]) * (x - i as f32)
    }
}

/// §10.3.4: RGB to CMYK through black generation `bg` and undercolour
/// removal `ucr`. c = 1 − red, m = 1 − green, y = 1 − blue, k = min(c, m, y);
/// cyan = c − UCR(k), magenta = m − UCR(k), yellow = y − UCR(k),
/// black = BG(k), each clamped to [0, 1].
///
/// A function not given takes this renderer's device default, each on its
/// own. §10.3.4 leaves the defaults to the device ("each device shall be
/// configured with default values"), and Table 58 makes `/BG` and `/UCR`
/// independent entries. The device default here is full black generation and
/// full undercolour removal, `BG(k) = k` and `UCR(k) = k` — NOTE 3's nominal
/// k, "the amount of black that can be removed from the cyan, magenta, and
/// yellow components and substituted as a separate black component", and the
/// model poppler/xpdf and MuPDF separate with. One model for both keeps the
/// two halves consistent: a graphics state that sets only `/UCR` keeps black
/// generation (a default of 0 removed a black fill's colour and put no black
/// in its place, so `0 0 0 rg` separated to bare paper), and one that sets
/// only `/BG` keeps the matching removal. With neither set, the nominal
/// functions apply; the renderer separates through a CMYK profile instead
/// when the document has one.
pub fn separate_rgb(
    (r, g, b): (f32, f32, f32),
    bg: Option<&ToneTable>,
    ucr: Option<&ToneTable>,
) -> (f32, f32, f32, f32) {
    let (c, m, y) = (1.0 - r.clamp(0.0, 1.0), 1.0 - g.clamp(0.0, 1.0), 1.0 - b.clamp(0.0, 1.0));
    let k = c.min(m).min(y);
    let removed = ucr.map_or(k, |f| f.eval(k));
    let black = bg.map_or(k, |f| f.eval(k));
    (
        (c - removed).clamp(0.0, 1.0),
        (m - removed).clamp(0.0, 1.0),
        (y - removed).clamp(0.0, 1.0),
        black.clamp(0.0, 1.0),
    )
}

/// Graphics state parameters.
///
/// Tracks all parameters that affect how content is rendered, including
/// transformations, colors, line styles, and text state.
#[derive(Debug, Clone)]
pub struct GraphicsState {
    /// Current transformation matrix (maps user space to device space)
    pub ctm: Matrix,
    /// Text matrix (maps text space to user space)
    pub text_matrix: Matrix,
    /// Text line matrix (saved position at start of line)
    pub text_line_matrix: Matrix,

    // Text state parameters
    /// Character spacing (Tc)
    pub char_space: f32,
    /// Word spacing (Tw)
    pub word_space: f32,
    /// Horizontal scaling percentage (Tz)
    pub horizontal_scaling: f32,
    /// Text leading (TL)
    pub leading: f32,
    /// Current font name
    pub font_name: Option<String>,
    /// Current font size (Tf)
    pub font_size: f32,
    /// Text rise (Ts)
    pub text_rise: f32,
    /// Text rendering mode (Tr)
    pub render_mode: u8,
    /// Writing mode for the currently selected font (0 = horizontal, 1 = vertical).
    ///
    /// Cached here rather than dereferenced from the font on every Tj/TJ so
    /// the advance helpers in the extractor and rasterizer can branch on a
    /// single primitive field read. Refreshed whenever the operator loop
    /// processes a Tf (font selection) operator. Defaults to `0` so the
    /// horizontal fast path stays cold on every existing document and
    /// hot-path test that constructs a fresh state without calling Tf.
    pub text_wmode: u8,

    // Color parameters
    /// Fill color space name (DeviceRGB, DeviceCMYK, DeviceGray, etc.)
    pub fill_color_space: String,
    /// Stroke color space name (DeviceRGB, DeviceCMYK, DeviceGray, etc.)
    pub stroke_color_space: String,
    /// The fill colour space `fill_color_space` names, resolved through the
    /// page's `/ColorSpace` resources when it is a resource name (§8.6.3).
    pub(crate) fill_color_space_resolved:
        Option<std::sync::Arc<crate::extractors::text_color::ColorSpacePlan>>,
    /// As `fill_color_space_resolved`, for the stroke colour space.
    pub(crate) stroke_color_space_resolved:
        Option<std::sync::Arc<crate::extractors::text_color::ColorSpacePlan>>,
    /// Fill color (RGB)
    pub fill_color_rgb: (f32, f32, f32),
    /// Stroke color (RGB)
    pub stroke_color_rgb: (f32, f32, f32),
    /// Fill color (CMYK) - optional, if CMYK color space is used
    pub fill_color_cmyk: Option<(f32, f32, f32, f32)>,
    /// Stroke color (CMYK) - optional, if CMYK color space is used
    pub stroke_color_cmyk: Option<(f32, f32, f32, f32)>,
    /// Raw fill-colour components from the most recent `sc`/`scn`/`g`/`rg`/`k`
    /// operator. The renderer's inline match arms always evaluate these to
    /// RGB eagerly; this field retains the originals so the renderer's
    /// resolution pipeline can re-evaluate them through a richer path
    /// (e.g. PostScript Type 4 tint transforms) when the pilot operator
    /// is routed through it. The pipeline itself lives under the
    /// `rendering` feature so it cannot be linked from here without
    /// breaking no-default-features doc builds.
    ///
    /// Empty means "no explicit fill colour set yet" (the implicit PDF
    /// default is DeviceGray black, which the dispatcher records by setting
    /// `fill_color_rgb = (0,0,0)`).
    pub fill_color_components: smallvec::SmallVec<[f32; 8]>,
    /// Raw stroke-colour components from the most recent `SC`/`SCN`/`G`/`RG`/`K`
    /// operator. See [`Self::fill_color_components`] for rationale.
    pub stroke_color_components: smallvec::SmallVec<[f32; 8]>,

    // Line parameters (for completeness, though mainly used for graphics)
    /// Line width
    pub line_width: f32,
    /// Line dash pattern ([on1, off1, on2, off2, ...], phase)
    /// Empty array means solid line
    pub dash_pattern: (Vec<f32>, f32),
    /// Line cap style (J): 0=butt cap, 1=round cap, 2=projecting square cap
    pub line_cap: u8,
    /// Line join style (j): 0=miter join, 1=round join, 2=bevel join
    pub line_join: u8,
    /// Miter limit (M): ratio of miter length to line width
    pub miter_limit: f32,
    /// Rendering intent (ri): color rendering intent for images and graphics
    pub rendering_intent: String,
    /// Flatness tolerance (i): precision for curve approximation (0-100)
    pub flatness: f32,
    /// Smoothness tolerance (ExtGState `/SM`, §10.6.3, Table 58): the error
    /// allowed in smooth shadings, as a fraction of the colour range.
    #[cfg_attr(not(feature = "rendering"), allow(dead_code))]
    pub(crate) smoothness: f32,
    /// Automatic stroke adjustment (ExtGState `/SA`, §10.6.5, Table 58),
    /// initially false.
    #[cfg_attr(not(feature = "rendering"), allow(dead_code))]
    pub(crate) stroke_adjust: bool,

    // Transparency parameters (from ExtGState)
    /// Fill alpha/opacity (CA): 0.0 (transparent) to 1.0 (opaque)
    pub fill_alpha: f32,
    /// The text knockout parameter (ExtGState `/TK`, §9.3.8), initially
    /// true: the glyphs of one text object knock each other out.
    #[cfg_attr(not(feature = "rendering"), allow(dead_code))]
    pub(crate) text_knockout: bool,
    /// The alpha source flag (ExtGState `/AIS`, Table 58), initially false:
    /// whether the alpha constants and soft mask are shape rather than
    /// opacity (§11.3.7.2).
    #[cfg_attr(not(feature = "rendering"), allow(dead_code))]
    pub(crate) alpha_is_shape: bool,
    /// Stroke alpha/opacity (ca): 0.0 (transparent) to 1.0 (opaque)
    pub stroke_alpha: f32,
    /// Blend mode (BM): Normal, Multiply, Screen, Overlay, etc.
    pub blend_mode: String,

    // Overprint parameters (from ExtGState, ISO 32000-1 §11.7.4)
    /// Overprint for non-stroking ops (ExtGState `/op`). PDF default `false`.
    pub fill_overprint: bool,
    /// Overprint for stroking ops (ExtGState `/OP`). PDF default `false`.
    pub stroke_overprint: bool,
    /// Overprint mode (ExtGState `/OPM`): 0 = standard, 1 = nonzero
    /// ("Adobe nonzero overprint"). PDF default `0`.
    pub overprint_mode: u8,

    /// Active Form-XObject soft mask (§11.4.7). When `Some`, each paint
    /// operator within the graphics-state scope has its destination
    /// alpha modulated by the rasterised Form XObject's projected
    /// values (alpha channel for /S /Alpha, BT.601 luminance for
    /// /S /Luminosity). PDF default `None` (no soft mask).
    pub smask: Option<SoftMaskForm>,

    /// The transfer function (ExtGState `/TR` or `/TR2`, ISO 32000-1:2008
    /// §10.4, Table 58) as tables for the red, green and blue components of
    /// the output. `None` is the identity, the default.
    pub transfer: Option<std::sync::Arc<TransferTables>>,

    /// The black-generation function (ExtGState `/BG2` or `/BG`, §10.3.4,
    /// Table 58). `None` is the device default.
    pub black_generation: Option<std::sync::Arc<ToneTable>>,

    /// The undercolour-removal function (ExtGState `/UCR2` or `/UCR`,
    /// §10.3.4, Table 58). `None` is the device default.
    pub undercolor_removal: Option<std::sync::Arc<ToneTable>>,

    /// Active spot ink names paired with their tint values for the most
    /// recent fill paint. Populated by the SetFillColor / SetFillColorN
    /// dispatchers when the active fill colour space is `/Separation`
    /// (ISO 32000-1 §8.6.6.4) or `/DeviceN` (§8.6.6.5). Each tuple is
    /// `(ink_name, subtractive_tint)` matching the source colorant
    /// declaration order; `/All` and `/None` are surfaced verbatim so
    /// the §8.6.6.3 reserved-name branch in the renderer can dispatch
    /// on them. Empty Vec means "no explicit spot ink active" — i.e.
    /// the fill came from Device-family / CIE-based / Indexed source.
    ///
    /// The sidecar's per-paint spot-lane mirror reads this field at
    /// paint time to decide which lanes to write under the §11.7.3
    /// "every object paints every component" + §11.7.4.2 BM split
    /// rules. Process colorants named by a DeviceN /Process attrs dict
    /// (§8.6.6.5) are NOT surfaced here — they ride the CMYK plane
    /// alongside the spot lanes.
    pub fill_spot_inks: Vec<(String, f32)>,
    /// Same as [`Self::fill_spot_inks`], for the stroke side
    /// (`SetStrokeColorN`, §8.6.5.1).
    pub stroke_spot_inks: Vec<(String, f32)>,

    /// Name of the pattern selected by the most recent `scn` operator when
    /// the active fill colour space is `/Pattern` (ISO 32000-1 §8.7.3).
    /// The `scn` operator carries the pattern name (e.g. `/P0`) but the
    /// renderer's colour dispatch only kept the numeric components; this
    /// field retains the name so the `Fill` path can look the pattern
    /// stream up in `Resources/Pattern/<name>` and rasterise it (tiling
    /// pattern cells for `/PatternType 1`). `None` means no pattern is
    /// selected for filling. Cleared whenever a device/CIE fill colour is
    /// set.
    pub fill_pattern_name: Option<String>,
    /// The pattern selected for *stroking*, by name, when the stroking colour
    /// space is `/Pattern`.
    ///
    /// The exact counterpart of [`Self::fill_pattern_name`], and missing for
    /// the same reason it was needed: §8.7.4.1 (`docs/spec/pdf.md`:12899) names
    /// **S** (stroke) alongside **f** and **Tj** among the operators a pattern
    /// may paint with, but `SetStrokeColorN` discarded the operand's name, so
    /// after `/P1 SCN` nothing downstream could tell which pattern had been
    /// selected and every patterned stroke painted flat. `None` means no
    /// pattern is selected for stroking. Cleared whenever a device/CIE stroke
    /// colour is set.
    pub stroke_pattern_name: Option<String>,
    /// The region the clips in force leave visible to text, in the page's
    /// user space: the union of the rectangles of each clip, intersected
    /// clip by clip (§8.5.4), a form's `/BBox` among them (Table 95).
    /// `None` when no clip the text reader can judge is in force.
    pub(crate) text_clip: Option<std::sync::Arc<Vec<crate::geometry::Rect>>>,
}

/// Subtype of a soft-mask (§11.4.7 / Table 144 `S` field). Alpha uses
/// the rasterised Form XObject's alpha channel as the modulation
/// source; Luminosity uses the BT.601 luma of its RGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoftMaskSubtype {
    /// `/S /Alpha` — modulation source is the form's alpha channel.
    Alpha,
    /// `/S /Luminosity` — modulation source is the form's BT.601 luma.
    Luminosity,
}

/// Form-XObject soft-mask payload (§11.4.7).
#[derive(Clone, Debug)]
pub struct SoftMaskForm {
    /// Reference to the Form XObject that supplies the mask geometry.
    pub form_ref: crate::object::ObjectRef,
    /// Alpha vs Luminosity projection.
    pub subtype: SoftMaskSubtype,
    /// Optional `/BC` backdrop colour. Length matches the Group
    /// colour-space component count (1 for /DeviceGray, 3 for
    /// /DeviceRGB, 4 for /DeviceCMYK). Per §11.4.7 honoured only for
    /// /S /Luminosity.
    pub backdrop: Option<Vec<f32>>,
    /// Optional `/TR` transfer function (PDF Function object).
    pub transfer: Option<crate::object::Object>,
    /// The CTM in force when `gs` established this mask.
    ///
    /// ISO 32000-1:2008 §11.6.5.2 (`docs/spec/pdf.md`:23908): "The mask's
    /// coordinate system shall be defined by concatenating the transformation
    /// matrix specified by the **Matrix** entry in the transparency group's
    /// form dictionary ... with the current transformation matrix at the
    /// moment the soft mask is established in the graphics state with the
    /// **gs** operator."
    ///
    /// It is recorded here rather than read at paint time because those are
    /// different moments: the mask is established once by `gs` and may then be
    /// used by paints under any number of further `cm` operators, which must
    /// not move it. Identity for the common case of a mask set before any
    /// `cm`, which is why every file that does that renders unchanged.
    pub ctm_at_gs: Matrix,
}

impl GraphicsState {
    /// Create a new graphics state with default values.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::GraphicsState;
    ///
    /// let state = GraphicsState::new();
    /// assert_eq!(state.font_size, 12.0);
    /// assert_eq!(state.horizontal_scaling, 100.0);
    /// ```
    pub fn new() -> Self {
        Self {
            ctm: Matrix::identity(),
            text_matrix: Matrix::identity(),
            text_line_matrix: Matrix::identity(),
            char_space: 0.0,
            word_space: 0.0,
            horizontal_scaling: 100.0,
            leading: 0.0,
            font_name: None,
            font_size: 12.0,
            text_rise: 0.0,
            render_mode: 0,
            text_wmode: 0,
            fill_color_space: "DeviceGray".to_string(), // PDF default
            stroke_color_space: "DeviceGray".to_string(), // PDF default
            fill_color_space_resolved: None,
            stroke_color_space_resolved: None,
            fill_color_rgb: (0.0, 0.0, 0.0),                  // Black
            stroke_color_rgb: (0.0, 0.0, 0.0),                // Black
            fill_color_cmyk: None,                            // No CMYK color set initially
            stroke_color_cmyk: None,                          // No CMYK color set initially
            fill_color_components: smallvec::SmallVec::new(), // No explicit fill colour yet
            stroke_color_components: smallvec::SmallVec::new(), // No explicit stroke colour yet
            line_width: 1.0,
            dash_pattern: (Vec::new(), 0.0), // Solid line
            line_cap: 0,                     // Butt cap (PDF default)
            line_join: 0,                    // Miter join (PDF default)
            miter_limit: 10.0,               // PDF default miter limit
            rendering_intent: "RelativeColorimetric".to_string(), // PDF default
            flatness: 1.0,                   // PDF default flatness tolerance
            smoothness: 0.0,                 // Table 58: device-dependent, none asked for
            stroke_adjust: false,            // Table 58 `/SA` initial value
            fill_alpha: 1.0,                 // Fully opaque (PDF default)
            text_knockout: true,
            alpha_is_shape: false,
            stroke_alpha: 1.0,                // Fully opaque (PDF default)
            blend_mode: "Normal".to_string(), // Normal blend mode (PDF default)
            fill_overprint: false,            // §11.7.4 default
            stroke_overprint: false,          // §11.7.4 default
            overprint_mode: 0,                // §11.7.4 default (standard mode)
            smask: None,                      // §11.4.7 default (no soft mask)
            transfer: None,                   // §10.4 default (identity)
            black_generation: None,           // §10.3.4 device default
            undercolor_removal: None,         // §10.3.4 device default
            fill_spot_inks: Vec::new(),       // no spot source yet
            stroke_spot_inks: Vec::new(),     // no spot source yet
            fill_pattern_name: None,          // no fill pattern selected yet
            stroke_pattern_name: None,        // no stroke pattern selected yet
            text_clip: None,                  // no clip: the whole page
        }
    }

    /// The displacement a `TJ` array's number `offset` makes, along the
    /// writing axis: ISO 32000-1:2008 §9.4.4, `tx = (−Tj/1000) × Tfs × Th` in
    /// horizontal writing and `ty = (−Tj/1000) × Tfs` in vertical, where
    /// horizontal scaling does not apply (§9.3.4). Pass it to
    /// [`Self::advance_text_matrix`].
    pub fn tj_adjustment(&self, offset: f32) -> f32 {
        let shift = -offset / 1000.0 * self.font_size;
        if self.text_wmode == 0 {
            shift * self.horizontal_scaling / 100.0
        } else {
            shift
        }
    }

    /// Apply a text-space displacement to the text matrix on the active
    /// writing axis. Returns the resulting `(Δe, Δf)` user-space deltas.
    ///
    /// Per ISO 32000-1:2008 §9.4.4 the show-text operator updates
    /// `Tm := [1 0 0 1 tx 0] × Tm` after horizontal advancement, which by
    /// matrix-multiplication identity adds `tx*a` to `Tm.e` and `tx*b` to
    /// `Tm.f`. In vertical writing mode (WMode 1) the same paragraph of the
    /// spec routes the displacement into the y-column of the pre-multiplier:
    /// `Tm := [1 0 0 1 0 ty] × Tm`, which adds `ty*c` to `Tm.e` and
    /// `ty*d` to `Tm.f`.
    ///
    /// This is the single axis-swap site for the extractor's advance
    /// helpers and the rasterizer's measure path. Horizontal callers pay
    /// only one branch (predicted not-taken) per Tj/TJ operator.
    #[inline]
    pub fn advance_text_matrix(&mut self, displacement: f32) -> (f32, f32) {
        let tm = self.text_matrix;
        let (de, df) = if self.text_wmode == 0 {
            (displacement * tm.a, displacement * tm.b)
        } else {
            (displacement * tm.c, displacement * tm.d)
        };
        self.text_matrix.e += de;
        self.text_matrix.f += df;
        (de, df)
    }

    /// Check if the current line style is dashed (not solid).
    ///
    /// Returns true if the dash pattern is non-empty.
    pub fn is_dashed(&self) -> bool {
        !self.dash_pattern.0.is_empty()
    }

    /// Check if the current line style is a dotted line pattern.
    ///
    /// A dotted line typically has short equal on/off segments.
    pub fn is_dotted(&self) -> bool {
        if self.dash_pattern.0.len() >= 2 {
            let on = self.dash_pattern.0[0];
            let off = self.dash_pattern.0[1];
            // Consider it dotted if on/off are similar and small (< 5 units)
            on < 5.0 && off < 5.0 && (on - off).abs() < 2.0
        } else {
            false
        }
    }
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self::new()
    }
}

/// Stack of graphics states for save/restore operations.
///
/// PDF's q (save) and Q (restore) operators push and pop graphics states.
/// This allows temporary modifications to the graphics state that can be
/// easily reverted.
#[derive(Debug, Clone)]
pub struct GraphicsStateStack {
    /// The saved states, then the current one. A saved state is kept without
    /// its style (see [`SavedStyle`]): `styles[i]` is the style of
    /// `stack[i]` for every state below the current one.
    stack: Vec<GraphicsState>,
    styles: Vec<std::sync::Arc<SavedStyle>>,
    /// The style last copied for a save, shared by the next save that has
    /// the same one (a page's blocks save and restore the same style).
    recent_style: Option<std::sync::Arc<SavedStyle>>,
    /// The depth `Q` cannot pop below: 1 (the initial state), or the depth
    /// of a form's implicit save while its content runs (see
    /// [`GraphicsStateStack::set_floor`]).
    floor: usize,
    /// Saves made past [`MAX_SAVE_DEPTH`], counted instead of stored; the
    /// `Q` of each consumes one before any stored state is popped, so `q`
    /// and `Q` stay paired.
    unsaved: usize,
    /// Whether a save was ever made past [`MAX_SAVE_DEPTH`]. From then on the
    /// state a `Q` restores may differ from a conforming reader's, so a
    /// consumer that must locate every glyph exactly (redaction) refuses.
    overflowed: bool,
}

/// The parts of a graphics state that are rarely changed between a save and
/// its restore and own their heap memory: names, the dash array, spot inks,
/// the soft mask. A saved state is kept without them; they are kept once,
/// shared by the saves that have the same, and moved back on restore where
/// the state restored over still holds them. "The same" is the same bits:
/// a float part is compared by its bits (so `-0.0` stays apart from `0.0`),
/// and a soft mask by its full description.
#[derive(Debug, Clone, Default)]
struct SavedStyle {
    font_name: Option<String>,
    fill_color_space: String,
    stroke_color_space: String,
    rendering_intent: String,
    blend_mode: String,
    dash_array: Vec<f32>,
    fill_spot_inks: Vec<(String, f32)>,
    stroke_spot_inks: Vec<(String, f32)>,
    fill_pattern_name: Option<String>,
    stroke_pattern_name: Option<String>,
    smask: Option<SoftMaskForm>,
}

/// Equality of the same bits, for the parts of a [`SavedStyle`].
trait SameBits {
    fn same_bits(&self, other: &Self) -> bool;
    /// Whether a copy of this duplicates heap memory.
    fn owns_heap(&self) -> bool;
}

impl SameBits for String {
    fn same_bits(&self, other: &Self) -> bool {
        self == other
    }
    fn owns_heap(&self) -> bool {
        !self.is_empty()
    }
}

impl SameBits for Option<String> {
    fn same_bits(&self, other: &Self) -> bool {
        self == other
    }
    fn owns_heap(&self) -> bool {
        self.as_ref().is_some_and(|s| !s.is_empty())
    }
}

impl SameBits for Vec<f32> {
    fn same_bits(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self
                .iter()
                .zip(other)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
    fn owns_heap(&self) -> bool {
        !self.is_empty()
    }
}

impl SameBits for Vec<(String, f32)> {
    fn same_bits(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self
                .iter()
                .zip(other)
                .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits())
    }
    fn owns_heap(&self) -> bool {
        !self.is_empty()
    }
}

impl SameBits for Option<SoftMaskForm> {
    fn same_bits(&self, other: &Self) -> bool {
        match (self, other) {
            (None, None) => true,
            // Rare (a `gs` with /SMask): its full description, which keeps the
            // sign of every zero.
            (Some(a), Some(b)) => format!("{a:?}") == format!("{b:?}"),
            _ => false,
        }
    }
    fn owns_heap(&self) -> bool {
        self.is_some()
    }
}

impl SavedStyle {
    /// The style of `state`, taken out of it (left empty).
    fn take(state: &mut GraphicsState) -> Self {
        use std::mem::take;
        Self {
            font_name: take(&mut state.font_name),
            fill_color_space: take(&mut state.fill_color_space),
            stroke_color_space: take(&mut state.stroke_color_space),
            rendering_intent: take(&mut state.rendering_intent),
            blend_mode: take(&mut state.blend_mode),
            dash_array: take(&mut state.dash_pattern.0),
            fill_spot_inks: take(&mut state.fill_spot_inks),
            stroke_spot_inks: take(&mut state.stroke_spot_inks),
            fill_pattern_name: take(&mut state.fill_pattern_name),
            stroke_pattern_name: take(&mut state.stroke_pattern_name),
            smask: take(&mut state.smask),
        }
    }

    /// Put this style into `state`.
    fn put(self, state: &mut GraphicsState) {
        state.font_name = self.font_name;
        state.fill_color_space = self.fill_color_space;
        state.stroke_color_space = self.stroke_color_space;
        state.rendering_intent = self.rendering_intent;
        state.blend_mode = self.blend_mode;
        state.dash_pattern.0 = self.dash_array;
        state.fill_spot_inks = self.fill_spot_inks;
        state.stroke_spot_inks = self.stroke_spot_inks;
        state.fill_pattern_name = self.fill_pattern_name;
        state.stroke_pattern_name = self.stroke_pattern_name;
        state.smask = self.smask;
    }

    /// Whether `other` is this style, bit for bit.
    fn same_bits(&self, other: &Self) -> bool {
        self.font_name.same_bits(&other.font_name)
            && self.fill_color_space.same_bits(&other.fill_color_space)
            && self.stroke_color_space.same_bits(&other.stroke_color_space)
            && self.rendering_intent.same_bits(&other.rendering_intent)
            && self.blend_mode.same_bits(&other.blend_mode)
            && self.dash_array.same_bits(&other.dash_array)
            && self.fill_spot_inks.same_bits(&other.fill_spot_inks)
            && self.stroke_spot_inks.same_bits(&other.stroke_spot_inks)
            && self.fill_pattern_name.same_bits(&other.fill_pattern_name)
            && self
                .stroke_pattern_name
                .same_bits(&other.stroke_pattern_name)
            && self.smask.same_bits(&other.smask)
    }

    /// [`Self::restore`] with a style no save shares: each part moved from
    /// `from` where it is the saved one bit for bit, from `saved` where not.
    fn restore_owned(state: &mut GraphicsState, from: &mut GraphicsState, mut saved: Self) {
        fn part<T: SameBits + Default>(into: &mut T, from: &mut T, saved: &mut T) {
            *into = if from.same_bits(saved) {
                std::mem::take(from)
            } else {
                std::mem::take(saved)
            };
        }
        let s = &mut saved;
        part(&mut state.font_name, &mut from.font_name, &mut s.font_name);
        part(&mut state.fill_color_space, &mut from.fill_color_space, &mut s.fill_color_space);
        part(
            &mut state.stroke_color_space,
            &mut from.stroke_color_space,
            &mut s.stroke_color_space,
        );
        part(&mut state.rendering_intent, &mut from.rendering_intent, &mut s.rendering_intent);
        part(&mut state.blend_mode, &mut from.blend_mode, &mut s.blend_mode);
        part(&mut state.dash_pattern.0, &mut from.dash_pattern.0, &mut s.dash_array);
        part(&mut state.fill_spot_inks, &mut from.fill_spot_inks, &mut s.fill_spot_inks);
        part(&mut state.stroke_spot_inks, &mut from.stroke_spot_inks, &mut s.stroke_spot_inks);
        part(
            &mut state.fill_pattern_name,
            &mut from.fill_pattern_name,
            &mut s.fill_pattern_name,
        );
        part(
            &mut state.stroke_pattern_name,
            &mut from.stroke_pattern_name,
            &mut s.stroke_pattern_name,
        );
        part(&mut state.smask, &mut from.smask, &mut s.smask);
    }

    /// Give `state` (saved, without its style) the style `saved`: each part
    /// moved from `from`, the state restored over, where it is the saved one
    /// bit for bit, copied from `saved` where it is not.
    fn restore(state: &mut GraphicsState, from: &mut GraphicsState, saved: &Self) {
        fn part<T: SameBits + Clone + Default>(into: &mut T, from: &mut T, saved: &T) {
            *into = if from.same_bits(saved) {
                std::mem::take(from)
            } else {
                if saved.owns_heap() {
                    crate::work::add(crate::work::Work::StateStyleCopies, 1);
                }
                saved.clone()
            };
        }
        part(&mut state.font_name, &mut from.font_name, &saved.font_name);
        part(&mut state.fill_color_space, &mut from.fill_color_space, &saved.fill_color_space);
        part(
            &mut state.stroke_color_space,
            &mut from.stroke_color_space,
            &saved.stroke_color_space,
        );
        part(&mut state.rendering_intent, &mut from.rendering_intent, &saved.rendering_intent);
        part(&mut state.blend_mode, &mut from.blend_mode, &saved.blend_mode);
        part(&mut state.dash_pattern.0, &mut from.dash_pattern.0, &saved.dash_array);
        part(&mut state.fill_spot_inks, &mut from.fill_spot_inks, &saved.fill_spot_inks);
        part(&mut state.stroke_spot_inks, &mut from.stroke_spot_inks, &saved.stroke_spot_inks);
        part(
            &mut state.fill_pattern_name,
            &mut from.fill_pattern_name,
            &saved.fill_pattern_name,
        );
        part(
            &mut state.stroke_pattern_name,
            &mut from.stroke_pattern_name,
            &saved.stroke_pattern_name,
        );
        part(&mut state.smask, &mut from.smask, &saved.smask);
    }
}

/// The deepest the graphics-state stack grows. Annex C gives 28 as the
/// least nesting a reader supports; a page's own content nests a few
/// levels, a generated one a few dozen. Each saved level holds a copy of
/// the state (its style shared with the saves of the same style), so a
/// stream of nested saves without a bound held a copy per save.
pub const MAX_SAVE_DEPTH: usize = 1024;

/// The longest dash array a graphics state records (§8.4.3.6 sets no
/// limit). A save shares it with the saves of the same dash array; a
/// pattern longer than this repeats
/// faster than any output resolves. The path extractor records the same.
pub const MAX_DASH_ENTRIES: usize = 256;

impl GraphicsState {
    /// Record the `d` operator's dash array and phase, cycling an odd-length
    /// array into the even-length form a rasteriser can consume.
    ///
    /// ISO 32000-1:2008 §8.4.3.6 (`docs/spec/pdf.md:9038`): "the dash array
    /// shall be cycled through, adding up the lengths of dashes and gaps …
    /// and the dash array shall be used cyclically from that point onward."
    /// Table 56 (`:9068`) gives the case in full — `[ 3 ] 0` is "3 units on,
    /// 3 units off, …".
    ///
    /// Cycling an odd array is exactly concatenating it with itself: the
    /// on/off roles swap on each pass, so `[3]` becomes `[3 3]` and `[2 1 3]`
    /// becomes `[2 1 3 2 1 3]` — 2 on, 1 off, 3 on, 2 off, 1 on, 3 off. After
    /// one doubling the length is even and the roles no longer swap, so a
    /// single pass is sufficient for any input.
    ///
    /// This normalises where the operator is recorded rather than at a
    /// rasteriser, so every stroke consumer — the page renderer and the
    /// separation renderer both read this field — gets the same array.
    /// `tiny_skia::StrokeDash::new` rejects an odd count and yields `None`,
    /// which silently means "no dash", so an odd array previously stroked
    /// solid on every path in the document.
    ///
    /// An empty array is left empty: Table 56 gives `[ ] 0` as the way to
    /// express a solid line. An all-zero array is malformed — §8.4.3.6 requires
    /// the numbers be "nonnegative and not all zero" — and is left alone for
    /// the rasteriser to reject, which produces the same solid line.
    pub fn set_dash_pattern(&mut self, array: &[f32], phase: f32) {
        // A saved state shares the array with the saves that have the same one, so one past the bound is drawn
        // as a solid line, as the path extractor records it, and reported.
        if array.len() > MAX_DASH_ENTRIES {
            let message = format!(
                "dash array of {} entries exceeds {MAX_DASH_ENTRIES}; drawn as a solid line",
                array.len()
            );
            log::warn!("{message}");
            crate::extractors::warnings::push_global_warning(
                crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::OperatorCapExceeded,
                    page: None,
                    message,
                    spec_section: Some("8.4.3.6"),
                },
            );
            self.dash_pattern = (Vec::new(), 0.0);
            return;
        }
        let normalized = if array.len() % 2 == 1 {
            let mut doubled = Vec::with_capacity(array.len() * 2);
            doubled.extend_from_slice(array);
            doubled.extend_from_slice(array);
            doubled
        } else {
            array.to_vec()
        };
        self.dash_pattern = (normalized, phase);
    }
}

impl GraphicsStateStack {
    /// Create a new graphics state stack with an initial state.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::GraphicsStateStack;
    ///
    /// let stack = GraphicsStateStack::new();
    /// assert_eq!(stack.depth(), 1);
    /// ```
    pub fn new() -> Self {
        Self {
            floor: 1,
            unsaved: 0,
            overflowed: false,
            stack: vec![GraphicsState::new()],
            styles: Vec::new(),
            recent_style: None,
        }
    }

    /// Get a reference to the current graphics state.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::GraphicsStateStack;
    ///
    /// let stack = GraphicsStateStack::new();
    /// let state = stack.current();
    /// assert_eq!(state.font_size, 12.0);
    /// ```
    pub fn current(&self) -> &GraphicsState {
        self.stack.last().expect("Stack should never be empty")
    }

    /// Get a mutable reference to the current graphics state.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::GraphicsStateStack;
    ///
    /// let mut stack = GraphicsStateStack::new();
    /// stack.current_mut().font_size = 14.0;
    /// assert_eq!(stack.current().font_size, 14.0);
    /// ```
    pub fn current_mut(&mut self) -> &mut GraphicsState {
        self.stack.last_mut().expect("Stack should never be empty")
    }

    /// Save the current graphics state (q operator).
    ///
    /// Pushes a copy of the current state onto the stack.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::GraphicsStateStack;
    ///
    /// let mut stack = GraphicsStateStack::new();
    /// stack.save();
    /// assert_eq!(stack.depth(), 2);
    /// ```
    pub fn save(&mut self) {
        if self.stack.len() >= MAX_SAVE_DEPTH {
            if !self.overflowed {
                let message = format!(
                    "graphics state saved more than {MAX_SAVE_DEPTH} levels deep; deeper saves are \
                     not kept, and their restores keep the current state"
                );
                log::warn!("{message}");
                crate::extractors::warnings::push_global_warning(
                    crate::extractors::warnings::Warning {
                        category: crate::extractors::warnings::WarningCategory::SpecViolation,
                        page: None,
                        message,
                        spec_section: Some("Annex C"),
                    },
                );
            }
            self.unsaved += 1;
            self.overflowed = true;
            return;
        }
        // The state saved keeps all but its style, which is the current
        // state's: shared with an earlier save while it is the same.
        let top = self.stack.last_mut().expect("Stack should never be empty");
        let style = SavedStyle::take(top);
        let mut current = top.clone();
        let earlier = [self.styles.last(), self.recent_style.as_ref()]
            .into_iter()
            .flatten()
            .find(|earlier| earlier.same_bits(&style))
            .map(std::sync::Arc::clone);
        let shared = match earlier {
            Some(earlier) => earlier,
            None => {
                crate::work::add(crate::work::Work::StateStyleCopies, 1);
                let copied = std::sync::Arc::new(style.clone());
                self.recent_style = Some(std::sync::Arc::clone(&copied));
                copied
            },
        };
        style.put(&mut current);
        self.styles.push(shared);
        self.stack.push(current);
    }

    /// Restore the previous graphics state (Q operator).
    ///
    /// Pops the current state from the stack. If only one state remains
    /// (the initial state), this operation has no effect.
    ///
    /// # Examples
    ///
    /// ```
    /// use pdf_oxide::content::GraphicsStateStack;
    ///
    /// let mut stack = GraphicsStateStack::new();
    /// stack.save();
    /// stack.save();
    /// stack.restore();
    /// assert_eq!(stack.depth(), 2);
    /// stack.restore();
    /// assert_eq!(stack.depth(), 1);
    /// stack.restore(); // No effect, can't pop last state
    /// assert_eq!(stack.depth(), 1);
    /// ```
    pub fn restore(&mut self) {
        if self.depth() <= self.floor.max(1) {
            return;
        }
        if self.unsaved > 0 {
            self.unsaved -= 1;
        } else {
            self.pop_to(self.stack.len() - 1);
        }
    }

    /// Pop the states above `depth`, making the one at `depth - 1` current
    /// again with its saved style: each part taken from the state popped
    /// where it is still the same, copied from the saved style where not.
    fn pop_to(&mut self, depth: usize) {
        let Some(mut from) = self.stack.pop() else {
            return;
        };
        self.stack.truncate(depth);
        self.styles.truncate(depth);
        let style = self.styles.pop().expect("a style for every saved state");
        let top = self.stack.last_mut().expect("Stack should never be empty");
        // A style no other save shares is moved back whole, not copied.
        match std::sync::Arc::try_unwrap(style) {
            Ok(owned) => SavedStyle::restore_owned(top, &mut from, owned),
            Err(shared) => SavedStyle::restore(top, &mut from, &shared),
        }
    }

    /// Set the depth `Q` cannot pop below, returning the previous one.
    ///
    /// §8.4.2, §8.10.1: a form is painted between an implicit `q` and `Q`,
    /// so its own operators cannot reach the states its caller saved. While
    /// a form's content runs the floor is the depth of that implicit save;
    /// a surplus `Q` in the form then leaves the caller's states alone.
    pub fn set_floor(&mut self, depth: usize) -> usize {
        std::mem::replace(&mut self.floor, depth.max(1))
    }

    /// Restore the state that was current when the stack was `depth` deep,
    /// popping every state saved since.
    ///
    /// For a scope that must end where it began however its content was
    /// balanced — a form XObject, whose painting §8.10.1 brackets with a save
    /// and "Restores the saved graphics state". Never pops the initial state.
    pub fn restore_to_depth(&mut self, depth: usize) {
        let depth = depth.max(1);
        if depth <= self.stack.len() {
            if depth < self.stack.len() {
                self.pop_to(depth);
            }
            self.unsaved = 0;
        } else {
            // Saves past the bound below `depth` are the caller's own; only
            // those made since are dropped.
            self.unsaved = self.unsaved.min(depth - self.stack.len());
        }
    }

    /// Whether the next save is past [`MAX_SAVE_DEPTH`] and will not be
    /// stored: a scope that must end in the state it began in keeps that
    /// state itself.
    pub fn at_save_bound(&self) -> bool {
        self.stack.len() >= MAX_SAVE_DEPTH
    }

    /// Whether a save was made past [`MAX_SAVE_DEPTH`]: the states restored
    /// since may not be the ones a conforming reader restores.
    pub fn overflowed(&self) -> bool {
        self.overflowed
    }

    /// Get the current stack depth: the saves made and not yet restored,
    /// those past [`MAX_SAVE_DEPTH`] included.
    ///
    /// The depth is always at least 1 (the initial state).
    pub fn depth(&self) -> usize {
        self.stack.len() + self.unsaved
    }
}

impl Default for GraphicsStateStack {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "_tests/graphics_state__tests.rs"]
mod tests;

#[cfg(test)]
#[path = "_tests/graphics_state__separate_rgb_tests.rs"]
mod separate_rgb_tests;

#[cfg(test)]
#[path = "_tests/graphics_state__transfer_tests.rs"]
mod transfer_tests;
