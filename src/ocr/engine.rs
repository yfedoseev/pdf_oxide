//! Main OCR engine combining detection and recognition.
//!
//! The OcrEngine provides a high-level interface for performing OCR on images,
//! coordinating the detection and recognition pipelines.

use std::path::Path;

use image::DynamicImage;

use super::config::OcrConfig;
use super::detector::TextDetector;
use super::error::OcrResult;
use super::preprocessor::crop_text_region;
use super::reading_order::{arrange, join_lines, Line, TextBox};
use super::recognizer::TextRecognizer;
use crate::text::rtl_detector::{is_rtl_dominant, run_order, RunOrder};

/// The em of text whose recognised line box is `height` high. A box
/// encloses the ascenders and descenders and a margin, so the em is about
/// three quarters of it. The result is in the unit of `height` and is not
/// clamped: small print is small. `None` for a height that is not a
/// positive finite number.
fn font_size_of_box(height: f32) -> Option<f32> {
    const EM_PER_BOX_HEIGHT: f32 = 0.75;
    let size = height * EM_PER_BOX_HEIGHT;
    (size.is_finite() && size > 0.0).then_some(size)
}

/// A line tilted by less than this many degrees from an axis is within the
/// detector's tolerance and its box is taken as it is.
const LEVEL_TOLERANCE_DEGREES: f32 = 0.3;

/// A recognised box on some plane (the image's samples, or the page).
struct LineGeometry {
    /// The extent of the line on the plane: the hull of the box when the
    /// line runs along an axis, else a box of the line's own length and
    /// thickness, centred on it. The hull of a tilted box is taller than
    /// the line by the tilt over the line's length, and lines set close
    /// would overlap in it.
    extent: crate::geometry::Rect,
    /// How thick the line is: the length of its side edges on the plane.
    /// This is what gives the text its size; the hull's height does not,
    /// for a line turned a quarter is as tall as it is long.
    thickness: f32,
    /// The direction the line runs in on the plane, in radians.
    direction: f32,
}

fn edge(p: &[[f32; 2]; 4], from: usize, to: usize) -> [f32; 2] {
    [p[to][0] - p[from][0], p[to][1] - p[from][1]]
}

fn length(v: [f32; 2]) -> f32 {
    v[0].hypot(v[1])
}

/// The geometry of a box whose corners are `plane`, in the order
/// [`OcrSpan::polygon`] keeps: top-left, top-right, bottom-right,
/// bottom-left. The order is the text's own whatever has been done to the
/// box since the detector drew it (a turn or a tilt moves the corners, not
/// their names, and so does a matrix), so the line runs along the top edge
/// and its thickness is the length of the side edges. A box that is taller
/// than wide is a tall box of horizontal text, such as a lone digit or a
/// page number, and its size is its height; the box is not taken for
/// sideways text because it is short on the page. `None` when a corner is
/// not finite or the box has no length or thickness on the plane.
fn line_geometry(plane: &[[f32; 2]; 4]) -> Option<LineGeometry> {
    if !plane.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let mean = |a: [f32; 2], b: [f32; 2]| (length(a) + length(b)) / 2.0;
    let along_edges = (edge(plane, 0, 1), edge(plane, 3, 2));
    let thickness_edges = (edge(plane, 0, 3), edge(plane, 1, 2));
    let along = mean(along_edges.0, along_edges.1);
    let thickness = mean(thickness_edges.0, thickness_edges.1);
    let (dx, dy) = (along_edges.0[0] + along_edges.1[0], along_edges.0[1] + along_edges.1[1]);
    if !(along.is_finite() && along > 0.0 && thickness.is_finite() && thickness > 0.0) {
        return None;
    }
    let (major, minor) = (dx.abs().max(dy.abs()), dx.abs().min(dy.abs()));
    let min_x = plane.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
    let max_x = plane.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
    let min_y = plane.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
    let max_y = plane.iter().map(|p| p[1]).fold(f32::MIN, f32::max);
    let level = minor <= major * LEVEL_TOLERANCE_DEGREES.to_radians().tan();
    let extent = if level {
        crate::geometry::Rect::from_points(min_x, min_y, max_x, max_y)
    } else {
        let centre = (
            plane.iter().map(|p| p[0]).sum::<f32>() / 4.0,
            plane.iter().map(|p| p[1]).sum::<f32>() / 4.0,
        );
        let (w, h) = if dx.abs() >= dy.abs() {
            (along, thickness)
        } else {
            (thickness, along)
        };
        crate::geometry::Rect::new(centre.0 - w / 2.0, centre.1 - h / 2.0, w, h)
    };
    Some(LineGeometry {
        extent,
        thickness,
        direction: dy.atan2(dx),
    })
}

/// `angle` folded into the quarter turn around zero: how far a line is from
/// the nearest axis.
fn off_axis(angle: f32) -> f32 {
    let quarter = std::f32::consts::FRAC_PI_2;
    angle - (angle / quarter).round() * quarter
}

/// Recognized text span with position and confidence.
#[derive(Debug, Clone)]
pub struct OcrSpan {
    /// Recognized text
    pub text: String,
    /// Quadrilateral bounding box [top-left, top-right, bottom-right, bottom-left]
    pub polygon: [[f32; 2]; 4],
    /// Overall confidence score (0.0 - 1.0)
    pub confidence: f32,
    /// Per-character confidence scores
    pub char_confidences: Vec<f32>,
}

impl OcrSpan {
    /// Convert OCR span to a TextSpan for integration with existing text extraction.
    ///
    /// This creates a TextSpan with:
    /// - Bounding box converted from polygon
    /// - Font size estimated from text height
    /// - Default styling (font name "OCR", normal weight, black color)
    ///
    /// # Arguments
    ///
    /// * `sequence` - Sequence number for reading order
    /// * `scale` - Scale factor to convert from image coordinates to PDF coordinates
    ///            (typically image_dpi / 72.0 to convert to points)
    pub fn to_text_span(&self, sequence: usize, scale: f32) -> crate::layout::text_block::TextSpan {
        use crate::geometry::Rect;

        // Convert polygon to axis-aligned bounding box
        let min_x = self.polygon.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
        let max_x = self.polygon.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
        let min_y = self.polygon.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let max_y = self.polygon.iter().map(|p| p[1]).fold(f32::MIN, f32::max);

        // Apply scale to convert image coordinates to PDF coordinates
        let hull = Rect::from_points(min_x / scale, min_y / scale, max_x / scale, max_y / scale);

        // The size follows the line's thickness: a small receipt line is a
        // small font, and a tilted line is not made taller by its tilt.
        let scaled = self.polygon.map(|[x, y]| [x / scale, y / scale]);
        match line_geometry(&scaled) {
            Some(g) => {
                self.span_with_box(sequence, g.extent, font_size_of_box(g.thickness).unwrap_or(0.0))
            },
            None => {
                self.span_with_box(sequence, hull, font_size_of_box(hull.height).unwrap_or(0.0))
            },
        }
    }

    /// Convert this OCR span to a TextSpan in PDF page space.
    ///
    /// ISO 32000-1:2008 §8.9.4: image space runs from (0, 0) at the image's
    /// upper-left to (`w`, `h`), and maps to the unit square of user space
    /// with (0, `h`) at its lower-left; the CTM in force when the image was
    /// painted places that square on the page. Each polygon corner goes
    /// through both, so the box lands where the recognised text is drawn,
    /// with PDF's upward y, whatever the scan's resolution and placement.
    ///
    /// * `image_width`, `image_height` - the image's size in samples
    /// * `ctm` - the image's placement matrix `[a b c d e f]`
    ///
    /// The text's size is three quarters of the box's thickness on the page:
    /// the box's side edges (top-left to bottom-left, top-right to
    /// bottom-right, which stay the text's height whatever turn or tilt the
    /// image was read at) mapped through `ctm`, so an image drawn turned a
    /// quarter, or a line that is long, does not make the text big. (Vertical
    /// text set as tall boxes has its column length for a size, as it always
    /// had.) The
    /// span's box is the box's hull on the page when the line runs along an
    /// axis; a line tilted off the axes by more than a fraction of a degree
    /// gets a box of its own length and thickness centred on it, which does
    /// not grow with the tilt.
    ///
    /// `None` when the box has no usable extent on the page (a coordinate
    /// that is not a finite number, or a box without height or width, as a
    /// singular `ctm` makes): such a span has no size to give the text, and
    /// none is made up.
    pub fn to_page_span(
        &self,
        sequence: usize,
        image_width: u32,
        image_height: u32,
        ctm: [f32; 6],
    ) -> Option<crate::layout::text_block::TextSpan> {
        if image_width == 0
            || image_height == 0
            || !self.polygon.iter().flatten().all(|v| v.is_finite())
            || !ctm.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let (w, h) = (image_width as f32, image_height as f32);
        let [a, b, c, d, e, f] = ctm;
        let corners = self.polygon.map(|[px, py]| {
            let (u, v) = (px / w, 1.0 - py / h);
            (a * u + c * v + e, b * u + d * v + f)
        });
        let plane = corners.map(|(x, y)| [x, y]);
        let geometry = line_geometry(&plane)?;
        let bbox = geometry.extent;
        // A singular matrix flattens the box to a line or a point.
        if !(bbox.x.is_finite()
            && bbox.y.is_finite()
            && bbox.width.is_finite()
            && bbox.height.is_finite()
            && bbox.width > 0.0
            && bbox.height > 0.0)
        {
            return None;
        }
        let font_size = font_size_of_box(geometry.thickness)?;
        Some(self.span_with_box(sequence, bbox, font_size))
    }

    /// The TextSpan for this OCR span, with its box and size already decided.
    fn span_with_box(
        &self,
        sequence: usize,
        bbox: crate::geometry::Rect,
        font_size: f32,
    ) -> crate::layout::text_block::TextSpan {
        use crate::layout::text_block::{Color, FontWeight, TextSpan};

        TextSpan {
            provenance: None,
            artifact_type: None,
            text: self.text.clone(),
            bbox,
            font_name: "OCR".to_string(),
            font_size,
            font_weight: FontWeight::Normal,
            is_italic: false,
            is_monospace: false,
            color: Color::black(),
            mcid: None,
            mcid_scope: None,
            sequence,
            split_boundary_before: false,
            offset_semantic: false,
            char_spacing: 0.0,
            word_spacing: 0.0,
            snap_shift: 0.0,
            drawn_parts: Vec::new(),
            text_rise: 0.0,
            horizontal_scaling: 100.0,
            primary_detected: false,
            char_widths: Vec::new(),
            char_x_offsets: Vec::new(),
            heading_level: None,
            rotation_degrees: 0.0,
            wmode: 0,
            rtl_draw_logical: false,
            visual_order: false,
            mirrored: false,
            page_rotation_applied: 0,
            // Recognised from pixels: no marked content declared it, and no
            // glyph positions settled its direction.
            bdc_seq: 0,
            bidi_settled: false,
            render_mode: 0,
            replacement_text: false,
            caps: Default::default(),
            clipped: false,
            font_key: 0,
        }
    }

    /// Get the axis-aligned bounding box of the polygon.
    pub fn bounding_rect(&self) -> crate::geometry::Rect {
        use crate::geometry::Rect;

        let min_x = self.polygon.iter().map(|p| p[0]).fold(f32::MAX, f32::min);
        let max_x = self.polygon.iter().map(|p| p[0]).fold(f32::MIN, f32::max);
        let min_y = self.polygon.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let max_y = self.polygon.iter().map(|p| p[1]).fold(f32::MIN, f32::max);

        Rect::new(min_x, min_y, max_x - min_x, max_y - min_y)
    }
}

/// Result of OCR processing on an image.
#[derive(Debug, Clone)]
pub struct OcrOutput {
    /// All recognized text spans
    pub spans: Vec<OcrSpan>,
    /// Average confidence across all spans
    pub total_confidence: f32,
}

impl OcrOutput {
    /// The mean confidence of the recognised text, each span weighted by its
    /// character count, so a long line counts for more than a stray glyph;
    /// 0 when nothing was recognised.
    pub fn char_weighted_confidence(&self) -> f32 {
        let (weighted, chars) = self.spans.iter().fold((0.0f64, 0usize), |(w, n), s| {
            let c = s.text.chars().count();
            (w + f64::from(s.confidence) * c as f64, n + c)
        });
        if chars == 0 {
            0.0
        } else {
            (weighted / chars as f64) as f32
        }
    }

    /// Get all text concatenated with spaces.
    pub fn text(&self) -> String {
        self.spans
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// How far the lines are tilted off the axes, in radians: the median of
    /// the directions of the boxes' long edges, each taken off the nearest
    /// axis. Zero when the median is within the detector's tolerance, or
    /// when no box is usable.
    fn line_tilt(&self) -> f32 {
        let mut tilts: Vec<f32> = self
            .spans
            .iter()
            .filter_map(|s| line_geometry(&s.polygon))
            .map(|g| off_axis(g.direction))
            .collect();
        tilts.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        match tilts.get(tilts.len() / 2) {
            Some(&t) if t.abs() > LEVEL_TOLERANCE_DEGREES.to_radians() => t,
            _ => 0.0,
        }
    }

    /// The extents of the spans as boxes to order (image space, y down), in
    /// the frame of the lines: when they are tilted the corners are turned
    /// back by the tilt first, so that two lines set close do not overlap in
    /// their hulls and the words of one tilted line share a row.
    fn text_boxes(&self) -> Vec<TextBox> {
        let tilt = self.line_tilt();
        let (sin, cos) = tilt.sin_cos();
        self.spans
            .iter()
            .map(|s| {
                let r = if tilt == 0.0 {
                    s.bounding_rect()
                } else {
                    let turned = s
                        .polygon
                        .map(|[x, y]| (x * cos + y * sin, y * cos - x * sin));
                    let min_x = turned.iter().map(|p| p.0).fold(f32::MAX, f32::min);
                    let max_x = turned.iter().map(|p| p.0).fold(f32::MIN, f32::max);
                    let min_y = turned.iter().map(|p| p.1).fold(f32::MAX, f32::min);
                    let max_y = turned.iter().map(|p| p.1).fold(f32::MIN, f32::max);
                    crate::geometry::Rect::new(min_x, min_y, max_x - min_x, max_y - min_y)
                };
                TextBox {
                    left: r.x,
                    top: r.y,
                    right: r.x + r.width,
                    bottom: r.y + r.height,
                    rtl: run_order([s.text.as_str()]) == RunOrder::RightToLeft,
                }
            })
            .collect()
    }

    /// The lines of the recognised text in reading order, from the boxes'
    /// own geometry (see [`super::reading_order`]).
    pub(crate) fn arranged_lines(&self) -> Vec<Line> {
        let rtl_page = is_rtl_dominant(self.spans.iter().map(|s| s.text.as_str()));
        arrange(&self.text_boxes(), rtl_page)
    }

    /// The text in reading order: one text line per detected line, words of
    /// a line separated by a space, and a blank line where a paragraph or a
    /// column ends. Lines are grouped by how far their boxes overlap
    /// vertically, and a page in columns is read column by column; neither
    /// depends on the scan's resolution.
    pub fn text_in_reading_order(&self) -> String {
        join_lines(&self.arranged_lines(), |i| self.spans[i].text.as_str())
    }

    /// The indices of the spans in reading order.
    fn reading_order(&self) -> Vec<usize> {
        self.arranged_lines()
            .into_iter()
            .flat_map(|line| line.members)
            .collect()
    }

    /// Convert all OCR spans to TextSpans for integration with layout analysis.
    ///
    /// # Arguments
    ///
    /// * `scale` - Scale factor to convert from image coordinates to PDF coordinates
    ///            (typically image_dpi / 72.0 to convert to points)
    ///
    /// # Returns
    ///
    /// Vector of TextSpans sorted in reading order. Empty, and said in the
    /// log, for a `scale` that is not a positive finite number: boxes cannot
    /// be put on the page through it.
    pub fn to_text_spans(&self, scale: f32) -> Vec<crate::layout::text_block::TextSpan> {
        if !(scale.is_finite() && scale > 0.0) {
            log::warn!("OCR: a scale of {scale} places no text; the recognised lines are left out");
            return Vec::new();
        }
        let fixed_pitch = self.fixed_pitch_lines();
        self.reading_order()
            .into_iter()
            .enumerate()
            .map(|(seq, i)| {
                let mut span = self.spans[i].to_text_span(seq, scale);
                span.is_monospace = fixed_pitch[i];
                span
            })
            .collect()
    }

    /// Which recognised lines are set in a fixed-pitch face, as a till
    /// receipt or a listing is: one flag per span.
    ///
    /// Pixels carry no font name, but a fixed-pitch line is as long as it has
    /// characters: its width in line heights is a straight line through the
    /// character count (plus the detector's margin), with only box-edge
    /// noise left over. Lines of a proportional face leave several percent
    /// of their width unexplained, since letters differ in width.
    ///
    /// The judgement is the page's, made from the lines that can take part,
    /// and the lines that took part are the ones flagged. A line takes part
    /// when it has at least eight characters, all of them plain ASCII, and a
    /// letter among them (digits alone are tabular in many proportional
    /// faces; an ideograph fills a cell of its own in any face, so text that
    /// is not plain ASCII is not judged). There must be at least six such
    /// lines, of lengths that differ by more than 15% (else the pitch
    /// cannot be told from the detector's margin), and the fit may leave
    /// at most 3% of a line's width unexplained. Failing any of these, no
    /// line is flagged.
    ///
    /// The widths and heights are those of the boxes as recognised, in the
    /// image's own samples, before any turn or tilt is undone: the hull of
    /// a tilted box or the width of a sideways one is not the line's length,
    /// so such a page is judged on shapes that are not its lines'.
    fn fixed_pitch_lines(&self) -> Vec<bool> {
        const MIN_LINES: usize = 6;
        const MIN_CHARS: usize = 8;
        // Spread of the line lengths needed to tell pitch from margin.
        const MIN_LENGTH_SPREAD: f64 = 0.15;
        // Unexplained width, as a fraction of a line's width.
        const MAX_RESIDUAL: f64 = 0.03;

        let mut flags = vec![false; self.spans.len()];
        // (span, characters, width in line heights)
        let mut lines: Vec<(usize, f64, f64)> = Vec::new();
        for (index, span) in self.spans.iter().enumerate() {
            let text = span.text.trim();
            let chars = text.chars().count();
            if chars < MIN_CHARS {
                continue;
            }
            if !text.chars().all(|c| c.is_ascii_graphic() || c == ' ')
                || !text.chars().any(|c| c.is_ascii_alphabetic())
            {
                continue;
            }
            let r = span.bounding_rect();
            let (w, h) = (f64::from(r.width), f64::from(r.height));
            if w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0 {
                lines.push((index, chars as f64, w / h));
            }
        }
        if lines.len() < MIN_LINES {
            return flags;
        }
        let n = lines.len() as f64;
        let mean_len = lines.iter().map(|l| l.1).sum::<f64>() / n;
        let mean_width = lines.iter().map(|l| l.2).sum::<f64>() / n;
        let var_len = lines.iter().map(|l| (l.1 - mean_len).powi(2)).sum::<f64>() / n;
        if var_len.sqrt() < mean_len * MIN_LENGTH_SPREAD {
            return flags;
        }
        let covariance = lines
            .iter()
            .map(|l| (l.1 - mean_len) * (l.2 - mean_width))
            .sum::<f64>()
            / n;
        let slope = covariance / var_len;
        if slope <= 0.0 {
            return flags;
        }
        let residual = (lines
            .iter()
            .map(|l| (l.2 - (mean_width + slope * (l.1 - mean_len))).powi(2))
            .sum::<f64>()
            / n)
            .sqrt();
        if residual <= mean_width * MAX_RESIDUAL {
            for (index, ..) in lines {
                flags[index] = true;
            }
        }
        flags
    }

    /// Convert to TextSpans in PDF page space, for an image of
    /// `image_width` × `image_height` samples painted under `ctm`; see
    /// [`OcrSpan::to_page_span`]. In reading order like
    /// [`Self::to_text_spans`]; a span whose box has no extent on the page
    /// is left out, and said in the log.
    pub fn to_page_spans(
        &self,
        image_width: u32,
        image_height: u32,
        ctm: [f32; 6],
    ) -> Vec<crate::layout::text_block::TextSpan> {
        let mut out = Vec::with_capacity(self.spans.len());
        let fixed_pitch = self.fixed_pitch_lines();
        for i in self.reading_order() {
            match self.spans[i].to_page_span(out.len(), image_width, image_height, ctm) {
                Some(mut span) => {
                    span.is_monospace = fixed_pitch[i];
                    out.push(span)
                },
                None => log::warn!(
                    "OCR: a recognised box has no extent on the page and was left out ({} samples, matrix {:?})",
                    self.spans[i].text.chars().count(),
                    ctm
                ),
            }
        }
        out
    }
}

/// Anything that reads the text of one image: the model-backed
/// [`OcrEngine`], or another recogniser a caller supplies.
///
/// The page-level functions of this module take `&dyn ImageOcr`, so the
/// geometry they own (placing boxes on the page, ordering lines, merging
/// with a native text layer) is the same for every recogniser. Boxes are
/// returned in the image's own sample coordinates, x to the right and y
/// downward from the upper-left sample.
pub trait ImageOcr: Send + Sync {
    /// Recognise the text of `image`.
    fn ocr_image(&self, image: &DynamicImage) -> OcrResult<OcrOutput>;
}

impl ImageOcr for OcrEngine {
    fn ocr_image(&self, image: &DynamicImage) -> OcrResult<OcrOutput> {
        OcrEngine::ocr_image(self, image)
    }
}

/// Main OCR engine for text extraction from images.
///
/// Combines text detection (DBNet++) and recognition (SVTR) models
/// for end-to-end OCR.
///
/// # Example
///
/// ```ignore
/// use pdf_oxide::ocr::{OcrEngine, OcrConfig};
/// use image::open;
///
/// let engine = OcrEngine::new(
///     "models/det.onnx",
///     "models/rec.onnx",
///     "models/en_dict.txt",
///     OcrConfig::default()
/// )?;
///
/// let image = open("document.png")?;
/// let result = engine.ocr_image(&image)?;
///
/// println!("Extracted text: {}", result.text());
/// ```
pub struct OcrEngine {
    detector: TextDetector,
    recognizer: TextRecognizer,
    config: OcrConfig,
}

impl OcrEngine {
    /// Create a new OCR engine from model file paths.
    ///
    /// # Arguments
    ///
    /// * `det_model_path` - Path to DBNet++ detection model
    /// * `rec_model_path` - Path to SVTR recognition model
    /// * `dict_path` - Path to character dictionary
    /// * `config` - OCR configuration
    pub fn new(
        det_model_path: impl AsRef<Path>,
        rec_model_path: impl AsRef<Path>,
        dict_path: impl AsRef<Path>,
        config: OcrConfig,
    ) -> OcrResult<Self> {
        let detector = TextDetector::new(det_model_path, config.clone())?;
        let recognizer = TextRecognizer::new(rec_model_path, dict_path, config.clone())?;

        Ok(Self {
            detector,
            recognizer,
            config,
        })
    }

    /// Create a new OCR engine from model bytes (for bundled models).
    ///
    /// # Arguments
    ///
    /// * `det_model_bytes` - Detection model ONNX bytes
    /// * `rec_model_bytes` - Recognition model ONNX bytes
    /// * `dict_content` - Character dictionary content
    /// * `config` - OCR configuration
    pub fn from_bytes(
        det_model_bytes: &[u8],
        rec_model_bytes: &[u8],
        dict_content: &str,
        config: OcrConfig,
    ) -> OcrResult<Self> {
        let detector = TextDetector::from_bytes(det_model_bytes, config.clone())?;
        let recognizer = TextRecognizer::from_bytes(rec_model_bytes, dict_content, config.clone())?;

        Ok(Self {
            detector,
            recognizer,
            config,
        })
    }

    /// Perform OCR on an image.
    ///
    /// # Arguments
    ///
    /// * `image` - Input image
    ///
    /// # Returns
    ///
    /// OCR result containing all recognized text spans with positions.
    pub fn ocr_image(&self, image: &DynamicImage) -> OcrResult<OcrOutput> {
        // Step 1: Detect text regions
        let boxes = self.detector.detect(image)?;

        if boxes.is_empty() {
            return Ok(OcrOutput {
                spans: Vec::new(),
                total_confidence: 0.0,
            });
        }

        // Step 2: Recognize text in each region
        let mut spans = Vec::new();
        let mut total_confidence = 0.0;

        // Each crop becomes its model input at once and is dropped, and the
        // inputs run in width batches within a bounded window, so only one
        // window of inputs is ever alive, whatever the page holds.
        let recognitions = self.recognizer.recognize_streamed(
            boxes.iter().map(|detected_box| {
                let crop = crop_text_region(image, &detected_box.polygon)?;
                self.recognizer.preprocess(&crop)
            }),
            super::recognizer::MAX_RECOGNITION_WINDOW_BYTES,
        )?;

        for (detected_box, recognition) in boxes.iter().zip(recognitions) {
            // Filter out low-confidence results
            if recognition.confidence >= self.config.rec_threshold
                && !recognition.text.trim().is_empty()
            {
                total_confidence += recognition.confidence;

                spans.push(OcrSpan {
                    text: recognition.text,
                    polygon: detected_box.polygon,
                    confidence: recognition.confidence,
                    char_confidences: recognition.char_confidences,
                });
            }
        }

        // Calculate average confidence
        let avg_confidence = if spans.is_empty() {
            0.0
        } else {
            total_confidence / spans.len() as f32
        };

        Ok(OcrOutput {
            spans,
            total_confidence: avg_confidence,
        })
    }

    /// Get reference to the detector.
    pub fn detector(&self) -> &TextDetector {
        &self.detector
    }

    /// Get reference to the recognizer.
    pub fn recognizer(&self) -> &TextRecognizer {
        &self.recognizer
    }

    /// Get the configuration.
    pub fn config(&self) -> &OcrConfig {
        &self.config
    }
}

// OcrEngine is Send + Sync because its components use Mutex

#[cfg(test)]
mod tests {
    use super::*;

    /// A long line outweighs a stray glyph: "Invoice total" at 0.95 and a
    /// one-character speck at 0.10 average to about 0.89, not 0.53.
    #[test]
    fn test_confidence_is_weighted_by_characters() {
        let make_span = |text: &str, confidence: f32| OcrSpan {
            text: text.to_string(),
            polygon: [[0.0, 0.0]; 4],
            confidence,
            char_confidences: vec![],
        };
        let output = OcrOutput {
            spans: vec![make_span("Invoice total", 0.95), make_span("x", 0.10)],
            total_confidence: 0.525,
        };
        let c = output.char_weighted_confidence();
        assert!((c - (0.95 * 13.0 + 0.10) / 14.0).abs() < 1e-6, "{c}");
        let empty = OcrOutput {
            spans: vec![],
            total_confidence: 0.0,
        };
        assert_eq!(empty.char_weighted_confidence(), 0.0);
    }

    #[test]
    fn test_ocr_output_text() {
        let result = OcrOutput {
            spans: vec![
                OcrSpan {
                    text: "Hello".to_string(),
                    polygon: [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]],
                    confidence: 0.95,
                    char_confidences: vec![],
                },
                OcrSpan {
                    text: "World".to_string(),
                    polygon: [[60.0, 0.0], [110.0, 0.0], [110.0, 20.0], [60.0, 20.0]],
                    confidence: 0.92,
                    char_confidences: vec![],
                },
            ],
            total_confidence: 0.935,
        };

        assert_eq!(result.text(), "Hello World");
    }

    /// `Rect::new` takes an origin, a width and a height; the span's box was
    /// built from the polygon's two corners, so its width and height were the
    /// far corner's coordinates.
    #[test]
    fn test_an_ocr_span_box_is_its_polygon_scaled() {
        let span = OcrSpan {
            text: "Hello".to_string(),
            polygon: [[10.0, 20.0], [60.0, 20.0], [60.0, 40.0], [10.0, 40.0]],
            confidence: 0.95,
            char_confidences: vec![],
        }
        .to_text_span(0, 2.0);
        assert_eq!(
            (span.bbox.x, span.bbox.y, span.bbox.width, span.bbox.height),
            (5.0, 10.0, 25.0, 10.0)
        );
    }

    /// Image space has its origin at the image's upper-left with y growing
    /// down, and maps to the unit square that the CTM places on the page
    /// (ISO 32000-1:2008 §8.9.4). A 1000 × 500 scan drawn at 500 × 250 pt
    /// from (50, 100): its top line belongs near the top of that box.
    #[test]
    fn test_ocr_spans_are_placed_on_the_page_by_the_image_matrix() {
        let line = |text: &str, y0: f32, y1: f32| OcrSpan {
            text: text.to_string(),
            polygon: [[100.0, y0], [300.0, y0], [300.0, y1], [100.0, y1]],
            confidence: 0.9,
            char_confidences: vec![],
        };
        let output = OcrOutput {
            spans: vec![line("bottom", 300.0, 350.0), line("top", 50.0, 100.0)],
            total_confidence: 0.9,
        };
        let spans = output.to_page_spans(1000, 500, [500.0, 0.0, 0.0, 250.0, 50.0, 100.0]);
        assert_eq!(spans[0].text, "top", "reading order starts at the top of the scan");
        let b = spans[0].bbox;
        assert_eq!((b.x, b.y, b.width, b.height), (100.0, 300.0, 100.0, 25.0));
        let b = spans[1].bbox;
        assert_eq!((b.x, b.y, b.width, b.height), (100.0, 175.0, 100.0, 25.0));
    }

    #[test]
    fn test_an_ocr_span_declares_no_marked_content_and_no_settled_direction() {
        // Recognised from pixels, so it belongs to no BDC sequence and its
        // direction was not settled from glyph positions.
        let span = OcrSpan {
            text: "Hello".to_string(),
            polygon: [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]],
            confidence: 0.95,
            char_confidences: vec![],
        }
        .to_text_span(3, 2.0);
        assert_eq!(span.sequence, 3);
        assert_eq!(span.bdc_seq, 0);
        assert!(!span.bidi_settled);
        assert_eq!(span.font_name, "OCR");
    }

    // The boxes that made the old pairwise comparator intransitive (and the
    // sort panic, aborting the host process): near-aligned labels whose
    // neighbours fall in and out of a fixed band. Reading order now sorts on
    // keys, so any boxes, including degenerate ones, come out as a
    // permutation without a panic.
    #[test]
    fn test_reading_order_places_every_span_once_for_near_aligned_boxes() {
        let poly = |x: f32, y: f32| [[x, y], [x + 5.0, y], [x + 5.0, y + 2.0], [x, y + 2.0]];
        let make = |text: &str, polygon| OcrSpan {
            text: text.to_string(),
            polygon,
            confidence: 0.9,
            char_confidences: vec![],
        };
        let polygons = [
            poly(10.0, 0.0),
            poly(5.0, 8.0),
            poly(0.0, 16.0),
            poly(0.0, 0.0),
            poly(100.0, 1.0),
            poly(50.0, 9.0),
            poly(7.0, 23.0),
            poly(7.0, 24.0),
            poly(7.0, 25.0),
            [[f32::NAN, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            [[0.0, 0.0]; 4],
        ];
        let output = OcrOutput {
            spans: polygons
                .iter()
                .enumerate()
                .map(|(i, p)| make(&format!("s{i}"), *p))
                .collect(),
            total_confidence: 0.9,
        };
        let text = output.text_in_reading_order();
        for i in 0..polygons.len() {
            let name = format!("s{i}");
            assert_eq!(text.split_whitespace().filter(|t| *t == name).count(), 1, "{text}");
        }
        assert_eq!(output.to_text_spans(1.0).len(), polygons.len());
    }

    /// Small print is small: the size follows the box, with no floor. A
    /// receipt line 7 pt high is a 5.25 pt font, not the 6 pt the old clamp
    /// made of every line below it.
    #[test]
    fn test_the_font_size_follows_the_box_without_a_floor() {
        let span = |top: f32, bottom: f32| OcrSpan {
            text: "tiny".to_string(),
            polygon: [[0.0, top], [40.0, top], [40.0, bottom], [0.0, bottom]],
            confidence: 0.9,
            char_confidences: vec![],
        };
        let small = span(0.0, 7.0).to_page_span(0, 100, 100, [100.0, 0.0, 0.0, 100.0, 0.0, 0.0]);
        assert_eq!(small.expect("a box with height").font_size, 5.25);
        let large = span(0.0, 400.0).to_page_span(0, 100, 100, [100.0, 0.0, 0.0, 100.0, 0.0, 0.0]);
        assert_eq!(large.expect("a box with height").font_size, 300.0);
        // Per the scale, too.
        assert_eq!(span(0.0, 28.0).to_text_span(0, 4.0).font_size, 5.25);
    }

    /// The size is the line's thickness as the page shows it: a long line
    /// turned a quarter, or squeezed by a non-uniform matrix, does not take
    /// the size of its length.
    #[test]
    fn test_the_font_size_is_the_thickness_of_the_line_on_the_page() {
        let line = OcrSpan {
            text: "a long line of text".to_string(),
            polygon: [[100.0, 80.0], [900.0, 80.0], [900.0, 120.0], [100.0, 120.0]],
            confidence: 0.9,
            char_confidences: vec![],
        };
        // 1000 x 200 samples over 600 x 300 pt turned a quarter: the line is
        // 40 / 200 of the 300 pt across the page.
        let turned = line.to_page_span(0, 1000, 200, [0.0, 600.0, -300.0, 0.0, 400.0, 100.0]);
        let span = turned.expect("a box");
        assert!((span.font_size - 45.0).abs() < 1e-3, "{}", span.font_size);
        assert!(span.bbox.height > span.bbox.width * 4.0, "{:?}", span.bbox);
        // Upright, the thickness is the box's height: 40 / 200 of 100 pt.
        let upright = line.to_page_span(0, 1000, 200, [500.0, 0.0, 0.0, 100.0, 0.0, 0.0]);
        assert!((upright.expect("a box").font_size - 15.0).abs() < 1e-3);
    }

    /// A lone digit or a page number is a box taller than wide holding
    /// horizontal text: its size is its height, as the page shows it.
    #[test]
    fn test_a_tall_box_of_horizontal_text_is_sized_by_its_height() {
        let digit = OcrSpan {
            text: "7".to_string(),
            polygon: [[0.0, 0.0], [12.0, 0.0], [12.0, 40.0], [0.0, 40.0]],
            confidence: 0.9,
            char_confidences: vec![],
        };
        let upright = digit.to_page_span(0, 100, 100, [100.0, 0.0, 0.0, 100.0, 0.0, 0.0]);
        assert!((upright.expect("a box").font_size - 30.0).abs() < 1e-3);
        assert!((digit.to_text_span(0, 1.0).font_size - 30.0).abs() < 1e-3);
    }

    /// Lines tilted by a few degrees, set close and long, stay two lines in
    /// order and keep the size of their thickness: the hull of a tilted box
    /// is taller than the line by the tilt over its length.
    #[test]
    fn test_adjacent_tilted_lines_stay_two_lines_of_the_right_size() {
        let tilt = 5.0f32.to_radians();
        let (sin, cos) = tilt.sin_cos();
        // A 1000 x 30 line whose left end is at (x0, y0), tilted clockwise.
        let tilted = |text: &str, x0: f32, y0: f32| {
            let at = |u: f32, v: f32| [x0 + u * cos - v * sin, y0 + u * sin + v * cos];
            OcrSpan {
                text: text.to_string(),
                polygon: [
                    at(0.0, 0.0),
                    at(1000.0, 0.0),
                    at(1000.0, 30.0),
                    at(0.0, 30.0),
                ],
                confidence: 0.9,
                char_confidences: vec![],
            }
        };
        // Listed in the wrong order, 60 samples apart across the lines.
        let lower = tilted("second line", 100.0 - 60.0 * sin, 300.0 + 60.0 * cos);
        let upper = tilted("first line", 100.0, 300.0);
        let output = OcrOutput {
            spans: vec![lower, upper],
            total_confidence: 0.9,
        };
        assert_eq!(output.text_in_reading_order(), "first line\nsecond line");
        let spans = output.to_page_spans(1000, 1000, [1000.0, 0.0, 0.0, 1000.0, 0.0, 0.0]);
        assert_eq!(spans.len(), 2);
        for span in &spans {
            assert!((span.font_size - 22.5).abs() < 0.1, "size {}", span.font_size);
            // The hull would be 30 * cos + 1000 * sin = 117 high.
            assert!(span.bbox.height < 40.0, "{:?}", span.bbox);
        }
        let (a, b) = (spans[0].bbox, spans[1].bbox);
        assert!(a.y > b.y + b.height - 1.0 || b.y > a.y + a.height - 1.0, "{a:?} overlaps {b:?}");
        // The first line is the upper one; on the page y grows upward.
        assert_eq!(spans[0].text, "first line");
        assert!(a.y > b.y, "{a:?} {b:?}");
    }

    /// Scales that place nothing place nothing.
    #[test]
    fn test_a_scale_that_is_not_positive_and_finite_places_no_spans() {
        let output = fixed_pitch_page(&RECEIPT);
        for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(output.to_text_spans(scale).is_empty(), "scale {scale}");
        }
        assert_eq!(output.to_text_spans(1.0).len(), RECEIPT.len());
    }

    /// A singular matrix flattens every box to a line: no width, no span.
    #[test]
    fn test_a_matrix_that_flattens_the_box_to_a_line_gives_no_page_span() {
        let span = OcrSpan {
            text: "squashed".to_string(),
            polygon: [[0.0, 0.0], [40.0, 0.0], [40.0, 10.0], [0.0, 10.0]],
            confidence: 0.9,
            char_confidences: vec![],
        };
        // The image's width collapses: x is the same for every point.
        assert!(span
            .to_page_span(0, 100, 100, [0.0, 0.0, 0.0, 100.0, 5.0, 0.0])
            .is_none());
        assert!(span
            .to_page_span(0, 100, 100, [100.0, 0.0, 0.0, 0.0, 0.0, 5.0])
            .is_none());
    }

    /// A box with no extent on the page has no size to give its text.
    #[test]
    fn test_a_box_without_extent_gives_no_page_span() {
        let ctm = [100.0, 0.0, 0.0, 100.0, 0.0, 0.0];
        let flat = OcrSpan {
            text: "flat".to_string(),
            polygon: [[0.0, 5.0], [40.0, 5.0], [40.0, 5.0], [0.0, 5.0]],
            confidence: 0.9,
            char_confidences: vec![],
        };
        assert!(flat.to_page_span(0, 100, 100, ctm).is_none());
        let broken = OcrSpan {
            polygon: [[f32::NAN, 0.0], [40.0, 0.0], [40.0, 9.0], [0.0, 9.0]],
            ..flat.clone()
        };
        assert!(broken.to_page_span(0, 100, 100, ctm).is_none());
        assert!(flat.to_page_span(0, 0, 100, ctm).is_none(), "an image without samples");
    }

    /// Lines set in a fixed pitch: every character is 0.6 line heights wide
    /// and the box has a margin of 1.5 line heights.
    fn fixed_pitch_page(texts: &[&str]) -> OcrOutput {
        let spans = texts
            .iter()
            .enumerate()
            .map(|(row, text)| {
                let top = row as f32 * 30.0;
                let width = (text.chars().count() as f32 * 0.6 + 1.5) * 20.0;
                OcrSpan {
                    text: text.to_string(),
                    polygon: [
                        [10.0, top],
                        [10.0 + width, top],
                        [10.0 + width, top + 20.0],
                        [10.0, top + 20.0],
                    ],
                    confidence: 0.9,
                    char_confidences: vec![],
                }
            })
            .collect();
        OcrOutput {
            spans,
            total_confidence: 0.9,
        }
    }

    /// Whether any line of `output` is judged fixed-pitch.
    fn any_fixed_pitch(output: &OcrOutput) -> bool {
        output.fixed_pitch_lines().iter().any(|flag| *flag)
    }

    const RECEIPT: [&str; 8] = [
        "STORE NO 4411 MAIN STREET",
        "2 x Coffee beans 500g",
        "Subtotal and tax included",
        "Card payment accepted ok",
        "Thank you for shopping",
        "Items sold 14",
        "Total due paid in full today",
        "Please keep this receipt",
    ];

    #[test]
    fn test_lines_whose_width_follows_their_character_count_are_fixed_pitch() {
        let output = fixed_pitch_page(&RECEIPT);
        assert!(any_fixed_pitch(&output));
        let spans = output.to_page_spans(1000, 1000, [1000.0, 0.0, 0.0, 1000.0, 0.0, 0.0]);
        assert!(!spans.is_empty() && spans.iter().all(|s| s.is_monospace));
        assert!(output.to_text_spans(1.0).iter().all(|s| s.is_monospace));
    }

    /// Guard: ordinary text is not monospace. Widths here vary with the
    /// letters the way a proportional face makes them.
    #[test]
    fn test_lines_of_uneven_letters_are_not_fixed_pitch() {
        let mut output = fixed_pitch_page(&RECEIPT);
        let wobble = [1.0f32, 0.93, 1.08, 0.97, 1.1, 0.9, 1.05, 0.95];
        for (span, f) in output.spans.iter_mut().zip(wobble) {
            let width = span.polygon[1][0] - span.polygon[0][0];
            let right = span.polygon[0][0] + width * f;
            span.polygon[1][0] = right;
            span.polygon[2][0] = right;
        }
        assert!(!any_fixed_pitch(&output));
        let spans = output.to_page_spans(1000, 1000, [1000.0, 0.0, 0.0, 1000.0, 0.0, 0.0]);
        assert!(spans.iter().all(|s| !s.is_monospace));
    }

    /// Only the lines that took part in the judgement are marked: a short
    /// label or a line in another script beside a receipt is not made
    /// monospace by the lines around it.
    #[test]
    fn test_only_the_lines_that_took_part_in_the_fit_are_marked_fixed_pitch() {
        let mut texts: Vec<&str> = RECEIPT.to_vec();
        texts.push("ok");
        texts.push("0123456789");
        let output = fixed_pitch_page(&texts);
        let flags = output.fixed_pitch_lines();
        assert!(flags[..RECEIPT.len()].iter().all(|f| *f), "{flags:?}");
        assert!(flags[RECEIPT.len()..].iter().all(|f| !*f), "{flags:?}");
        let spans = output.to_page_spans(1000, 1000, [1000.0, 0.0, 0.0, 1000.0, 0.0, 0.0]);
        for span in spans {
            assert_eq!(span.is_monospace, RECEIPT.contains(&span.text.as_str()), "{}", span.text);
        }
    }

    #[test]
    fn test_too_few_lines_digits_or_non_ascii_text_are_not_judged() {
        assert!(!any_fixed_pitch(&fixed_pitch_page(&RECEIPT[..5])), "too few lines");
        let digits = [
            "1234567890",
            "123456789012",
            "12345678901234",
            "123456789",
            "1234567890123",
            "12345678901",
        ];
        assert!(!any_fixed_pitch(&fixed_pitch_page(&digits)), "digits are tabular in many faces");
        let wide: Vec<String> = (8..14)
            .map(|n| {
                (0..n)
                    .map(|k| char::from_u32(0x65E5 + k).unwrap())
                    .collect()
            })
            .collect();
        let wide: Vec<&str> = wide.iter().map(String::as_str).collect();
        assert!(!any_fixed_pitch(&fixed_pitch_page(&wide)), "not plain ASCII");
        // Equal lengths leave no way to tell pitch from margin.
        let same = ["abcdefghij"; 8];
        assert!(!any_fixed_pitch(&fixed_pitch_page(&same)));
    }

    #[test]
    fn test_an_ocr_line_is_a_line_of_text() {
        let line = |text: &str, top: f32| OcrSpan {
            text: text.to_string(),
            polygon: [
                [0.0, top],
                [50.0, top],
                [50.0, top + 20.0],
                [0.0, top + 20.0],
            ],
            confidence: 0.9,
            char_confidences: vec![],
        };
        let output = OcrOutput {
            spans: vec![line("b", 25.0), line("a", 0.0), line("c", 50.0)],
            total_confidence: 0.9,
        };
        assert_eq!(output.text_in_reading_order(), "a\nb\nc");
        assert_eq!(output.text(), "b a c", "the flat join keeps its meaning");
    }

    #[test]
    fn test_ocr_output_reading_order() {
        let result = OcrOutput {
            spans: vec![
                // Second line
                OcrSpan {
                    text: "Line2".to_string(),
                    polygon: [[0.0, 50.0], [50.0, 50.0], [50.0, 70.0], [0.0, 70.0]],
                    confidence: 0.9,
                    char_confidences: vec![],
                },
                // First line
                OcrSpan {
                    text: "Line1".to_string(),
                    polygon: [[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [0.0, 20.0]],
                    confidence: 0.9,
                    char_confidences: vec![],
                },
            ],
            total_confidence: 0.9,
        };

        // Should sort by Y position (top to bottom)
        assert_eq!(result.text_in_reading_order(), "Line1\nLine2");
    }

    #[test]
    fn test_ocr_span() {
        let span = OcrSpan {
            text: "Test".to_string(),
            polygon: [[10.0, 20.0], [110.0, 20.0], [110.0, 60.0], [10.0, 60.0]],
            confidence: 0.98,
            char_confidences: vec![0.99, 0.97, 0.98, 0.99],
        };

        assert_eq!(span.text, "Test");
        assert!(span.confidence > 0.9);
    }
}
