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
            past_pen: Vec::new(),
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
#[path = "_tests/engine__tests.rs"]
mod tests;
