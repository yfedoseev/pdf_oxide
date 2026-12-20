//! OCR (Optical Character Recognition) module for scanned PDF text extraction.
//!
//! This module provides PaddleOCR-based text extraction for scanned PDFs using
//! ONNX Runtime for CPU-only inference. It integrates seamlessly with the existing
//! text extraction pipeline.
//!
//! # Features
//!
//! - **Auto-detect scanned pages**: Automatically identify pages that need OCR
//! - **Unified output**: OCR results match the format of native text extraction
//! - **Style detection**: Infer font sizes and heading styles from OCR geometry
//! - **Fast CPU inference**: Target < 1 second per A4 page on modern CPU
//!
//! # Architecture
//!
//! The OCR pipeline consists of:
//! 1. **Preprocessing**: Image resizing, normalization, tensor conversion
//! 2. **Detection**: DBNet++ model finds text regions (bounding boxes)
//! 3. **Recognition**: SVTR model reads text from cropped regions
//! 4. **Postprocessing**: Convert OCR results to TextSpan format
//!
//! # Example
//!
//! ```ignore
//! use pdf_oxide::{PdfDocument, ocr::OcrEngine};
//!
//! let mut doc = PdfDocument::open("scanned.pdf")?;
//! let engine = OcrEngine::new()?;
//!
//! // Check if page needs OCR
//! if ocr::needs_ocr(&doc, 0)? {
//!     let result = engine.ocr_page(&doc, 0)?;
//!     for span in result.spans {
//!         println!("{} at {:?}", span.text, span.bbox);
//!     }
//! }
//! ```

// Sub-modules
mod backend;
mod config;
mod detector;
mod engine;
mod error;
mod orientation;
mod postprocessor;
mod preprocessor;
mod reading_order;
mod recognizer;

// Re-exports
pub use config::{DetResizeStrategy, OcrConfig, OcrConfigBuilder};
pub use detector::TextDetector;
pub use engine::{ImageOcr, OcrEngine, OcrOutput, OcrSpan};
pub use error::OcrError;
pub use postprocessor::DetectedBox;
pub use preprocessor::{crop_text_region, preprocess_for_detection, preprocess_for_recognition};
pub use recognizer::{RecognitionResult, TextRecognizer};

// High-level OCR functions and types exported at module level:
// PageType, detect_page_type, needs_ocr, ocr_page, ocr_page_spans, extract_text_with_ocr

use crate::extractors::ImageData;
use crate::geometry::Rect;
use crate::layout::text_block::TextSpan;
use crate::text::rtl_detector::{is_rtl_dominant, run_order, RunOrder};
use crate::{PdfDocument, Result};
use reading_order::{arrange, join_lines, TextBox};
use std::collections::HashMap;

/// Check if a PDF page needs OCR (is a scanned page).
///
/// A page is considered "scanned" if:
/// 1. It has no native text (or very little)
/// 2. It contains images (typically a full-page scan)
///
/// # Arguments
///
/// * `doc` - The PDF document
/// * `page` - Page number (0-indexed)
///
/// # Returns
///
/// `true` if the page likely needs OCR, `false` otherwise.
///
/// # Example
///
/// ```ignore
/// use pdf_oxide::{PdfDocument, ocr};
///
/// let mut doc = PdfDocument::open("document.pdf")?;
/// if ocr::needs_ocr(&doc, 0)? {
///     println!("Page 0 is scanned, needs OCR");
/// }
/// ```
/// Result of scanned page detection with granular classification.
#[derive(Debug, Clone, PartialEq)]
pub enum PageType {
    /// Page has native text — no OCR needed.
    NativeText,
    /// Page is fully scanned (large image, no/minimal text) — OCR the whole page.
    ScannedPage,
    /// Page has some native text but also large images that may contain text.
    /// Hybrid merge should be used: native text + OCR for image regions.
    HybridPage,
}

/// Detect the type of a PDF page for OCR purposes.
///
/// Since an earlier report this delegates to the unified v0.3.51 classifier
/// [`PdfDocument::classify_page`] (render-mode-3, union
/// CTM-transformed image coverage, the enriched T0.5 garbled gate,
/// structure-tree + producer priors) and maps its [`PageKind`] to a
/// [`PageType`]: `TextLayer`/`Empty` → `NativeText`, `Scanned` →
/// `ScannedPage`, `ImageText`/`Mixed` → `HybridPage`. This keeps
/// `detect_page_type` / `needs_ocr` / `extract_text_with_ocr` and the
/// `AutoExtractor` making the *same* per-page decision (the headline
/// Win); the old bespoke text-length / largest-image / U+FFFD
/// heuristics were replaced — the `PageType` contract is unchanged.
///
/// # Arguments
///
/// * `doc` - The PDF document
/// * `page` - Page number (0-indexed)
///
/// # Returns
///
/// The detected [`PageType`].
pub fn detect_page_type(doc: &PdfDocument, page: usize) -> Result<PageType> {
    // Route OCR detection through the unified v0.3.51 classifier
    // (`PdfDocument::classify_page`) instead of a separate heuristic, so
    // `detect_page_type` / `needs_ocr` / `extract_text_with_ocr` and the
    // new `AutoExtractor`/`extract_page_auto` make the *same* per-page
    // decision (the headline an earlier report win — no divergent reading order /
    // sparse-text-over-scan misfire). The classifier is signal-richer
    // (render-mode-3, union transformed-image coverage, enriched T0.5
    // garbled gate) than the old text-len/largest-image heuristic, so
    // results are equal-or-better; the `PageType` contract is unchanged.
    // (No recursion: `classify_page` uses `extract_spans`, never
    // `extract_text`.)
    use crate::extractors::auto::PageKind;
    let cls = doc.classify_page(page)?;
    Ok(match cls.kind {
        // Usable native text (incl. a good invisible OCR sidecar) or a
        // blank page → no OCR needed.
        PageKind::TextLayer | PageKind::Empty => PageType::NativeText,
        // Image-dominated / garbled-or-no usable text → OCR the page.
        PageKind::Scanned => PageType::ScannedPage,
        // Real native text *and* image regions that may carry text →
        // hybrid merge (native + region OCR).
        PageKind::ImageText | PageKind::Mixed => PageType::HybridPage,
    })
}

/// Check if a PDF page needs OCR (is a scanned page).
///
/// This is a simplified wrapper around [`detect_page_type`] that returns
/// `true` for both `ScannedPage` and `HybridPage` types.
pub fn needs_ocr(doc: &PdfDocument, page: usize) -> Result<bool> {
    let page_type = detect_page_type(doc, page)?;
    Ok(matches!(page_type, PageType::ScannedPage | PageType::HybridPage))
}

/// OCR text extraction options.
#[derive(Debug, Clone)]
pub struct OcrExtractOptions {
    /// Never read: the [`OcrEngine`] runs with the configuration it was
    /// built with ([`OcrEngine::new`]), which is where detection and
    /// recognition settings take effect.
    #[deprecated(
        since = "0.3.80",
        note = "never read; pass the configuration to OcrEngine::new. Removed in 0.4.0"
    )]
    pub config: OcrConfig,
    /// Image samples per point, for an image whose placement on the page is
    /// unknown (image DPI / 72.0).
    ///
    /// An image drawn on a page is placed by its matrix and the scan's
    /// resolution does not enter. This value is read only for an image
    /// without a known placement; `0.0`, the default, means none was given,
    /// and such an image is then an error rather than a guess at the
    /// resolution. [`OcrExtractOptions::with_dpi`] sets it.
    pub scale: f32,
    /// Whether to fall back to native text if OCR fails. Read by the text
    /// functions ([`extract_text_with_ocr`], [`ocr_page`]); the functions
    /// that return spans or Markdown report a failed recognition of a
    /// scanned page as an error whatever it says.
    pub fallback_to_native: bool,
}

impl Default for OcrExtractOptions {
    #[allow(deprecated)]
    fn default() -> Self {
        Self {
            config: OcrConfig::default(),
            scale: 0.0,
            fallback_to_native: true,
        }
    }
}

impl OcrExtractOptions {
    /// Create options with a custom DPI.
    pub fn with_dpi(dpi: f32) -> Self {
        Self {
            scale: dpi / 72.0,
            ..Default::default()
        }
    }
}

// ───────────────────────── page-level recognition ─────────────────────────

/// The work one page may cost. A page holds a handful of scans or figures;
/// an image per glyph, an image of a size no recogniser could take, or a
/// page that asks for readings without end is hostile.
#[derive(Debug, Clone, Copy)]
struct Limits {
    /// Most images of one page that are decoded and recognised, the first
    /// that the page paints; the rest are skipped, and the log says so.
    images: usize,
    /// Largest image, in samples, that is decoded and handed to a
    /// recogniser. A larger one is not decompressed.
    image_samples: u64,
    /// Most samples, summed over the images, that are decoded.
    decoded_samples: u64,
    /// Most samples, summed over every reading, that are handed to a
    /// recogniser, with the copies made to turn or straighten an image.
    reading_samples: u64,
    /// Most recognised boxes kept from one image: the most confident.
    boxes: usize,
}

const LIMITS: Limits = Limits {
    images: 64,
    image_samples: 1 << 28,
    decoded_samples: 1 << 29,
    reading_samples: 1 << 30,
    boxes: 20_000,
};

/// One image of a page, recognised.
pub(crate) struct Recognised {
    width: u32,
    height: u32,
    matrix: [f32; 6],
    /// The image's extent on the page (§8.9.4), when it is known.
    placement: Option<Rect>,
    output: OcrOutput,
}

/// The recognised text of every image of a page.
pub(crate) struct PageRecognition {
    images: Vec<Recognised>,
    /// Images the page draws that were not recognised (over the limits, or
    /// not decodable).
    skipped: usize,
}

/// The text of one placed image.
pub(crate) struct Figure {
    /// Where the image sits on the page.
    pub bbox: Rect,
    /// Its recognised lines, in page space, in reading order.
    pub spans: Vec<TextSpan>,
}

impl Recognised {
    /// The spans in page space, `None` when neither the image's placement
    /// nor an explicit scale says where they go.
    fn page_spans(&self, options: &OcrExtractOptions) -> Option<Vec<TextSpan>> {
        if self.placement.is_some() {
            return Some(
                self.output
                    .to_page_spans(self.width, self.height, self.matrix),
            );
        }
        (options.scale.is_finite() && options.scale > 0.0)
            .then(|| self.output.to_text_spans(options.scale))
    }
}

/// A cheap hash of an image's samples, to find the images that may be the
/// same one. It is not collision resistant (it has fixed keys, and a page
/// can be written to collide in it), so a match is only a candidate: the
/// samples themselves are compared before a reading is reused.
fn fingerprint(data: &ImageData) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    match data {
        ImageData::Jpeg(bytes) => bytes.hash(&mut hasher),
        ImageData::Raw { pixels, .. } => pixels.hash(&mut hasher),
    }
    hasher.finish()
}

/// Keep the `max` most confident of `spans`, in their order. Ties go to the
/// earlier span; a confidence that is not a number counts as none.
fn keep_most_confident(spans: &mut Vec<OcrSpan>, max: usize) {
    if spans.len() <= max {
        return;
    }
    let confidence = |s: &OcrSpan| {
        if s.confidence.is_nan() {
            0.0
        } else {
            s.confidence
        }
    };
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by(|&a, &b| {
        crate::utils::safe_float_cmp(confidence(&spans[b]), confidence(&spans[a]))
            .then_with(|| a.cmp(&b))
    });
    let mut keep = vec![false; spans.len()];
    for &i in &order[..max] {
        keep[i] = true;
    }
    let mut index = 0;
    spans.retain(|_| {
        index += 1;
        keep[index - 1]
    });
}

impl PageRecognition {
    /// Recognise every image the page draws.
    ///
    /// Scans are often stored in strips, and a page can hold several
    /// figures with text, so no single image stands for the page. One
    /// image drawn several times is recognised once. The work is bounded
    /// by [`Limits`]: an image beyond the count, over the size, or past the
    /// page's total is not even decoded, the readings of all the images
    /// together are held to a budget, and the most confident boxes of an
    /// image are kept. An image that cannot be decoded is skipped and
    /// counted; it is an error only when no image could be recognised.
    pub(crate) fn run(doc: &PdfDocument, page: usize, engine: &dyn ImageOcr) -> Result<Self> {
        Self::run_within(doc, page, engine, &LIMITS, fingerprint)
    }

    /// [`Self::run`] with its limits and the hash that finds repeated images
    /// given (a test makes them small, or makes the hash collide).
    fn run_within(
        doc: &PdfDocument,
        page: usize,
        engine: &dyn ImageOcr,
        limits: &Limits,
        hash: fn(&ImageData) -> u64,
    ) -> Result<Self> {
        let (mut images, refused) = doc.extract_images_within(
            page,
            limits.images,
            limits.image_samples,
            limits.decoded_samples,
        )?;
        let mut skipped = refused;
        // The extraction holds to the count; the loop below does not rely on it.
        if images.len() > limits.images {
            skipped += images.len() - limits.images;
            images.truncate(limits.images);
        }
        if refused > 0 {
            log::warn!(
                "OCR: {refused} image(s) of page {page} are beyond the limits (at most {} images, \
                 {} samples each, {} in all) and are not read",
                limits.images,
                limits.image_samples,
                limits.decoded_samples
            );
        }

        // The images already read, by size and hash; a hash match is only
        // a candidate, and is confirmed against the samples.
        let mut done: HashMap<(u32, u32, u64), Vec<(usize, usize)>> = HashMap::new();
        let mut recognised: Vec<Recognised> = Vec::new();
        let mut first_error: Option<crate::error::Error> = None;
        let mut budget = orientation::Budget::new(limits.reading_samples);
        for (i, image) in images.iter().enumerate() {
            let samples = u64::from(image.width()) * u64::from(image.height());
            if samples == 0 {
                continue;
            }
            if samples > limits.image_samples {
                log::warn!(
                    "OCR: an image of {}x{} samples on page {page} is over the size limit and is skipped",
                    image.width(),
                    image.height()
                );
                skipped += 1;
                continue;
            }
            let key = (image.width(), image.height(), hash(image.data()));
            let same = done.get(&key).and_then(|candidates| {
                candidates
                    .iter()
                    .find(|(j, _)| images[*j].data() == image.data())
                    .map(|&(_, k)| k)
            });
            let output = match same {
                Some(k) => recognised[k].output.clone(),
                None => {
                    if !budget.affords(samples) {
                        log::warn!(
                            "OCR: the readings of page {page} have used their budget; an image of \
                             {}x{} samples is not read",
                            image.width(),
                            image.height()
                        );
                        skipped += 1;
                        continue;
                    }
                    let read = image.to_dynamic_image().and_then(|pixels| {
                        // Text turned a quarter or tilted a few degrees is read
                        // upright; the boxes come back in this image's samples.
                        orientation::recognise_upright(engine, &pixels, &mut budget)
                            .map_err(|e| crate::error::Error::Image(format!("OCR failed: {e}")))
                    });
                    match read {
                        Ok(mut output) => {
                            if output.spans.len() > limits.boxes {
                                log::warn!(
                                    "OCR: {} boxes recognised in one image; the {} most confident are kept",
                                    output.spans.len(),
                                    limits.boxes
                                );
                                keep_most_confident(&mut output.spans, limits.boxes);
                            }
                            done.entry(key).or_default().push((i, recognised.len()));
                            output
                        },
                        Err(e) => {
                            log::warn!("OCR: an image on page {page} was not recognised: {e}");
                            skipped += 1;
                            first_error.get_or_insert(e);
                            continue;
                        },
                    }
                },
            };
            recognised.push(Recognised {
                width: image.width(),
                height: image.height(),
                matrix: image.matrix(),
                placement: image.bbox().copied(),
                output,
            });
        }
        if recognised.is_empty() {
            if let Some(e) = first_error {
                return Err(e);
            }
            if skipped > 0 {
                return Err(crate::error::Error::Image(format!(
                    "page {page}: every image is over the OCR limits"
                )));
            }
        }
        Ok(Self {
            images: recognised,
            skipped,
        })
    }

    /// Whether the page draws no image at all.
    pub(crate) fn is_empty(&self) -> bool {
        self.images.is_empty() && self.skipped == 0
    }

    /// The mean confidence of all the recognised text, weighted by
    /// characters; `None` when no image was recognised.
    pub(crate) fn confidence(&self) -> Option<f32> {
        if self.images.is_empty() {
            return None;
        }
        let (weighted, chars) = self.images.iter().fold((0.0f64, 0usize), |(w, n), image| {
            image.output.spans.iter().fold((w, n), |(w, n), s| {
                let c = s.text.chars().count();
                (w + f64::from(s.confidence) * c as f64, n + c)
            })
        });
        Some(if chars == 0 {
            0.0
        } else {
            (weighted / chars as f64) as f32
        })
    }

    /// The recognised lines of all images in page space, in the reading
    /// order of the page as a whole. An error for an image whose placement
    /// is unknown when `options.scale` gives none.
    pub(crate) fn spans(&self, options: &OcrExtractOptions) -> Result<Vec<TextSpan>> {
        let mut all = Vec::new();
        for image in &self.images {
            all.extend(image.page_spans(options).ok_or_else(unplaced)?);
        }
        Ok(page_order(all).0)
    }

    /// The text of the page: the lines of all placed images in the
    /// reading order of the page as a whole, then the text of any image
    /// whose placement is unknown, in the order the page draws them.
    pub(crate) fn text(&self, options: &OcrExtractOptions) -> String {
        let mut placed = Vec::new();
        let mut loose = Vec::new();
        for image in &self.images {
            match image.page_spans(options) {
                Some(spans) => placed.extend(spans),
                None => loose.push(image.output.text_in_reading_order()),
            }
        }
        let mut parts = Vec::new();
        let (_, text) = page_order(placed);
        if !text.is_empty() {
            parts.push(text);
        }
        parts.extend(loose.into_iter().filter(|t| !t.is_empty()));
        parts.join("\n\n")
    }

    /// The placed images with text, one [`Figure`] each. An image whose
    /// placement is unknown cannot have its text put on the page and is
    /// left out, and the log says so; it does not take the figures that are
    /// placed down with it.
    pub(crate) fn figures(&self, options: &OcrExtractOptions) -> Vec<Figure> {
        let mut figures = Vec::new();
        for image in &self.images {
            let Some(bbox) = image.placement else {
                if image.output.spans.iter().any(|s| !s.text.trim().is_empty()) {
                    log::warn!(
                        "OCR: an image of {}x{} samples with text has no known placement on \
                         the page; its text is left out of the figures",
                        image.width,
                        image.height
                    );
                }
                continue;
            };
            let Some(spans) = image.page_spans(options) else {
                continue;
            };
            if spans.is_empty() {
                continue;
            }
            figures.push(Figure { bbox, spans });
        }
        figures
    }
}

fn unplaced() -> crate::error::Error {
    crate::error::Error::Image(
        "an image's placement on the page is unknown; set OcrExtractOptions::scale \
         (image DPI / 72) to place its text"
            .to_string(),
    )
}

/// Boxes of page-space spans for ordering: y grows down in the ordering,
/// up on the page.
fn span_boxes(spans: &[TextSpan]) -> Vec<TextBox> {
    spans
        .iter()
        .map(|s| TextBox {
            left: s.bbox.x,
            top: -(s.bbox.y + s.bbox.height),
            right: s.bbox.x + s.bbox.width,
            bottom: -s.bbox.y,
            rtl: run_order([s.text.as_str()]) == RunOrder::RightToLeft,
        })
        .collect()
}

/// `spans` in reading order with their `sequence` renumbered, and the text
/// they read as (see [`reading_order`]).
fn page_order(spans: Vec<TextSpan>) -> (Vec<TextSpan>, String) {
    let rtl_page = is_rtl_dominant(spans.iter().map(|s| s.text.as_str()));
    let lines = arrange(&span_boxes(&spans), rtl_page);
    let text = join_lines(&lines, |i| spans[i].text.as_str());
    let mut slots: Vec<Option<TextSpan>> = spans.into_iter().map(Some).collect();
    let mut ordered = Vec::with_capacity(slots.len());
    for line in &lines {
        for &i in &line.members {
            if let Some(mut span) = slots[i].take() {
                span.sequence = ordered.len();
                ordered.push(span);
            }
        }
    }
    (ordered, text)
}

/// The text of `spans` in reading order, as lines.
pub(crate) fn spans_text(spans: &[TextSpan]) -> String {
    page_order(spans.to_vec()).1
}

fn normalised(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// A recognised box is already on the page as native text when native
/// text covers at least this fraction of it and says the same thing.
const DUPLICATE_COVERAGE: f32 = 0.5;
/// Native spans examined per recognised box; a hostile page cannot make
/// the comparison quadratic. A box not settled within it is kept.
const MAX_NATIVE_PER_BOX: usize = 2048;

/// The recognised spans that the page's own text does not already carry.
///
/// A span is a duplicate when native text lies over at least half of its
/// box **and** reads the same: an invisible text layer laid over the scan
/// it was made from. The same words elsewhere on the page do not make it
/// one: a caption "Figure 3" inside an image is content that body text
/// mentioning "Figure 3" does not hold, and a date stamp is not dropped
/// for a date in a paragraph. Where the image is drawn decides, not a
/// substring match of text.
pub(crate) fn spans_not_in_native(candidates: Vec<TextSpan>, native: &[TextSpan]) -> Vec<TextSpan> {
    let mut by_bottom: Vec<&TextSpan> = native
        .iter()
        .filter(|s| {
            !s.text.trim().is_empty()
                && [s.bbox.x, s.bbox.y, s.bbox.width, s.bbox.height]
                    .iter()
                    .all(|v| v.is_finite())
        })
        .collect();
    by_bottom.sort_by(|a, b| crate::utils::safe_float_cmp(a.bbox.y, b.bbox.y));
    let tallest = by_bottom
        .iter()
        .map(|s| s.bbox.height.abs())
        .fold(0.0f32, f32::max);

    candidates
        .into_iter()
        .filter(|c| {
            let area = c.bbox.width * c.bbox.height;
            if !(area.is_finite() && area > 0.0) {
                return true;
            }
            let low = c.bbox.y - tallest;
            let first = by_bottom.partition_point(|s| s.bbox.y < low);
            let mut covered = 0.0f32;
            let mut overlapping: Vec<&TextSpan> = Vec::new();
            for s in by_bottom[first..].iter().take(MAX_NATIVE_PER_BOX) {
                if s.bbox.y > c.bbox.y + c.bbox.height {
                    break;
                }
                let w =
                    (c.bbox.x + c.bbox.width).min(s.bbox.x + s.bbox.width) - c.bbox.x.max(s.bbox.x);
                let h = (c.bbox.y + c.bbox.height).min(s.bbox.y + s.bbox.height)
                    - c.bbox.y.max(s.bbox.y);
                if w > 0.0 && h > 0.0 {
                    covered += w * h;
                    overlapping.push(s);
                }
            }
            if covered / area < DUPLICATE_COVERAGE {
                return true;
            }
            overlapping.sort_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x));
            let there = normalised(
                &overlapping
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" "),
            );
            let here = normalised(&c.text);
            !(there.contains(&here) || here.contains(&there))
        })
        .collect()
}

/// The marked-content identifier of the native line immediately above a
/// figure. A tagged page is assembled in marked-content order, so a span
/// with none would land after the whole page; borrowing the one above the
/// figure puts the recognised text right after it. On an untagged page,
/// which is assembled by position, it is `None` and harmless.
fn anchor_mcid(native: &[TextSpan], figure: &Rect) -> Option<u32> {
    let centre = figure.y + figure.height * 0.5;
    native
        .iter()
        .filter(|s| !s.text.trim().is_empty() && s.bbox.y > centre)
        .min_by(|a, b| crate::utils::safe_float_cmp(a.bbox.y, b.bbox.y))
        .and_then(|s| s.mcid)
}

/// The figures of a hybrid page with the spans the native text does not
/// already carry, anchored for marked-content assembly; figures left with
/// no span are dropped.
pub(crate) fn new_figures(figures: Vec<Figure>, native: &[TextSpan]) -> Vec<Figure> {
    figures
        .into_iter()
        .filter_map(|figure| {
            let mut spans = spans_not_in_native(figure.spans, native);
            if spans.is_empty() {
                return None;
            }
            let anchor = anchor_mcid(native, &figure.bbox);
            for span in &mut spans {
                span.mcid = anchor;
            }
            Some(Figure {
                bbox: figure.bbox,
                spans,
            })
        })
        .collect()
}

/// The spans a hybrid page's native text lacks: the text of its images,
/// less what the native layer carries; empty when there is none.
pub(crate) fn hybrid_extra_spans(
    doc: &PdfDocument,
    page: usize,
    engine: &dyn ImageOcr,
    options: &OcrExtractOptions,
) -> Result<Vec<TextSpan>> {
    let recognition = PageRecognition::run(doc, page, engine)?;
    let native = doc.extract_visible_spans(page)?;
    let figures = new_figures(recognition.figures(options), &native);
    Ok(figures.into_iter().flat_map(|f| f.spans).collect())
}

/// The text of a page that has native `native` text and the recognised
/// `extra` spans of its images: the page's own reading order with the extra
/// lines put where they are drawn.
///
/// When the page cannot be assembled with the extra spans, or comes out
/// empty, the recovered text is not lost: it follows the native text, and
/// the log says why. `native` itself stands only when there are no extra
/// spans.
pub(crate) fn text_with_extra_spans(
    doc: &PdfDocument,
    page: usize,
    native: &str,
    extra: Vec<TextSpan>,
) -> String {
    if extra.is_empty() {
        return native.to_string();
    }
    let conversion = crate::converters::ConversionOptions {
        extract_tables: true,
        ..Default::default()
    };
    match doc.extract_text_with_extra_spans(page, extra.clone(), &conversion) {
        Ok(text) if !text.trim().is_empty() => text,
        outcome => {
            match outcome {
                Ok(_) => log::warn!(
                    "OCR: page {page} assembled to no text with the recognised lines; \
                     they follow the native text"
                ),
                Err(e) => log::warn!(
                    "OCR: page {page} could not be assembled with the recognised lines ({e}); \
                     they follow the native text"
                ),
            }
            let recovered = spans_text(&extra);
            if native.trim().is_empty() {
                recovered
            } else {
                format!("{}\n{recovered}", native.trim_end())
            }
        },
    }
}

/// OCR a single page of a PDF document.
///
/// This function:
/// 1. Recognises the text of every image the page draws (a scan stored in
///    strips, several figures)
/// 2. Places each recognised line on the page through its image's matrix
/// 3. Returns the text in the reading order of the page, one line of text
///    per detected line
///
/// # Arguments
///
/// * `doc` - The PDF document
/// * `page` - Page number (0-indexed)
/// * `engine` - The OCR engine to use
/// * `options` - OCR extraction options
///
/// # Returns
///
/// The recognized text from the page.
///
/// # Example
///
/// ```ignore
/// use pdf_oxide::{PdfDocument, ocr::{self, OcrEngine, OcrConfig}};
///
/// let mut doc = PdfDocument::open("scanned.pdf")?;
/// let engine = OcrEngine::new("det.onnx", "rec.onnx", "dict.txt", OcrConfig::default())?;
///
/// let text = ocr::ocr_page(&doc, 0, &engine, OcrExtractOptions::default())?;
/// println!("OCR text: {}", text);
/// ```
pub fn ocr_page(
    doc: &PdfDocument,
    page: usize,
    engine: &dyn ImageOcr,
    options: &OcrExtractOptions,
) -> Result<String> {
    ocr_page_with_confidence(doc, page, engine, options).map(|(text, _)| text)
}

/// [`ocr_page`], with the character-weighted mean confidence of the OCR'd
/// text ([`OcrOutput::char_weighted_confidence`]); `None` when no OCR ran
/// (the page has no image, and the text is the native text or nothing).
pub fn ocr_page_with_confidence(
    doc: &PdfDocument,
    page: usize,
    engine: &dyn ImageOcr,
    options: &OcrExtractOptions,
) -> Result<(String, Option<f32>)> {
    let recognition = PageRecognition::run(doc, page, engine)?;

    if recognition.is_empty() {
        if options.fallback_to_native {
            return doc.extract_text(page).map(|t| (t, None));
        }
        return Ok((String::new(), None));
    }

    Ok((recognition.text(options), recognition.confidence()))
}

/// OCR a page and return TextSpans for layout integration.
///
/// This function is similar to `ocr_page` but returns structured TextSpans
/// that can be used with the existing layout analysis pipeline. Every image
/// of the page is recognised and each span is placed on the page through its
/// image's matrix (ISO 32000-1:2008 8.9.4), whatever the scan's resolution.
///
/// # Arguments
///
/// * `doc` - The PDF document
/// * `page` - Page number (0-indexed)
/// * `engine` - The OCR engine to use
/// * `options` - OCR extraction options
///
/// # Returns
///
/// Vector of TextSpans from the OCR result, in reading order. An image
/// whose placement is unknown is an error unless `options.scale` is set.
pub fn ocr_page_spans(
    doc: &PdfDocument,
    page: usize,
    engine: &dyn ImageOcr,
    options: &OcrExtractOptions,
) -> Result<Vec<TextSpan>> {
    PageRecognition::run(doc, page, engine)?.spans(options)
}

/// Extract text from a page, automatically using OCR if needed.
///
/// This is the main entry point for text extraction that handles both
/// native PDF text and scanned pages transparently.
///
/// # Arguments
///
/// * `doc` - The PDF document
/// * `page` - Page number (0-indexed)
/// * `engine` - The OCR engine to use (optional, only needed for scanned pages)
/// * `options` - OCR extraction options
///
/// # Returns
///
/// The extracted text, either from native PDF text or OCR.
///
/// # Example
///
/// ```ignore
/// use pdf_oxide::{PdfDocument, ocr::{self, OcrEngine, OcrConfig, OcrExtractOptions}};
///
/// let mut doc = PdfDocument::open("mixed.pdf")?;
/// let engine = OcrEngine::new("det.onnx", "rec.onnx", "dict.txt", OcrConfig::default())?;
///
/// // Automatically uses native text or OCR as needed
/// let text = ocr::extract_text_with_ocr(&doc, 0, Some(&engine), OcrExtractOptions::default())?;
/// ```
pub fn extract_text_with_ocr(
    doc: &PdfDocument,
    page: usize,
    engine: Option<&OcrEngine>,
    options: OcrExtractOptions,
) -> Result<String> {
    extract_text_with_recogniser(doc, page, engine.map(|e| e as &dyn ImageOcr), options)
}

/// [`extract_text_with_ocr`] for any recogniser.
pub fn extract_text_with_recogniser(
    doc: &PdfDocument,
    page: usize,
    engine: Option<&dyn ImageOcr>,
    options: OcrExtractOptions,
) -> Result<String> {
    let page_type = detect_page_type(doc, page)?;

    match page_type {
        PageType::NativeText => {
            // Native text is sufficient
            doc.extract_text(page)
        },
        PageType::ScannedPage => {
            // Full OCR needed
            if let Some(ocr_engine) = engine {
                match ocr_page(doc, page, ocr_engine, &options) {
                    Ok(ocr_text) => Ok(ocr_text),
                    Err(e) => {
                        log::warn!("OCR failed for scanned page {}: {}", page, e);
                        if options.fallback_to_native {
                            doc.extract_text(page)
                        } else {
                            Err(e)
                        }
                    },
                }
            } else {
                // No OCR engine, return whatever native text exists
                doc.extract_text(page)
            }
        },
        PageType::HybridPage => {
            // Real native text layer AND images that may carry their own
            // text (screenshot/figure/caption). The two sources are
            // disjoint, so the result is their UNION: the native text, and
            // the image text the native layer does not already carry,
            // placed where its image is drawn.
            let native_text = doc.extract_text(page).unwrap_or_default();

            if let Some(ocr_engine) = engine {
                match hybrid_extra_spans(doc, page, ocr_engine, &options) {
                    Ok(extra) => Ok(text_with_extra_spans(doc, page, &native_text, extra)),
                    Err(e) => {
                        log::warn!("OCR failed for hybrid page {}: {}, using native text", page, e);
                        Ok(native_text)
                    },
                }
            } else {
                Ok(native_text)
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ocr_module_compiles() {
        let _ = OcrConfig::default();
    }

    /// No resolution is assumed: the options carry none until the caller
    /// gives one.
    #[test]
    fn test_ocr_extract_options_default() {
        let options = OcrExtractOptions::default();
        assert_eq!(options.scale, 0.0);
        assert!(options.fallback_to_native);
    }

    #[test]
    fn test_ocr_extract_options_with_dpi() {
        let options = OcrExtractOptions::with_dpi(200.0);
        assert!((options.scale - 200.0 / 72.0).abs() < 0.01);
    }

    #[test]
    fn test_page_type_enum() {
        assert_eq!(PageType::NativeText, PageType::NativeText);
        assert_ne!(PageType::NativeText, PageType::ScannedPage);
        assert_ne!(PageType::ScannedPage, PageType::HybridPage);
    }

    fn span(text: &str, x: f32, y: f32, w: f32, h: f32) -> TextSpan {
        TextSpan {
            text: text.to_string(),
            bbox: Rect::new(x, y, w, h),
            font_size: h * 0.75,
            ..Default::default()
        }
    }

    fn recognised_line(text: &str, left: f32, top: f32, right: f32, bottom: f32) -> OcrSpan {
        OcrSpan {
            text: text.to_string(),
            polygon: [[left, top], [right, top], [right, bottom], [left, bottom]],
            confidence: 0.9,
            char_confidences: vec![],
        }
    }

    /// An invisible text layer over the scan it was made from is not
    /// said twice: native text over the box that reads the same.
    #[test]
    fn test_recognised_text_over_native_text_that_reads_the_same_is_a_duplicate() {
        let native = vec![span("Hello   World", 100.0, 500.0, 120.0, 12.0)];
        let found = vec![span("hello world", 102.0, 499.0, 118.0, 14.0)];
        assert!(spans_not_in_native(found, &native).is_empty());
    }

    /// "Figure 3" inside an image is content even when the body text says
    /// "Figure 3": the words elsewhere do not make it a duplicate.
    #[test]
    fn test_the_same_words_elsewhere_on_the_page_do_not_drop_image_text() {
        let native = vec![span(
            "see Figure 3 for the details",
            72.0,
            700.0,
            250.0,
            12.0,
        )];
        let found = vec![span("Figure 3", 100.0, 300.0, 60.0, 14.0)];
        let kept = spans_not_in_native(found, &native);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].text, "Figure 3");
    }

    /// Native text over the box that reads something else leaves the
    /// image text: a label on a chart is not the chart's own text.
    #[test]
    fn test_native_text_over_image_text_that_reads_differently_leaves_it() {
        let native = vec![span("Draft", 100.0, 300.0, 60.0, 14.0)];
        let found = vec![span("Revenue", 100.0, 300.0, 60.0, 14.0)];
        assert_eq!(spans_not_in_native(found, &native).len(), 1);
    }

    #[test]
    fn test_degenerate_native_spans_do_not_stop_the_comparison() {
        let mut broken = span("Total", 100.0, 300.0, 60.0, 14.0);
        broken.bbox.y = f32::NAN;
        let native = vec![broken, span("elsewhere", 10.0, 10.0, 50.0, 10.0)];
        let found = vec![span("Total", 100.0, 300.0, 60.0, 14.0)];
        assert_eq!(spans_not_in_native(found, &native).len(), 1);
    }

    #[test]
    fn test_page_order_numbers_the_spans_in_reading_order() {
        // Page space: y grows up, so the span with the larger y is first.
        let spans = vec![
            span("lower", 72.0, 100.0, 100.0, 12.0),
            span("upper right", 300.0, 400.0, 100.0, 12.0),
            span("upper left", 72.0, 401.0, 100.0, 12.0),
        ];
        let (ordered, text) = page_order(spans);
        assert_eq!(
            ordered
                .iter()
                .map(|s| (s.sequence, s.text.as_str()))
                .collect::<Vec<_>>(),
            vec![(0, "upper left"), (1, "upper right"), (2, "lower")]
        );
        assert_eq!(text, "upper left upper right\nlower");
    }

    fn unplaced_image() -> Recognised {
        Recognised {
            width: 1000,
            height: 500,
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            placement: None,
            output: OcrOutput {
                spans: vec![recognised_line("hello", 100.0, 50.0, 300.0, 100.0)],
                total_confidence: 0.9,
            },
        }
    }

    /// Without a placement the resolution is not guessed: the default
    /// options place nothing, and an explicit scale places by exactly it.
    #[test]
    fn test_an_unplaced_image_is_not_placed_at_an_assumed_resolution() {
        let image = unplaced_image();
        assert!(image.page_spans(&OcrExtractOptions::default()).is_none());

        for dpi in [150.0f32, 300.0, 600.0] {
            let spans = image
                .page_spans(&OcrExtractOptions::with_dpi(dpi))
                .expect("scaled");
            let scale = dpi / 72.0;
            assert!((spans[0].bbox.x - 100.0 / scale).abs() < 1e-3, "{dpi} dpi");
            assert!((spans[0].bbox.width - 200.0 / scale).abs() < 1e-3, "{dpi} dpi");
        }
    }

    #[test]
    fn test_an_unplaced_image_is_an_error_for_spans_and_loose_text_for_text() {
        let page = PageRecognition {
            images: vec![unplaced_image()],
            skipped: 0,
        };
        let options = OcrExtractOptions::default();
        assert!(page.spans(&options).is_err());
        assert!(page.figures(&options).is_empty(), "no placement, no figure");
        assert_eq!(page.text(&options), "hello", "the text is not lost");
        assert!(page.confidence().is_some());
    }

    fn placed_image() -> Recognised {
        Recognised {
            width: 1000,
            height: 500,
            matrix: [500.0, 0.0, 0.0, 250.0, 50.0, 100.0],
            placement: Some(Rect::new(50.0, 100.0, 500.0, 250.0)),
            output: OcrOutput {
                spans: vec![recognised_line("placed words", 100.0, 50.0, 300.0, 100.0)],
                total_confidence: 0.9,
            },
        }
    }

    /// One image without a placement does not take the figures of the
    /// images that have one down with it.
    #[test]
    fn test_an_unplaced_image_leaves_the_placed_figures_of_the_page() {
        let page = PageRecognition {
            images: vec![placed_image(), unplaced_image(), placed_image()],
            skipped: 0,
        };
        let figures = page.figures(&OcrExtractOptions::default());
        assert_eq!(figures.len(), 2);
        assert!(figures
            .iter()
            .all(|f| f.spans.iter().all(|s| s.text == "placed words")));
        // Given a scale the unplaced image still has no extent to anchor a figure.
        assert_eq!(page.figures(&OcrExtractOptions::with_dpi(144.0)).len(), 2);
    }

    fn recognised_with_confidence(texts_and_confidences: &[(&str, f32)]) -> Vec<OcrSpan> {
        texts_and_confidences
            .iter()
            .map(|(text, confidence)| OcrSpan {
                confidence: *confidence,
                ..recognised_line(text, 0.0, 0.0, 10.0, 10.0)
            })
            .collect()
    }

    /// Over the limit the boxes kept are the most confident, in their own
    /// order, not whichever the recogniser listed first.
    #[test]
    fn test_boxes_beyond_the_limit_keep_the_most_confident_in_order() {
        let mut spans = recognised_with_confidence(&[
            ("weak a", 0.30),
            ("sure b", 0.95),
            ("weak c", 0.35),
            ("sure d", 0.90),
            ("unknown e", f32::NAN),
            ("sure f", 0.99),
        ]);
        keep_most_confident(&mut spans, 3);
        let kept: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(kept, vec!["sure b", "sure d", "sure f"]);
        // Within the limit nothing is dropped.
        let mut few = recognised_with_confidence(&[("a", 0.1), ("b", 0.2)]);
        keep_most_confident(&mut few, 2);
        assert_eq!(few.len(), 2);
    }

    /// A page of grey images, `(width, height, grey)` each, painted one
    /// above the other.
    fn page_of_images(images: &[(u32, u32, u8)]) -> PdfDocument {
        let mut objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        ];
        let mut xobjects = String::new();
        let mut content = String::new();
        for (n, _) in images.iter().enumerate() {
            xobjects.push_str(&format!("/Im{n} {} 0 R ", 5 + n));
            content.push_str(&format!("q 50 0 0 50 10 {} cm /Im{n} Do Q\n", 10 + 60 * n));
        }
        objects.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /XObject << {xobjects}>> >> /Contents 4 0 R >>"
            )
            .into_bytes(),
        );
        let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
        stream.extend_from_slice(content.as_bytes());
        stream.extend_from_slice(b"\nendstream");
        objects.push(stream);
        for &(w, h, grey) in images {
            let mut obj = format!(
                "<< /Type /XObject /Subtype /Image /Width {w} /Height {h} \
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length {} >>\nstream\n",
                w * h
            )
            .into_bytes();
            obj.resize(obj.len() + (w * h) as usize, grey);
            obj.extend_from_slice(b"\nendstream");
            objects.push(obj);
        }
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (n, body) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", n + 1).as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
        );
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        PdfDocument::from_bytes(pdf).expect("open")
    }

    /// A page whose content stream is `content` and which has no resources.
    fn page_with_content(content: &[u8]) -> PdfDocument {
        let mut objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_vec(),
        ];
        let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
        stream.extend_from_slice(content);
        stream.extend_from_slice(b"\nendstream");
        objects.push(stream);
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (n, body) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", n + 1).as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        PdfDocument::from_bytes(pdf).expect("open")
    }

    /// A recogniser that finds nothing and remembers the size of each image
    /// it was handed.
    struct Looking(std::sync::Mutex<Vec<(u32, u32)>>);

    impl ImageOcr for Looking {
        fn ocr_image(&self, image: &image::DynamicImage) -> error::OcrResult<OcrOutput> {
            self.0.lock().unwrap().push((image.width(), image.height()));
            Ok(OcrOutput {
                spans: vec![],
                total_confidence: 0.0,
            })
        }
    }

    fn looking() -> Looking {
        Looking(std::sync::Mutex::new(Vec::new()))
    }

    const SMALL: Limits = Limits {
        images: 3,
        image_samples: 1000,
        decoded_samples: 600,
        reading_samples: u64::MAX,
        boxes: 10,
    };

    /// Past the limits an image is not decoded or read: not the one over
    /// the size, not those beyond the page's total, and the count of those
    /// refused is kept.
    #[test]
    fn test_images_beyond_the_page_limits_are_not_read() {
        let doc = page_of_images(&[(16, 16, 10), (400, 400, 40), (16, 16, 20), (16, 16, 30)]);
        let engine = looking();
        let page = PageRecognition::run_within(&doc, 0, &engine, &SMALL, fingerprint).expect("run");
        // 400 x 400 is over the size; of the three of 256 samples only two
        // fit in 600.
        assert_eq!(*engine.0.lock().unwrap(), vec![(16, 16), (16, 16)]);
        assert_eq!(page.skipped, 2);
        assert_eq!(page.images.len(), 2);
    }

    /// The readings of all the images of a page share one budget.
    #[test]
    fn test_the_readings_of_a_page_share_one_budget() {
        let doc = page_of_images(&[(16, 16, 10), (16, 16, 20), (16, 16, 30)]);
        let engine = looking();
        let limits = Limits {
            decoded_samples: u64::MAX,
            reading_samples: 600,
            ..SMALL
        };
        let page =
            PageRecognition::run_within(&doc, 0, &engine, &limits, fingerprint).expect("run");
        assert_eq!(engine.0.lock().unwrap().len(), 2, "the third has no budget left");
        assert_eq!(page.skipped, 1);
    }

    /// Images drawn inline in the content stream count against the page's
    /// limits like any other: a page of thousands of distinct small ones
    /// does not reach the recogniser thousands of times.
    #[test]
    fn test_inline_images_beyond_the_count_are_not_read() {
        let mut content = Vec::new();
        for n in 0..6u8 {
            content.extend_from_slice(
                format!(
                    "q 50 0 0 50 10 {} cm\nBI /W 8 /H 8 /CS /G /BPC 8 ID ",
                    10 + 60 * u32::from(n)
                )
                .as_bytes(),
            );
            content.extend(std::iter::repeat_n(0x80 + n, 64));
            content.extend_from_slice(b"\nEI Q\n");
        }
        let doc = page_with_content(&content);
        let engine = looking();
        let limits = Limits {
            decoded_samples: u64::MAX,
            ..SMALL
        };
        let page =
            PageRecognition::run_within(&doc, 0, &engine, &limits, fingerprint).expect("run");
        assert_eq!(engine.0.lock().unwrap().len(), 3, "the count limit is 3");
        assert_eq!(page.skipped, 3);
    }

    /// With nothing recovered the page's native text is the text; with
    /// lines recovered and an assembly that cannot place them, they
    /// follow the native text, never dropped.
    #[test]
    fn test_text_with_extra_spans_never_loses_the_recovered_lines() {
        let doc = page_of_images(&[(16, 16, 10)]);
        assert_eq!(text_with_extra_spans(&doc, 0, "native text", Vec::new()), "native text");
        let extra = vec![span("recovered line", 100.0, 300.0, 120.0, 12.0)];
        let text = text_with_extra_spans(&doc, 0, "native text", extra);
        assert!(text.contains("recovered line"), "{text:?}");
    }

    fn collide(_: &ImageData) -> u64 {
        0
    }

    /// The hash only finds candidates: images that collide in it but differ
    /// are each read, and one that is really repeated is read once.
    #[test]
    fn test_images_that_collide_in_the_hash_are_compared_before_a_reading_is_reused() {
        let doc = page_of_images(&[(16, 16, 10), (16, 16, 20), (16, 16, 10)]);
        let engine = looking();
        let limits = Limits {
            decoded_samples: u64::MAX,
            ..SMALL
        };
        let page = PageRecognition::run_within(&doc, 0, &engine, &limits, collide).expect("run");
        assert_eq!(engine.0.lock().unwrap().len(), 2, "two different images, one repeated");
        assert_eq!(page.images.len(), 3);
    }

    #[test]
    fn test_a_page_without_images_is_empty_and_has_no_confidence() {
        let page = PageRecognition {
            images: vec![],
            skipped: 0,
        };
        assert!(page.is_empty());
        assert_eq!(page.confidence(), None);
    }
}
