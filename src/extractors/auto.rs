//! Comprehensive auto-extraction — public vocabulary.
//!
//! The configured-once [`AutoExtractor`] returns *all* recoverable text
//! from a PDF — native text **and** text embedded in images,
//! image-tables and figures — decided per-page/per-region, with a
//! machine-readable [`ReasonCode`] for every degraded result.
//!
//! This module is the **dependency root** and is *pure PDF inspection*:
//! it carries **no `#[cfg(feature = "ocr")]`** gate and is fully
//! testable on the no-`ocr` build (00-common-foundation §5/§9). The
//! classification signal model (T2/T3) and the [`AutoExtractor`]
//! pipeline (T4–T8) build on these types.
//!
//! Design contracts (api-design.md §3, README "Locked decisions"):
//! - **Strictly additive** — existing `extract_text`/`extract_spans`/…
//!   are byte-identical; this is a *new* surface.
//! - **Single mode knob** [`ExtractMode`] (Tika/unstructured pattern),
//!   not boolean soup.
//! - **Typed reason per region** — never a bare empty string; degraded
//!   results always say *why* (the #1 cross-tool user pain).
//! - **Graceful, never fail-loud** — OCR unavailable → warn + native
//!   fallback + [`ReasonCode::OcrRequestedButUnavailable`] (best-effort
//!   extraction degrades gracefully; only security ops fail-closed).
//! - All public types are `#[non_exhaustive]` + `serde` (the JSON
//!   C-ABI boundary, matching the shipped split-by-bookmarks idiom) so
//!   later tiers (T2/T3) are additive and non-breaking.

use serde::{Deserialize, Serialize};

/// How [`AutoExtractor`](crate::extractors::auto) decides text-vs-OCR.
///
/// One knob collapses off/auto/force (Tika `OCR_STRATEGY` /
/// unstructured `strategy` — the cleanest mode model; the multi-boolean
/// designs are the ones that caused upstream bugs). `#[non_exhaustive]`
/// → a future tier is a non-breaking addition (T2/T3 are deliberately
/// *not* present — `tier-model-strategy.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ExtractMode {
    /// Native text layer only — never OCR (≈ today's `extract_text`).
    TextOnly,
    /// Per-region heuristic: text-layer vs OCR vs image-table recovery.
    /// The default (README locked decision 2).
    #[default]
    Auto,
    /// OCR everything, ignore any native text layer (the "suspect text
    /// layer" forced-OCR escape hatch).
    ForceOcr,
}

/// OCR recognition language (selects the per-language model + dict;
/// the detector is shared and script-agnostic). Default
/// [`English`](OcrLanguage::English). Only languages with an upstream
/// PaddleOCR ONNX model are listed — Hebrew is intentionally absent
/// (PaddleOCR publishes a Hebrew dict but **no** recognition model;
/// the loader is ready the instant such a pair is provided, but none
/// exists to fetch — a provisioning limit, not a code defect).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum OcrLanguage {
    /// English / basic Latin (the default; legacy `rec.onnx`/`en_dict.txt`).
    #[default]
    English,
    /// Simplified Chinese (CJK).
    Chinese,
    /// Traditional Chinese.
    ChineseTraditional,
    /// Japanese.
    Japanese,
    /// Korean.
    Korean,
    /// Arabic (RTL).
    Arabic,
    /// Cyrillic (Russian and related).
    Cyrillic,
    /// Latin-script European languages (accented).
    Latin,
    /// Devanagari (Hindi/Marathi/…).
    Devanagari,
    /// Tamil.
    Tamil,
    /// Telugu.
    Telugu,
    /// Kannada.
    Kannada,
}

/// Resolved download/cache spec for one [`OcrLanguage`].
#[derive(Debug, Clone)]
pub struct OcrModelSpec {
    /// Recognition model filename in the cache dir.
    pub rec_file: String,
    /// Character dictionary filename in the cache dir.
    pub dict_file: String,
    /// Recognition model source URL.
    pub rec_url: String,
    /// Dictionary source URL.
    pub dict_url: String,
    /// SHA-256 of the recognition model, lowercase hex.
    pub rec_sha256: String,
    /// SHA-256 of the dictionary, lowercase hex.
    pub dict_sha256: String,
}

/// `monkt/paddleocr-onnx` revision the English and Chinese packs come from.
/// Largest model file a prefetch reads: the Chinese recognition model is
/// about 84 MB.
#[cfg(feature = "ocr")]
const MAX_MODEL_BYTES: u64 = 256 * 1024 * 1024;

const MONKT_REVISION: &str = "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65";
/// `deepghs/paddleocr` revision the detector and other languages come from.
const DEEPGHS_REVISION: &str = "e7bd63d9c674c96bd4fdab435af0efb383919c18";
/// PaddleOCR commit the upstream dictionaries come from.
const PADDLEOCR_REVISION: &str = "dab3fe35379033fdcb2d0e9572fac0b36c9a9ebf";

/// Pinned SHA-256 of each non-English, non-Chinese language's
/// `(recognition model, dictionary)`, by PaddleOCR language code.
const PADDLEOCR_V3_HASHES: &[(&str, &str, &str)] = &[
    (
        "chinese_cht",
        "e9c18904f7e982bd46bb984e1113d6b0361a20a3e5d87a9942ee1f90c9d846d3",
        "832551fee1f2fbc97508772d81ebdc8dba12c00de97a35c71c9ddf43ddac1a83",
    ),
    (
        "japan",
        "37ab0d0c32a21c09d28682235da9dd6ce0af76699121203d2c5995cab5f12935",
        "1dcfcb41eec90576a945b3084f22ade11ced506e24f14879245b071698f308e8",
    ),
    (
        "korean",
        "a24c96b1cace57c38fdbdea4c93f4571fbba4fdbc162867aee529b64a04cc18a",
        "aa1fdc8ae8f7cd40a0ec4edb472eb0421e11427e6ccfee9915440742c18b0a20",
    ),
    (
        "arabic",
        "1be9c242e6f4cb974ba19e75b55368eee776c8fe411a7150616f82a210b974c0",
        "637c27c88512c22089bef927b34ada08f748dc132ac70facd68d8202384c2726",
    ),
    (
        "cyrillic",
        "befb0c18a5648d44c6e7891ea10d8ee8edd8ee98698e2b952c33474025273f31",
        "369a82c6c8c479784a5d726448b83b1eafb5fef0a4129a5eaa3929625ddcd132",
    ),
    (
        "latin",
        "f26feb219f30a5bf6cc8e8e69e5d05dae9114f10c657245747e5629edfacd0ad",
        "8e6d4e3629788c35c31f7e530287d6147b549bb7a265bd6708bb281134429e2c",
    ),
    (
        "devanagari",
        "5a402cae34f84c7d252afbff5d9bbeae292365fc9f8408e862ee44a1e3298c69",
        "b5f1be6d8bbff1a19fb96c5d4ca96a423380234bb7d2ce0e07b5838adb4d18ea",
    ),
    (
        "ta",
        "0efe02168a23dec719eb4fd21e0cec3db4cfa73b2a06453123946f184c956d38",
        "e93e694814afd9ff1e918b6f4bb4267fb4c65a9344ee5d7464f9135b90c0a270",
    ),
    (
        "te",
        "974705f1c3e4c81c385b0885e1a453f0db7a903c0ae6bbac5f7b97cda30f711a",
        "ee9946a60d7701977474e89883694a4ca20eaa3868a23334bf7940dcd008f0f9",
    ),
    (
        "ka",
        "52a75cdf860878447a36b911299bf75419ad55b0e8e68f24904af507e19df958",
        "fad3f765943275eec2134a6fbc9b52785426641104d4e7db3a159dc73f341dde",
    ),
];

impl OcrLanguage {
    /// Shared, script-agnostic detector (PP-OCRv4) — one per cache dir.
    /// The revision is `DEEPGHS_REVISION`.
    pub const DET_URL: &'static str = "https://huggingface.co/deepghs/paddleocr/resolve/e7bd63d9c674c96bd4fdab435af0efb383919c18/det/ch_PP-OCRv4_det/model.onnx";

    /// SHA-256 of [`DET_URL`](Self::DET_URL)'s file, lowercase hex.
    pub const DET_SHA256: &'static str =
        "30a86f5731181461d08021402766601e4302a9b9b9666be8aff402696339cdff";

    /// Every supported language — for "provision everything" (the
    /// Docker/CI build case): `prefetch_models(OcrLanguage::ALL)` or
    /// `pdf-oxide models prefetch --all`. Hebrew is absent (no upstream
    /// PaddleOCR recognition model).
    pub const ALL: &'static [OcrLanguage] = &[
        OcrLanguage::English,
        OcrLanguage::Chinese,
        OcrLanguage::ChineseTraditional,
        OcrLanguage::Japanese,
        OcrLanguage::Korean,
        OcrLanguage::Arabic,
        OcrLanguage::Cyrillic,
        OcrLanguage::Latin,
        OcrLanguage::Devanagari,
        OcrLanguage::Tamil,
        OcrLanguage::Telugu,
        OcrLanguage::Kannada,
    ];

    /// Parse a free-form language code / alias (CLI, `ocr_languages`,
    /// auto-detection). Unknown → `None` (caller decides the fallback).
    ///
    /// Case and the separator do not matter (`zh-Hant`, `zh_hant`), and a
    /// tag with a region or script subtag is read the way BCP 47 reads it:
    /// a Chinese tag names Traditional script by `hant`, `tw`, `hk` or `mo`
    /// and Simplified otherwise; any other tag falls back to its primary
    /// language (`ja-JP` is Japanese).
    #[must_use]
    pub fn from_code(s: &str) -> Option<Self> {
        let code = s.trim().to_ascii_lowercase().replace('-', "_");
        if let Some(l) = Self::from_name(&code) {
            return Some(l);
        }
        let mut subtags = code.split('_');
        let primary = subtags.next()?;
        let rest: Vec<&str> = subtags.collect();
        if rest.is_empty() {
            return None;
        }
        if matches!(primary, "zh" | "chinese") {
            let traditional = rest
                .iter()
                .any(|t| matches!(*t, "hant" | "tw" | "hk" | "mo"));
            return Some(if traditional {
                Self::ChineseTraditional
            } else {
                Self::Chinese
            });
        }
        Self::from_name(primary)
    }

    /// A language by one of its names, lowercase with `_` as the separator.
    fn from_name(code: &str) -> Option<Self> {
        Some(match code {
            "" | "en" | "eng" | "english" | "latin_en" => Self::English,
            "zh" | "ch" | "chi" | "chinese" | "cjk" | "chinese_simplified"
            | "simplified_chinese" => Self::Chinese,
            "chinese_cht"
            | "cht"
            | "traditional"
            | "chinese_traditional"
            | "traditional_chinese" => Self::ChineseTraditional,
            "ja" | "jpn" | "japanese" | "japan" => Self::Japanese,
            "ko" | "kor" | "korean" => Self::Korean,
            "ar" | "ara" | "arabic" => Self::Arabic,
            "ru" | "rus" | "russian" | "cyrillic" | "uk" | "be" | "bg" | "sr" => Self::Cyrillic,
            "lat" | "latin" | "fr" | "de" | "es" | "it" | "pt" => Self::Latin,
            "hi" | "mr" | "ne" | "devanagari" => Self::Devanagari,
            "ta" | "tam" | "tamil" => Self::Tamil,
            "te" | "tel" | "telugu" => Self::Telugu,
            "kn" | "kan" | "ka" | "kannada" => Self::Kannada,
            _ => return None,
        })
    }

    /// PaddleOCR language code (also the cache-file stem for
    /// non-English).
    #[must_use]
    pub fn code(self) -> &'static str {
        match self {
            Self::English => "english",
            Self::Chinese => "chinese",
            Self::ChineseTraditional => "chinese_cht",
            Self::Japanese => "japan",
            Self::Korean => "korean",
            Self::Arabic => "arabic",
            Self::Cyrillic => "cyrillic",
            Self::Latin => "latin",
            Self::Devanagari => "devanagari",
            Self::Tamil => "ta",
            Self::Telugu => "te",
            Self::Kannada => "ka",
        }
    }

    /// Cache filenames + source URLs for this language. English &
    /// Simplified-Chinese use the `monkt/paddleocr-onnx` PP-OCRv5
    /// packs (English keeps the legacy `rec.onnx`/`en_dict.txt`
    /// names); every other language uses the broader
    /// `deepghs/paddleocr` PP-OCRv3 rec ONNX + the PaddleOCR upstream
    /// dictionary (`rec_<code>.onnx` / `<code>_dict.txt`). Every URL names
    /// a fixed revision, and every file carries its SHA-256.
    #[must_use]
    pub fn spec(self) -> OcrModelSpec {
        let code = self.code();
        let monkt = |language: &str, file: &str| {
            format!(
                "https://huggingface.co/monkt/paddleocr-onnx/resolve/{MONKT_REVISION}/languages/{language}/{file}"
            )
        };
        match self {
            Self::English => OcrModelSpec {
                rec_file: "rec.onnx".into(),
                dict_file: "en_dict.txt".into(),
                rec_url: monkt("english", "rec.onnx"),
                dict_url: monkt("english", "dict.txt"),
                rec_sha256: "4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7"
                    .into(),
                dict_sha256: "e025a66d31f327ba0c232e03f407ae8d105e1e709e7ccb3f408aa778c24e70d6"
                    .into(),
            },
            Self::Chinese => OcrModelSpec {
                rec_file: "rec_chinese.onnx".into(),
                dict_file: "chinese_dict.txt".into(),
                rec_url: monkt("chinese", "rec.onnx"),
                dict_url: monkt("chinese", "dict.txt"),
                rec_sha256: "26fa4f47060f58e25962b9af6beaee05c8182b90e026c4ecc6db165d9dfdc38a"
                    .into(),
                dict_sha256: "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b"
                    .into(),
            },
            _ => {
                let (_, rec_sha256, dict_sha256) = PADDLEOCR_V3_HASHES
                    .iter()
                    .find(|(c, _, _)| *c == code)
                    .copied()
                    .expect("every OcrLanguage other than English and Chinese has pinned hashes");
                OcrModelSpec {
                    rec_file: format!("rec_{code}.onnx"),
                    dict_file: format!("{code}_dict.txt"),
                    rec_url: format!(
                        "https://huggingface.co/deepghs/paddleocr/resolve/{DEEPGHS_REVISION}/rec/{code}_PP-OCRv3_rec/model.onnx"
                    ),
                    dict_url: format!(
                        "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/{PADDLEOCR_REVISION}/ppocr/utils/dict/{code}_dict.txt"
                    ),
                    rec_sha256: rec_sha256.into(),
                    dict_sha256: dict_sha256.into(),
                }
            },
        }
    }
}

/// Options for [`AutoExtractor`](crate::extractors::auto).
///
/// Plain struct + `Default` + `#[non_exhaustive]` (house style:
/// `RedactionOptions`/`SplitByBookmarksOptions`); construct with
/// struct-update (`..Default::default()`), a preset
/// ([`fast`](Self::fast)/[`balanced`](Self::balanced)/
/// [`high_fidelity`](Self::high_fidelity)), or the
/// [`builder`](Self::builder) (mirrors the in-repo `OcrConfigBuilder`).
/// `serde` is the JSON config wire at the C-ABI.
// `deny_unknown_fields`: a misspelt key in the JSON config is an error, not
// a setting silently left at its default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub struct AutoExtractOptions {
    /// Text-vs-OCR mode. Default [`ExtractMode::Auto`].
    pub mode: ExtractMode,
    /// Reconstruct image-tables into a structured [`TableData`] via the
    /// existing spatial detector over OCR spans (default `true`).
    pub reconstruct_image_tables: bool,
    /// Emit positioned `Figure`/`Table` placeholders in the text flow
    /// so reading order is never silently corrupted (default `true`).
    pub emit_placeholders: bool,
    /// OCR language hints (engine dict selection). Empty = auto/default.
    pub ocr_languages: Vec<String>,
    /// Auto-decision confidence threshold (`None` = preset/calibrated).
    pub min_text_confidence: Option<f32>,
    /// Image-table reconstruction confidence threshold (`None` =
    /// preset/calibrated).
    pub table_confidence: Option<f32>,
    /// Force OCR on these **0-based** page indices regardless of `mode`
    /// (additive on `Auto`; does not change [`ExtractMode`]). Empty =
    /// honour `mode` for every page.
    pub force_ocr_pages: Vec<usize>,
}

impl Default for AutoExtractOptions {
    fn default() -> Self {
        // `balanced()` is the documented default (README locked dec. 2;
        // api-design.md §3).
        Self::balanced()
    }
}

impl AutoExtractOptions {
    /// Text-layer biased, no layout/table work — the cheapest path.
    #[must_use]
    pub fn fast() -> Self {
        Self {
            mode: ExtractMode::TextOnly,
            reconstruct_image_tables: false,
            emit_placeholders: true,
            ocr_languages: Vec::new(),
            min_text_confidence: None,
            table_confidence: None,
            force_ocr_pages: Vec::new(),
        }
    }

    /// The default — `Auto` per-region routing with image-table
    /// reconstruction (calibrated thresholds).
    #[must_use]
    pub fn balanced() -> Self {
        Self {
            mode: ExtractMode::Auto,
            reconstruct_image_tables: true,
            emit_placeholders: true,
            ocr_languages: Vec::new(),
            min_text_confidence: None,
            table_confidence: None,
            force_ocr_pages: Vec::new(),
        }
    }

    /// Aggressive OCR + image-table recovery (still local-CPU T1; no
    /// VLM/cloud — `tier-model-strategy.md`).
    #[must_use]
    pub fn high_fidelity() -> Self {
        Self {
            mode: ExtractMode::Auto,
            reconstruct_image_tables: true,
            emit_placeholders: true,
            ocr_languages: Vec::new(),
            // Lower bars → escalate to OCR / table recovery sooner.
            min_text_confidence: Some(0.55),
            table_confidence: Some(0.45),
            force_ocr_pages: Vec::new(),
        }
    }

    /// Fluent builder (mirrors the in-repo `OcrConfigBuilder`).
    #[must_use]
    pub fn builder() -> AutoExtractOptionsBuilder {
        AutoExtractOptionsBuilder::new()
    }
}

/// Fluent builder for [`AutoExtractOptions`] — same shape as the
/// canonical in-repo `OcrConfigBuilder` (`mut self -> Self`, validating
/// setters, terminal `build`).
#[derive(Debug, Clone, Default)]
pub struct AutoExtractOptionsBuilder {
    opts: AutoExtractOptions,
}

impl AutoExtractOptionsBuilder {
    /// Start from the [`balanced`](AutoExtractOptions::balanced) preset.
    #[must_use]
    pub fn new() -> Self {
        Self {
            opts: AutoExtractOptions::balanced(),
        }
    }

    /// Set the text-vs-OCR [`ExtractMode`].
    #[must_use]
    pub fn mode(mut self, mode: ExtractMode) -> Self {
        self.opts.mode = mode;
        self
    }

    /// Toggle image-table reconstruction.
    #[must_use]
    pub fn reconstruct_image_tables(mut self, yes: bool) -> Self {
        self.opts.reconstruct_image_tables = yes;
        self
    }

    /// Toggle figure/table placeholders in the text flow.
    #[must_use]
    pub fn emit_placeholders(mut self, yes: bool) -> Self {
        self.opts.emit_placeholders = yes;
        self
    }

    /// Set OCR language hints.
    #[must_use]
    pub fn ocr_languages<I, S>(mut self, langs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.opts.ocr_languages = langs.into_iter().map(Into::into).collect();
        self
    }

    /// Auto-decision confidence threshold (clamped to `0.0..=1.0`).
    #[must_use]
    pub fn min_text_confidence(mut self, c: f32) -> Self {
        self.opts.min_text_confidence = Some(c.clamp(0.0, 1.0));
        self
    }

    /// Image-table confidence threshold (clamped to `0.0..=1.0`).
    #[must_use]
    pub fn table_confidence(mut self, c: f32) -> Self {
        self.opts.table_confidence = Some(c.clamp(0.0, 1.0));
        self
    }

    /// Force OCR on these 0-based page indices (additive on `mode`).
    #[must_use]
    pub fn force_ocr_pages<I: IntoIterator<Item = usize>>(mut self, pages: I) -> Self {
        self.opts.force_ocr_pages = pages.into_iter().collect();
        self
    }

    /// Finalise.
    #[must_use]
    pub fn build(self) -> AutoExtractOptions {
        self.opts
    }
}

/// Per-page classification outcome (T0/T0.5 — pure inspection).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PageKind {
    /// Usable native text dominates — extract the text layer.
    TextLayer,
    /// Image-dominated, no/garbled text — OCR the page.
    Scanned,
    /// Native text **and** image regions containing text — hybrid
    /// (native + region OCR).
    ImageText,
    /// Heterogeneous within the page (text + image-table/figure).
    Mixed,
    /// Blank/near-empty — neither extract nor OCR; not an error.
    Empty,
}

/// Machine-readable *why* for a region/page result — **the #1
/// cross-tool user-pain fix**. A non-degraded result is
/// [`Ok`](ReasonCode::Ok); any degraded one **must** name the cause.
/// `#[non_exhaustive]`, frozen `snake_case` wire tokens (append-only —
/// never renumber/rename, the `PadesLevel` lesson).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ReasonCode {
    /// Extracted cleanly.
    Ok,
    /// Native text present and high-confidence.
    NativeTextHighConfidence,
    /// No text layer on the page at all.
    NoTextLayerPresent,
    /// Text layer present but below the usable-quality threshold.
    TextLayerBelowThreshold,
    /// Glyphs without usable ToUnicode/`(cid:NN)`/garbled mapping.
    GlyphMappingMissing,
    /// Encrypted and not authorised to extract.
    EncryptedNoExtractPermission,
    /// An image-table was reconstructed into [`TableData`].
    ImageTableReconstructed,
    /// A table region was detected but structure could not be
    /// recovered (graceful — heuristic fallback used, not fail-loud).
    ImageTableNoStructure,
    /// A chart/figure was detected; its internal data is **not**
    /// transcribed (honest scope boundary — placeholder emitted).
    ChartNotTranscribed,
    /// OCR was needed but unavailable (feature off / models absent /
    /// `mode = TextOnly`) → fell back to native text + warned.
    OcrRequestedButUnavailable,
    /// OCR ran but confidence was low → native used/merged.
    OcrLowConfidenceFallback,
    /// Region/page yielded no recoverable content.
    Empty,
    /// OCR produced the text, but its character-weighted confidence is
    /// below 0.70: the text is likely wrong in places and worth review.
    OcrLowConfidence,
}

/// The reason an OCR result carries: below 0.70 character-weighted
/// confidence the text is flagged for review rather than reported clean.
#[cfg_attr(not(feature = "ocr"), allow(dead_code))]
fn ocr_result_reason(confidence: Option<f32>) -> ReasonCode {
    match confidence {
        Some(c) if c < 0.70 => ReasonCode::OcrLowConfidence,
        _ => ReasonCode::Ok,
    }
}

/// Where a region's text came from. `#[non_exhaustive]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ExtractSource {
    /// pdf_oxide native text-layer extraction.
    NativeText,
    /// OCR (region or full page).
    Ocr,
    /// Structured image-table reconstruction.
    ImageTableRecovery,
    /// Degraded fallback to native after an unavailable/low-confidence
    /// higher tier (paired with a non-`Ok` [`ReasonCode`]).
    Fallback,
}

/// Region classification. `#[non_exhaustive]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RegionKind {
    /// Body / inline text.
    Text,
    /// Heading (from structure tree or font-size heuristic).
    Heading,
    /// Tabular region (native or reconstructed image-table).
    Table,
    /// Figure/illustration (text recovered via region OCR if any).
    Figure,
    /// Chart/plot — internal data not transcribed (honest boundary).
    Chart,
}

/// A 4-point quadrilateral bounding box in PDF points (top-left,
/// top-right, bottom-right, bottom-left). A quad (not an AABB) so
/// skewed/rotated regions survive (cases I/J — Textract/Azure
/// convention). `serde` for the JSON C-ABI boundary.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Quad {
    /// `[tl, tr, br, bl]`, each `[x, y]` in PDF points.
    pub points: [[f32; 2]; 4],
}

impl Quad {
    /// Axis-aligned quad from `(x, y, w, h)` (PDF points, origin
    /// bottom-left).
    #[must_use]
    pub fn from_xywh(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self {
            points: [[x, y + h], [x + w, y + h], [x + w, y], [x, y]],
        }
    }
}

/// Structured table payload (serde-friendly — what crosses the JSON
/// C-ABI). Decoupled from the internal
/// `structure::table_extractor::Table` on purpose: T7 maps the spatial
/// detector's output into this; consumers get cells + markdown.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub struct TableData {
    /// Row-major cell text.
    pub rows: Vec<Vec<String>>,
    /// First row is a header.
    pub has_header: bool,
    /// GitHub-flavoured Markdown rendering of the table.
    pub markdown: String,
}

/// One classified, extracted region of a page.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub struct Region {
    /// 4-point bbox in PDF points.
    pub bbox: Quad,
    /// Region classification.
    pub kind: RegionKind,
    /// Recovered text (`""` if none — e.g. an un-transcribed chart;
    /// the bbox + reason still locate it for reading order).
    pub text: String,
    /// Reconstructed table (only for [`RegionKind::Table`]).
    pub table: Option<TableData>,
    /// Confidence `0.0..=1.0`, always present.
    pub confidence: f32,
    /// Where the text came from.
    pub source: ExtractSource,
    /// Why this source/outcome (typed; never opaque).
    pub reason: ReasonCode,
}

/// Document-level rollup status. `#[non_exhaustive]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ExtractionStatus {
    /// Every region extracted cleanly.
    Complete,
    /// Some regions degraded (see per-region [`ReasonCode`]) but text
    /// was recovered — *not* an error (Docling `PARTIAL_SUCCESS`).
    PartialSuccess,
    /// No usable text recovered anywhere.
    NoTextRecovered,
}

/// Per-page extraction result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub struct PageExtraction {
    /// 0-based page index.
    pub page: usize,
    /// Per-page classification.
    pub kind: PageKind,
    /// Assembled, reading-ordered text for the page.
    pub text: String,
    /// Per-region results (bbox + reason always present, even when
    /// `text` is empty — pain #2/#8).
    pub regions: Vec<Region>,
    /// Page-level confidence `0.0..=1.0`.
    pub confidence: f32,
    /// Page-level rollup reason.
    pub reason: ReasonCode,
    /// Whether OCR actually ran for this page.
    pub ocr_used: bool,
    /// Page-level status.
    pub status: ExtractionStatus,
}

/// Whole-document extraction result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub struct DocumentExtraction {
    /// Per-page results (per-page decision — never one forced doc mode;
    /// case Q).
    pub pages: Vec<PageExtraction>,
    /// Document rollup status.
    pub status: ExtractionStatus,
    /// 0-based page indices a cheap preflight says need OCR.
    pub pages_needing_ocr: Vec<usize>,
}

/// Lightweight document classification (the cheap `classify_document`
/// preflight — no OCR, no rasterisation).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub struct DocumentClassification {
    /// Per-page kinds.
    pub pages: Vec<PageKind>,
    /// 0-based page indices needing OCR.
    pub pages_needing_ocr: Vec<usize>,
    /// Aggregate `mostly_text` / `mostly_scanned` / `mixed`.
    pub summary: DocumentSummary,
}

/// Aggregate document character. `#[non_exhaustive]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DocumentSummary {
    /// Predominantly born-digital text.
    MostlyText,
    /// Predominantly scanned/image.
    MostlyScanned,
    /// Heterogeneous (case Q).
    Mixed,
    /// No meaningful content.
    Empty,
}

// ───────────────────────── classifier (T2/T2.5/T3) ─────────────────────────
//
// Pure inspection of pdf_oxide *internals* — never the flattened output
// string (00-common-foundation §9). Lowest-level decision logic takes
// **injected primitives** so it is unit-testable without a
// `PdfDocument` (00-common-foundation §8 — the `sanitize_catalog`
// injected-resolver precedent). `PdfDocument::classify_page` /
// `classify_document` (in `document.rs`) gather the internal signals and
// delegate here. No `#[cfg(feature = "ocr")]`.

/// Dominant raster codec on a page — a strong scan-vs-pictorial prior.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ImageCodecClass {
    /// No raster images.
    None,
    /// CCITT Group 3/4 fax — 1-bit, almost always a scan.
    Ccitt,
    /// JBIG2 — 1-bit, almost always a scan.
    Jbig2,
    /// DCT/JPEG — photo or colour scan.
    Dct,
    /// Flate/other raster.
    Other,
}

/// Document-level scanner-vs-authoring prior (case P). Weak, never
/// decisive — only a tie-break nudge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ProducerPrior {
    /// Producer/Creator looks like scanner/OCR software.
    Scanner,
    /// Producer/Creator looks like authoring software.
    Authoring,
    /// Unknown / no Info.
    Unknown,
}

/// Per-page signals gathered from pdf_oxide internals (T2). All ratios
/// are `0.0..=1.0`. Serde so it can ride the explainable result.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub struct PageSignals {
    /// Non-artifact glyph count from the native text layer.
    pub text_glyph_count: usize,
    /// Σ text-box area ∩ page ÷ page area.
    pub text_area_ratio: f32,
    /// Σ CTM-transformed image-box area ∩ page ÷ page area (clamped;
    /// summed not max'd → multi-strip scans, case J, are caught).
    pub image_area_ratio: f32,
    /// Dominant raster codec.
    pub codec: ImageCodecClass,
    /// Tr-mode-3 (invisible) glyphs ÷ all glyphs — the OCR-sidecar /
    /// painted-over signal (cases C/C2).
    pub invisible_text_ratio: f32,
    /// (U+FFFD + control + replacement) ÷ chars — `(cid:NN)`/garbled.
    pub garbled_ratio: f32,
    /// Short-fragmented-"word" ratio (broken CMaps split every glyph).
    pub fragmented_word_ratio: f32,
    /// Consecutive/duplicated-token run ratio — 2-column born-digital
    /// scramble (the T0.5 addition, research §3a).
    pub consecutive_repeat_ratio: f32,
    /// Path-ish ops ÷ all content ops — outlined/vectorised text
    /// (case F).
    pub vector_path_density: f32,
    /// How many painted paths the page carries.
    ///
    /// The density beside it is `paths / (paths + glyphs + images)`, which
    /// saturates at 1.0 as soon as the page has no glyphs and no images —
    /// four paths and four thousand are indistinguishable by that ratio
    /// alone. Outlined text is the case the ratio exists to catch, and it is
    /// a case with *many* paths, so the count is what separates it from a
    /// diagram, a logo, or a pattern swatch.
    pub vector_path_count: usize,
    /// `MarkInfo.marked && !suspects` — high-precision digital prior.
    pub has_reliable_structure: bool,
    /// Scanner-vs-authoring producer prior (weak).
    pub producer_prior: ProducerPrior,
    /// No text, no significant image, no paths.
    pub page_is_empty: bool,
}

/// Cheap per-page classification (the `classify_page` preflight — no
/// OCR, no rasterisation): kind + confidence + typed reason + the raw
/// signals (explainable; our differentiator over downstream wrappers).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub struct PageClassification {
    /// 0-based page index.
    pub page: usize,
    /// Decided page kind.
    pub kind: PageKind,
    /// Confidence `0.0..=1.0`.
    pub confidence: f32,
    /// Typed reason for the decision.
    pub reason: ReasonCode,
    /// Raw signals (explainability).
    pub signals: PageSignals,
}

/// Whether `text` is CJK/Hangul-dominant: a majority of its non-whitespace
/// characters fall in the Han, Hiragana, Katakana, or Hangul Unicode
/// blocks. These scripts don't use inter-word spaces, so glyph-adjacency
/// word clustering naturally produces short (often 1-2 character) tokens —
/// a `frag`/`avg_word_len` signal calibrated for space-separated Latin
/// text misreads that as fragmentation. Used to skip the Latin-specific
/// checks in [`text_quality_gate`] for such text; script-agnostic signals
/// (garbled/repeat ratio) still apply normally.
#[must_use]
pub fn is_cjk_dominant_text(text: &str) -> bool {
    let mut total = 0usize;
    let mut cjk = 0usize;
    for c in text.chars() {
        if c.is_whitespace() {
            continue;
        }
        total += 1;
        let cp = c as u32;
        if (0x4E00..=0x9FFF).contains(&cp)   // CJK Unified Ideographs
            || (0x3400..=0x4DBF).contains(&cp) // CJK Extension A
            || (0x3040..=0x309F).contains(&cp) // Hiragana
            || (0x30A0..=0x30FF).contains(&cp) // Katakana
            || (0xAC00..=0xD7A3).contains(&cp)
        // Hangul Syllables
        {
            cjk += 1;
        }
    }
    total > 0 && (cjk as f32 / total as f32) > 0.5
}

/// The share of a page's codes past which its text layer is unusable: the
/// limit the replacement-character check below applies to decoded text.
const UNUSABLE_CODE_SHARE: f32 = 0.20;

/// What a page's codes say about whether its text is what it shows
/// (ISO 32000-1:2008 §9.10.2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum MappingEvidence {
    /// Every code (or all but a few) mapped through a method §9.10.2 names:
    /// the text is the file's own, whatever its words look like.
    Mapped,
    /// This share of the codes has no Unicode value from any method.
    Unmapped(f32),
    /// Some codes were read as Unicode code points by guess, or nothing is
    /// known about the page's codes: the text alone has to be judged.
    Unknown,
}

/// The share of a page's words, past which a page whose codes all mapped is
/// still judged by its text: a font whose encoding maps its codes to the
/// wrong characters (a producer reusing a standard encoding for another
/// script's glyphs) yields mostly words of punctuation and symbols.
const MARK_WORD_SHARE: f32 = 0.30;

/// The evidence of a page's code counts, beside its `text` (an unmapped code
/// is dropped from the text, so it is added back to the glyphs shown).
pub(crate) fn mapping_evidence(
    mapping: Option<crate::extractors::text::CodeMapping>,
    text: &str,
) -> MappingEvidence {
    // A code with no value is counted once: when the text keeps its U+FFFD
    // (`set_preserve_unmapped_glyphs`) that character is not a shown glyph.
    let shown = text
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '\u{FFFD}')
        .count();
    let Some(mapping) = mapping else {
        return MappingEvidence::Unknown;
    };
    let total = shown + mapping.unmapped as usize;
    if total == 0 {
        return MappingEvidence::Unknown;
    }
    let unmapped = mapping.unmapped as f32 / total as f32;
    if unmapped > UNUSABLE_CODE_SHARE {
        return MappingEvidence::Unmapped(unmapped);
    }
    if mapping.guessed > 0 || mark_word_share(text) >= MARK_WORD_SHARE {
        return MappingEvidence::Unknown;
    }
    MappingEvidence::Mapped
}

/// The share of `text`'s words with no letter or digit (of any script), a run
/// of one word repeated (dot leaders, rules) counted once.
fn mark_word_share(text: &str) -> f32 {
    let mut total = 0usize;
    let mut marks = 0usize;
    let mut prev: Option<&str> = None;
    for word in text.split_whitespace() {
        if prev == Some(word) {
            continue;
        }
        prev = Some(word);
        total += 1;
        if !word.chars().any(char::is_alphanumeric) {
            marks += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        marks as f32 / total as f32
    }
}

/// [`text_quality_gate`] with what the page's codes say. Unmapped codes make
/// the layer unusable; codes that all mapped make it usable unless the text
/// itself is replacement, control or private-use characters; and with no
/// evidence the text alone is judged, as [`text_quality_gate`] does.
pub(crate) fn text_quality_gate_with(text: &str, evidence: MappingEvidence) -> Option<ReasonCode> {
    match evidence {
        MappingEvidence::Unmapped(_) => Some(ReasonCode::GlyphMappingMissing),
        MappingEvidence::Unknown => text_quality_gate(text),
        MappingEvidence::Mapped => {
            let total = text.chars().count();
            if total < 16 {
                return None;
            }
            if garbled_share(text) > UNUSABLE_CODE_SHARE {
                return Some(ReasonCode::GlyphMappingMissing);
            }
            // Codes a font's encoding maps to the wrong characters read as
            // punctuation and symbols with almost no letters or digits, in
            // any script. A run of one mark repeated (dot leaders, rules) is
            // one mark here, so a table of contents is not mistaken for it.
            (letter_share_beside_marks(text) < UNUSABLE_CODE_SHARE)
                .then_some(ReasonCode::TextLayerBelowThreshold)
        },
    }
}

/// The share of `text`'s characters other than white space that are letters
/// or digits (of any script), counting a run of one repeated mark once.
fn letter_share_beside_marks(text: &str) -> f32 {
    let mut total = 0usize;
    let mut letters = 0usize;
    let mut prev_mark: Option<char> = None;
    for c in text.chars().filter(|c| !c.is_whitespace()) {
        if c.is_alphanumeric() {
            letters += 1;
            total += 1;
            prev_mark = None;
        } else if prev_mark != Some(c) {
            total += 1;
            prev_mark = Some(c);
        }
    }
    if total == 0 {
        1.0
    } else {
        letters as f32 / total as f32
    }
}

/// The share of `text` that is U+FFFD, a control character other than
/// whitespace, or a private-use character (a notdef or tofu glyph).
fn garbled_share(text: &str) -> f32 {
    let mut total = 0usize;
    let mut bad = 0usize;
    for c in text.chars() {
        total += 1;
        // Half-open ranges: HT, LF, VT, FF, CR and SP are whitespace and are
        // not counted.
        if c == '\u{FFFD}'
            || ('\u{0}'..'\u{9}').contains(&c)
            || ('\u{E}'..'\u{20}').contains(&c)
            || ('\u{E000}'..='\u{F8FF}').contains(&c)
        {
            bad += 1;
        }
    }
    if total == 0 {
        0.0
    } else {
        bad as f32 / total as f32
    }
}

/// T0.5 enriched text-quality gate (research §3a).
/// Pure: operates on the native-extracted text only. Returns the
/// degrading [`ReasonCode`] if the "born-digital" text is unusable, or
/// `None` if it is good.
///
/// Signals (thresholds are conservative defaults; presets/calibration
/// own tuning — we encode the signals, not 16 user knobs):
/// - U+FFFD / replacement / control ratio (`(cid:NN)`/garbled);
/// - **critical** short-fragmented-word ratio — a hard trigger that
///   overrides everything else;
/// - **consecutive-repeat / column-scramble** ratio;
/// - average word length & alphanumeric ratio;
/// - Unicode-block-aware script validity (no ASCII bias — case H).
#[must_use]
pub fn text_quality_gate(text: &str) -> Option<ReasonCode> {
    let chars: Vec<char> = text.chars().collect();
    let total = chars.len();
    if total < 16 {
        // Too little to judge; let the coverage cascade decide.
        return None;
    }
    // Half-open `..` ranges are intentional: HT(0x09) LF(0x0A) VT(0x0B)
    // FF(0x0C) CR(0x0D) and SP(0x20) are legitimate whitespace and are
    // deliberately NOT counted as garbled (the range stops *before*
    // 0x09 and *before* 0x20) — a review finding.
    let bad = chars
        .iter()
        .filter(|&&c| {
            c == '\u{FFFD}'
                || ('\u{0}'..'\u{9}').contains(&c)
                || ('\u{E}'..'\u{20}').contains(&c)
                || ('\u{E000}'..='\u{F8FF}').contains(&c) // private-use (notdef/tofu)
        })
        .count();
    let garbled_ratio = bad as f32 / total as f32;
    if garbled_ratio > 0.20 {
        return Some(ReasonCode::GlyphMappingMissing);
    }

    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() >= 8 {
        let frag =
            words.iter().filter(|w| w.chars().count() <= 2).count() as f32 / words.len() as f32;
        // CJK/Hangul text has no inter-word spaces, so glyph-adjacency
        // clustering naturally produces short tokens — `frag` and
        // `avg_word_len` below are calibrated for space-separated Latin
        // text and would otherwise misread ordinary dense CJK prose as
        // fragmented. The repeat-ratio check (script-agnostic) still
        // applies normally.
        let cjk_dominant = is_cjk_dominant_text(text);
        // Critical hard-trigger (broken CMap splitting every glyph).
        if frag > 0.80 && !cjk_dominant {
            return Some(ReasonCode::GlyphMappingMissing);
        }
        // Consecutive-repeat / 2-column scramble: long runs of the
        // same token, or duplicated adjacent tokens.
        let mut repeats = 0usize;
        for w in words.windows(2) {
            if w[0] == w[1] {
                repeats += 1;
            }
        }
        let repeat_ratio = repeats as f32 / words.len() as f32;
        let avg_word_len =
            words.iter().map(|w| w.chars().count()).sum::<usize>() as f32 / words.len() as f32;
        if repeat_ratio > 0.30 || (frag > 0.55 && avg_word_len < 2.5 && !cjk_dominant) {
            return Some(ReasonCode::TextLayerBelowThreshold);
        }
    }

    // Unicode-block-aware validity: a page dominated by control /
    // replacement / private-use is unusable regardless of script.
    let alnum = chars.iter().filter(|c| c.is_alphanumeric()).count();
    if (alnum as f32 / total as f32) < 0.20 {
        return Some(ReasonCode::TextLayerBelowThreshold);
    }
    None
}

/// T3 decision cascade — pure, from gathered [`PageSignals`] + config.
/// Deterministic ordered guards then a coverage/density verdict (KISS:
/// a rule cascade, not ML). Returns `(kind, confidence, reason)`.
#[must_use]
pub fn classify_from_signals(
    s: &PageSignals,
    cfg: &AutoExtractOptions,
) -> (PageKind, f32, ReasonCode) {
    // Calibrated defaults (research §3/§4); presets/cfg override.
    let min_text_conf = cfg.min_text_confidence.unwrap_or(0.70);
    let scan_cover_min = 0.80_f32;
    let sparse_text_max = 0.10_f32;
    let min_glyphs = 24_usize;

    if s.page_is_empty {
        return (PageKind::Empty, 0.99, ReasonCode::Empty);
    }

    let usable_text = s.text_glyph_count >= min_glyphs
        && s.garbled_ratio <= 0.20
        && s.fragmented_word_ratio <= 0.80;

    // Outlined/vectorised text (case F): paths dominate, ~no text/raster.
    //
    // The path COUNT is load-bearing, not only the density. Text converted to
    // outlines produces one or more paths per glyph, so a page of it carries
    // paths in the hundreds or thousands; `min_glyphs` is already the bar for
    // "enough characters to be text", and outlined text cannot clear that bar
    // with fewer paths than glyphs it stands in for. Without the count a page
    // holding four vector drawings and nothing else scores a density of 1.0 —
    // the ratio saturates when there are no glyphs and no images to divide by
    // — and a diagram, a logo or a pattern swatch is reported as a scan that
    // OCR will recover. It is not a scan, there is no raster in it, and OCR
    // returns nothing from it.
    if !usable_text
        && s.vector_path_density > 0.60
        && s.vector_path_count >= min_glyphs
        && s.image_area_ratio < 0.20
    {
        return (PageKind::Scanned, 0.80, ReasonCode::NoTextLayerPresent);
    }

    // Scan dominates the page.
    if s.image_area_ratio >= scan_cover_min {
        // OCR sidecar already present and usable (cases C/C2) → keep it.
        if usable_text && s.invisible_text_ratio >= 0.50 {
            return (PageKind::TextLayer, 0.85, ReasonCode::NativeTextHighConfidence);
        }
        // Sparse text over a scan (case G) — the headline fix: text
        // *presence* is not enough; coverage must be relative.
        if s.text_area_ratio < sparse_text_max || !usable_text {
            // Clean, visible native glyphs over a scan (a stamp, a Bates
            // number, a slide headline) are content the raster does not
            // hold: the page is mixed, and its native text is merged with
            // the OCR of the raster rather than discarded for it. An
            // invisible layer is an OCR sidecar, not content of its own.
            if s.text_glyph_count > 0 && s.garbled_ratio <= 0.20 && s.invisible_text_ratio < 0.50 {
                return (PageKind::Mixed, 0.80, ReasonCode::TextLayerBelowThreshold);
            }
            let conf = if s.codec == ImageCodecClass::Ccitt || s.codec == ImageCodecClass::Jbig2 {
                0.95
            } else {
                0.85
            };
            // A full-bleed background image with a real, extractable
            // headline is not "no text layer" — the glyphs are there
            // and mapped. `usable_text` requires `min_glyphs` (24), so
            // a short slide title ("Quarterly Results") was reported as
            // having no text layer even though `extract_text` returned
            // it. Any clean native glyphs mean a text layer exists; it
            // is just too sparse to outweigh the scan coverage.
            let reason = if s.text_glyph_count > 0 && s.garbled_ratio <= 0.20 {
                ReasonCode::TextLayerBelowThreshold
            } else {
                ReasonCode::NoTextLayerPresent
            };
            return (PageKind::Scanned, conf, reason);
        }
    }

    // Genuine hybrid: real text AND sub-page image region(s) (cases D/S).
    if usable_text && s.image_area_ratio > 0.05 && s.image_area_ratio < scan_cover_min {
        return (PageKind::ImageText, 0.75, ReasonCode::Ok);
    }

    // Usable native text dominates (case A, good sidecar).
    if usable_text {
        let mut conf = min_text_conf.max(0.80);
        if s.has_reliable_structure {
            conf = (conf + 0.10).min(0.99);
        }
        return (PageKind::TextLayer, conf, ReasonCode::NativeTextHighConfidence);
    }

    // Text present but below the high-confidence bar (< min_glyphs).
    if s.text_glyph_count > 0 {
        // Distinguish "few but CLEAN glyphs" from "garbled glyphs".
        // A short page of well-mapped, image-free text (e.g. a cover
        // line, a stub, a placeholder) is a *text* page — not a scan.
        // Only genuinely garbled glyphs (broken CMap/CID) or text
        // sitting over raster route to OCR. Without this guard a tiny
        // valid text PDF was misclassified `Scanned` and wrongly
        // listed in `pages_needing_ocr` (cross-binding smoke).
        let clean = s.garbled_ratio <= 0.20 && s.fragmented_word_ratio <= 0.80;
        if clean && s.image_area_ratio < 0.05 {
            return (PageKind::TextLayer, 0.60, ReasonCode::NativeTextHighConfidence);
        }
        // The same few clean glyphs beside a picture smaller than the page (a
        // cover's title and logo, a letterhead): the text is the page's own,
        // and the picture a region of it. Text shown invisibly is a scan's
        // OCR layer instead.
        if clean && s.image_area_ratio < scan_cover_min && s.invisible_text_ratio < 0.50 {
            return (PageKind::ImageText, 0.60, ReasonCode::TextLayerBelowThreshold);
        }
        return (PageKind::Scanned, 0.80, ReasonCode::GlyphMappingMissing);
    }

    // Nothing usable, some raster → OCR; tie-break with producer prior.
    //
    // "Some raster" was the stated premise and was never tested. A page with
    // no text and no image — vector artwork, a chart, a rule-only frame —
    // reached here and was reported as a scan, so a caller was told OCR would
    // recover text from a page holding nothing OCR can read. `Empty` is the
    // honest answer: its contract is "neither extract nor OCR; not an error",
    // which is exactly the instruction such a page warrants. The page need not
    // be visually blank for that to hold — `PageKind` classifies what text
    // extraction should do, not whether the page has ink.
    //
    // The test keys on the CODEC, not the measured area: an image whose
    // placement rectangle cannot be resolved contributes 0 to
    // `image_area_ratio` while still being a raster the page draws, and gating
    // on area alone would report a genuine scan as needing no OCR.
    if s.codec == ImageCodecClass::None && s.image_area_ratio <= 0.0 {
        return (PageKind::Empty, 0.80, ReasonCode::Empty);
    }
    let conf = match s.producer_prior {
        ProducerPrior::Scanner => 0.85,
        _ => 0.70,
    };
    (PageKind::Scanned, conf, ReasonCode::NoTextLayerPresent)
}

/// Roll per-page kinds into a [`DocumentSummary`] (case Q — never a
/// forced single doc mode; this is an *aggregate* only).
#[must_use]
pub fn summarise(pages: &[PageKind]) -> DocumentSummary {
    if pages.is_empty() || pages.iter().all(|k| *k == PageKind::Empty) {
        return DocumentSummary::Empty;
    }
    let non_empty: Vec<&PageKind> = pages.iter().filter(|k| **k != PageKind::Empty).collect();
    let text = non_empty
        .iter()
        .filter(|k| matches!(k, PageKind::TextLayer))
        .count();
    let scanned = non_empty
        .iter()
        .filter(|k| matches!(k, PageKind::Scanned))
        .count();
    let n = non_empty.len();
    if text * 100 >= n * 80 {
        DocumentSummary::MostlyText
    } else if scanned * 100 >= n * 80 {
        DocumentSummary::MostlyScanned
    } else {
        DocumentSummary::Mixed
    }
}

// ─────────────────────────── AutoExtractor (T4–T8) ─────────────────────────
//
// The configured-once, reusable object (api-design.md §3 — rejected the
// document-bolted sketch). Construction is cheap & infallible (no I/O,
// never downloads); model provisioning is the separate
// build-time `prefetch_models()`. The native/markdown/html/classify
// surface needs **no** `ocr` feature; OCR enrichment is `#[cfg(feature
// = "ocr")]` and **always** degrades gracefully (warn + native
// fallback + typed reason — never fail-loud; only security ops
// fail-closed — `feedback_extraction_graceful_fallback`).

use crate::converters::ConversionOptions;
use crate::document::PdfDocument;

/// Comprehensive auto-extractor — configure once, reuse across pages
/// and documents.
#[derive(Debug, Clone)]
pub struct AutoExtractor {
    opts: AutoExtractOptions,
    /// The recogniser to use in place of the one built from the model
    /// cache; see [`AutoExtractor::with_ocr_engine`].
    #[cfg(feature = "ocr")]
    engine: Option<SharedImageOcr>,
}

/// What OCR contributes to a page's Markdown or HTML.
#[cfg(feature = "ocr")]
enum OcrSpans {
    /// Lines to add to the page's own spans (a hybrid page).
    Add(Vec<crate::model::TextSpan>),
    /// Lines that replace the page's own spans (a scanned page).
    Replace(Vec<crate::model::TextSpan>),
}

/// The recognised text of a hybrid page's images.
#[cfg(feature = "ocr")]
struct HybridOcr {
    /// The images with text the native layer does not already carry.
    figures: Vec<crate::ocr::Figure>,
    /// Character-weighted confidence of everything recognised.
    confidence: Option<f32>,
    /// Whether the images gave any text the native layer does not already
    /// carry (and that could be placed): `false` when they held none, or
    /// only what the page's own text says, so that nothing read by OCR is
    /// reported as the page's text.
    recovered: bool,
}

/// The extent of the page's native text; the media box when there is none.
#[cfg(feature = "ocr")]
fn native_extent(doc: &PdfDocument, page: usize) -> Quad {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for s in doc.extract_visible_spans(page).unwrap_or_default() {
        let b = s.bbox;
        if s.text.trim().is_empty() || ![b.x, b.y, b.width, b.height].iter().all(|v| v.is_finite())
        {
            continue;
        }
        x0 = x0.min(b.x);
        y0 = y0.min(b.y);
        x1 = x1.max(b.x + b.width);
        y1 = y1.max(b.y + b.height);
    }
    if x0 <= x1 && y0 <= y1 {
        return Quad::from_xywh(x0, y0, x1 - x0, y1 - y0);
    }
    doc.get_page_media_box(page)
        .map(|(a, b, c, d)| Quad::from_xywh(a.min(c), b.min(d), (c - a).abs(), (d - b).abs()))
        .unwrap_or(Quad::from_xywh(0.0, 0.0, 0.0, 0.0))
}

/// A caller-supplied recogniser, shared between clones of the extractor.
#[cfg(feature = "ocr")]
#[derive(Clone)]
struct SharedImageOcr(std::sync::Arc<dyn crate::ocr::ImageOcr>);

#[cfg(feature = "ocr")]
impl std::fmt::Debug for SharedImageOcr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ImageOcr")
    }
}

impl Default for AutoExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoExtractor {
    /// Default extractor (`balanced` preset, `ExtractMode::Auto`).
    /// Infallible, no I/O, never downloads.
    #[must_use]
    pub fn new() -> Self {
        Self::with(AutoExtractOptions::balanced())
    }

    /// Never touches OCR/models at all (`ExtractMode::TextOnly`) — the
    /// `new(DisableOcr)` shape.
    #[must_use]
    pub fn text_only() -> Self {
        Self::with(AutoExtractOptions::fast())
    }

    /// Construct with explicit options.
    #[must_use]
    pub fn with(opts: AutoExtractOptions) -> Self {
        Self {
            opts,
            #[cfg(feature = "ocr")]
            engine: None,
        }
    }

    /// Recognise scanned pages and image regions with `engine` instead of
    /// the model-backed engine built from the model cache. The extractor
    /// then never looks for models, so any recogniser (another model, a
    /// service, a fixed script in a test) takes part in the same routing,
    /// placement and merging as the built-in one.
    #[cfg(feature = "ocr")]
    #[must_use]
    pub fn with_ocr_engine(mut self, engine: std::sync::Arc<dyn crate::ocr::ImageOcr>) -> Self {
        self.engine = Some(SharedImageOcr(engine));
        self
    }

    /// The active options.
    #[must_use]
    pub fn options(&self) -> &AutoExtractOptions {
        &self.opts
    }

    /// Model cache directory (dependency-free, cross-platform):
    /// `$PDF_OXIDE_MODEL_DIR` if set; else the platform cache base —
    /// Windows `%LOCALAPPDATA%` (or `%USERPROFILE%`), elsewhere
    /// `$XDG_CACHE_HOME` (or `$HOME/.cache`) — joined with
    /// `pdf_oxide/models`. Falls back to a relative `.cache/...` only
    /// when no base env var exists at all (review: `HOME` is
    /// typically unset on Windows).
    #[must_use]
    pub fn model_cache_dir() -> std::path::PathBuf {
        use std::path::PathBuf;
        if let Some(d) = std::env::var_os("PDF_OXIDE_MODEL_DIR") {
            return PathBuf::from(d);
        }
        #[cfg(windows)]
        let base = std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from);
        #[cfg(not(windows))]
        let base = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")));
        base.unwrap_or_else(|| PathBuf::from(".cache"))
            .join("pdf_oxide")
            .join("models")
    }

    /// **BUILD-TIME** model provisioning (`pdf-oxide models prefetch`,
    /// the Dockerfile `RUN`). Ensures the model cache dir exists and
    /// returns it. Idempotent, **never** errors on a missing network
    /// and is a no-op without the `ocr` feature (prefetch-only, no
    /// in-wheel bundling; graceful). With `ocr` the ONNX
    /// det+rec+dict (+ T1 SLANet/PP-DocLayout) fetch is wired by the
    /// T-models task; the build-time contract + cache layout exist now.
    pub fn prefetch_models(langs: &[OcrLanguage]) -> crate::Result<std::path::PathBuf> {
        let dir = Self::model_cache_dir();
        std::fs::create_dir_all(&dir).map_err(crate::error::Error::Io)?;
        #[cfg(feature = "ocr")]
        {
            let mut want: Vec<OcrLanguage> = langs.to_vec();
            if want.is_empty() {
                want.push(OcrLanguage::English);
            }
            // Shared, script-agnostic detector (downloaded once).
            Self::http_fetch(OcrLanguage::DET_URL, &dir.join("det.onnx"), OcrLanguage::DET_SHA256)?;
            for l in want {
                let s = l.spec();
                Self::http_fetch(&s.rec_url, &dir.join(&s.rec_file), &s.rec_sha256)?;
                // Cached as served, so it keeps matching its hash; the
                // recognizer adds PaddleOCR's trailing space class itself.
                Self::http_fetch(&s.dict_url, &dir.join(&s.dict_file), &s.dict_sha256)?;
            }
        }
        #[cfg(not(feature = "ocr"))]
        {
            let _ = langs; // OCR models are only usable with the `ocr` feature
        }
        Ok(dir)
    }

    /// One-shot English provisioning (back-compat / the common case) —
    /// equivalent to `prefetch_models(&[OcrLanguage::English])`.
    pub fn prefetch_models_default() -> crate::Result<std::path::PathBuf> {
        Self::prefetch_models(&[OcrLanguage::English])
    }

    /// Whether this build can actually **download** models — i.e. it
    /// was compiled with the `ocr` feature (which pulls the `ureq`
    /// fetcher). When `false`, [`prefetch_models`](Self::prefetch_models)
    /// only ensures the cache dir exists (no network). Callers (CLI,
    /// bindings) should warn instead of reporting a misleading success.
    #[must_use]
    pub fn prefetch_available() -> bool {
        cfg!(feature = "ocr")
    }

    /// Provision exactly the models **this** extractor's configured
    /// `ocr_languages` need — the languages flow from one config object
    /// into both download *and* extraction (no re-specifying).
    /// Unrecognised codes are skipped; empty → English.
    ///
    /// ```no_run
    /// # use pdf_oxide::extractors::{AutoExtractOptions, AutoExtractor};
    /// # fn f(doc: &pdf_oxide::document::PdfDocument) -> pdf_oxide::Result<()> {
    /// let opts = AutoExtractOptions::builder().ocr_languages(["chinese"]).build();
    /// let ae = AutoExtractor::with(opts);
    /// ae.prefetch()?;                 // downloads the Chinese pack (from opts)
    /// let page = ae.extract_page(doc, 0)?;
    /// # let _ = page; Ok(()) }
    /// ```
    pub fn prefetch(&self) -> crate::Result<std::path::PathBuf> {
        let mut langs: Vec<OcrLanguage> = self
            .opts
            .ocr_languages
            .iter()
            .filter_map(|s| OcrLanguage::from_code(s))
            .collect();
        if langs.is_empty() {
            langs.push(OcrLanguage::English);
        }
        Self::prefetch_models(&langs)
    }

    /// HTTP GET → file, verified against `sha256` (lowercase hex) before
    /// it is cached (atomic via a temporary). A cached file that
    /// matches is kept; one that does not is fetched again. The body is
    /// read up to [`MAX_MODEL_BYTES`]. `#[cfg(feature = "ocr")]` (download
    /// needs the `ureq` dep the `ocr` feature pulls in).
    #[cfg(feature = "ocr")]
    fn http_fetch(url: &str, dest: &std::path::Path, sha256: &str) -> crate::Result<()> {
        let hex = |bytes: &[u8]| -> String {
            use sha2::Digest;
            sha2::Sha256::digest(bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        };
        if std::fs::read(dest).is_ok_and(|cached| hex(&cached) == sha256) {
            return Ok(());
        }
        let ioerr = |m: String| crate::error::Error::Io(std::io::Error::other(m));
        let https = url
            .get(..6)
            .is_some_and(|scheme| scheme.eq_ignore_ascii_case("https:"));
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(std::time::Duration::from_secs(180)))
            .https_only(https)
            .build()
            .new_agent();
        let mut resp = agent
            .get(url)
            .call()
            .map_err(|e| ioerr(format!("prefetch GET {url}: {e}")))?;
        let buf = resp
            .body_mut()
            .with_config()
            .limit(MAX_MODEL_BYTES)
            .read_to_vec()
            .map_err(|e| ioerr(format!("prefetch read {url}: {e}")))?;
        let got = hex(&buf);
        if got != sha256 {
            return Err(ioerr(format!(
                "prefetch {url}: SHA-256 {got} does not match the pinned {sha256}"
            )));
        }
        crate::temporary_file::write_through_temporary(dest, |writer| {
            Ok(std::io::Write::write_all(writer, &buf)?)
        })
    }

    /// Air-gapped model manifest — real JSON
    /// `{det, languages:[{language,rec_file,dict_file,rec_url,dict_url}]}`
    /// for every supported [`OcrLanguage`] (via `pdf-oxide models
    /// manifest`). Static & network-free; the canonical source of the
    /// download URLs + cache-file layout for mirroring/verification.
    #[must_use]
    pub fn model_manifest() -> String {
        let langs = [
            OcrLanguage::English,
            OcrLanguage::Chinese,
            OcrLanguage::ChineseTraditional,
            OcrLanguage::Japanese,
            OcrLanguage::Korean,
            OcrLanguage::Arabic,
            OcrLanguage::Cyrillic,
            OcrLanguage::Latin,
            OcrLanguage::Devanagari,
            OcrLanguage::Tamil,
            OcrLanguage::Telugu,
            OcrLanguage::Kannada,
        ];
        let entries: Vec<serde_json::Value> = langs
            .iter()
            .map(|l| {
                let s = l.spec();
                serde_json::json!({
                    "language": l.code(),
                    "rec_file": s.rec_file,
                    "dict_file": s.dict_file,
                    "rec_url": s.rec_url,
                    "dict_url": s.dict_url,
                    "rec_sha256": s.rec_sha256,
                    "dict_sha256": s.dict_sha256,
                })
            })
            .collect();
        serde_json::json!({
            "detector": {
                "file": "det.onnx",
                "url": OcrLanguage::DET_URL,
                "sha256": OcrLanguage::DET_SHA256,
            },
            "languages": entries,
            "note": "Hebrew has no upstream PaddleOCR recognition model; \
                     the loader is ready if one is provided.",
        })
        .to_string()
    }

    /// Cheap whole-document classification preflight (no OCR).
    pub fn classify(&self, doc: &PdfDocument) -> crate::Result<DocumentClassification> {
        doc.classify_document()
    }

    // ── tier-1 simple: text / markdown / html ──

    /// Per-page text. `Auto`/`ForceOcr` route via classification; OCR is
    /// attempted only with the `ocr` feature and **always** falls back
    /// to native text + a `log::warn` if unavailable/failed (never
    /// crashes, never silent-empty — the reason is observable via
    /// [`extract_page`](Self::extract_page)).
    pub fn extract_text(&self, doc: &PdfDocument, page: usize) -> crate::Result<String> {
        // TextOnly is the cheapest path and must NOT classify —
        // classification pulls spans/images, defeating the stated
        // "fast" contract (review). `doc.extract_text` itself
        // fails closed on an encrypted-unauthenticated PDF (case L),
        // so the security invariant holds without classifying here.
        if matches!(self.opts.mode, ExtractMode::TextOnly) {
            return doc.extract_text(page);
        }
        // Auto/ForceOcr: classify (fails closed on encrypted, case L)
        // then route. `route` owns the OCR-vs-native decision and the
        // observable provenance.
        let cls = doc.classify_page(page)?;
        Ok(self.route(doc, page, &cls)?.0)
    }

    /// Resolve an OCR language code to its `(rec, dict)` filenames in
    /// the model cache dir. The detector (`det.onnx`) is shared and
    /// script-agnostic. English keeps the legacy `rec.onnx`/
    /// `en_dict.txt` names (back-compat); every other language uses
    /// `rec_<lang>.onnx` / `<lang>_dict.txt` — the layout
    /// `scripts/setup_ocr_models.sh <lang>…` produces. Aliases are
    /// normalised; an unknown code passes through as a file name only
    /// when it is a plain identifier — letters, digits and `_` — and is
    /// `None` otherwise. A code comes from caller configuration (JSON at the
    /// FFI and Python surface), and `dir.join` of an absolute or `..` path
    /// leaves the cache directory: `/tmp/evil` read `/tmp/evil_dict.txt`.
    #[cfg_attr(not(feature = "ocr"), allow(dead_code))]
    fn ocr_lang_files(lang: &str) -> Option<(String, String)> {
        // Single source of truth: the same [`OcrLanguage`] spec that
        // `prefetch_models` / `model_manifest` / the setup script use,
        // so the loader filenames always match what was provisioned
        // (e.g. Japanese → `rec_japan.onnx`, not `rec_japanese.onnx`).
        // Unknown codes pass through verbatim for forward-compat.
        match OcrLanguage::from_code(lang) {
            Some(l) => {
                let s = l.spec();
                Some((s.rec_file, s.dict_file))
            },
            None => {
                let other = lang.trim().to_ascii_lowercase();
                let plain = !other.is_empty()
                    && other
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_');
                plain.then(|| (format!("rec_{other}.onnx"), format!("{other}_dict.txt")))
            },
        }
    }

    /// Build an [`OcrEngine`](crate::ocr::OcrEngine) for the requested
    /// `ocr_languages` from the documented model cache dir
    /// ([`model_cache_dir`](Self::model_cache_dir):
    /// `$PDF_OXIDE_MODEL_DIR` / the platform cache; layout per
    /// `prefetch_models()` / `scripts/setup_ocr_models.sh`). PaddleOCR
    /// uses one recognition model per pass, so the first requested
    /// language whose models are present wins; English is the final
    /// fallback. `None` when no usable models exist → callers degrade
    /// to native text gracefully (never fail-loud — only security ops
    /// fail-closed). Non-English languages require the matching
    /// per-language models to be provisioned; scripts without a
    /// PaddleOCR ONNX model (e.g. Hebrew) are a provisioning limit,
    /// not a code defect — the loader is ready the moment a
    /// `rec_<lang>.onnx`/`<lang>_dict.txt` pair is dropped in.
    /// Simple OCR-language heuristic from the source PDF: when
    /// `ocr_languages` is unset, sample the document's own native text
    /// (this page, else page 0) and pick the dominant non-Latin script
    /// — so a scanned Chinese/Arabic/Cyrillic/Devanagari PDF whose
    /// other pages (or sparse layer) carry that script is OCR'd with
    /// the right model instead of the English default. `None` → English
    /// fallback (no clear non-Latin signal). Deliberately cheap and
    /// conservative — a hint, not a language classifier.
    #[cfg(feature = "ocr")]
    #[must_use]
    fn detect_ocr_language(doc: &PdfDocument, page: usize) -> Option<OcrLanguage> {
        let mut s = doc.extract_text(page).unwrap_or_default();
        if s.trim().is_empty() {
            s = doc.extract_text(0).unwrap_or_default();
        }
        if s.trim().is_empty() {
            return None;
        }
        Self::ocr_language_for_text(&s)
    }

    /// The OCR model for text in the script `s` is mostly written in, or
    /// `None` when no non-Latin script is clearly present.
    ///
    /// Kana mark Japanese even beside Han (Japanese writes both), and Hangul
    /// marks Korean: both used to be counted as nothing, so Japanese went to
    /// the Chinese model and Korean to English.
    #[cfg_attr(not(feature = "ocr"), allow(dead_code))]
    fn ocr_language_for_text(s: &str) -> Option<OcrLanguage> {
        let (mut han, mut kana, mut hangul, mut cyr, mut arab, mut deva) = (0usize, 0, 0, 0, 0, 0);
        let (mut tamil, mut telugu, mut kannada, mut latin) = (0usize, 0, 0, 0);
        for c in s.chars().take(8000) {
            match c {
                '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' => han += 1,
                '\u{3040}'..='\u{30FF}' | '\u{31F0}'..='\u{31FF}' => kana += 1,
                '\u{AC00}'..='\u{D7AF}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}' => {
                    hangul += 1
                },
                '\u{0400}'..='\u{04FF}' => cyr += 1,
                '\u{0600}'..='\u{06FF}' | '\u{0750}'..='\u{077F}' => arab += 1,
                '\u{0900}'..='\u{097F}' => deva += 1,
                '\u{0B80}'..='\u{0BFF}' => tamil += 1,
                '\u{0C00}'..='\u{0C7F}' => telugu += 1,
                '\u{0C80}'..='\u{0CFF}' => kannada += 1,
                'A'..='Z' | 'a'..='z' => latin += 1,
                _ => {},
            }
        }
        // Han with kana is Japanese text; the pair counts as one script.
        let (han, japanese) = if kana > 0 { (0, han + kana) } else { (han, 0) };
        let (n, lang) = [
            (han, OcrLanguage::Chinese),
            (japanese, OcrLanguage::Japanese),
            (hangul, OcrLanguage::Korean),
            (cyr, OcrLanguage::Cyrillic),
            (arab, OcrLanguage::Arabic),
            (deva, OcrLanguage::Devanagari),
            (tamil, OcrLanguage::Tamil),
            (telugu, OcrLanguage::Telugu),
            (kannada, OcrLanguage::Kannada),
        ]
        .into_iter()
        .max_by_key(|(n, _)| *n)?;
        // Require a real, non-incidental non-Latin presence.
        (n >= 4 && n * 2 >= latin).then_some(lang)
    }

    /// Build an OCR engine for `page` using this extractor's configured
    /// languages, or — when unset — a cheap script heuristic on the
    /// document's own native text (so a Chinese/Arabic/Cyrillic scan is
    /// not OCR'd with the English model; empty → the loader's English
    /// fallback). The single source of truth for the engine the
    /// Auto/ForceOcr router AND `extract_page`'s per-region split use
    /// (DRY — no divergent language selection).
    #[cfg(feature = "ocr")]
    #[must_use]
    fn build_ocr_engine(
        &self,
        doc: &PdfDocument,
        page: usize,
    ) -> Option<std::sync::Arc<dyn crate::ocr::ImageOcr>> {
        if let Some(supplied) = &self.engine {
            return Some(std::sync::Arc::clone(&supplied.0));
        }
        let req: Vec<String> = if !self.opts.ocr_languages.is_empty() {
            self.opts.ocr_languages.clone()
        } else {
            Self::detect_ocr_language(doc, page)
                .map(|l| vec![l.code().to_string()])
                .unwrap_or_default()
        };
        Self::load_ocr_engine(&req).map(|e| std::sync::Arc::new(e) as _)
    }

    #[cfg(feature = "ocr")]
    #[must_use]
    fn load_ocr_engine(langs: &[String]) -> Option<crate::ocr::OcrEngine> {
        Self::load_ocr_engine_in(&Self::model_cache_dir(), langs)
    }

    /// [`load_ocr_engine`](Self::load_ocr_engine) from the models in `dir`.
    #[cfg(feature = "ocr")]
    #[must_use]
    fn load_ocr_engine_in(
        dir: &std::path::Path,
        langs: &[String],
    ) -> Option<crate::ocr::OcrEngine> {
        let det = dir.join("det.onnx");
        if !det.is_file() {
            return None;
        }
        let mut tries: Vec<String> = langs
            .iter()
            .filter(|s| !s.trim().is_empty())
            .cloned()
            .collect();
        tries.push("english".to_string());
        for lang in tries {
            let Some((recf, dictf)) = Self::ocr_lang_files(&lang) else {
                log::warn!("OCR language {lang:?} is not a language code; skipped");
                continue;
            };
            let rec = dir.join(&recf);
            let dict = dir.join(&dictf);
            if !(rec.is_file() && dict.is_file()) && lang != "english" {
                // Asked for, not provisioned: the next language's models,
                // English last, read the page instead — said, not silent.
                crate::extractors::warnings::push_global_warning(
                    crate::extractors::warnings::Warning {
                        category: crate::extractors::warnings::WarningCategory::OcrModelMissing,
                        page: None,
                        message: format!(
                            "OCR language {lang:?}: {} or {} missing in {}; trying the next language",
                            recf,
                            dictf,
                            dir.display()
                        ),
                        spec_section: None,
                    },
                );
            }
            if rec.is_file() && dict.is_file() {
                if let Ok(e) = crate::ocr::OcrEngine::new(
                    &det,
                    &rec,
                    &dict,
                    crate::ocr::OcrConfig::document_scan(),
                ) {
                    return Some(e);
                }
            }
        }
        None
    }

    /// The single source of truth for the Auto/ForceOcr routing
    /// decision **and** its resulting provenance: returns the text plus
    /// the *actual* `(ExtractSource, ReasonCode)`. A native fallback
    /// after a failed / empty / not-compiled OCR is reported as
    /// [`ExtractSource::Fallback`], never mislabelled as
    /// [`ExtractSource::Ocr`] (review). Always falls back to
    /// native text with a precise `log::warn`; never crashes, never
    /// silent-empty. `cls` is the already-computed classification (the
    /// caller classifies once — no double work for the rich path).
    fn route(
        &self,
        doc: &PdfDocument,
        page: usize,
        cls: &PageClassification,
    ) -> crate::Result<(String, ExtractSource, ReasonCode, Option<f32>)> {
        let force = matches!(self.opts.mode, ExtractMode::ForceOcr)
            || self.opts.force_ocr_pages.contains(&page);
        let needs_ocr =
            force || matches!(cls.kind, PageKind::Scanned | PageKind::ImageText | PageKind::Mixed);
        if !needs_ocr {
            return Ok((doc.extract_text(page)?, ExtractSource::NativeText, cls.reason, None));
        }
        // Distinguish "OCR ran but produced nothing / errored" from
        // "OCR was unavailable (feature off / models absent)". Only the
        // former is `OcrLowConfidenceFallback`; the latter is
        // `OcrRequestedButUnavailable` per the `ReasonCode` docs
        // (review — the reason code was previously always
        // `OcrRequestedButUnavailable` even when OCR was attempted).
        #[allow(unused_mut)]
        let mut ocr_attempted = false;
        #[cfg(feature = "ocr")]
        {
            // The page needs OCR. Build an engine from the documented
            // model cache dir (`AutoExtractor::model_cache_dir()` —
            // `$PDF_OXIDE_MODEL_DIR` or the platform cache, populated by
            // `prefetch_models()` / `scripts/setup_ocr_models.sh`).
            // Language selection: explicit `ocr_languages` wins;
            // otherwise a cheap script heuristic on the document's own
            // native text picks the model (so a Chinese/Arabic/Cyrillic
            // scan is not OCR'd with the English model). Empty → the
            // loader's English fallback.
            //
            // A page that carries BOTH a usable native text layer AND
            // image region(s) (ImageText / Mixed) must be the UNION of
            // the two disjoint sources: the native layer (higher
            // fidelity, already reading-ordered) PLUS any text recovered
            // from the image — never the native text *replaced* by a
            // full-page OCR pass that re-renders and garbles the clean
            // vector glyphs. Only a genuinely scanned page (no usable
            // native layer) is fully OCR-driven. `ForceOcr` keeps its
            // "ignore native" contract and never merges.
            let native_layer = doc.extract_text(page).unwrap_or_default();
            let native_is_good = !native_layer.trim().is_empty()
                && doc.native_text_gate(page, &native_layer).is_none();
            let hybrid = !force
                && native_is_good
                && matches!(cls.kind, PageKind::ImageText | PageKind::Mixed);
            let options = crate::ocr::OcrExtractOptions::default();
            match self.build_ocr_engine(doc, page) {
                Some(engine) => {
                    // The text of the page and its confidence; `None` when the
                    // recogniser found no text at all.
                    let outcome: crate::Result<Option<(String, Option<f32>)>> = if hybrid {
                        // Native preserved verbatim; the text of each image is
                        // placed at that image, as lines, less what the native
                        // layer already carries.
                        self.hybrid_text(doc, page, &*engine, &native_layer, &options)
                    } else {
                        crate::ocr::ocr_page_with_confidence(doc, page, &*engine, &options).map(
                            |(text, confidence)| {
                                (!text.trim().is_empty()).then_some((text, confidence))
                            },
                        )
                    };
                    match outcome {
                        Ok(Some((text, confidence))) => {
                            let reason = ocr_result_reason(confidence);
                            return Ok((text, ExtractSource::Ocr, reason, confidence));
                        },
                        // OCR ran but yielded nothing / errored: warn
                        // precisely (attempted - NOT "unavailable").
                        Ok(None) => {
                            ocr_attempted = true;
                            log::warn!(
                                "auto-extract: OCR gave no text beyond the native text for page \
                                 {page} (kind={:?}); falling back to native text",
                                cls.kind
                            )
                        },
                        Err(e) => {
                            ocr_attempted = true;
                            log::warn!(
                                "auto-extract: OCR failed for page {page}: {e}; \
                                 falling back to native text"
                            )
                        },
                    }
                },
                None => log::warn!(
                    "auto-extract: page {page} (kind={:?}) needs OCR but \
                     no models in {} - run scripts/setup_ocr_models.sh or \
                     set PDF_OXIDE_MODEL_DIR; falling back to native text",
                    cls.kind,
                    Self::model_cache_dir().display()
                ),
            }
        }
        #[cfg(not(feature = "ocr"))]
        {
            log::warn!(
                "auto-extract: OCR unavailable (ocr feature not enabled) \
                 for page {page} (kind={:?}); falling back to native \
                 text (reason OcrRequestedButUnavailable)",
                cls.kind
            );
        }
        // The classifier wanted OCR but it is unavailable. Do NOT
        // blanket-label the native fallback "partial / OCR-unavailable":
        // if the native text we got is itself high-quality (passes the
        // T0.5 gate) the extraction is genuinely COMPLETE — trust the
        // gate over the routing guess. Only when the native fallback is
        // *also* poor is the result truly degraded. Without this a
        // misclassified text page reported `partial_success` /
        // `ocr_requested_but_unavailable` despite a perfect extraction
        // (cross-binding smoke).
        let native = doc.extract_text(page)?;
        if !native.trim().is_empty() && doc.native_text_gate(page, &native).is_none() {
            Ok((native, ExtractSource::NativeText, ReasonCode::NativeTextHighConfidence, None))
        } else {
            let reason = if ocr_attempted {
                // OCR genuinely ran but failed / produced no usable text.
                ReasonCode::OcrLowConfidenceFallback
            } else {
                // OCR was never run: feature off, or models absent.
                ReasonCode::OcrRequestedButUnavailable
            };
            Ok((native, ExtractSource::Fallback, reason, None))
        }
    }

    /// The recognised text of a hybrid page's images, placed on the page:
    /// one [`Figure`](crate::ocr::Figure) per image that has text the native
    /// layer does not already carry, its lines in page space and anchored for
    /// marked-content assembly. Shared by the text, Markdown, HTML and rich
    /// paths so all four position recovered image text identically.
    #[cfg(feature = "ocr")]
    fn recognise_hybrid(
        &self,
        doc: &PdfDocument,
        page: usize,
        engine: &dyn crate::ocr::ImageOcr,
        options: &crate::ocr::OcrExtractOptions,
    ) -> crate::Result<HybridOcr> {
        let recognition = crate::ocr::PageRecognition::run(doc, page, engine)?;
        let native = doc.extract_visible_spans(page)?;
        let figures = crate::ocr::new_figures(recognition.figures(options), &native);
        Ok(HybridOcr {
            confidence: recognition.confidence(),
            recovered: !figures.is_empty(),
            figures,
        })
    }

    /// The text of a hybrid page: the native text, with each figure's lines
    /// put where the figure is drawn. `None` when the images gave nothing
    /// beyond the native text (no text, or only text the page already
    /// carries): the result is then the native text and not OCR's.
    #[cfg(feature = "ocr")]
    fn hybrid_text(
        &self,
        doc: &PdfDocument,
        page: usize,
        engine: &dyn crate::ocr::ImageOcr,
        native: &str,
        options: &crate::ocr::OcrExtractOptions,
    ) -> crate::Result<Option<(String, Option<f32>)>> {
        let found = self.recognise_hybrid(doc, page, engine, options)?;
        if !found.recovered {
            return Ok(None);
        }
        Ok(Some((
            Self::text_with_figures(doc, page, native, &found.figures),
            found.confidence,
        )))
    }

    /// `native` with the lines of `figures` placed in its reading order;
    /// `native` itself when there are none. Matches `extract_text`'s options
    /// (tables on) so the native portion is what the plain path produces.
    #[cfg(feature = "ocr")]
    fn text_with_figures(
        doc: &PdfDocument,
        page: usize,
        native: &str,
        figures: &[crate::ocr::Figure],
    ) -> String {
        let extra: Vec<crate::model::TextSpan> =
            figures.iter().flat_map(|f| f.spans.clone()).collect();
        // The same assembly, and the same fallback that never loses the
        // recovered text, as `extract_text_with_ocr` uses.
        crate::ocr::text_with_extra_spans(doc, page, native, extra)
    }

    /// The spans OCR contributes to `page`'s Markdown and HTML: the lines of
    /// the images in addition to the native layer on a hybrid page, in
    /// place of the native layer on a scanned page or under `ForceOcr`
    /// (the contract `extract_text` keeps). `None` for any other page, when
    /// OCR is unavailable, or when nothing is recognised.
    #[cfg(feature = "ocr")]
    fn ocr_spans(&self, doc: &PdfDocument, page: usize) -> Option<OcrSpans> {
        if matches!(self.opts.mode, ExtractMode::TextOnly) {
            return None;
        }
        let cls = doc.classify_page(page).ok()?;
        let force = matches!(self.opts.mode, ExtractMode::ForceOcr)
            || self.opts.force_ocr_pages.contains(&page);
        if !(force || matches!(cls.kind, PageKind::Scanned | PageKind::ImageText | PageKind::Mixed))
        {
            return None;
        }
        let native = doc.extract_text(page).ok()?;
        let hybrid = !force
            && !native.trim().is_empty()
            && doc.native_text_gate(page, &native).is_none()
            && matches!(cls.kind, PageKind::ImageText | PageKind::Mixed);
        let engine = self.build_ocr_engine(doc, page)?;
        let options = crate::ocr::OcrExtractOptions::default();
        if hybrid {
            let found = self
                .recognise_hybrid(doc, page, &*engine, &options)
                .map_err(|e| log::warn!("auto-extract: OCR failed for page {page}: {e}"))
                .ok()?;
            let spans: Vec<crate::model::TextSpan> =
                found.figures.into_iter().flat_map(|f| f.spans).collect();
            (!spans.is_empty()).then_some(OcrSpans::Add(spans))
        } else {
            let spans = crate::ocr::PageRecognition::run(doc, page, &*engine)
                .and_then(|recognition| recognition.spans(&options))
                .map_err(|e| log::warn!("auto-extract: OCR failed for page {page}: {e}"))
                .ok()?;
            (!spans.is_empty()).then_some(OcrSpans::Replace(spans))
        }
    }

    /// Per-page Markdown (reuses the existing converter — DRY; no
    /// forked renderer). Mirrors the CLI `markdown` subcommand.
    pub fn extract_markdown(&self, doc: &PdfDocument, page: usize) -> crate::Result<String> {
        // Auto mode: same contract as text. A hybrid page gives its native
        // Markdown PLUS the text recovered from its images, positioned in
        // reading order (never replacing the native layer); a scanned page
        // gives the recognised text; any other page, and the no-`ocr` build,
        // gives the native Markdown.
        #[cfg(feature = "ocr")]
        match self.ocr_spans(doc, page) {
            Some(OcrSpans::Add(spans)) => {
                return doc.to_markdown_with_extra_spans(
                    page,
                    &spans,
                    &ConversionOptions::default(),
                );
            },
            Some(OcrSpans::Replace(spans)) => {
                return doc.to_markdown_replacing_spans(page, spans, &ConversionOptions::default());
            },
            None => {},
        }
        doc.to_markdown(page, &ConversionOptions::default())
    }

    /// Per-page HTML (reuses the existing converter — DRY).
    pub fn extract_html(&self, doc: &PdfDocument, page: usize) -> crate::Result<String> {
        // Auto mode: as `extract_markdown` - native HTML plus positioned
        // image-region OCR on a hybrid page, the recognised text on a scanned
        // one, native HTML otherwise.
        #[cfg(feature = "ocr")]
        match self.ocr_spans(doc, page) {
            Some(OcrSpans::Add(spans)) => {
                return doc.to_html_with_extra_spans(page, &spans, &ConversionOptions::default());
            },
            Some(OcrSpans::Replace(spans)) => {
                return doc.to_html_replacing_spans(page, spans, &ConversionOptions::default());
            },
            None => {},
        }
        doc.to_html(page, &ConversionOptions::default())
    }

    /// Whole-document text (the common LLM/RAG case), reading-ordered
    /// per page.
    pub fn extract_document_text(&self, doc: &PdfDocument) -> crate::Result<String> {
        let n = doc.page_count()?;
        let mut out = String::new();
        for p in 0..n {
            if p > 0 {
                out.push_str("\n\n");
            }
            out.push_str(&self.extract_text(doc, p)?);
        }
        Ok(out)
    }

    /// Whole-document Markdown.
    pub fn extract_document_markdown(&self, doc: &PdfDocument) -> crate::Result<String> {
        let n = doc.page_count()?;
        let mut out = String::new();
        for p in 0..n {
            if p > 0 {
                out.push_str("\n\n");
            }
            out.push_str(&self.extract_markdown(doc, p)?);
        }
        Ok(out)
    }

    // ── tier-2 rich: per-region + typed reasons ──

    /// Rich per-page extraction: classified text + per-region results,
    /// each with a 4-point bbox and a typed [`ReasonCode`] — **never a
    /// bare empty string** (the #1 user-pain fix). Reading-order region
    /// granularity (per-image-region OCR / image-table reconstruction)
    /// is layered by the OCR pipeline tasks without changing this
    /// surface.
    pub fn extract_page(&self, doc: &PdfDocument, page: usize) -> crate::Result<PageExtraction> {
        let cls = doc.classify_page(page)?;

        // Hybrid page (`PageKind::ImageText`/`Mixed` = a native
        // text layer AND an image that may carry its own text): emit
        // TRUTHFUL per-source regions — a `NativeText` region for the
        // text layer plus an `Ocr` region for text recovered from the
        // image — and assemble `text` as their merge. The generic path
        // below emits ONE region whose `source` is *inferred from
        // `cls.kind`*, which mislabelled the native text as `Ocr` and
        // (via the old HybridPage either/or in `extract_text_with_ocr`)
        // silently dropped the in-image text — you could not "extract
        // both". Fully `ocr`-gated; non-hybrid pages are unchanged.
        #[cfg(feature = "ocr")]
        {
            if matches!(cls.kind, PageKind::ImageText | PageKind::Mixed)
                && !matches!(self.opts.mode, ExtractMode::TextOnly)
            {
                let native = doc.extract_text(page).unwrap_or_default();
                let options = crate::ocr::OcrExtractOptions::default();
                let found = self
                    .build_ocr_engine(doc, page)
                    .and_then(|e| {
                        self.recognise_hybrid(doc, page, &*e, &options)
                            .map_err(|err| {
                                log::warn!("auto-extract: OCR failed for page {page}: {err}")
                            })
                            .ok()
                    })
                    .filter(|f| f.recovered);
                let mut regions = Vec::new();
                if !native.trim().is_empty() {
                    let nr = if doc.native_text_gate(page, &native).is_none() {
                        ReasonCode::NativeTextHighConfidence
                    } else {
                        ReasonCode::Ok
                    };
                    regions.push(Region {
                        bbox: native_extent(doc, page),
                        kind: RegionKind::Text,
                        text: native.clone(),
                        table: None,
                        confidence: cls.confidence,
                        source: ExtractSource::NativeText,
                        reason: nr,
                    });
                }
                if let Some(found) = found.as_ref() {
                    for figure in &found.figures {
                        regions.push(Region {
                            bbox: Quad::from_xywh(
                                figure.bbox.x,
                                figure.bbox.y,
                                figure.bbox.width,
                                figure.bbox.height,
                            ),
                            kind: RegionKind::Figure,
                            text: crate::ocr::spans_text(&figure.spans),
                            table: None,
                            confidence: cls.confidence,
                            source: ExtractSource::Ocr,
                            reason: ReasonCode::Ok,
                        });
                    }
                }
                if !regions.is_empty() {
                    // The same text `extract_text` gives: the figures' lines
                    // placed where the figures are drawn.
                    let text = match found.as_ref() {
                        Some(f) => Self::text_with_figures(doc, page, &native, &f.figures),
                        None => native.clone(),
                    };
                    let ocr_used = found.is_some();
                    let status = if text.trim().is_empty() {
                        ExtractionStatus::NoTextRecovered
                    } else {
                        ExtractionStatus::Complete
                    };
                    return Ok(PageExtraction {
                        page,
                        kind: cls.kind,
                        text,
                        regions,
                        confidence: cls.confidence,
                        reason: ReasonCode::Ok,
                        ocr_used,
                        status,
                    });
                }
                // No content recovered → fall through to the generic
                // (precise Fallback / NoTextRecovered) path.
            }
        }

        // Use `route()`'s ACTUAL provenance instead of re-deriving
        // source/reason from `cls.kind` + `cfg!(ocr)` + text-emptiness.
        // The old heuristic mislabelled an OCR-attempted-but-failed
        // native fallback as `source=Ocr, reason=Ok` and computed
        // `ocr_used` from the feature flag rather than real usage
        // (review). `route()` is the single source of truth and
        // already returns the truthful `(text, source, reason)`;
        // `TextOnly` keeps its classify-free fast path (mirrors
        // `extract_text`). `ocr_used` is now a fact: OCR text was used.
        let (text, source, reason, ocr_confidence) =
            if matches!(self.opts.mode, ExtractMode::TextOnly) {
                (doc.extract_text(page)?, ExtractSource::NativeText, cls.reason, None)
            } else {
                self.route(doc, page, &cls)?
            };
        // OCR'd text carries the OCR's own confidence, not the classifier's.
        let confidence = ocr_confidence.unwrap_or(cls.confidence);
        let ocr_used = source == ExtractSource::Ocr;
        let bbox = doc
            .get_page_media_box(page)
            .map(|(x0, y0, x1, y1)| {
                Quad::from_xywh(x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs())
            })
            .unwrap_or(Quad::from_xywh(0.0, 0.0, 0.0, 0.0));
        // A high-confidence native text result is COMPLETE, not partial
        // — `NativeTextHighConfidence` is a success reason, same as `Ok`
        // (do not report `partial_success` for a full extraction).
        let status = if text.trim().is_empty() {
            ExtractionStatus::NoTextRecovered
        } else if matches!(reason, ReasonCode::Ok | ReasonCode::NativeTextHighConfidence) {
            ExtractionStatus::Complete
        } else {
            ExtractionStatus::PartialSuccess
        };
        let region = Region {
            bbox,
            kind: RegionKind::Text,
            text: text.clone(),
            table: None,
            confidence,
            source,
            reason,
        };
        Ok(PageExtraction {
            page,
            kind: cls.kind,
            text,
            regions: vec![region],
            confidence,
            reason,
            ocr_used,
            status,
        })
    }

    /// Rich whole-document extraction (per-page — never a forced doc
    /// mode, case Q) + aggregate status + `pages_needing_ocr`.
    pub fn extract_document(&self, doc: &PdfDocument) -> crate::Result<DocumentExtraction> {
        let n = doc.page_count()?;
        let mut pages = Vec::with_capacity(n);
        let mut need = Vec::new();
        for p in 0..n {
            let pe = self.extract_page(doc, p)?;
            if matches!(pe.kind, PageKind::Scanned | PageKind::ImageText | PageKind::Mixed) {
                need.push(p);
            }
            pages.push(pe);
        }
        let any_text = pages.iter().any(|p| !p.text.trim().is_empty());
        let all_ok = pages
            .iter()
            .all(|p| matches!(p.reason, ReasonCode::Ok | ReasonCode::NativeTextHighConfidence));
        let status = if !any_text {
            ExtractionStatus::NoTextRecovered
        } else if all_ok {
            ExtractionStatus::Complete
        } else {
            ExtractionStatus::PartialSuccess
        };
        Ok(DocumentExtraction {
            pages,
            status,
            pages_needing_ocr: need,
        })
    }
}

#[cfg(test)]
#[path = "_tests/auto__tests.rs"]
mod tests;

#[cfg(test)]
#[path = "_tests/auto__vector_artwork_is_not_a_scan_tests.rs"]
mod vector_artwork_is_not_a_scan_tests;
