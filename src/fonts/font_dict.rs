//! Font dictionary parsing.
//!
//! This module handles parsing of PDF font dictionaries and encoding information.
//! Fonts in PDF can have various encodings, and the ToUnicode CMap provides the
//! most accurate character-to-Unicode mapping.

use super::adobe_glyph_list::ADOBE_GLYPH_LIST;
use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::fonts::cmap::LazyCMap;
use crate::fonts::TrueTypeCMap;
use crate::model::FontWeight;
use crate::object::Object;
use std::collections::HashMap;
use std::sync::Arc;

/// How far, in ems, the ink of a reader's substitute face for a
/// non-embedded standard font may stand past the font metrics' glyph box.
const SUBSTITUTE_FACE_INK_MARGIN_EM: f32 = 0.05;

/// What a font's `/BaseFont` name says about it, read once per font — see
/// [`FontInfo::name_flags`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NameFlags {
    /// A simple font whose name declares a GB codepage — see
    /// `unicode_decode::font_declares_gb_codepage`.
    pub gb_codepage: bool,
    /// The synthetic font OCR text layers use (`GlyphLessFont`).
    pub glyphless: bool,
    /// The name marks a fixed-pitch face (Courier, Consolas, *Mono*, *Fixed*).
    pub monospace_name: bool,
}

impl NameFlags {
    fn of(font: &FontInfo) -> Self {
        // A Type 3 font's name only identifies it: it draws its own glyphs, and its
        // descriptor's flags say what its pitch is.
        let named = font.subtype != "Type3";
        let upper = font.base_font.to_uppercase();
        Self {
            gb_codepage: crate::fonts::unicode_decode::name_declares_gb_codepage(font),
            glyphless: named && upper.contains("GLYPHLESS"),
            monospace_name: named
                && (upper.contains("COURIER")
                    || upper.contains("CONSOLAS")
                    || upper.contains("MONO")
                    || upper.contains("FIXED")),
        }
    }
}

/// Name-derived Standard-14 classification of a font, resolved once and
/// memoized (see [`FontInfo::std14_memo`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Std14Flags {
    /// Font is one of the Times family.
    pub is_times: bool,
    /// Font is one of the Courier (monospace) family.
    pub is_courier: bool,
    /// Font name carries a Bold marker.
    pub is_bold: bool,
    /// Font name carries a BoldItalic marker.
    pub is_bold_italic: bool,
    /// Font is one of the Helvetica family.
    pub is_helvetica: bool,
    /// Font name carries an Italic marker.
    pub is_italic: bool,
}

/// What an embedded sfnt program says about its own face.
#[derive(Debug, Clone, Copy)]
struct EmbeddedProgramStyle {
    /// `OS/2.usWeightClass`, 400 when the table is absent.
    weight_class: u16,
    /// `fsSelection` BOLD or `macStyle` bold.
    bold: bool,
    /// `fsSelection` ITALIC / OBLIQUE, `macStyle` italic, or a slanted `post` angle.
    italic: bool,
}

/// The name a font is held under when it names itself nowhere: a font
/// dictionary with no `/BaseFont`, as a Type 3 font has none (ISO 32000-1:2008
/// Table 112), and neither a `/Name` nor a font descriptor's `/FontName`. No
/// name of a face: every such font has it, so it tells none apart.
pub(crate) const UNNAMED_FONT: &str = "Unknown";

/// Font information extracted from a PDF font dictionary.
#[derive(Debug, Clone)]
pub struct FontInfo {
    /// Base font name (e.g., "Times-Roman", "Helvetica-Bold")
    pub base_font: String,
    /// Font subtype (e.g., "Type1", "TrueType", "Type0")
    pub subtype: String,
    /// Encoding information
    pub encoding: Encoding,
    /// ToUnicode CMap (character code to Unicode mapping)
    /// Lazily parsed on first character lookup for improved performance
    pub to_unicode: Option<LazyCMap>,
    /// Font weight from FontDescriptor (400 = normal, 700 = bold)
    pub font_weight: Option<i32>,
    /// Font descriptor flags (bit field)
    /// Bit 1: FixedPitch, Bit 2: Serif, Bit 3: Symbolic, Bit 4: Script,
    /// Bit 6: Nonsymbolic, Bit 7: Italic
    /// ISO 32000-1:2008 Table 123 (`docs/spec/pdf.md:19454`), whose bit
    /// positions are 1-based. "Table 5.20" was a PDF Reference 1.7 number and
    /// has no occurrence in ISO 32000-1.
    pub flags: Option<i32>,
    /// Stem thickness (vertical) from FontDescriptor (used for weight inference)
    /// PDF Spec: ISO 32000-1:2008, Section 9.6.2
    /// Typical values: <80 = light, 80-110 = normal/medium, >110 = bold
    pub stem_v: Option<f32>,
    /// Ascent above the baseline (fraction of em, from FontDescriptor /Ascent).
    /// Converted from PDF's 1/1000-em units to a fraction of em (raw value ÷ 1000).
    /// Defaults to 0.95 when the font descriptor is absent (matching Poppler's fallback).
    pub ascent: f32,
    /// Descent below the baseline (fraction of em, from FontDescriptor /Descent).
    /// Converted from PDF's 1/1000-em units to a fraction of em; always ≤ 0.
    /// Defaults to -0.35 when the font descriptor is absent (matching Poppler's fallback).
    pub descent: f32,
    /// The font's own `/Ascent` as a fraction of the em: the font
    /// descriptor's value ÷ 1000, or the built-in metric of a standard 14
    /// font. `None` when the font gives neither and [`Self::ascent`] is the
    /// library's default.
    pub declared_ascent: Option<f32>,
    /// The font's own `/Descent` as a fraction of the em, as the descriptor
    /// writes it (÷ 1000; a producer may write it positive, which
    /// [`Self::descent`] corrects and this keeps), or the built-in metric of
    /// a standard 14 font. `None` when the font gives neither and
    /// [`Self::descent`] is the library's default.
    pub declared_descent: Option<f32>,
    /// Embedded TrueType font data (from FontFile2 stream)
    /// Shared via Arc to avoid expensive cloning
    pub embedded_font_data: Option<Arc<Vec<u8>>>,
    /// Lazily-extracted TrueType cmap table (GID to Unicode mappings).
    /// Used as fallback when ToUnicode CMap is missing.
    /// Initialized on first access via `truetype_cmap()` accessor to avoid
    /// the 10-25ms per-font extraction cost when ToUnicode resolves all chars.
    pub truetype_cmap: std::sync::OnceLock<Option<TrueTypeCMap>>,
    /// Lazily-extracted embedded TrueType/CFF `post`-table glyph names,
    /// indexed by GID. `None` element = no name for that GID (post format 3,
    /// or the glyph name table is absent). Used by §9.10.2 Priority 3c
    /// fallback in `decode_char_to_unicode`: when `truetype_cmap.get_unicode`
    /// misses, we try this glyph name via `glyph_name_to_unicode` (AGL +
    /// `uniXXXX`/`uXXXXX` synth) before falling through to the hardcoded
    /// `gid_to_standard_glyph_name` ASCII map and CID-as-Unicode last
    /// resort. Resolves `•` → `❍` substitution and `fi`/`fl` ligature
    /// corruption on Identity-H subset fonts without `CIDToGIDMap`.
    ///
    pub embedded_glyph_names: std::sync::OnceLock<Option<Vec<Option<String>>>>,
    /// Set once a CID of this Identity-ordered font has been read as a
    /// Unicode code point: §9.10.2's methods failed, the font program had no
    /// name for the glyph, and the reading is a guess the extractor reports.
    pub cid_unicode_guessed: std::sync::OnceLock<()>,
    /// Whether this font's codes are glyph ids: an embedded TrueType CIDFont
    /// with no /ToUnicode and no /CIDToGIDMap stream whose /W CIDs number
    /// the program's glyphs densely from 1 (§9.7.4.2). A code §9.10.2
    /// cannot map is then extracted as U+FFFD, not as the code point.
    /// Decided once, on first use.
    pub cid_codes_are_glyph_ids: std::sync::OnceLock<bool>,
    /// Whether a Type0 font's CIDFont carries the /FontDescriptor Table 117
    /// requires: the description of the face it names.
    pub cid_font_described: bool,
    /// Whether the font's descriptor names a font program (`/FontFile`,
    /// `/FontFile2` or `/FontFile3`), or cannot be read to tell, whether
    /// or not the program loaded. A font that names one is drawn by it, so
    /// the built-in metrics of a standard 14 font do not describe its glyphs.
    pub names_font_program: bool,
    /// Whether this font has an embedded TrueType font (FontFile2).
    /// Controls whether lazy truetype_cmap extraction is attempted.
    pub is_truetype_font: bool,
    /// CID to GID mapping (Type0 fonts only, Phase 3)
    /// Converts Character IDs in the PDF to Glyph IDs in the embedded font
    /// Used to look up Unicode values via the TrueType cmap table
    /// Phase 3: Enables CFF/OpenType support via CIDToGIDMap parsing
    pub cid_to_gid_map: Option<CIDToGIDMap>,
    /// CIDFont character collection info (Type0 fonts only)
    /// Identifies the character set (e.g., Adobe-Japan1, Adobe-GB1)
    pub cid_system_info: Option<CIDSystemInfo>,
    /// CIDFont subtype ("CIDFontType0" for CFF, "CIDFontType2" for TrueType)
    pub cid_font_type: Option<String>,
    /// `FontMatrix[a]` element — scales glyph-space widths to text-space units.
    /// Standard Type1/TrueType: 0.001 (widths in 1/1000 em).
    /// Type3 with `FontMatrix [1 0 0 1 0 0]`: 1.0 (widths already in text-space units).
    /// `advance_in_text_space = width × font_matrix_a × font_size`
    pub font_matrix_a: f32,
    /// For a Type 3 font whose `FontMatrix` is not the standard 1/1000 em
    /// scale, the height of its glyphs in text space per unit of font size:
    /// the `FontBBox` height mapped through the matrix's vertical scale
    /// (§9.2.4, §9.6.5). Such a font's glyphs are drawn under the font
    /// matrix, so `Tfs` alone does not give their size: a font with
    /// `FontMatrix [1 0 0 -1 0 0]` set at `Tf 1` under a 0.12 scale draws
    /// glyphs 80 units tall about 9.6 pt high, not 0.12 pt. `None` for
    /// every other font, and where the box or matrix is unusable.
    pub type3_em: Option<f32>,
    /// Character widths in 1000ths of em (PDF units)
    /// For simple fonts (Type1, TrueType): array indexed by (char_code - first_char)
    /// PDF Spec: ISO 32000-1:2008, Section 9.7.4
    pub widths: Option<Vec<f32>>,
    /// First character code covered by widths array
    /// Used to map character codes to width array indices
    pub first_char: Option<u32>,
    /// Last character code covered by widths array
    pub last_char: Option<u32>,
    /// Default width for characters not in widths array (in 1000ths of em)
    /// Typical values: 500-600 for proportional fonts, 600 for monospace
    pub default_width: f32,
    /// CID to width mapping for Type0 (CIDFont) fonts
    /// Per PDF Spec ISO 32000-1:2008, Section 9.7.4.3
    /// Widths in 1000ths of em. Uses HashMap for sparse CID distributions.
    pub cid_widths: Option<HashMap<u16, f32>>,
    /// Default width for CIDs not in cid_widths (Type0 fonts only)
    /// Per PDF Spec: default is 1000 if /DW not specified
    pub cid_default_width: f32,
    /// Whether /DW was explicitly present in the CIDFont dictionary.
    /// Used by has_explicit_widths() and get_glyph_width() to distinguish
    /// a spec-default 1000 from an authored 1000 (F14/F15 fix).
    pub has_explicit_dw: bool,
    /// Multi-character encoding map for compound glyph names (e.g. f_f → "ff")
    /// Stores mappings from character code to multi-char strings
    pub multi_char_map: HashMap<u8, String>,
    /// CFF byte_code → glyph_id mapping for embedded CFF subset fonts.
    /// Allows direct glyph rendering without Unicode cmap.
    ///
    /// Not filled by [`FontInfo::from_dict`], which leaves the map to be built
    /// when first read: read [`FontInfo::cff_gid_map`]. A font built field by
    /// field keeps the map set here.
    pub cff_gid_map: Option<HashMap<u8, u16>>,
    /// CID → GID mapping read from a **CID-keyed** CFF's charset.
    ///
    /// ISO 32000-1:2008 §9.7.4.2 (`docs/spec/pdf.md`:18641-18644): when the
    /// embedded CFF's Top DICT uses CIDFont operators, "the CIDs shall be used
    /// to determine the GID value for the glyph procedure using the charset
    /// table in the CFF program" — and the NOTE at :18646 warns the two "may
    /// differ". `None` means the font is not CID-keyed, in which case the same
    /// clause (:18649-18650) says the CIDs are the GIDs.
    pub cff_cid_to_gid: Option<HashMap<u16, u16>>,
    /// Code → CID mapping of a Type0 font whose `/Encoding` is an embedded
    /// CMap stream (§9.7.5). `None` for Identity-H/V, for a predefined CMap
    /// name, and for simple fonts: there the code is the CID (or there is no
    /// CID at all). The renderer resolves `/CIDToGIDMap` and `/W` through
    /// [`FontInfo::cid_for_code`], which consults this first.
    pub encoding_cmap: Option<std::sync::Arc<super::cmap::CidCMap>>,
    /// Pre-computed byte→char lookup for simple (non-Type0) fonts.
    /// Index by byte value (0-255). '\0' means "use full char_to_unicode fallback".
    /// Built lazily on first text decode. Avoids per-byte HashMap lookups.
    pub byte_to_char_table: std::sync::OnceLock<[char; 256]>,
    /// Lookup tables derived from this font's fields on first use, for the
    /// lookups text extraction makes once per glyph. Not part of the font's
    /// description: build a `FontInfo` with `Default::default()` here.
    #[doc(hidden)]
    pub glyph_tables: GlyphTables,
    /// No longer read: the font's own lookups remember codes past their
    /// per-code table in a table of their own. Kept so that code building a
    /// `FontInfo` field by field still compiles.
    ///
    /// Formerly: per-font memo of `char_to_unicode`. Type0/CID fonts have no
    /// `byte_to_char_table`, so without this each glyph re-runs the decode
    /// cascade. `Arc<Mutex<…>>` keeps `FontInfo: Clone` (clones share the memo).
    /// Each entry also records what the decode found to report (a code read
    /// by guess, or one with no Unicode value), so a memo hit is reported
    /// like the first decode.
    pub type0_unicode_memo:
        std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u32, (Option<String>, u8)>>>,
    /// Pre-computed byte→width lookup for simple (non-Type0) fonts.
    /// Index by byte value (0-255). Built lazily on first advance_position call.
    /// Eliminates per-byte bounds check and subtraction in get_glyph_width.
    pub byte_to_width_table: std::sync::OnceLock<[f32; 256]>,
    /// Memo of [`FontInfo::get_font_weight`]. The name-based fallback lowercases
    /// `base_font` and runs a dozen substring searches; text extraction asks for
    /// the weight once per glyph, where the answer is loop-invariant.
    pub weight_memo: std::sync::OnceLock<FontWeight>,
    /// Memo of [`FontInfo::is_italic`] — same per-glyph hot path as `weight_memo`.
    pub italic_memo: std::sync::OnceLock<bool>,
    /// Memo of the Standard-14 name classification. `get_standard_font_width`
    /// is called per glyph and otherwise re-strips the subset prefix and
    /// re-scans a 15-name table every time.
    pub std14_memo: std::sync::OnceLock<Option<Std14Flags>>,
    /// Memo of [`FontInfo::name_flags`]: facts read off `/BaseFont` that the
    /// text extractor asked once per text run — uppercasing and scanning the
    /// name, and GBK-decoding it — though the answer is fixed per font.
    pub name_flags_memo: std::sync::OnceLock<NameFlags>,
    /// Memo of [`FontInfo::get_space_glyph_width`]: the space's advance is
    /// fixed per font, and word-gap tests ask for it at every gap.
    pub space_width_memo: std::sync::OnceLock<f32>,
    /// Raw `/Differences` glyph names retained by character code (simple fonts).
    /// Populated alongside the `Encoding::Custom` map during `parse_encoding`,
    /// but unlike the Custom map (which stores the *resolved* char) this keeps the
    /// authoritative glyph *name* the writer assigned via the encoding dictionary's
    /// `/Differences` array (ISO 32000-1 §9.6.6.1, Table 114). Used by
    /// `glyph_name_for_code` to recover punctuation (`period`/`comma`/`hyphen`/
    /// `minus`) when an upstream decode yields a non-sensible symbol — see the
    /// glyph-name-gated interceptions in `char_to_unicode`.
    pub diff_glyph_names: HashMap<u8, String>,
    /// The `/BaseEncoding` name of the font's encoding dictionary, when it
    /// names one (§9.6.6.1, Table 114): `/Differences` modify this encoding,
    /// and a code they leave out keeps its glyph.
    pub base_encoding: Option<String>,
    /// Writing mode resolved from this font's encoding and (when available)
    /// from the embedded CMap stream's `/WMode` directive.
    ///
    /// - `0` (default): horizontal writing — glyph advance along x-axis.
    /// - `1`: vertical writing (tategaki) — glyph advance along y-axis with
    ///   per-CID vertical-origin offset applied per glyph.
    ///
    /// Resolution rules (highest precedence first):
    /// 1. The embedded CMap stream's `/WMode` directive when one is parsed
    ///    (via `LazyCMap::wmode()` on the encoding's CMap).
    /// 2. Predefined PDF CMap name ending in `-V` (Identity-V, UniJIS-UTF16-V,
    ///    UniGB-UTF16-V, UniCNS-UTF16-V, UniKS-UTF16-V) or the bare legacy
    ///    `V`. The original encoding name is retained even when the
    ///    `Encoding` enum collapses `Identity-H`/`Identity-V` into
    ///    `Encoding::Identity`.
    /// 3. Otherwise `0`.
    pub wmode: u8,
    /// Per-CID vertical-writing metrics parsed from the CIDFont's `/W2`
    /// array (ISO 32000-1 §9.7.4.3). `None` for horizontal-only fonts so
    /// they pay no allocation/hash-lookup cost.
    pub cid_vertical_metrics: Option<HashMap<u16, VerticalMetrics>>,
    /// Default vertical metrics for CIDs not covered by `cid_vertical_metrics`.
    /// Parsed from `/DW2` (defaults to [`VerticalMetrics::SPEC_DEFAULT`] when
    /// `/DW2` is absent). Held by value because the struct is `Copy`.
    pub cid_default_vertical_metrics: VerticalMetrics,
    /// `Some(collection)` when this is a Type0 CIDFont referencing one of
    /// Adobe's predefined CJK base names (`Ryumin-Light`, `GothicBBB-Medium`,
    /// `STSong-Light`, `MHei-Medium`, `HYSMyeongJo-Medium`, …), has no
    /// embedded font program (no `/FontFile{,2,3}` key on either the Type0
    /// wrapper's or the CIDFont descendant's descriptor), AND uses an
    /// Identity charcode→CID `/Encoding` (Identity-H/V or an
    /// Adobe-collection identity CMap stream). ISO 32000-2 §9.7.5.2 requires
    /// a conforming reader to supply glyphs for these character collections;
    /// the renderer consults this field to route the paint through a bundled
    /// covering font (see [`super::predefined_cidfont`]) and convert each CID
    /// through the appropriate [`super::cid_mappings`] table to a Unicode
    /// code point. The collection follows the descendant's `/CIDSystemInfo`
    /// Ordering when it names a known collection, falling back to the
    /// name-derived collection for Identity/unknown orderings.
    ///
    /// `None` for every other font, including:
    /// - Type0 fonts whose CIDFont declares an embedded program — even when
    ///   that program fails to load/decode, substitution would mask the
    ///   decode defect; the failure is logged instead;
    /// - Type0 fonts with a non-Identity predefined CMap (`90ms-RKSJ-H`,
    ///   `GBK-EUC-H`, …) whose charcodes are raw legacy multi-byte values,
    ///   not CIDs — unsupported until a charcode→CID CMap pass is wired;
    /// - Type0 fonts whose base name is not in the predefined registry (we
    ///   cannot safely guess a substitution);
    /// - Simple Type1 / TrueType fonts.
    pub cjk_substitution: Option<super::predefined_cidfont::CharacterCollection>,
    /// The descriptor's `/MissingWidth` when it states one (Table 122): the
    /// width of a code outside FirstChar..LastChar in a font with `/Widths`.
    pub missing_width: Option<f32>,
    /// Diagnostics loading this font raised into its document that the font
    /// cannot be asked for again, such as an `/Encoding` naming no CMap of
    /// Table 118. A font served from a cache to another document replays
    /// them there (`load_diagnostics`).
    pub load_warnings: Vec<crate::extractors::warnings::Warning>,
}

/// The most bytes of glyph outlines one font face keeps for reuse, in the
/// renderer's outline caches and a Type 1 program's interpreted glyphs. A
/// glyph past it is outlined for the show that draws it and not kept, so the
/// font's charge to a byte-budgeted cache ([`FontInfo::retained_bytes`]) is
/// fixed when it is cached and never grows.
pub(crate) const GLYPH_OUTLINES_MAX_BYTES: usize = 256 << 10;

/// The most bytes of glyph outlines the whole process keeps for reuse, over
/// every face of every open document: a document drawing hundreds of embedded
/// fonts keeps at most this much, not [`GLYPH_OUTLINES_MAX_BYTES`] for each.
/// A face's share is given back when the face is dropped.
pub(crate) const GLYPH_OUTLINES_PROCESS_MAX_BYTES: usize = 32 << 20;

static GLYPH_OUTLINES_IN_PROCESS: ByteBudget = ByteBudget(std::sync::atomic::AtomicUsize::new(0));

/// The outline bytes one face keeps: within [`GLYPH_OUTLINES_MAX_BYTES`] for
/// the face and [`GLYPH_OUTLINES_PROCESS_MAX_BYTES`] for the process, whose
/// share is given back when the face is dropped.
#[derive(Debug, Default)]
pub(crate) struct OutlineBytes(ByteBudget);

impl OutlineBytes {
    /// Take `bytes` for an outline the face will keep; `false` (and nothing
    /// taken) when either allowance would be exceeded.
    pub(crate) fn take(&self, bytes: usize) -> bool {
        if !self.0.take(bytes, GLYPH_OUTLINES_MAX_BYTES) {
            return false;
        }
        if GLYPH_OUTLINES_IN_PROCESS.take(bytes, GLYPH_OUTLINES_PROCESS_MAX_BYTES) {
            return true;
        }
        self.0.give_back(bytes);
        false
    }
}

impl Drop for OutlineBytes {
    fn drop(&mut self) {
        GLYPH_OUTLINES_IN_PROCESS.give_back(self.0 .0.load(std::sync::atomic::Ordering::Relaxed));
    }
}

/// A count of bytes taken from a fixed allowance, shared by the threads that
/// fill one cache.
#[derive(Debug, Default)]
pub(crate) struct ByteBudget(std::sync::atomic::AtomicUsize);

impl ByteBudget {
    /// Return `bytes` taken earlier.
    pub(crate) fn give_back(&self, bytes: usize) {
        self.0
            .fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// Take `bytes` if the total stays within `max`; `false` (and nothing
    /// taken) when it would not.
    pub(crate) fn take(&self, bytes: usize, max: usize) -> bool {
        use std::sync::atomic::Ordering;
        let mut used = self.0.load(Ordering::Relaxed);
        loop {
            let Some(total) = used.checked_add(bytes).filter(|&total| total <= max) else {
                return false;
            };
            match self
                .0
                .compare_exchange_weak(used, total, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return true,
                Err(now) => used = now,
            }
        }
    }
}

/// Lookup tables a [`FontInfo`] derives from its own fields on first use.
///
/// Like the font's other memos (`byte_to_width_table`, `weight_memo`), each
/// is built from the fields as they stand when first asked, so a field
/// changed after the font has been used is not seen.
#[derive(Debug, Clone, Default)]
#[doc(hidden)]
pub struct GlyphTables {
    /// [`FontInfo::cff_gid_map`], built from the program, encoding and
    /// `/Differences` names when first read.
    cff_gid: std::sync::OnceLock<Option<HashMap<u8, u16>>>,
    /// Whether the font's CFF glyph map is built on first read: a simple
    /// font with an embedded program, as `from_dict` makes it.
    cff_gid_lazy: bool,
    /// Whether `/Encoding` is the name WinAnsiEncoding, also where the
    /// embedded program's own encoding was laid over it
    /// ([`FontInfo::encoding`] is then no longer that name).
    names_win_ansi: bool,
    /// `cid_widths` indexed by CID.
    cid_widths: std::sync::OnceLock<CidWidthTable>,
    /// How a code of a composite font finds the CIDs `/W` is keyed by.
    cid_route: std::sync::OnceLock<CidRoute>,
    /// [`FontInfo::byte_char`] of each byte, decoded when first asked.
    byte_chars: ByteChars,
    /// [`FontInfo::embedded_program_has_glyph_names`], answered once.
    has_glyph_names: std::sync::OnceLock<bool>,
    /// [`FontInfo::embedded_glyph_codes`], read from the program once.
    glyph_codes: std::sync::OnceLock<Option<Box<[bool; 256]>>>,
    /// [`FontInfo::embedded_render_face`], made when first asked. Charged in
    /// [`FontInfo::retained_bytes`] at its largest.
    #[cfg(feature = "rendering")]
    render_face: std::sync::OnceLock<Option<Arc<dyn std::any::Any + Send + Sync>>>,
    /// [`FontInfo::type1_program`], parsed when first asked.
    type1_program: std::sync::OnceLock<Option<Arc<super::type1_program::Type1Program>>>,
    /// The glyph of each code of a symbolic simple TrueType font
    /// ([`FontInfo::simple_truetype_gid`]), read with one parse of the
    /// program; `None` without a program that parses.
    symbolic_gids: std::sync::OnceLock<Option<Box<[Option<u16>; 256]>>>,
    /// [`FontInfo::read_ligatures`], read from the program when a glyph first
    /// has no other text. At most [`MAX_LIGATURES`].
    ligatures: std::sync::OnceLock<super::int_hash::IntMap<u16, Box<str>>>,
    /// [`FontInfo::char_to_unicode`] of each code below 65,536, decoded when
    /// first asked: read without a lock or a hash.
    unicode: UnicodeTable,
    /// The decodes of codes past [`Self::unicode`]'s pages, up to
    /// [`TYPE0_UNICODE_MEMO_MAX`], keyed with the integer hasher of the
    /// font's code maps. Shared by clones, as the table is not.
    unicode_overflow: std::sync::Arc<
        std::sync::Mutex<crate::fonts::int_hash::IntMap<u32, (Option<Box<str>>, u8)>>,
    >,
    /// The bytes of `/W`, `/W2` and a program's charset, counted in the font's document.
    _held_cid_tables: Option<crate::cache::HeldBytes>,
}

/// Why a font is refused when those in memory hold all that
/// `PdfDocument::hold_cid_tables` lets them.
pub(crate) const TOO_MANY_WIDTHS_BY_CID: &str =
    "the fonts of the document hold too many widths and glyphs by CID";

/// One decode per code below 65,536 — its text and what the decode found to
/// report — in 256 pages of 256 entries, each page made when a code in it is
/// first asked for.
/// The page list itself is made on first use, so a font never asked for its
/// text costs one empty cell. At most [`UnicodeTable::MAX_CODE_PAGES`] pages are
/// made per font, so a font whose codes are spread over the whole range
/// cannot grow the table past a fixed size; codes on other pages use the
/// font's bounded memo.
#[derive(Default)]
struct UnicodeTable {
    pages: std::sync::OnceLock<Box<[std::sync::OnceLock<Box<[DecodedCode]>>]>>,
    /// Pages made or being made, never above [`UnicodeTable::MAX_CODE_PAGES`].
    made: std::sync::atomic::AtomicUsize,
}

impl Clone for UnicodeTable {
    fn clone(&self) -> Self {
        Self {
            pages: self.pages.clone(),
            made: std::sync::atomic::AtomicUsize::new(
                self.made.load(std::sync::atomic::Ordering::Relaxed),
            ),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// How many times this thread has asked [`FontInfo::char_to_unicode`]
    /// for an owned copy of a code's text, for tests that pin which paths
    /// borrow it instead.
    static OWNED_DECODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Codes one font's [`GlyphTables::unicode_overflow`] keeps.
const TYPE0_UNICODE_MEMO_MAX: usize = 4096;

/// The longest text a font keeps for a code, which a `/ToUnicode` CMap gives in up to 512
/// bytes (§9.10.3). That of a code that has a longer one is made each time.
const MAX_KEPT_TEXT_BYTES: usize = 32;

/// The most ligatures one font program is read for; a text face has some tens.
const MAX_LIGATURES: usize = 1024;

/// Unicode's Spacing Modifier Letters. They count as letters, but one beside a
/// letter is its accent (`ď` is drawn as `d` and an apostrophe).
const SPACING_MODIFIERS: std::ops::RangeInclusive<char> = '\u{02B0}'..='\u{02FF}';

/// Whether `text` is one a font keeps for its code.
fn is_short(text: Option<&str>) -> bool {
    text.is_none_or(|text| text.len() <= MAX_KEPT_TEXT_BYTES)
}

/// A code's decode: its text and its report flags, set once.
type DecodedCode = std::sync::OnceLock<(Option<Box<str>>, u8)>;

impl UnicodeTable {
    /// Pages one font may make: 2,048 codes, enough for any simple font and
    /// for the codes a typical subset shows.
    const MAX_CODE_PAGES: usize = 8;

    /// The most this table holds, charged to the font cache's byte budget
    /// whether or not it is filled, so the charge never changes while the
    /// font is cached.
    const MAX_BYTES: usize = 256 * std::mem::size_of::<std::sync::OnceLock<Box<[DecodedCode]>>>()
        + Self::MAX_CODE_PAGES * 256 * (std::mem::size_of::<DecodedCode>() + MAX_KEPT_TEXT_BYTES);

    /// The entry of `code`, or `None` above the table's codes or on a page
    /// past the table's limit.
    fn entry(&self, code: u32) -> Option<&DecodedCode> {
        use std::sync::atomic::Ordering;
        if code > 0xFFFF {
            return None;
        }
        let pages = self
            .pages
            .get_or_init(|| (0..256).map(|_| std::sync::OnceLock::new()).collect());
        let page = pages.get(usize::try_from(code >> 8).ok()?)?;
        let page = match page.get() {
            Some(page) => page,
            None => {
                // Reserve a page before making it; give the reservation back
                // when the limit is reached or another thread made the page.
                if self.made.fetch_add(1, Ordering::Relaxed) >= Self::MAX_CODE_PAGES {
                    self.made.fetch_sub(1, Ordering::Relaxed);
                    return None;
                }
                let mut made_here = false;
                let page = page.get_or_init(|| {
                    made_here = true;
                    (0..256).map(|_| DecodedCode::new()).collect()
                });
                if !made_here {
                    self.made.fetch_sub(1, Ordering::Relaxed);
                }
                page
            },
        };
        page.get(usize::try_from(code & 0xFF).ok()?)
    }
}

#[cfg(test)]
impl UnicodeTable {
    /// The codes decoded so far, in order: for tests of what a page decodes.
    fn decoded_codes(&self) -> Vec<u32> {
        let Some(pages) = self.pages.get() else {
            return Vec::new();
        };
        let mut codes = Vec::new();
        for (p, page) in pages.iter().enumerate() {
            if let Some(page) = page.get() {
                for (k, entry) in page.iter().enumerate() {
                    if entry.get().is_some() {
                        codes.push(((p as u32) << 8) | k as u32);
                    }
                }
            }
        }
        codes
    }
}

impl std::fmt::Debug for UnicodeTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let pages = self
            .pages
            .get()
            .map_or(0, |p| p.iter().filter(|p| p.get().is_some()).count());
        write!(f, "UnicodeTable {{ pages: {pages} }}")
    }
}

/// One character per byte value, each decoded on first use: a `char` as
/// `u32`, or [`ByteChars::UNREAD`].
struct ByteChars([std::sync::atomic::AtomicU32; 256]);

impl ByteChars {
    /// No `char` is `u32::MAX`.
    const UNREAD: u32 = u32::MAX;
}

impl Default for ByteChars {
    fn default() -> Self {
        Self(std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(Self::UNREAD)))
    }
}

impl Clone for ByteChars {
    fn clone(&self) -> Self {
        Self(std::array::from_fn(|i| {
            std::sync::atomic::AtomicU32::new(self.0[i].load(std::sync::atomic::Ordering::Relaxed))
        }))
    }
}

impl std::fmt::Debug for ByteChars {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let read = self
            .0
            .iter()
            .filter(|c| c.load(std::sync::atomic::Ordering::Relaxed) != Self::UNREAD)
            .count();
        write!(f, "ByteChars({read} of 256 read)")
    }
}

/// A composite font's `/W` widths (§9.7.4.3) by CID: a vector over the CIDs
/// from the lowest to the highest one given when they are close enough
/// together, else the CIDs in order for a binary search.
#[derive(Debug, Clone)]
enum CidWidthTable {
    Dense {
        first: u16,
        widths: Vec<Option<f32>>,
    },
    Sparse(Vec<(u16, f32)>),
}

impl CidWidthTable {
    fn new(widths: &HashMap<u16, f32>) -> Self {
        let mut entries: Vec<(u16, f32)> = widths.iter().map(|(&cid, &w)| (cid, w)).collect();
        entries.sort_unstable_by_key(|&(cid, _)| cid);
        match (entries.first(), entries.last()) {
            // At most a few slots per width given, plus a page's worth.
            (Some(&(first, _)), Some(&(last, _)))
                if usize::from(last - first) < 4 * entries.len() + 256 =>
            {
                let mut dense = vec![None; usize::from(last - first) + 1];
                for (cid, w) in entries {
                    dense[usize::from(cid - first)] = Some(w);
                }
                CidWidthTable::Dense {
                    first,
                    widths: dense,
                }
            },
            _ => CidWidthTable::Sparse(entries),
        }
    }

    fn get(&self, cid: u16) -> Option<f32> {
        match self {
            CidWidthTable::Dense { first, widths } => widths
                .get(usize::from(cid.checked_sub(*first)?))
                .copied()
                .flatten(),
            CidWidthTable::Sparse(entries) => entries
                .binary_search_by_key(&cid, |&(c, _)| c)
                .ok()
                .map(|i| entries[i].1),
        }
    }
}

/// The CIDs a character code of a composite font may denote, for a lookup
/// keyed by CID such as `/W` (§9.7.4.3), decided once per font.
///
/// A CMap — predefined (Table 118) or embedded — answers exactly; Identity
/// is the code itself: [`CidRoute::Code`]. For a CMap name outside Table 118
/// there is no code→CID table, so the code is decoded to Unicode and the
/// collection's CID→Unicode table is inverted — one CID for an ideograph,
/// several for a Latin letter or digit that the collection holds in
/// proportional, half-width and full-width forms; the lookup takes the
/// first candidate its table covers: [`CidRoute::Collection`].
#[derive(Debug, Clone, Copy)]
enum CidRoute {
    Code,
    Collection(super::predefined_cidfont::CharacterCollection),
}

/// The most values `/W`, `/W2` and `/DW2` resolve to together: a width for
/// every CID, or a `/W2` triple for most of them (§9.7.4.3).
const MAX_RESOLVED_METRIC_VALUES: usize = 1 << 18;

/// Font encoding types.
#[derive(Debug, Clone)]
pub enum Encoding {
    /// Standard PDF encoding (WinAnsiEncoding, MacRomanEncoding, etc.)
    Standard(String),
    /// Custom encoding with explicit character mappings
    Custom(HashMap<u8, char>),
    /// Identity encoding (typically used for CID fonts)
    Identity,
}

/// How many glyphs a TrueType program numbers and how many of their slots
/// hold no outline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GlyphSlots {
    /// The glyph count of `maxp`.
    pub(crate) glyphs: u16,
    /// The slots whose `loca` entry spans no bytes.
    pub(crate) empty: usize,
}

impl GlyphSlots {
    /// Whether more slots are empty than drawn: a subset that kept the
    /// glyph numbering of the face it was cut from, leaving the glyphs it
    /// dropped as empty slots, rather than numbering its glyphs afresh.
    pub(crate) fn kept_face_numbering(&self) -> bool {
        self.empty > usize::from(self.glyphs).saturating_sub(self.empty)
    }
}

fn be16_at(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes(data.get(at..at.checked_add(2)?)?.try_into().ok()?))
}

fn be32_at(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(data.get(at..at.checked_add(4)?)?.try_into().ok()?))
}

/// The bytes of table `tag` of a TrueType program, from its table
/// directory. None when the program has no such table or it runs past the
/// program's end.
pub(crate) fn truetype_table<'a>(program: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    let tables = usize::from(be16_at(program, 4)?);
    let record = (0..tables)
        .map(|i| 12 + 16 * i)
        .find(|&at| program.get(at..at + 4) == Some(tag.as_slice()))?;
    let offset = usize::try_from(be32_at(program, record + 8)?).ok()?;
    let length = usize::try_from(be32_at(program, record + 12)?).ok()?;
    program.get(offset..offset.checked_add(length)?)
}

/// The glyph slots of a TrueType program, read from the glyph count of its
/// `maxp` table and the offsets of its `loca` table, in the format the
/// `indexToLocFormat` of its `head` table names. None when a table is
/// missing or short, or the offsets
/// are in no known format or fall back.
pub(crate) fn truetype_glyph_slots(program: &[u8]) -> Option<GlyphSlots> {
    let (be16, be32) = (be16_at, be32_at);
    let table = |tag: &[u8; 4]| truetype_table(program, tag);
    let glyphs = be16(table(b"maxp")?, 4)?;
    // `indexToLocFormat` is 0 (short offsets) or 1 (long); any other value
    // leaves the offsets unreadable.
    let long_offsets = match be16(table(b"head")?, 50)? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let loca = table(b"loca")?;
    let entry = |i: usize| {
        if long_offsets {
            be32(loca, 4 * i)
        } else {
            be16(loca, 2 * i).map(|v| 2 * u32::from(v))
        }
    };
    let mut empty = 0;
    let mut start = entry(0)?;
    for i in 1..=usize::from(glyphs) {
        let end = entry(i)?;
        // Offsets only grow; one that falls back reads no glyph extents.
        if end < start {
            return None;
        }
        if end == start {
            empty += 1;
        }
        start = end;
    }
    Some(GlyphSlots { glyphs, empty })
}

/// A TrueType program with only the tables [`truetype_glyph_slots`] reads:
/// `glyphs` glyph slots, of which those in `drawn` hold an outline, its
/// `loca` in long offsets when `long_offsets` is set.
#[cfg(test)]
pub(crate) fn glyph_slot_program(glyphs: u16, drawn: &[u16], long_offsets: bool) -> Vec<u8> {
    glyph_slot_program_of(glyphs, drawn, long_offsets, false)
}

/// [`glyph_slot_program`] with a `cmap` table of its own (its contents are
/// not read here).
#[cfg(test)]
pub(crate) fn glyph_slot_program_with_cmap(glyphs: u16, drawn: &[u16]) -> Vec<u8> {
    glyph_slot_program_of(glyphs, drawn, false, true)
}

#[cfg(test)]
fn glyph_slot_program_of(glyphs: u16, drawn: &[u16], long_offsets: bool, cmap: bool) -> Vec<u8> {
    let mut head = vec![0u8; 54];
    head[50..52].copy_from_slice(&u16::from(long_offsets).to_be_bytes());
    let mut maxp = 0x0000_5000u32.to_be_bytes().to_vec();
    maxp.extend(glyphs.to_be_bytes());
    let mut loca = Vec::new();
    let mut offset = 0u32;
    for gid in 0..=glyphs {
        if long_offsets {
            loca.extend(offset.to_be_bytes());
        } else {
            loca.extend(u16::try_from(offset / 2).unwrap_or(u16::MAX).to_be_bytes());
        }
        if drawn.contains(&gid) {
            offset += 12;
        }
    }
    let glyf = vec![0u8; offset as usize];
    let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"glyf", glyf),
        (b"head", head),
        (b"loca", loca),
        (b"maxp", maxp),
    ];
    if cmap {
        tables.push((b"cmap", vec![0, 0, 0, 0]));
    }
    let mut out = 0x0001_0000u32.to_be_bytes().to_vec();
    for v in [tables.len() as u16, 0, 0, 0] {
        out.extend(v.to_be_bytes());
    }
    let mut at = 12 + 16 * tables.len();
    for (tag, data) in &tables {
        out.extend_from_slice(*tag);
        out.extend(0u32.to_be_bytes());
        out.extend((at as u32).to_be_bytes());
        out.extend((data.len() as u32).to_be_bytes());
        at += data.len();
    }
    for (_, data) in &tables {
        out.extend_from_slice(data);
    }
    out
}

/// CID to GID mapping for Type 2 CIDFonts (TrueType-based)
/// Per PDF Spec ISO 32000-1:2008, Section 9.7.4.2
///
/// This mapping converts Character IDs (CIDs) in the PDF document to Glyph IDs (GIDs)
/// in the embedded TrueType font, which can then be mapped to Unicode via the cmap table.
#[derive(Debug, Clone)]
pub enum CIDToGIDMap {
    /// Identity mapping: CID == GID (default, most common)
    /// Used when each character ID directly corresponds to a glyph ID
    Identity,

    /// Explicit mapping: CID → GID via uint16 stream
    /// Stream format: GID at bytes [2*CID, 2*CID+1], big-endian
    /// Used for non-standard glyph ID assignments
    Explicit(Vec<u16>),
}

impl CIDToGIDMap {
    /// Convert a Character ID (CID) to a Glyph ID (GID) using this mapping.
    ///
    /// Per PDF Spec ISO 32000-1:2008, Section 9.7.4.2:
    /// - Identity mapping: CID == GID (most common, default)
    /// - Explicit mapping: Use uint16 array lookup
    ///
    /// # Arguments
    ///
    /// * `cid` - The Character ID from the PDF document
    ///
    /// # Returns
    ///
    /// The corresponding Glyph ID in the embedded font.
    ///
    /// A CID past the end of an explicit map yields **0**, the `.notdef` glyph,
    /// not the CID itself. Table 117 (`pdf.md:18622`) defines the
    /// stream only for the CIDs it covers — "the glyph index for a particular
    /// CID value *c* shall be a 2-byte value stored in bytes 2 × *c* and
    /// 2 × *c* + 1" — so a CID beyond it has no defined glyph index, and
    /// §9.7.6.3 (`pdf.md:19329`) says that when "no glyph exists for that CID,
    /// the glyph for CID 0 (which shall be present) shall be substituted".
    ///
    /// Falling back to identity invents exactly the mapping the producer
    /// declined to use by writing an explicit stream, and it disagreed with the
    /// renderer's own inline match, which already yielded 0 — two answers to
    /// one question in one crate.
    pub fn get_gid(&self, cid: u16) -> u16 {
        match self {
            CIDToGIDMap::Identity => cid,
            CIDToGIDMap::Explicit(gid_array) => gid_array.get(cid as usize).copied().unwrap_or(0),
        }
    }
}

/// CIDFont character collection identifier
/// Per PDF Spec ISO 32000-1:2008, Section 9.7.4.2
///
/// Identifies which character encoding the CIDFont uses, such as:
/// - Adobe-Japan1: Japanese text
/// - Adobe-GB1: Simplified Chinese
/// - Adobe-CNS1: Traditional Chinese
/// - Adobe-Korea1: Korean
#[derive(Debug, Clone)]
pub struct CIDSystemInfo {
    /// Registry name (typically "Adobe")
    pub registry: String,

    /// Ordering string (e.g., "Japan1", "GB1", "CNS1", "Korea1")
    pub ordering: String,

    /// Supplement number (version of the character collection)
    pub supplement: i32,
}

/// Per-CID vertical-writing metrics from a CIDFont's `/W2` array.
///
/// Per ISO 32000-1:2008 §9.7.4.3 and the Adobe CMap & CIDFont Files
/// Specification §9.7. In vertical writing mode the glyph advances along the
/// y-axis (not the x-axis) and is shifted from its default horizontal origin
/// to a vertical origin so that the glyph stacks correctly within a column.
///
/// All values are in 1000ths-of-em (glyph-space units), matching the
/// convention used throughout PDF font dictionaries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerticalMetrics {
    /// `w1y`: vertical displacement (advance) of the glyph along the y-axis.
    ///
    /// Typically negative (around `-1000` for a full-em CJK glyph) because PDF
    /// user space has y increasing upward, while vertical text advances
    /// downward. The text matrix is translated by `w1y * font_size / 1000`
    /// after the glyph is painted.
    pub w1y: f32,

    /// `v_x`: x-component of the vector from the default (horizontal) origin
    /// to the vertical origin, in 1000ths-of-em.
    ///
    /// For a CID without a `/W2` entry it is half the glyph's own width
    /// (§9.7.4.3), which places the vertical origin at the glyph's
    /// horizontal centre; 500 for a full-width glyph.
    pub v_x: f32,

    /// `v_y`: y-component of the vertical-origin offset, in 1000ths-of-em.
    ///
    /// Spec default `880` places the vertical origin near the top of the em.
    pub v_y: f32,
}

impl VerticalMetrics {
    /// Spec default per ISO 32000-1 §9.7.4.3: vertical origin at
    /// `(500, 880)` and glyph displacement `-1000` (one full em downward).
    pub const SPEC_DEFAULT: VerticalMetrics = VerticalMetrics {
        w1y: -1000.0,
        v_x: 500.0,
        v_y: 880.0,
    };
}

/// Decide writing mode from a predefined PDF CMap name.
///
/// Per ISO 32000-1 §9.7.5.2 (Table 118) and the Adobe CMap & CIDFont Files
/// Specification, predefined CMap names whose suffix is `-V` (e.g.
/// `Identity-V`, `UniJIS-UTF16-V`, `UniGB-UTF16-V`, `UniCNS-UTF16-V`,
/// `UniKS-UTF16-V`, `GBK-EUC-V`, `90ms-RKSJ-V`, …) and the bare legacy `V`
/// declare vertical writing (`/WMode 1`). Every other name implies
/// horizontal writing (`/WMode 0`).
///
/// The name is enough: each table the reader supplies declares the mode its
/// name implies, and unpacking the tables for every font that names an
/// encoding cost more than reading a short page.
///
/// This function is the canonical name-to-wmode decision used by both
/// `FontInfo::resolve_encoding_writing_mode` and the encoding-name fallback
/// inside `FontInfo::from_dict`.
pub(crate) fn wmode_from_predefined_cmap_name(name: &str) -> u8 {
    if name == "V" || name.ends_with("-V") {
        1
    } else {
        0
    }
}

/// The Adobe Core-14 width of WinAnsi code `code` in the Standard-14 face
/// `base_font`, in 1000-unit em — the metrics §9.6.2.2 makes part of those
/// fonts, read through the same lookup the extractor uses for a Standard-14
/// font dictionary without `/Widths`. `None` when `base_font` is not one of
/// the fourteen, or the face has no metric for the code.
pub(crate) fn standard14_width(base_font: &str, code: u8) -> Option<f32> {
    /// The names that have such metrics: [`STANDARD_14`] and the name Symbol
    /// goes by in files written on Windows.
    const NAMES: usize = STANDARD_14.len() + 1;
    static WIDTHS: [std::sync::OnceLock<Box<[Option<f32>; 256]>>; NAMES] =
        [const { std::sync::OnceLock::new() }; NAMES];

    // The Windows core faces borrow these metrics when they give no widths;
    // they are not standard fonts the reader supplies.
    if core_truetype_family(super::unicode_decode::strip_subset_tag(base_font)).is_some() {
        return None;
    }
    // Symbol and ZapfDingbats are told by what follows the last `+` of the
    // name, the Latin faces by what follows the first.
    let last = base_font.rsplit('+').next().unwrap_or(base_font);
    let name = if matches!(last, "Symbol" | "SymbolMT" | "ZapfDingbats") {
        last
    } else {
        standard14_name(base_font)
    };
    let index = STANDARD_14
        .iter()
        .chain(&["SymbolMT"])
        .position(|known| *known == name)?;
    WIDTHS[index].get_or_init(|| {
        let font = standard14_font(name);
        Box::new(std::array::from_fn(|code| font.get_standard_font_width(code as u16)))
    })[usize::from(code)]
}

/// The Standard-14 font names of ISO 32000-1 Annex D, with `HelveticaOblique`
/// beside `Helvetica-Oblique`, the name nearly every file writes.
const STANDARD_14: &[&str] = &[
    "Courier",
    "Courier-Bold",
    "Courier-BoldOblique",
    "Courier-Oblique",
    "Helvetica",
    "Helvetica-Bold",
    "Helvetica-BoldOblique",
    "Helvetica-Oblique",
    "HelveticaOblique",
    "Times-Roman",
    "Times-Bold",
    "Times-BoldItalic",
    "Times-Italic",
    "Symbol",
    "ZapfDingbats",
];

/// `base_font` without its subset tag: what follows the first `+`, if anything
/// does.
fn standard14_name(base_font: &str) -> &str {
    match base_font.split_once('+') {
        Some((_, name)) if !name.is_empty() => name,
        _ => base_font,
    }
}

/// The font a dictionary naming the standard font `name` and nothing else
/// describes, in WinAnsiEncoding.
fn standard14_font(name: &str) -> FontInfo {
    crate::work::add(crate::work::Work::StandardFontSetups, 1);
    FontInfo {
        base_font: name.to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: None,
        font_weight: None,
        flags: None,
        stem_v: None,
        ascent: crate::model::text::DEFAULT_ASCENT_EM,
        declared_ascent: None,
        declared_descent: None,
        descent: crate::model::text::DEFAULT_DESCENT_EM,
        embedded_font_data: None,
        truetype_cmap: std::sync::OnceLock::new(),
        embedded_glyph_names: std::sync::OnceLock::new(),
        cid_unicode_guessed: std::sync::OnceLock::new(),
        load_warnings: Vec::new(),
        cid_codes_are_glyph_ids: std::sync::OnceLock::new(),
        cid_font_described: false,
        names_font_program: false,
        is_truetype_font: false,
        widths: None,
        first_char: None,
        last_char: None,
        font_matrix_a: 0.001,
        type3_em: None,
        default_width: 500.0,
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(HashMap::new())),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    }
}

/// The glyph names an embedded sfnt program gives, in the order
/// `Face::glyph_name` reads them — the `post` table, then the CFF charset —
/// each table read once for all its glyphs.
struct EmbeddedNames<'a> {
    post: Option<PostNames<'a>>,
    post_table: Option<ttf_parser::post::Table<'a>>,
    cff: Option<super::cff_encoding::CffGlyphNames<'a>>,
    cff_table: Option<ttf_parser::cff::Table<'a>>,
}

impl<'a> EmbeddedNames<'a> {
    fn new(face: &ttf_parser::Face<'a>) -> Self {
        let raw = |tag: &[u8; 4]| face.raw_face().table(ttf_parser::Tag::from_bytes(tag));
        let cff_table = face.tables().cff;
        let cff = cff_table.and_then(|table| {
            let names = super::cff_encoding::CffGlyphNames::parse(raw(b"CFF ")?)?;
            // The charset is read as `cff::Table` reads it; should a table
            // read differently answer otherwise at its ends or middle, it
            // is asked glyph by glyph instead.
            let last = table.number_of_glyphs();
            let short = |name: &&str| name.len() <= MAX_GLYPH_NAME_BYTES;
            [0, 1, last / 2, last.saturating_sub(1), last]
                .into_iter()
                .all(|g| names.name(g) == table.glyph_name(ttf_parser::GlyphId(g)).filter(short))
                .then_some(names)
        });
        Self {
            post: raw(b"post").and_then(PostNames::parse),
            post_table: face.tables().post,
            // Asked glyph by glyph, the table reads the whole name each time.
            cff_table: cff_table.filter(|table| {
                let glyphs = table.number_of_glyphs();
                cff.is_none()
                    && raw(b"CFF ").is_some_and(|data| {
                        super::cff_encoding::strings_can_be_read_for_all(data, glyphs)
                    })
            }),
            cff,
        }
    }

    /// The name the program gives glyph `gid`, as `Face::glyph_name` gives it.
    fn name(&self, gid: u16) -> Option<&'a str> {
        let glyph = ttf_parser::GlyphId(gid);
        let from_post = match &self.post {
            Some(post) => post.name(glyph),
            None => self.post_table.and_then(|post| post.glyph_name(glyph)),
        };
        from_post.or_else(|| match &self.cff {
            Some(cff) => cff.name(gid),
            None => self.cff_table.and_then(|cff| cff.glyph_name(glyph)),
        })
    }

    /// [`Self::name`] when it names the glyph: not empty, not `.notdef`, and
    /// no longer than a name may be.
    fn usable_name(&self, gid: u16) -> Option<&'a str> {
        self.name(gid)
            .filter(|s| !s.is_empty() && *s != ".notdef" && s.len() <= MAX_GLYPH_NAME_BYTES)
    }
}

/// The longest glyph name kept, in bytes: a name is at most 127 (Annex C,
/// Table C.1). Every glyph of a font may name one string of it.
pub(super) const MAX_GLYPH_NAME_BYTES: usize = 127;

/// A version 2.0 `post` table's glyph names, read once: each glyph's name
/// index, and the table's own names in order.
///
/// `Face::glyph_name` finds a glyph's own name by walking the names from the
/// first each time, so naming every glyph of a font was quadratic in its glyph
/// count — seconds on a page of subset fonts of a few thousand glyphs. A name
/// index below 258 is a Macintosh standard name, which the post table reader
/// returns at once; only the font's own names need the walk, done once here.
struct PostNames<'a> {
    table: ttf_parser::post::Table<'a>,
    indexes: Vec<u16>,
    own: Vec<&'a str>,
}

impl<'a> PostNames<'a> {
    /// The number of Macintosh standard glyph names a name index may select.
    const MACINTOSH_NAMES: u16 = 258;

    fn parse(data: &'a [u8]) -> Option<Self> {
        let table = ttf_parser::post::Table::parse(data)?;
        if data.get(0..4)? != [0, 2, 0, 0] {
            return None;
        }
        let count = usize::from(u16::from_be_bytes([*data.get(32)?, *data.get(33)?]));
        let (pairs, _) = data.get(34..34 + 2 * count)?.as_chunks::<2>();
        let indexes = pairs.iter().map(|b| u16::from_be_bytes(*b)).collect();
        let own = table.names().collect();
        Some(Self {
            table,
            indexes,
            own,
        })
    }

    /// The glyph's name as the post table gives it; `None` when the table
    /// names no such glyph, for the caller's next source of names.
    fn name(&self, glyph: ttf_parser::GlyphId) -> Option<&'a str> {
        let index = *self.indexes.get(usize::from(glyph.0))?;
        if index < Self::MACINTOSH_NAMES {
            self.table.glyph_name(glyph)
        } else {
            self.own
                .get(usize::from(index - Self::MACINTOSH_NAMES))
                .copied()
        }
    }
}

/// How many elements of a `/Differences` array are read: it names the glyphs of up to
/// 256 codes (§9.6.6.1), and is read once for each font that has it.
const MAX_DIFFERENCES: usize = 4096;

fn report_differences_left_out(doc: &PdfDocument, stated: usize) {
    use crate::extractors::warnings::{Warning, WarningCategory};
    doc.push_structured_warning_once(Warning {
        category: WarningCategory::SpecViolation,
        page: None,
        message: format!(
            "a /Differences array has {stated} elements; those past the first \
             {MAX_DIFFERENCES} are not read"
        ),
        spec_section: Some("9.6.6.1"),
    });
}

/// The bytes the entries of `table` take: the map keeps an eighth free and a
/// byte beside each.
fn heap_bytes_of<V>(table: &Option<HashMap<u16, V>>) -> usize {
    table
        .as_ref()
        .map_or(0, |table| table.capacity() * 8 / 7 * (std::mem::size_of::<(u16, V)>() + 1))
}

/// The `cfirst clast` ranges of one `/W` or `/W2` array (ISO 32000-1:2008
/// §9.7.4.3), held to a number of CIDs in all: a font has 65,536, and an array
/// repeating the whole range assigned them once per repeat.
struct CidRanges {
    left: usize,
}

impl Default for CidRanges {
    fn default() -> Self {
        // Every CID sixteen times over.
        Self { left: 16 << 16 }
    }
}

impl CidRanges {
    /// The CIDs of `first..=last` that a font can have; `None` once the array
    /// has assigned its share, and the rest of it is not read.
    fn take(
        &mut self,
        first: i64,
        last: i64,
        base_font: &str,
    ) -> Option<std::ops::RangeInclusive<u16>> {
        let first = first.max(0);
        let last = last.min(i64::from(u16::MAX));
        let (Ok(start), Ok(end)) = (u16::try_from(first), u16::try_from(last)) else {
            #[allow(clippy::reversed_empty_ranges)]
            return Some(1..=0);
        };
        let count = usize::from(end)
            .saturating_add(1)
            .saturating_sub(start.into());
        if count > self.left {
            log::warn!(
                "Font '{base_font}': its width ranges cover the font's CIDs many times over; \
                 the rest of the array is not read"
            );
            return None;
        }
        self.left -= count;
        Some(start..=end)
    }
}

/// Whether an outline draws anything: a line or a curve. A bounding box is no test of that,
/// since an outline builder may extend the box on a bare move — a CFF space written
/// `100 0 rmoveto endchar` moves the pen and marks nothing.
#[derive(Default)]
struct Drawn(bool);

impl ttf_parser::OutlineBuilder for Drawn {
    fn move_to(&mut self, _: f32, _: f32) {}
    fn line_to(&mut self, _: f32, _: f32) {
        self.0 = true;
    }
    fn quad_to(&mut self, _: f32, _: f32, _: f32, _: f32) {
        self.0 = true;
    }
    fn curve_to(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {
        self.0 = true;
    }
    fn close(&mut self) {}
}

impl FontInfo {
    /// Get the TrueType cmap, lazily extracting it on first access.
    /// Returns `None` if the font is not TrueType or has no embedded data.
    pub fn truetype_cmap(&self) -> Option<&TrueTypeCMap> {
        self.truetype_cmap
            .get_or_init(|| {
                if !self.is_truetype_font {
                    return None;
                }
                let font_data = self.embedded_font_data.as_ref()?;
                if font_data.is_empty() {
                    return None;
                }
                match TrueTypeCMap::from_font_data(font_data) {
                    Ok(cmap) if !cmap.is_empty() => {
                        log::info!(
                            "Lazy-extracted TrueType cmap for font '{}': {} mappings",
                            self.base_font,
                            cmap.len()
                        );
                        Some(cmap)
                    },
                    Ok(_) => None,
                    Err(e) => {
                        log::warn!(
                            "Font '{}': TrueType cmap extraction failed: {}",
                            self.base_font,
                            e
                        );
                        None
                    },
                }
            })
            .as_ref()
    }

    /// Set the TrueType cmap directly (used by share_truetype_cmaps and tests).
    pub fn set_truetype_cmap(&mut self, cmap: Option<TrueTypeCMap>) {
        self.truetype_cmap = std::sync::OnceLock::new();
        if let Some(c) = cmap {
            let _ = self.truetype_cmap.set(Some(c));
        } else {
            let _ = self.truetype_cmap.set(None);
        }
    }

    /// Make this the font it would be with no `/ToUnicode`: the map goes, and
    /// with it all that was decoded through it.
    pub(crate) fn forget_to_unicode(&mut self) {
        self.to_unicode = None;
        self.byte_to_char_table = std::sync::OnceLock::new();
        self.cid_unicode_guessed = std::sync::OnceLock::new();
        self.cid_codes_are_glyph_ids = std::sync::OnceLock::new();
        self.space_width_memo = std::sync::OnceLock::new();
        self.glyph_tables.byte_chars = ByteChars::default();
        self.glyph_tables.unicode = UnicodeTable::default();
        self.glyph_tables.unicode_overflow = Arc::default();
    }

    /// Check if a TrueType cmap is available (either already extracted or extractable).
    pub fn has_truetype_cmap(&self) -> bool {
        self.truetype_cmap().is_some()
    }

    /// The most authoritative Unicode-mapping resource this font offers, as a
    /// [`MappingProvenance`](crate::fonts::MappingProvenance).
    ///
    /// This is a **fact** derived from the font's structure — which mapping
    /// resources exist — not a decode of any particular character code. It
    /// mirrors the ISO 32000-1 §9.10.2 priority order and covers every font
    /// type, so it is complete where a font-type-specific structural check is
    /// not.
    ///
    /// [`Fallback`](crate::fonts::MappingProvenance::Fallback) is the important
    /// value: it means the font carries **no** mapping resource — no usable
    /// `/ToUnicode`, no predefined CID→Unicode collection, no embedded `cmap`,
    /// and no simple-font encoding — so any Unicode extracted for its glyphs is
    /// a fabricated echo, not read from the file (§9.10.2: "there is no way to
    /// determine what the character code represents"). Callers compose their own
    /// policy from this (route to OCR, flag the page, keep the raw echo).
    pub fn best_mapping_provenance(&self) -> crate::fonts::MappingProvenance {
        use crate::fonts::MappingProvenance as P;
        // 1. A present, non-empty /ToUnicode CMap is authoritative (§9.10.2).
        if self
            .to_unicode
            .as_ref()
            .and_then(|c| c.get())
            .is_some_and(|m| !m.is_empty())
        {
            return P::ToUnicode;
        }
        // 2. A predefined CID→Unicode collection: a Type0 font whose descendant
        //    uses a known, non-Identity ordering (Adobe-GB1/CNS1/Japan1/Korea1).
        if self.subtype == "Type0" {
            if let Some(info) = &self.cid_system_info {
                if info.ordering != "Identity" && !info.ordering.is_empty() {
                    return P::PredefinedCMap;
                }
            }
        }
        // 3. The embedded program's own cmap (recoverable byte-as-GID / Identity
        //    subsets that kept a usable cmap).
        if self.has_truetype_cmap() {
            return P::EmbeddedCmap;
        }
        // 4. A simple font resolves through its /Encoding → glyph name → AGL, and
        //    symbolic Symbol/ZapfDingbats through their built-in encodings.
        if self.subtype != "Type0" {
            return P::EncodingName;
        }
        // 5. A Type0 font with none of the above severs every path to Unicode.
        P::Fallback
    }

    /// Look up the embedded font program's `post`-table glyph name for the
    /// given GID.
    ///
    /// Lazily parses the embedded TrueType/OpenType font (via `ttf-parser`)
    /// on first access, then caches a `Vec<Option<String>>` indexed by GID
    /// for O(1) subsequent lookups. The parsed font's `Face::glyph_name`
    /// abstracts over TrueType `post` Format 2 names and CFF `charset` SIDs,
    /// so this works for both TrueType (FontFile2) and CFF / Type1C
    /// (FontFile3) subset fonts.
    ///
    /// Returns `None` when:
    /// - the font has no embedded program (`embedded_font_data == None`),
    /// - the font program is empty or fails to parse,
    /// - the `post` table is Format 3 (no names) or the GID is out of range,
    /// - the parsed name is `.notdef` (which AGL doesn't map and isn't
    ///   useful as text anyway).
    ///
    /// Used by §9.10.2 Priority 3c in `decode_char_to_unicode`.
    /// Whether glyph `gid` of the embedded program has no outline at all.
    /// `None` when there is no embedded program or it does not parse; a
    /// glyph the program does not have is `None` too, so a caller cannot
    /// mistake "not there" for "blank".
    pub(crate) fn embedded_glyph_is_blank(&self, gid: u16) -> Option<bool> {
        let data = self.embedded_font_data.as_ref()?;
        let mut drawn = Drawn::default();
        if let Ok(face) = counted_face_parse(data, 0) {
            if gid >= face.number_of_glyphs() {
                return None;
            }
            if !super::outline_cost::face_glyph_is_affordable(&face, gid) {
                return None;
            }
            let _ = face.outline_glyph(ttf_parser::GlyphId(gid), &mut drawn);
            return Some(!drawn.0);
        }
        // A bare CFF program (`/FontFile3` of `/Type1C` or `/CIDFontType0C`)
        // is no sfnt; its charstring says whether the glyph marks anything.
        let table = ttf_parser::cff::Table::parse(data)?;
        if !super::outline_cost::cff_glyph_is_affordable(data, gid) {
            return None;
        }
        match table.outline(ttf_parser::GlyphId(gid), &mut drawn) {
            Ok(_) | Err(ttf_parser::CFFError::ZeroBBox) => Some(!drawn.0),
            Err(_) => None,
        }
    }

    /// Whether the glyph a composite font's CID selects in its embedded
    /// program has no outline and advances the pen: a space by
    /// construction, which occupies width and marks nothing. `Some(false)`
    /// when the glyph draws ink or advances nothing; `None` when there is
    /// no program that can say (none embedded, or one that does not parse).
    /// `code` is the character code, equal to the CID under an Identity
    /// CMap.
    fn identity_cid_glyph_is_blank_advance(&self, code: u32) -> Option<bool> {
        let Ok(cid) = u16::try_from(code) else {
            return Some(false);
        };
        let gid = match (&self.cff_cid_to_gid, &self.cid_to_gid_map) {
            (Some(cff), _) => cff.get(&cid).copied().unwrap_or(cid),
            (None, Some(map)) => map.get_gid(cid),
            (None, None) => cid,
        };
        let blank = self.embedded_glyph_is_blank(gid)?;
        Some(blank && self.glyph_width(code) > 0.0)
    }

    /// The vertical extent of the ink `code` paints, `(lowest, highest)` in
    /// ems of text space: from the outline of its glyph in the embedded
    /// program, or, for a standard 14 font drawn without one, from the
    /// glyph's AFM bounding box (§9.6.2.2). `None` when neither says: no
    /// program that parses, a glyph that cannot be told or that marks
    /// nothing, a Type 3 font, or an encoding other than the three Latin
    /// ones of Annex D.
    pub(crate) fn ink_extent(&self, code: u32) -> Option<(f32, f32)> {
        if self.subtype == "Type3" {
            return None;
        }
        if self.embedded_font_data.is_some() {
            return self.embedded_ink_extent(code);
        }
        // A program named and not loaded still draws the glyphs, in a shape
        // these metrics do not know.
        if self.names_font_program {
            return None;
        }
        let name = self.latin_glyph_name(code)?;
        let face = self
            .base_font
            .split_once('+')
            .map_or(self.base_font.as_str(), |(_, f)| f);
        let table = super::std14_ink_extents::table(face)?;
        let i = table.binary_search_by(|(n, _, _)| n.cmp(&name)).ok()?;
        let (_, low, high) = table[i];
        // A font the file does not embed is drawn by the reader's own face
        // for that name, whose ink differs from the metrics' by a few
        // hundredths of an em: the box is widened by that margin. Where no
        // such face is installed the built-in sans serif is drawn, whose
        // letters are taller than those of a serif or fixed-pitch font.
        let low = f32::from(low) / 1000.0 - SUBSTITUTE_FACE_INK_MARGIN_EM;
        let high = f32::from(high) / 1000.0 + SUBSTITUTE_FACE_INK_MARGIN_EM;
        let built_in = stand_in_ink_extents(name);
        Some(built_in.fold((low, high), |(low, high), (l, h)| (low.min(l), high.max(h))))
    }

    /// The glyph that `code` selects in `face`, the embedded program; none where it has no
    /// glyph for it.
    fn glyph_in_face(&self, face: &ttf_parser::Face<'_>, code: u32) -> Option<u16> {
        let gid = if self.subtype == "Type0" {
            let cid = self.cid_of(code);
            match (&self.cff_cid_to_gid, &self.cid_to_gid_map) {
                // A CID the charset does not hold names no glyph to
                // measure.
                (Some(cff), _) => *cff.get(&cid)?,
                (None, Some(map)) => map.get_gid(cid),
                (None, None) => cid,
            }
        } else if let Some(map) = self.cff_gid_map() {
            *map.get(&u8::try_from(code).ok()?)?
        } else {
            self.simple_truetype_gid(face, u8::try_from(code).ok()?)?
        };
        (gid != 0 && gid < face.number_of_glyphs()).then_some(gid)
    }

    /// Whether `code` is sure to mark nothing: its glyph in the embedded program has no
    /// outline, or the font has no program and its encoding names the glyph a space. What
    /// the font says its text is does not count, which the file may say of any glyph.
    pub(crate) fn marks_nothing(&self, code: u32) -> bool {
        if self.subtype == "Type3" {
            return false;
        }
        let Some(data) = self.embedded_font_data.as_ref() else {
            return !self.names_font_program && self.latin_glyph_name(code) == Some("space");
        };
        if self.subtype != "Type0" && super::type1_program::Type1Program::looks_like_type1(data) {
            let draws_nothing = || {
                let name = self.drawn_glyph_name(u8::try_from(code).ok()?)?;
                let glyph = self.type1_program()?.shared_glyph(&name)?;
                let is_move = |op: &super::type1_program::PathOp| {
                    use super::type1_program::PathOp;
                    matches!(op, PathOp::MoveTo(..) | PathOp::Close)
                };
                Some(glyph.path.iter().all(is_move))
            };
            return draws_nothing() == Some(true);
        }
        if let Ok(face) = counted_face_parse(data, 0) {
            let gid = self.glyph_in_face(&face, code);
            return gid.is_some_and(|gid| self.has_no_shape(&face, gid));
        }
        if self.subtype != "Type0" {
            return false;
        }
        let cid = self.cid_of(code);
        let map = self.cff_cid_to_gid.as_ref();
        let gid = map.map_or(Some(cid), |map| map.get(&cid).copied());
        gid.and_then(|gid| self.embedded_glyph_is_blank(gid)) == Some(true)
    }

    /// Whether glyph `gid` of `face`, the embedded program, is stated to have no shape. One
    /// whose outline cannot be read is not: another reader may draw it.
    fn has_no_shape(&self, face: &ttf_parser::Face<'_>, gid: u16) -> bool {
        const PICTURES: [&[u8; 4]; 5] = [b"sbix", b"CBDT", b"EBDT", b"COLR", b"SVG "];
        let has_table = |tag| {
            let tag = ttf_parser::Tag::from_bytes(tag);
            face.raw_face().table(tag).is_some()
        };
        if PICTURES.into_iter().any(has_table) {
            return false;
        }
        let id = ttf_parser::GlyphId(gid);
        let Some(cff) = face.tables().cff else {
            let stated = super::outline_cost::stated_outline(face, gid);
            return stated.is_some_and(<[u8]>::is_empty);
        };
        if !super::outline_cost::face_glyph_is_affordable(face, gid) {
            return false;
        }
        let mut drawn = Drawn::default();
        let read = cff.outline(id, &mut drawn);
        matches!(read, Ok(_) | Err(ttf_parser::CFFError::ZeroBBox)) && !drawn.0
    }

    /// The name that the font's encoding gives the glyph of `code`, when it is one of the
    /// three Latin ones of Annex D.
    fn latin_glyph_name(&self, code: u32) -> Option<&'static str> {
        let byte = u8::try_from(code).ok()?;
        let Encoding::Standard(encoding) = &self.encoding else {
            return None;
        };
        match encoding.as_str() {
            "WinAnsiEncoding" => super::annex_d_names::win_ansi(byte)
                .or_else(|| is_unused_in_win_ansi(byte).then_some("bullet")),
            "StandardEncoding" => super::annex_d_names::standard(byte),
            "MacRomanEncoding" => super::annex_d_names::mac_roman(byte),
            _ => None,
        }
    }

    /// [`Self::ink_extent`] from the embedded program: the lowest and
    /// highest point of the glyph's outline, control points included, so
    /// the extent holds every curve.
    fn embedded_ink_extent(&self, code: u32) -> Option<(f32, f32)> {
        struct Extent {
            low: f32,
            high: f32,
            drawn: bool,
            // The program's y for a point (x, y), in ems of text space.
            to_em: [f32; 3],
        }
        impl Extent {
            fn point(&mut self, x: f32, y: f32) {
                let [kx, sy, ty] = self.to_em;
                let y = x * kx + y * sy + ty;
                self.low = self.low.min(y);
                self.high = self.high.max(y);
            }
        }
        impl ttf_parser::OutlineBuilder for Extent {
            fn move_to(&mut self, x: f32, y: f32) {
                self.point(x, y);
            }
            fn line_to(&mut self, x: f32, y: f32) {
                self.drawn = true;
                self.point(x, y);
            }
            fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
                self.drawn = true;
                self.point(x1, y1);
                self.point(x, y);
            }
            fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
                self.drawn = true;
                self.point(x1, y1);
                self.point(x2, y2);
                self.point(x, y);
            }
            fn close(&mut self) {}
        }
        let data = self.embedded_font_data.as_ref()?;
        // A Type 1 program (`/FontFile`, §9.9): the glyph its code names,
        // its outline in glyph space, mapped to ems by its `/FontMatrix`.
        if self.subtype != "Type0" && super::type1_program::Type1Program::looks_like_type1(data) {
            let program = self.type1_program()?;
            let name = self.drawn_glyph_name(u8::try_from(code).ok()?)?;
            let glyph = program.shared_glyph(&name)?;
            let [_, _, c, d, _, f] = program.font_matrix;
            let (mut low, mut high, mut drawn) = (f32::INFINITY, f32::NEG_INFINITY, false);
            let mut point = |x: f32, y: f32| {
                let y = x * c + y * d + f;
                low = low.min(y);
                high = high.max(y);
            };
            for op in &glyph.path {
                match *op {
                    super::type1_program::PathOp::MoveTo(x, y) => point(x, y),
                    super::type1_program::PathOp::LineTo(x, y) => {
                        drawn = true;
                        point(x, y);
                    },
                    super::type1_program::PathOp::CurveTo(x1, y1, x2, y2, x, y) => {
                        drawn = true;
                        point(x1, y1);
                        point(x2, y2);
                        point(x, y);
                    },
                    super::type1_program::PathOp::Close => {},
                }
            }
            return (drawn && low.is_finite() && high.is_finite()).then_some((low, high));
        }
        let extent = |to_em: [f32; 3]| Extent {
            low: f32::INFINITY,
            high: f32::NEG_INFINITY,
            drawn: false,
            to_em,
        };
        let out = if let Ok(face) = counted_face_parse(data, 0) {
            let gid = self.glyph_in_face(&face, code)?;
            let upem = f32::from(face.units_per_em());
            // A CFF program draws in its own `/FontMatrix`; the outline is
            // in em units of `1 / upem` only when that matrix is the plain
            // uniform scale the em carries. Under any other matrix the ink
            // is not told here.
            if let Some(cff) = face.tables().cff {
                let m = cff.matrix();
                let plain = m.kx == 0.0
                    && m.ky == 0.0
                    && m.tx == 0.0
                    && m.ty == 0.0
                    && m.sx == m.sy
                    && (m.sy * upem - 1.0).abs() < 1e-3;
                // A CID-keyed program draws each glyph in its Font DICT's
                // own matrix as well, which the outline reader does not
                // apply: its ink is not told here either.
                if !plain || cff.glyph_cid(ttf_parser::GlyphId(gid)).is_some() {
                    return None;
                }
            }
            let mut out = extent([0.0, 1.0 / upem, 0.0]);
            if !super::outline_cost::face_glyph_is_affordable(&face, gid) {
                return None;
            }
            face.outline_glyph(ttf_parser::GlyphId(gid), &mut out)?;
            out
        } else {
            // A bare CFF program of a composite font: its CIDs select
            // glyphs through its charset.
            if self.subtype != "Type0" {
                return None;
            }
            let table = ttf_parser::cff::Table::parse(data)?;
            let cid = self.cid_of(code);
            let gid = self
                .cff_cid_to_gid
                .as_ref()
                .map_or(Some(cid), |m| m.get(&cid).copied())?;
            // A CID-keyed program: each Font DICT's own matrix is not
            // applied by the outline reader, so its ink is not told here.
            if table.glyph_cid(ttf_parser::GlyphId(gid)).is_some() {
                return None;
            }
            let m = table.matrix();
            let mut out = extent([m.ky, m.sy, m.ty]);
            if !super::outline_cost::cff_glyph_is_affordable(data, gid) {
                return None;
            }
            table.outline(ttf_parser::GlyphId(gid), &mut out).ok()?;
            out
        };
        // A glyph that draws nothing still carries its code's text; it has
        // no ink to bound it, so it gives no extent.
        if !out.drawn || !(out.low.is_finite() && out.high.is_finite()) {
            return None;
        }
        Some((out.low, out.high))
    }

    pub(crate) fn embedded_glyph_name(&self, gid: u16) -> Option<&str> {
        let names = self
            .embedded_glyph_names
            .get_or_init(|| {
                let font_data = self.embedded_font_data.as_ref()?;
                if font_data.is_empty() {
                    return None;
                }
                let face = match counted_face_parse(font_data, 0) {
                    Ok(f) => f,
                    Err(e) => {
                        log::debug!(
                            "Font '{}': ttf-parser Face::parse failed for glyph-name extraction: {:?}",
                            self.base_font,
                            e
                        );
                        return None;
                    },
                };
                let n = face.number_of_glyphs();
                // `number_of_glyphs` returns u16; cap the vec at that size.
                let mut out: Vec<Option<String>> = Vec::with_capacity(n as usize);
                let mut found_any = false;
                let names = EmbeddedNames::new(&face);
                for g in 0..n {
                    let name = names.usable_name(g).map(str::to_string);
                    if name.is_some() {
                        found_any = true;
                    }
                    out.push(name);
                }
                if !found_any {
                    log::debug!(
                        "Font '{}': embedded program has no usable glyph names (post Format 3 or stripped)",
                        self.base_font
                    );
                    return None;
                }
                log::info!(
                    "Font '{}': cached {} embedded glyph names (post/charset) for §9.10.2 Priority 3c fallback",
                    self.base_font,
                    out.iter().filter(|n| n.is_some()).count(),
                );
                Some(out)
            })
            .as_ref()?;
        names.get(gid as usize).and_then(|n| n.as_deref())
    }

    /// Authoritative glyph name for a *simple* font character code, in priority
    /// order (ISO 32000-1 §9.6.6.1 / §9.10.2):
    /// (a) the `/Differences` glyph name retained in `diff_glyph_names`;
    /// (b) else the embedded post/charset glyph name for the code's GID
    ///     (`embedded_glyph_name`), when the embedded program carries names;
    ///
    /// Used by the punctuation-recovery interceptions in `char_to_unicode`.
    ///
    /// **There is deliberately no third fallback to the base encoding**, which
    /// was proposed as the load-bearing step. Both forms of it were built and
    /// tried on real documents, and both are worse than the gap they close:
    ///
    /// * The **general** form — resolve any code through `/BaseEncoding` when
    ///   `/Differences` and the embedded program are silent — broke a
    ///   mathematical paper, turning `a ≜ b` into `a , b`. The font
    ///   maps a WinAnsi code point to U+225C through its `/ToUnicode`, U+225C
    ///   is in the "non-sensible symbol" range that gates Interception A, and a
    ///   synthesised name of `comma` then overrode the mapping the file states
    ///   outright. The premise of both interceptions is that the glyph name is
    ///   *authoritative* — from `/Differences` or the embedded program, which
    ///   are statements the font makes about that code. A name derived from the
    ///   base encoding is the default assumption, and a `/ToUnicode` entry
    ///   exists precisely to contradict the default, so the general form
    ///   inverts the rule it is meant to serve.
    ///
    /// * The form **narrowed to code 0xAD**, which is the only code with a
    ///   clause behind it (Annex D note 5: WinAnsi's duplicate code "shall be
    ///   typographically the same as hyphen"), changes nothing on those
    ///   documents — and it turns a reflow-marked `un<AD>be<AD>lievable` into
    ///   `un-be-lievable`. Wrap and reflow markers far outnumber painted
    ///   dashes, so trading the first two groups for the third is the wrong
    ///   direction.
    ///
    /// Neither form reaches the reported document either: its 0xAD never
    /// arrives at an interception. What did land is that both interceptions now ask this same
    /// accessor rather than one of them reading `diff_glyph_names` directly.
    ///
    /// The glyph name a byte selects in an embedded Type 1 program, for the
    /// renderer.
    ///
    /// ISO 32000-1:2008 §9.6.6.2: `/Differences` first; then the base
    /// encoding — the one the font dictionary names, or, when it names none,
    /// the program's own built-in encoding; a program that declares
    /// `StandardEncoding` resolves through that table. WinAnsi is the last
    /// resort, for a dictionary that says nothing and a program whose
    /// encoding does not cover the code.
    pub(crate) fn type1_glyph_name(
        &self,
        code: u8,
        program: &crate::fonts::type1_program::Type1Program,
    ) -> Option<String> {
        use crate::fonts::cff_encoding::{mac_roman_byte_to_name, standard_encoding_byte_to_name};
        if let Some(name) = self.diff_glyph_names.get(&code) {
            return Some(name.clone());
        }
        let from_builtin = || {
            if program.uses_standard_encoding {
                standard_encoding_byte_to_name(code).map(str::to_string)
            } else {
                program.builtin_encoding.get(&code).cloned()
            }
        };
        let named = match &self.encoding {
            Encoding::Standard(name) => match name.as_str() {
                "WinAnsiEncoding" => {
                    Self::gid_to_standard_glyph_name(u16::from(code)).map(str::to_string)
                },
                "MacRomanEncoding" => mac_roman_byte_to_name(code).map(str::to_string),
                "StandardEncoding" => standard_encoding_byte_to_name(code).map(str::to_string),
                _ => from_builtin(),
            },
            // /Differences over a named base keep that base for the codes
            // they leave out; a dictionary that names none, or no /Encoding
            // at all: the program's own encoding is the base.
            Encoding::Custom(_) | Encoding::Identity => match self.base_encoding.as_deref() {
                Some("WinAnsiEncoding") => {
                    Self::gid_to_standard_glyph_name(u16::from(code)).map(str::to_string)
                },
                Some("MacRomanEncoding") => mac_roman_byte_to_name(code).map(str::to_string),
                Some("StandardEncoding") => {
                    standard_encoding_byte_to_name(code).map(str::to_string)
                },
                _ => from_builtin(),
            },
        };
        named
            .or_else(|| standard_encoding_byte_to_name(code).map(str::to_string))
            .or_else(|| Self::gid_to_standard_glyph_name(u16::from(code)).map(str::to_string))
            .or_else(|| {
                self.shows_bullet_for_unused(code)
                    .then(|| "bullet".to_string())
            })
    }

    /// Whether `code` shows a bullet because WinAnsiEncoding, the font's base
    /// encoding, leaves it unused (ISO 32000-1:2008 Annex D.2, note 3) and
    /// `/Differences` says nothing of it. The codes of a font of symbols are
    /// of its own encoding (§9.6.6.1), and so are those of a symbolic TrueType
    /// font, whatever its `/Encoding` (§9.6.6.4).
    pub(crate) fn shows_bullet_for_unused(&self, code: u8) -> bool {
        let is_base = match &self.encoding {
            Encoding::Standard(name) => name == "WinAnsiEncoding",
            Encoding::Custom(map) if self.glyph_tables.names_win_ansi => !map.contains_key(&code),
            Encoding::Custom(_) | Encoding::Identity => {
                self.base_encoding.as_deref() == Some("WinAnsiEncoding")
            },
        };
        is_base
            && self.subtype != "Type0"
            && is_unused_in_win_ansi(code)
            && !(self.subtype == "TrueType" && self.is_symbolic())
            && !self.diff_glyph_names.contains_key(&code)
            && !self.is_symbol_or_zapf_dingbats()
            && self.wingdings_character('\u{80}').is_none()
    }

    /// The encoding, with the bullet at each code that shows it
    /// ([`Self::shows_bullet_for_unused`]).
    fn encoding_with_its_bullets(&self) -> std::borrow::Cow<'_, Encoding> {
        let Encoding::Custom(map) = &self.encoding else {
            return std::borrow::Cow::Borrowed(&self.encoding);
        };
        let mut codes = (0..=255)
            .filter(|&code| self.shows_bullet_for_unused(code))
            .peekable();
        if codes.peek().is_none() {
            return std::borrow::Cow::Borrowed(&self.encoding);
        }
        let mut map = map.clone();
        map.extend(codes.map(|code| (code, '\u{2022}')));
        std::borrow::Cow::Owned(Encoding::Custom(map))
    }

    /// The bullet of a TrueType program, for a code that shows it
    /// ([`Self::shows_bullet_for_unused`]). It is asked for last: a subset
    /// whose own `cmap` has the code keeps the glyph there.
    pub(crate) fn bullet_gid_for_unused(
        &self,
        face: &ttf_parser::Face<'_>,
        code: u8,
    ) -> Option<u16> {
        if !self.shows_bullet_for_unused(code) {
            return None;
        }
        face.glyph_index('\u{2022}')
            .map(|glyph| glyph.0)
            .filter(|&glyph| glyph != 0)
            .or_else(|| truetype_gid_of_name(face, "bullet"))
    }

    /// The glyph name a code selects in a simple TrueType font
    /// (ISO 32000-1:2008 §9.6.6.4): `/Differences` first, then the base
    /// encoding the dictionary names, and StandardEncoding when it names
    /// none.
    pub(crate) fn truetype_glyph_name(&self, code: u8) -> Option<String> {
        if let Some(name) = self.diff_glyph_names.get(&code) {
            return Some(name.clone());
        }
        let named = |name: &str| match name {
            "WinAnsiEncoding" => super::annex_d_names::win_ansi(code),
            "MacRomanEncoding" => super::annex_d_names::mac_roman(code),
            _ => super::annex_d_names::standard(code),
        };
        let base = match &self.encoding {
            Encoding::Standard(name) => named(name),
            // /Differences over a named base keep that base for the codes
            // they leave out; with none named, StandardEncoding is the base.
            Encoding::Custom(_) | Encoding::Identity => {
                named(self.base_encoding.as_deref().unwrap_or("StandardEncoding"))
            },
        };
        base.map(str::to_string)
    }

    /// The glyph a simple TrueType font's code selects, as ISO 32000-1:2008
    /// §9.6.6.4 sets out. A symbolic font looks the code up in (3,0) — as the
    /// code itself and prefixed by 0xF0, 0xF1 and 0xF2, the ranges a symbol
    /// subtable may use — and then in (1,0). A non-symbolic font maps the code
    /// to a glyph name through its encoding, and the name to Unicode for (3,1)
    /// or to its Mac OS Roman code (Annex D) for (1,0), then to the glyph of
    /// that name in the program. `None` when none of these finds a glyph.
    pub(crate) fn simple_truetype_gid(&self, face: &ttf_parser::Face, code: u8) -> Option<u16> {
        use ttf_parser::PlatformId;
        let c = u32::from(code);
        if self.is_symbolic() {
            return [0, 0xF000, 0xF100, 0xF200]
                .into_iter()
                .find_map(|base| gid_in_subtable(face, PlatformId::Windows, 0, base + c))
                .or_else(|| gid_in_subtable(face, PlatformId::Macintosh, 0, c));
        }
        truetype_gid_of_name(face, &self.truetype_glyph_name(code)?)
    }

    /// For each one-byte code of a simple font, whether its embedded program
    /// has a glyph for it (§9.6.6: the code selects a glyph through the
    /// encoding, by name in a Type 1 or CFF program, through the `cmap` in a
    /// TrueType one, §9.6.6.4). `None` when the font embeds no program, or one
    /// this cannot read, so the question cannot be answered from the program.
    pub(crate) fn embedded_glyph_codes(&self) -> Option<&[bool; 256]> {
        self.glyph_tables
            .glyph_codes
            .get_or_init(|| self.read_embedded_glyph_codes())
            .as_deref()
    }

    fn read_embedded_glyph_codes(&self) -> Option<Box<[bool; 256]>> {
        if self.subtype == "Type0" || self.subtype == "Type3" {
            return None;
        }
        let data = self.embedded_font_data.as_deref()?;
        let mut present = Box::new([false; 256]);
        if super::type1_program::Type1Program::looks_like_type1(data) {
            let program = self.type1_program()?;
            for code in 0..=255u8 {
                present[usize::from(code)] = self
                    .type1_glyph_name(code, &program)
                    .is_some_and(|name| name != ".notdef" && program.has_glyph(&name));
            }
            return Some(present);
        }
        let face = counted_face_parse(data, 0).ok()?;
        let truetype = face.tables().glyf.is_some();
        // A TrueType program with no cmap selects glyphs by nothing this can
        // read: no answer, rather than "no glyph".
        if truetype && face.tables().cmap.is_none() {
            return None;
        }
        // A program with no Unicode subtable cannot be reached by §9.6.6.4's
        // name route at all; a reader then finds glyphs by the code, as the
        // renderer does: in a (3,0) table (also in its 0xF0xx range) whatever
        // the Symbolic flag says, then in (1,0). With a Unicode subtable the
        // name route is the answer, and a code it finds no glyph for has none
        // (the byte would select some other glyph).
        let unicode_cmap = face.tables().cmap.is_some_and(|c| {
            c.subtables.into_iter().any(|s| {
                matches!(
                    (s.platform_id, s.encoding_id),
                    (ttf_parser::PlatformId::Windows, 1 | 10)
                        | (ttf_parser::PlatformId::Unicode, _)
                )
            })
        });
        let by_code = |code: u8| -> Option<u16> {
            if unicode_cmap {
                return None;
            }
            let c = u32::from(code);
            let subtables = face.tables().cmap?.subtables;
            subtables
                .into_iter()
                .filter(|s| {
                    matches!(
                        (s.platform_id, s.encoding_id),
                        (ttf_parser::PlatformId::Windows, 0)
                            | (ttf_parser::PlatformId::Macintosh, 0)
                    )
                })
                .find_map(|s| [c, 0xF000 + c].into_iter().find_map(|cp| s.glyph_index(cp)))
                .map(|g| g.0)
                .filter(|&g| g != 0)
        };
        for code in 0..=255u8 {
            let gid = if truetype {
                self.simple_truetype_gid(&face, code)
                    .or_else(|| by_code(code))
                    .or_else(|| self.bullet_gid_for_unused(&face, code))
            } else if let Some(map) = self.cff_gid_map() {
                map.get(&code).copied().filter(|&g| g != 0)
            } else {
                self.truetype_glyph_name(code)
                    .filter(|name| name != ".notdef")
                    .and_then(|name| face.glyph_index_by_name(&name))
                    .map(|g| g.0)
                    .filter(|&g| g != 0)
            };
            present[usize::from(code)] = gid.is_some();
        }
        Some(present)
    }

    fn glyph_name_for_code(&self, char_code: u32) -> Option<&str> {
        if let Some(name) = self.diff_glyph_names.get(&(char_code as u8)) {
            return Some(name.as_str());
        }
        // Fall back to the embedded program's glyph name for this code's GID.
        // For embedded CFF subsets the byte_code → GID map is authoritative;
        // otherwise treat the code as the GID (TrueType simple-font convention).
        let gid = self
            .cff_gid_map()
            .and_then(|m| m.get(&(char_code as u8)).copied())
            .unwrap_or(char_code as u16);
        self.embedded_glyph_name(gid)
    }

    /// The character Unicode encodes for a code whose ToUnicode text `mapped`
    /// is one of the private-use code points the Adobe Glyph List gives a
    /// glyph Unicode has since encoded (a bracket or brace piece, an
    /// extender, a serif or sans-serif ©®™), when the simple font names that
    /// code's glyph with that same name: `bracelefttp` mapped to U+F8F1 is
    /// U+23A7. A glyph named otherwise, or whose name cannot be read, keeps
    /// the code point the CMap gives (an icon font's own glyph at U+F8F1 is
    /// not a brace).
    fn named_character_for_private_use(&self, char_code: u32, mapped: &str) -> Option<char> {
        let mut chars = mapped.chars();
        let only = chars.next().filter(|_| chars.next().is_none())?;
        let (name, ch) = super::adobe_glyph_list::encoded_private_use_glyph(only)?;
        let code = u8::try_from(char_code)
            .ok()
            .filter(|_| self.subtype != "Type0")?;
        (self.drawn_glyph_name(code)?.as_str() == name).then_some(ch)
    }

    /// The name of the glyph a simple font's code selects, as its own
    /// program or dictionary names it: `/Differences`, then an embedded CFF
    /// program's charset, then an embedded Type 1 program's encoding (§9.6.6).
    /// `None` for a TrueType program, whose codes select glyphs through its
    /// `cmap`, not by name, and when nothing names the glyph.
    fn drawn_glyph_name(&self, code: u8) -> Option<String> {
        if let Some(name) = self.diff_glyph_names.get(&code) {
            return Some(name.clone());
        }
        if let Some(gid) = self.cff_gid_map().and_then(|m| m.get(&code).copied()) {
            return self.embedded_glyph_name(gid).map(str::to_string);
        }
        let program = self.type1_program()?;
        self.type1_glyph_name(code, &program)
    }

    /// A renderer's parsed form of the font's embedded program, made by
    /// `make` from the program's bytes the first time it is asked for and
    /// kept for the life of the font, so every text run drawn with the font
    /// shares it. `None` when the font embeds no program, `make` declines it,
    /// or it was first made as another type.
    #[cfg(feature = "rendering")]
    pub(crate) fn embedded_render_face<T: std::any::Any + Send + Sync>(
        &self,
        make: impl FnOnce(&Arc<Vec<u8>>) -> Option<T>,
    ) -> Option<Arc<T>> {
        let made = self.glyph_tables.render_face.get_or_init(|| {
            let data = self.embedded_font_data.as_ref()?;
            make(data).map(|face| Arc::new(face) as Arc<dyn std::any::Any + Send + Sync>)
        });
        made.clone()?.downcast::<T>().ok()
    }

    /// The font's embedded Type 1 program (`/FontFile`, §9.9), parsed once
    /// for the life of the font; `None` when the font embeds no Type 1
    /// program, or one that does not parse.
    pub(crate) fn type1_program(&self) -> Option<Arc<super::type1_program::Type1Program>> {
        self.glyph_tables
            .type1_program
            .get_or_init(|| {
                let data = self.embedded_font_data.as_deref()?;
                if !super::type1_program::Type1Program::looks_like_type1(data) {
                    return None;
                }
                super::type1_program::Type1Program::parse(data).map(Arc::new)
            })
            .clone()
    }

    /// The embedded font program a font descriptor's `key` entry
    /// (`FontFile`, `FontFile2` or `FontFile3`, §9.9) refers to, decoded,
    /// and a bare CFF wrapped as OpenType unless `key` is `FontFile2`. A
    /// program is decoded once per document: font dictionaries that name
    /// one descriptor, or descriptors that name one stream, share its bytes.
    fn embedded_program(
        key: &'static str,
        slot: &Object,
        base_font: &str,
        doc: &PdfDocument,
    ) -> Option<Arc<Vec<u8>>> {
        let program_ref = slot.as_reference()?;
        doc.font_program(key, program_ref, || {
            let stream = doc
                .load_object(program_ref)
                .inspect_err(|e| {
                    log::warn!(
                        "Font '{}': failed to load {} object {}: {}",
                        base_font,
                        key,
                        program_ref,
                        e
                    )
                })
                .ok()?;
            #[cfg(any(test, feature = "test-support"))]
            doc.note_font_program_decode();
            let data = doc
                .decode_stream_with_encryption(&stream, program_ref)
                .inspect_err(|e| {
                    log::warn!(
                        "Font '{}': failed to decode {} stream {}: {}",
                        base_font,
                        key,
                        program_ref,
                        e
                    )
                })
                .ok()?;
            // The key names the font type; the bytes decide. A producer
            // that files a bare CFF under /FontFile or /FontFile3 has
            // embedded a CFF, which is read through an OpenType wrapper.
            if key != "FontFile2" && is_bare_cff(&data) {
                log::info!(
                    "Font '{}': wrapping the bare CFF of {} in OpenType ({} bytes)",
                    base_font,
                    key,
                    data.len()
                );
                return Some(Arc::new(wrap_cff_in_opentype(&data)));
            }
            log::info!("Font '{}' loaded its {} program ({} bytes)", base_font, key, data.len());
            Some(Arc::new(data))
        })
    }

    /// Parse font information from a font dictionary object.
    ///
    /// # Arguments
    ///
    /// * `dict` - The font dictionary object (should be a Dictionary or Stream)
    /// * `doc` - The PDF document (needed to load referenced objects)
    ///
    /// # Returns
    ///
    /// A FontInfo struct containing the parsed font information.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The object is not a dictionary
    /// - Required font dictionary entries are missing or invalid
    /// - Referenced objects cannot be loaded
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use pdf_oxide::document::PdfDocument;
    /// use pdf_oxide::fonts::FontInfo;
    /// use pdf_oxide::object::ObjectRef;
    ///
    /// # fn example(doc: PdfDocument, font_ref: ObjectRef) -> Result<(), Box<dyn std::error::Error>> {
    /// let font_obj = doc.load_object(font_ref)?;
    /// let font_info = FontInfo::from_dict(&font_obj, &doc)?;
    /// println!("Font: {}", font_info.base_font);
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_dict(dict: &Object, doc: &PdfDocument) -> Result<Self> {
        crate::work::add(crate::work::Work::FontDictReads, 1);
        #[cfg(test)]
        if dict.as_dict().is_none() {
            NON_DICTIONARY_PARSES.with(|c| c.set(c.get() + 1));
        }
        let font_dict = dict.as_dict().ok_or_else(|| Error::ParseError {
            offset: 0,
            reason: "Font object is not a dictionary".to_string(),
        })?;

        // Extract Subtype (required). Any entry may be an object of its own (§7.3.10).
        let subtype = doc
            .entry_name(font_dict, "Subtype")
            .unwrap_or_else(|| "Unknown".to_string());

        // Extract BaseFont (required, but for a Type 3 font, which has none)
        let base_font = doc
            .entry_name(font_dict, "BaseFont")
            .or_else(|| {
                (subtype == "Type3")
                    .then(|| Self::type3_font_name(font_dict, doc))
                    .flatten()
            })
            .unwrap_or_else(|| UNNAMED_FONT.to_string());

        // Log Type 3 fonts - may require special glyph name mapping
        if subtype == "Type3" {
            let msg =
                format!("Font '{}' is Type 3 - may require special glyph name mapping", base_font);
            log::warn!("{}", msg);
            // push into the structured warning
            // sink. PDF Spec §9.6.4 "Type 3 Fonts" describes the
            // user-defined CharProcs glyph-program model; the
            // standard glyph name registry doesn't apply, so
            // extraction may fall back to glyph-name heuristics.
            // Straight to THIS document's sink. The free-function sink is
            // keyed by thread, not by document, so two documents parsed in
            // sequence on one thread take each other's warnings. `from_dict`
            // already holds `doc`, so no signature has to change — and it must
            // not, because this is a `pub fn` and the crate ships bindings for
            // fourteen languages.
            doc.push_structured_warning(crate::extractors::warnings::Warning {
                category: crate::extractors::warnings::WarningCategory::Type3Font,
                page: None,
                message: msg,
                spec_section: Some("9.6.4"),
            });
        }

        // Parse FontMatrix [a] for Type 3 fonts.
        // Standard Type 1 FontMatrix is [0.001 0 0 0.001 0 0], so widths are in 1/1000 em.
        // Type 3 fonts can use an identity FontMatrix [1 0 0 1 0 0], meaning widths are
        // in text-space units directly (no 1/1000 scaling needed).
        let type3 = type3_with_numbers_in_place(font_dict, doc);
        let font_matrix_a = if subtype == "Type3" {
            type3_font_matrix_a(&type3)
        } else {
            0.001
        };
        let type3_em = if subtype == "Type3" {
            type3_glyph_height(&type3)
        } else {
            None
        };

        // Parse FontDescriptor FIRST to get font flags (needed for encoding decision)
        // PDF Spec: ISO 32000-1:2008, Section 9.6.2 - Font Descriptor
        let (
            mut font_weight,
            mut flags,
            stem_v,
            mut embedded_font_data,
            mut is_truetype_font,
            raw_ascent,
            raw_descent,
            mut has_font_program,
        ) = if let Some(descriptor_slot) = font_dict.get("FontDescriptor") {
            // Load the FontDescriptor object: indirect (Table 111), or a
            // direct dictionary, which a malformed file may hold and which
            // the other descriptor readers of this file accept.
            if let Some(descriptor_obj) = Self::resolve_descriptor(descriptor_slot, doc) {
                if let Some(descriptor_dict) = descriptor_obj.as_dict() {
                    let weight = descriptor_dict
                        .get("FontWeight")
                        .and_then(|weight_obj| weight_obj.as_integer())
                        .map(|w| w as i32);

                    let descriptor_flags = descriptor_dict
                        .get("Flags")
                        .and_then(|flags_obj| flags_obj.as_integer())
                        .map(|f| f as i32);

                    let stem_v_value = descriptor_dict.get("StemV").and_then(|sv_obj| {
                        sv_obj
                            .as_real()
                            .map(|r| r as f32)
                            .or_else(|| sv_obj.as_integer().map(|i| i as f32))
                    });

                    let ascent_value = descriptor_dict.get("Ascent").and_then(|obj| {
                        obj.as_real()
                            .map(|r| r as f32)
                            .or_else(|| obj.as_integer().map(|i| i as f32))
                    });

                    let descent_value = descriptor_dict.get("Descent").and_then(|obj| {
                        obj.as_real()
                            .map(|r| r as f32)
                            .or_else(|| obj.as_integer().map(|i| i as f32))
                    });

                    // Load embedded font data from FontFile2 (TrueType), FontFile (Type 1), or FontFile3 (CFF/OpenType)
                    // IMPORTANT: Track whether font is TrueType or CFF - only TrueType fonts have cmaps!
                    //
                    // Key presence is recorded separately from extraction
                    // success: a present-but-undecodable font program means
                    // the document intended to be self-contained, which
                    // downstream gates (CJK predefined-CIDFont substitution)
                    // must distinguish from "no program at all".
                    let has_font_program = descriptor_dict.contains_key("FontFile2")
                        || descriptor_dict.contains_key("FontFile3")
                        || descriptor_dict.contains_key("FontFile");
                    let (embedded_font, is_truetype_font) = if let Some(ff2_obj) =
                        descriptor_dict.get("FontFile2")
                    {
                        log::info!("Font '{}' has FontFile2 entry (TrueType)", base_font);
                        let font_data =
                            Self::embedded_program("FontFile2", ff2_obj, &base_font, doc);
                        (font_data, true) // TrueType - can have cmaps
                    } else if let Some(ff3_obj) = descriptor_dict.get("FontFile3") {
                        log::info!("Font '{}' has FontFile3 entry (CFF/OpenType)", base_font);
                        let font_data =
                            Self::embedded_program("FontFile3", ff3_obj, &base_font, doc);
                        // §9.9 Table 126: an OpenType program may hold a
                        // TrueType font, which has a glyf table and a cmap
                        // like any /FontFile2 program; a CFF has neither.
                        let is_truetype = font_data
                            .as_deref()
                            .is_some_and(|data| has_sfnt_table(data, b"glyf"));
                        (font_data, is_truetype)
                    } else if let Some(ff_obj) = descriptor_dict.get("FontFile") {
                        log::info!("Font '{}' has FontFile entry (Type 1)", base_font);
                        let font_data = Self::embedded_program("FontFile", ff_obj, &base_font, doc);
                        (font_data, false) // Type 1 - no TrueType cmap
                    } else {
                        log::debug!("Font '{}' has no embedded font data", base_font);
                        (None, false)
                    };

                    (
                        weight,
                        descriptor_flags,
                        stem_v_value,
                        embedded_font,
                        is_truetype_font,
                        ascent_value,
                        descent_value,
                        has_font_program,
                    )
                } else {
                    (None, None, None, None, false, None, None, false)
                }
            } else {
                (None, None, None, None, false, None, None, false)
            }
        } else {
            (None, None, None, None, false, None, None, false)
        };

        // TrueType cmap extraction is now LAZY — deferred until first access via
        // truetype_cmap() accessor. This saves 10-25ms per font when ToUnicode CMap
        // (Priority 1) resolves all characters, making the cmap unnecessary.
        // The is_truetype_font flag is recorded here for the lazy accessor to use.

        // Helper function to check if font is symbolic (bit 3 set)
        let is_symbolic_font = |flags_opt: Option<i32>| -> bool {
            if let Some(flags_value) = flags_opt {
                const SYMBOLIC_BIT: i32 = 1 << 2; // Bit 3
                (flags_value & SYMBOLIC_BIT) != 0
            } else {
                // Fallback: check font name. Not a Type 3 font's: its
                // `/Encoding` is required and complete (§9.6.6.3), whatever it
                // is called.
                let name_lower = base_font.to_lowercase();
                subtype != "Type3"
                    && (name_lower.contains("symbol")
                        || name_lower.contains("zapf")
                        || name_lower.contains("dingbat"))
            }
        };

        // Parse encoding (now that we have flags)
        // PDF Spec: ISO 32000-1:2008, Section 9.6.6.1
        // "For symbolic fonts, the Encoding entry is ignored"
        //
        // However, many PDF generators (LaTeX, LibreOffice, etc.) incorrectly set the
        // Symbolic flag on non-symbolic fonts. When an explicit /Encoding entry exists,
        // we always parse it — real-world PDF viewers (MuPDF, poppler, pdf.js) do the same.
        // The Symbolic flag only controls behavior when NO /Encoding is present.
        // Pre-parse font program encoding (needed for /Differences base encoding per PDF spec)
        //
        // The program's encoding is read as code → text: a compound glyph
        // name (`f_f_i`) stands for several characters, which the
        // single-character map cannot hold; those codes go to the
        // multi-character map wherever the built-in encoding applies.
        let font_program_enc_text: Option<HashMap<u8, String>> =
            if let Some(font_data) = &embedded_font_data {
                if subtype == "Type1" || subtype == "MMType1" {
                    // A ZapfDingbats program names its glyphs `a1`…`a191`
                    // (Annex D.6); its built-in encoding is read through
                    // those names, as a /Differences array is.
                    if Self::base_font_name_is_zapf_dingbats(&base_font) {
                        super::type1_encoding::parse_type1_encoding_text_with(
                            font_data,
                            super::zapf_dingbats::unicode_for_glyph_name,
                        )
                    } else {
                        super::type1_encoding::parse_type1_encoding_text(font_data)
                    }
                } else {
                    super::cff_encoding::parse_cff_encoding_text(font_data)
                }
            } else {
                None
            };
        let font_program_enc_cache: Option<HashMap<u8, char>> =
            font_program_enc_text.as_ref().map(single_char_entries);
        let font_program_enc_multi: HashMap<u8, String> = font_program_enc_text
            .as_ref()
            .map(multi_char_entries)
            .unwrap_or_default();
        // A `/Type1` font may embed a CFF under `/FontFile3`, which opens with
        // the CFF header (major version 1) or `OTTO`; the Type 1 parser above
        // reads nothing true from it. With no `/Encoding` the code is read
        // through the program's built-in encoding (§9.6.6.1), so that branch
        // reads the CFF's own: for a program with no `Encoding` operator
        // that is StandardEncoding, each code's glyph found in the charset by
        // name, never the glyph whose index equals the code. A named
        // `/Encoding` is left as it was.
        let cff_builtin_of_type1: Option<HashMap<u8, String>> = embedded_font_data
            .as_ref()
            .filter(|d| {
                (subtype == "Type1" || subtype == "MMType1")
                    && (d.first() == Some(&1) || d.starts_with(b"OTTO"))
            })
            .and_then(|d| super::cff_encoding::parse_cff_builtin_encoding(d));

        // Writing-mode signal sourced from the encoding object. Resolved
        // here because the `Encoding` enum collapses `Identity-H` and
        // `Identity-V` to the same `Encoding::Identity` variant — we need
        // the original name to recover wmode. Defaults to `0` (horizontal)
        // when no encoding object is present.
        let mut encoding_wmode: u8 = 0;
        let mut encoding_cmap: Option<std::sync::Arc<super::cmap::CidCMap>> = None;
        // The writing mode that the program of an embedded Encoding CMap sets.
        let mut program_wmode: Option<u8> = None;
        // Diagnostics a cache hit could not raise again from the font.
        let mut load_warnings: Vec<crate::extractors::warnings::Warning> = Vec::new();
        let (encoding, diff_multi_char_map, diff_glyph_names) = if let Some(enc_obj) =
            font_dict.get("Encoding")
        {
            let resolved_enc_obj = doc.resolve_shared(enc_obj)?;
            let resolved_enc_obj: &Object = &resolved_enc_obj;

            // A Type0 font's embedded CMap stream is the code → CID mapping
            // (§9.7.5); keep it, so the renderer indexes /CIDToGIDMap and /W
            // by CID rather than by code.
            if subtype == "Type0" {
                if let (Object::Stream { .. }, Some(enc_ref)) =
                    (resolved_enc_obj, enc_obj.as_reference())
                {
                    if let Some(read) = doc.encoding_cmap(enc_ref) {
                        log::debug!(
                            "Font '{}': embedded /Encoding CMap stream read, \
                             code→CID entries present: {}",
                            base_font,
                            !read.mappings.is_empty()
                        );
                        if read.mappings.notdef_cut() {
                            let warning = super::cmap::notdef_cut_warning(&base_font);
                            doc.push_structured_warning(warning.clone());
                            load_warnings.push(warning);
                        }
                        if !read.mappings.is_empty() {
                            encoding_cmap = Some(std::sync::Arc::clone(&read.mappings));
                        }
                        program_wmode = read.writing_mode;
                    }
                }
            }

            // §9.7.5.2: a predefined CMap named in place of a stream maps
            // codes to CIDs through the Table 118 CMap of that name. A name
            // outside Table 118 has no table here, so its codes are taken as
            // CIDs, or matched through Unicode for widths: an approximation,
            // reported rather than silent.
            if subtype == "Type0" {
                if let Object::Name(cmap_name) = resolved_enc_obj {
                    if let Some(cmap) = super::predefined_cmap::predefined_cmap(cmap_name) {
                        encoding_cmap = Some(cmap);
                    } else if cmap_name != "Identity-H" && cmap_name != "Identity-V" {
                        // To this document, and kept on the font so a cache
                        // hit in another document raises it there too.
                        let warning = crate::extractors::warnings::Warning {
                            category: crate::extractors::warnings::WarningCategory::Font,
                            page: None,
                            message: format!(
                                "font '{base_font}': /{cmap_name} is not one of the \
                                 predefined CMaps of Table 118; its codes are mapped to CIDs \
                                 by approximation, so glyphs and widths may be wrong"
                            ),
                            spec_section: Some("9.7.5.2"),
                        };
                        doc.push_structured_warning(warning.clone());
                        load_warnings.push(warning);
                    }
                }
            }

            // Inspect for `-V` predefined name or embedded `/WMode 1 def`
            // before parse_encoding flattens the variant.
            let (_enc_name, wm) =
                Self::resolve_encoding_writing_mode(resolved_enc_obj, program_wmode, doc);
            encoding_wmode = wm;

            if is_symbolic_font(flags) {
                log::debug!(
                    "Font '{}' is symbolic (Flags={:?}) but has /Encoding — parsing it anyway (common in LaTeX/LibreOffice PDFs)",
                    base_font,
                    flags
                );
            } else {
                log::debug!("Font '{}' using /Encoding entry", base_font);
            }
            let (mut parsed_enc, mut multi_map, glyph_names) = Self::parse_encoding(
                resolved_enc_obj,
                doc,
                font_program_enc_cache
                    .as_ref()
                    .map(|chars| (chars, &font_program_enc_multi)),
            )?;

            // ISO 32000-1:2008 Annex D.6: the ZapfDingbats set's glyph names
            // (`a1`…`a191`, `a202`…`a206`) are not in the Adobe Glyph List
            // proper, so a `/Differences [1 /a109 /a110 …]` selecting card
            // suits by name resolved to nothing. The names belong to
            // that one font: a TeX Type 3 picture font calls its glyphs `a1`,
            // `a2`, … too, and reading those as scissors put ✁ into a paper's
            // shuffle-product symbol. So the set is consulted only when the
            // base font is ZapfDingbats.
            if subtype != "Type3" && Self::base_font_name_is_zapf_dingbats(&base_font) {
                if let Encoding::Custom(map) = &mut parsed_enc {
                    #[expect(
                        clippy::iter_over_hash_type,
                        reason = "the codes are distinct keys, and an existing entry is never overwritten"
                    )]
                    for (code, name) in &glyph_names {
                        if !map.contains_key(code) {
                            if let Some(ch) = super::zapf_dingbats::unicode_for_glyph_name(name) {
                                map.insert(*code, ch);
                            }
                        }
                    }
                }
            }

            // When /Encoding is a named encoding (e.g., /WinAnsiEncoding) AND the font
            // has an embedded program, merge the font program's encoding. This handles
            // fonts where the program maps glyphs to non-standard code positions
            // (e.g., space at 0xCA) that the named encoding maps differently.
            // The font program's mappings override the standard encoding.
            if matches!(parsed_enc, Encoding::Standard(_)) {
                if let Some(prog_enc) = &font_program_enc_cache {
                    let std_name = match &parsed_enc {
                        Encoding::Standard(n) => n.clone(),
                        _ => "StandardEncoding".to_string(),
                    };

                    // Decide whether the embedded program's built-in encoding is a
                    // meaningful text encoding (a few non-standard slots to overlay,
                    // e.g. space at 0xCA) or a re-indexed *cipher* — a subset font's
                    // own glyph ordering that bears no relation to the producer's
                    // declared named base encoding. Overlaying a cipher rewrites every
                    // mapped code into mojibake. Discriminate by agreement: count how
                    // many program codes resolve to the SAME character the named base
                    // already gives. A real encoding agrees on most; a cipher on
                    // almost none.
                    let looks_like_cipher = builtin_encoding_looks_like_cipher(prog_enc, &std_name);

                    if looks_like_cipher {
                        // Trust the producer-declared named encoding; the built-in
                        // cipher would corrupt it. Leave `parsed_enc` as the named
                        // Standard encoding.
                        log::debug!(
                            "Font '{base_font}': built-in encoding disagrees with {std_name} on most overlapping codes — treating as a subset cipher and keeping the named encoding"
                        );
                    } else {
                        log::info!(
                            "Font '{}': merging {} font program encoding entries with {}",
                            base_font,
                            prog_enc.len(),
                            std_name,
                        );
                        // Build Custom map: start with the named encoding, overlay the
                        // (consistent) font program for its few non-standard slots.
                        let mut custom_map: HashMap<u8, char> = HashMap::new();
                        for code in 0u8..=255 {
                            if let Some(unicode_str) = standard_encoding_lookup(&std_name, code) {
                                if let Some(ch) = unicode_str.chars().next() {
                                    custom_map.insert(code, ch);
                                }
                            }
                        }
                        #[expect(
                            clippy::iter_over_hash_type,
                            reason = "the codes are distinct keys"
                        )]
                        for (&code, &ch) in prog_enc {
                            custom_map.insert(code, ch);
                            if is_ligature_char(ch) {
                                if let Some(expanded) = expand_ligature_char(ch) {
                                    multi_map.insert(code, expanded.to_string());
                                }
                            }
                        }
                        // A compound glyph name's code reads as all its
                        // components, not as the named encoding's letter.
                        #[expect(
                            clippy::iter_over_hash_type,
                            reason = "the codes are distinct keys"
                        )]
                        for (&code, text) in &font_program_enc_multi {
                            custom_map.remove(&code);
                            multi_map.insert(code, text.clone());
                        }
                        parsed_enc = Encoding::Custom(custom_map);
                    }
                }
            }

            (parsed_enc, multi_map, glyph_names)
        } else {
            // No /Encoding entry — use font program's built-in encoding if available
            if let Some(prog_text) = cff_builtin_of_type1.or(font_program_enc_text) {
                let prog_enc = single_char_entries(&prog_text);
                log::info!(
                    "Font '{}' using built-in font program encoding ({} mappings)",
                    base_font,
                    prog_text.len()
                );
                // Compound glyph names read as all their components.
                let mut multi_map: HashMap<u8, String> = multi_char_entries(&prog_text);
                #[expect(clippy::iter_over_hash_type, reason = "the codes are distinct keys")]
                for (&code, &ch) in &prog_enc {
                    if is_ligature_char(ch) {
                        if let Some(expanded) = expand_ligature_char(ch) {
                            multi_map.insert(code, expanded.to_string());
                        }
                    }
                }
                (Encoding::Custom(prog_enc), multi_map, HashMap::new())
            } else if is_symbolic_font(flags) {
                log::debug!(
                    "Font '{}' is symbolic with no /Encoding - will use built-in encoding (Symbol/ZapfDingbats)",
                    base_font
                );
                (
                    Encoding::Standard("SymbolicBuiltIn".to_string()),
                    HashMap::new(),
                    HashMap::new(),
                )
            } else {
                log::debug!(
                    "Font '{}' has no /Encoding entry - defaulting to StandardEncoding",
                    base_font
                );
                (
                    Encoding::Standard("StandardEncoding".to_string()),
                    HashMap::new(),
                    HashMap::new(),
                )
            }
        };

        // The base encoding the dictionary names, which `Encoding::Custom`
        // does not keep.
        let encoding_entry = font_dict
            .get("Encoding")
            .and_then(|o| doc.resolve_shared(o).ok());
        let names_win_ansi =
            encoding_entry.as_deref().and_then(Object::as_name) == Some("WinAnsiEncoding");
        let base_encoding = encoding_entry.as_deref().and_then(|o| {
            o.as_dict()
                .and_then(|d| d.get("BaseEncoding"))
                .and_then(Object::as_name)
                .map(str::to_string)
        });
        // The glyph-name lookups below know these three; any other name
        // (MacExpertEncoding included) gets no base, which is said here
        // rather than left to read as StandardEncoding silently.
        if let Some(name) = base_encoding.as_deref() {
            if !matches!(name, "WinAnsiEncoding" | "MacRomanEncoding" | "StandardEncoding") {
                log::warn!(
                    "Font '{}': /BaseEncoding /{} is not supported; the codes /Differences \
                     leaves out use the default base",
                    base_font,
                    name
                );
            }
        }

        // Parse ToUnicode CMap if present (Phase 5.1: Lazy Loading)
        // The CMap stream is stored raw and parsed only on first character lookup
        let to_unicode = if let Some(cmap_ref) = font_dict
            .get("ToUnicode")
            .and_then(|obj| obj.as_reference())
        {
            let stream_opt = match doc.load_object(cmap_ref) {
                Ok(cmap_obj) => {
                    match doc.decode_stream_with_encryption(&cmap_obj, cmap_ref) {
                        Ok(data) => Some(data),
                        Err(e) => {
                            log::warn!(
                                "Font '{}': Failed to decrypt/decode ToUnicode CMap stream {:?}: {}",
                                base_font, cmap_ref, e
                            );
                            None
                        },
                    }
                },
                Err(e) => {
                    log::warn!(
                        "Font '{}': Failed to load ToUnicode CMap object {:?}: {}",
                        base_font,
                        cmap_ref,
                        e
                    );
                    None
                },
            };

            if let Some(stream_bytes) = stream_opt {
                // Store raw bytes for lazy parsing — LazyCMap handles errors on first access.
                // Skipping eager validation avoids parsing every CMap twice.
                log::info!(
                    "ToUnicode CMap stream loaded for font '{}': {} bytes (lazy parsing enabled)",
                    base_font,
                    stream_bytes.len()
                );
                Some(LazyCMap::new(stream_bytes))
            } else {
                // Specific error already logged above in the match arms
                None
            }
        } else {
            if subtype == "Type0" {
                let warning = missing_tounicode_warning(&base_font);
                log::warn!("{}", warning.message);
                // push to the structured sink. PDF
                // Spec §9.10.2 "ToUnicode CMaps" describes the
                // mapping; absent ToUnicode triggers the fallback
                // chain (Encoding → AGL → CID-as-Unicode) per §9.10.3.
                // Same reasoning as the Type 3 site above: the document is
                // already in scope, so the warning is attributed to it rather
                // than to whichever thread happened to parse it. A cache hit
                // in another document replays it (`load_diagnostics`).
                doc.push_structured_warning(warning);
            }
            None
        };

        // Parse /Widths array for glyph width information
        // PDF Spec: ISO 32000-1:2008, Section 9.7.4 - Font Widths
        //
        // For simple fonts (Type1, TrueType), widths are specified as an array
        // of integers in 1000ths of em, indexed from FirstChar to LastChar.
        //
        // Note: Type0 (CID) fonts use a different /W array format, parsed via parse_descendant_fonts below
        let (widths, first_char, last_char) = if subtype != "Type0" {
            // Try to parse /Widths array
            let widths_opt = font_dict.get("Widths").and_then(|widths_obj| {
                // Handle both direct arrays and references
                let resolved = if let Some(ref_obj) = widths_obj.as_reference() {
                    doc.load_object(ref_obj).ok()?
                } else {
                    widths_obj.clone()
                };

                // Each element is the width of one code, in order, and may be
                // indirect (§7.3.10). An element that is not a number keeps
                // its place, so the widths after it stay on their codes.
                // A simple font's codes are single bytes, so no element past
                // the 256th can be a width, however many references follow;
                // each distinct reference is loaded once.
                let mut loaded: HashMap<crate::object::ObjectRef, Object> = HashMap::new();
                resolved.as_array().map(|arr| {
                    arr.iter()
                        .take(256)
                        .map(|obj| {
                            let obj = match obj {
                                Object::Reference(r) => loaded
                                    .entry(*r)
                                    .or_insert_with(|| {
                                        doc.load_object(*r)
                                            .ok()
                                            .filter(|v| {
                                                matches!(v, Object::Integer(_) | Object::Real(_))
                                            })
                                            .unwrap_or(Object::Null)
                                    })
                                    .clone(),
                                direct => direct.clone(),
                            };
                            obj.as_integer()
                                .map(|i| i as f32)
                                .or_else(|| obj.as_real().map(|r| r as f32))
                                .unwrap_or_else(|| {
                                    log::warn!(
                                        "Font '{}': a /Widths element is not a number; using 0",
                                        base_font
                                    );
                                    0.0
                                })
                        })
                        .collect::<Vec<f32>>()
                })
            });

            let char_code = |key: &str| {
                font_dict
                    .get(key)
                    .and_then(|obj| doc.resolve_object(obj).ok())
                    .and_then(|obj| obj.as_integer())
                    .and_then(|i| u32::try_from(i).ok())
            };
            let first = char_code("FirstChar");
            let last = char_code("LastChar");

            if widths_opt.is_some() {
                log::debug!(
                    "Font '{}': parsed {} widths (FirstChar={:?}, LastChar={:?})",
                    base_font,
                    widths_opt.as_ref().map(|w| w.len()).unwrap_or(0),
                    first,
                    last
                );
            } else {
                log::debug!("Font '{}': no /Widths array found, will use default width", base_font);
            }

            (widths_opt, first, last)
        } else {
            // Type0 fonts use /W and /DW arrays parsed via parse_descendant_fonts
            log::debug!("Font '{}': Type0 font, widths parsed from CIDFont /W array", base_font);
            (None, None, None)
        };

        // Table 122: the width of a code outside FirstChar..LastChar.
        let missing_width = font_dict
            .get("FontDescriptor")
            .and_then(|slot| Self::resolve_descriptor(slot, doc))
            .and_then(|d| {
                let w = d.as_dict()?.get("MissingWidth")?;
                w.as_real()
                    .map(|r| r as f32)
                    .or_else(|| w.as_integer().map(|i| i as f32))
            });

        // Set default width based on font characteristics
        // PDF Spec: Typical values are 500-600 for proportional fonts, ~600 for monospace
        let default_width = if let Some(flags_val) = flags {
            const FIXED_PITCH_BIT: i32 = 1 << 0; // Bit 1
            if (flags_val & FIXED_PITCH_BIT) != 0 {
                600.0 // Monospace font
            } else {
                500.0 // Proportional font
            }
        } else {
            // No flags, use middle-ground default
            550.0
        };

        // Table 122: a descriptor that states /MissingWidth gives the width of
        // a code outside FirstChar..LastChar, and no guess is needed.
        let default_width = missing_width.unwrap_or(default_width);

        // The heuristic above is calibrated for standard fonts where font_matrix_a = 0.001
        // (i.e. glyph-space units are 1/1000 em).  Type3 fonts can use an arbitrary
        // FontMatrix; if font_matrix_a differs from 0.001, rescale so that callers
        // multiplying by font_matrix_a still get the intended em-fraction result.
        let default_width = if subtype == "Type3" && font_matrix_a != 0.001 && font_matrix_a != 0.0
        {
            default_width * 0.001 / font_matrix_a
        } else {
            default_width
        };

        // Phase 3: Parse DescendantFonts for Type0 fonts
        let (
            cid_to_gid_map,
            cid_system_info,
            cid_font_type,
            cid_widths,
            cid_default_width,
            has_explicit_dw,
            descendant_tt_cmap,
            desc_raw_ascent,
            desc_raw_descent,
            cid_vertical_metrics,
            cid_default_vertical_metrics,
        ) = if subtype == "Type0" {
            match Self::parse_descendant_fonts(font_dict, &base_font, doc) {
                Ok((
                    map,
                    info,
                    ftype,
                    widths,
                    dw,
                    explicit_dw,
                    desc_truetype,
                    (desc_has_font_program, desc_embedded),
                    d_ascent,
                    d_descent,
                    vmetrics,
                    dvmetrics,
                )) => {
                    log::info!(
                            "Font '{}': Parsed DescendantFonts - CIDFontType={}, CIDSystemInfo={}-{}, widths={}, embedded={}",
                            base_font,
                            ftype.as_ref().unwrap_or(&"Unknown".to_string()),
                            info.as_ref()
                                .map(|s| s.registry.as_str())
                                .unwrap_or("Unknown"),
                            info.as_ref()
                                .map(|s| s.ordering.as_str())
                                .unwrap_or("Unknown"),
                            widths.as_ref().map(|m| m.len()).unwrap_or(0),
                            desc_embedded.is_some()
                        );
                    // Use embedded font data from CIDFont descendant if top-level
                    // didn't have it. A TrueType descendant program then also
                    // gives the font its cmap, parsed from those bytes when a
                    // code first needs it. A top-level program the wrapper
                    // should not have keeps its place, and the descendant's
                    // cmap is read now, as the font holds no copy of it.
                    let tt_cmap = if desc_embedded.is_some() && embedded_font_data.is_none() {
                        embedded_font_data = desc_embedded;
                        is_truetype_font |= desc_truetype;
                        None
                    } else if desc_truetype {
                        desc_embedded
                            .as_deref()
                            .and_then(|data| TrueTypeCMap::from_font_data(data).ok())
                            .filter(|cmap| !cmap.is_empty())
                    } else {
                        None
                    };
                    has_font_program |= desc_has_font_program;
                    // The Type 0 parent has no descriptor (Table 117): the
                    // weight and flags are the descendant's. StemV is not
                    // taken: it feeds a weight heuristic that misfires on
                    // descriptors that state a generic stem width.
                    let (d_weight, d_flags, w_absent) =
                        Self::descendant_style_hints(font_dict, doc);
                    // 400 is the regular weight a descriptor writes by default; it
                    // is no statement that overrides what the program's tables or
                    // the face name say.
                    font_weight = font_weight.or(d_weight.filter(|w| *w != 400));
                    flags = flags.or(d_flags.map(|f| {
                        Self::cid_descendant_flags(f, widths.as_ref(), explicit_dw, w_absent)
                    }));
                    (
                        map,
                        info,
                        ftype,
                        widths,
                        dw,
                        explicit_dw,
                        tt_cmap,
                        d_ascent,
                        d_descent,
                        vmetrics,
                        dvmetrics,
                    )
                },
                Err(e) => {
                    log::warn!(
                        "Font '{}': Failed to parse DescendantFonts: {}. Using Identity fallback.",
                        base_font,
                        e
                    );
                    (
                        Some(CIDToGIDMap::Identity),
                        None,
                        None,
                        None,
                        1000.0,
                        false,
                        None,
                        None,
                        None,
                        None,
                        VerticalMetrics::SPEC_DEFAULT,
                    )
                },
            }
        } else {
            (
                None,
                None,
                None,
                None,
                1000.0,
                false,
                None,
                None,
                None,
                None,
                VerticalMetrics::SPEC_DEFAULT,
            )
        };

        // For Type0 fonts the /FontDescriptor lives on the CIDFont descendant (§9.7.4).
        // If the top-level font had no descriptor (the common case), fall back to the
        // descendant's values so CID/CJK glyphs get real metrics instead of the 0.95/-0.35
        // Poppler-compatible default.
        let raw_ascent = raw_ascent.or(desc_raw_ascent);
        let raw_descent = raw_descent.or(desc_raw_descent);

        // Pre-populate OnceLock with descendant's TrueType cmap if available.
        // Otherwise leave it for lazy extraction from embedded_font_data.
        let truetype_cmap_lock = std::sync::OnceLock::new();
        if let Some(desc_cmap) = descendant_tt_cmap {
            let _ = truetype_cmap_lock.set(Some(desc_cmap));
        }

        // Parse CFF GID mapping ONLY for simple (non-Type0) fonts with embedded CFF data.
        // Type0/CID fonts use Identity-H encoding and CIDToGIDMap, not CFF Standard Encoding.
        //
        // §9.6.6: the byte → GID resolution must use the PDF font dictionary's
        // /Encoding as the byte → glyph-name source and the CFF Charset as the
        // glyph-name → GID resolver. Subsetter-emitted custom CFF Encoding
        // tables are frequently sparse (some prepress subsetters emit only
        // `space` and `A`) and would silently drop most content bytes to
        // `.notdef` without this routing.
        // A CID-keyed CFF carries its own CID -> GID table in the charset, and
        // §9.7.4.2 requires it to be used. Only built for Type0, since the
        // clause is about CIDFonts; `None` for everything else means "the CID
        // is the GID", which is the other half of the same clause.
        let cff_cid_to_gid = if subtype == "Type0" {
            embedded_font_data.as_ref().and_then(|data| {
                super::cff_encoding::parse_cff_cid_to_gid(data).inspect(|map| {
                    log::debug!(
                        "Font '{}': CID-keyed CFF, {} CID->GID entries from the charset",
                        base_font,
                        map.len()
                    );
                })
            })
        } else {
            None
        };

        let _held_cid_tables = match heap_bytes_of(&cid_widths)
            + heap_bytes_of(&cid_vertical_metrics)
            + heap_bytes_of(&cff_cid_to_gid)
        {
            0 => None,
            bytes => Some(
                doc.hold_cid_tables(bytes)
                    .ok_or_else(|| Error::Font(TOO_MANY_WIDTHS_BY_CID.into()))?,
            ),
        };

        // The CFF glyph map of a simple font is read only where a code has
        // no other way to its glyph (a fallback of the text, the renderer, the
        // editor): it is built when first read, from the same program,
        // encoding and names, which nothing changes after this point.
        let cff_gid_lazy = subtype != "Type0" && embedded_font_data.is_some();

        // Normalize ascent/descent from 1000ths-of-em to fraction-of-em.
        // PDF spec says these are in 1/1000 of em (glyph space units).
        // Fall back to standard font metrics for the 14 standard PDF fonts,
        // then to Poppler-compatible defaults (0.95 / -0.35).
        let standard = (subtype != "Type3")
            .then(|| standard_font_metrics(&base_font))
            .flatten();
        let (default_ascent, default_descent) = standard.unwrap_or((
            crate::model::text::DEFAULT_ASCENT_EM,
            crate::model::text::DEFAULT_DESCENT_EM,
        ));
        let declared_ascent = raw_ascent.map(|v| v / 1000.0).or(standard.map(|m| m.0));
        let declared_descent = raw_descent.map(|v| v / 1000.0).or(standard.map(|m| m.1));
        let ascent = raw_ascent.map(|v| v / 1000.0).unwrap_or(default_ascent);
        // PDF Descent should be ≤ 0 (below baseline). Some PDFs store it as a positive
        // magnitude; Poppler normalizes by negating. Mirror that here.
        let descent = raw_descent
            .map(|v| {
                let d = v / 1000.0;
                if d > 0.0 {
                    -d
                } else {
                    d
                }
            })
            .unwrap_or(default_descent);

        // Final writing-mode resolution.
        //
        // Per ISO 32000-1:2008 §9.10.2 the ToUnicode CMap is for
        // extraction-time character → Unicode mapping ONLY. The active
        // writing mode is determined by the /Encoding CMap (§9.7.5):
        // either an embedded `/WMode 1 def` directive or a predefined
        // encoding name whose suffix is `-V`. Consulting the ToUnicode
        // CMap's `/WMode` here would silently flip a horizontal document
        // to vertical whenever a producer left a stale `/WMode 1 def`
        // in the ToUnicode prologue — a real-world tooling failure mode.
        //
        // We still emit a debug log when ToUnicode disagrees with the
        // /Encoding so producer bugs are diagnosable. This also parses the
        // map, which must stay here: the document-wide font cache charges a
        // font's `retained_bytes` when it is inserted, and that charge has to
        // be the size the font keeps; a map parsed later grows it unseen.
        let wmode = encoding_wmode;
        if let Some(tu) = to_unicode.as_ref() {
            let tu_wmode = tu.wmode();
            if tu_wmode != encoding_wmode {
                log::debug!(
                    "Font '{}': ToUnicode CMap declares /WMode {} but /Encoding wmode is {}. \
                     Honoring /Encoding per ISO 32000-1 §9.10.2.",
                    base_font,
                    tu_wmode,
                    encoding_wmode
                );
            }
        }

        // Detect Adobe predefined CIDFont substitution candidates.
        // Conditions (all must hold):
        //   1. Type0 font (the only place predefined CMaps are referenced).
        //   2. No embedded font program — neither the Type0 wrapper's nor the
        //      CIDFont descendant's FontDescriptor carries a `/FontFile{,2,3}`
        //      KEY. Key presence (not extraction success) is what gates here:
        //      a present-but-undecodable program means the document embeds its
        //      own outlines and the decode failure must surface as a warning,
        //      not be masked by a silent sans-serif substitution.
        //   3. The /Encoding resolves to an Identity charcode→CID mapping
        //      (Identity-H/V or an Adobe-collection identity CMap stream).
        //      Non-Identity predefined CMaps (90ms-RKSJ-H, GBK-EUC-H, …) carry
        //      raw legacy multi-byte codes, not CIDs — substituting would
        //      index the CID→Unicode tables with Shift-JIS / EUC values and
        //      paint wrong glyphs. Those CMaps stay unsubstituted until a
        //      charcode→CID CMap pass is wired.
        //   4. The base font name (after subset-prefix + CMap-suffix strip)
        //      matches one of the registered predefined names from
        //      Adobe's Technical Notes for the Japanese, Chinese and Korean
        //      character collections.
        // The character collection comes from the descendant's /CIDSystemInfo
        // Ordering when it names a known collection (it is authoritative for
        // CID semantics per ISO 32000-1 §9.7.3); the name-derived collection
        // is the fallback for Identity/unknown orderings.
        // When all hold, the renderer routes the paint through the bundled
        // covering font; otherwise we leave `cjk_substitution` at `None` and
        // the existing render path runs unchanged.
        let cjk_substitution = if subtype == "Type0"
            && !has_font_program
            && embedded_font_data.is_none()
            && matches!(encoding, Encoding::Identity)
        {
            use super::predefined_cidfont::CharacterCollection;
            let name_collection = super::predefined_cidfont::is_predefined(&base_font);
            let ordering_collection = cid_system_info
                .as_ref()
                .and_then(|info| CharacterCollection::from_ordering(&info.ordering));
            let collection = match (name_collection, ordering_collection) {
                (Some(n), Some(o)) if n != o => {
                    log::info!(
                        "Font '{}': base name implies collection {:?} but \
                         /CIDSystemInfo Ordering says {:?}; trusting CIDSystemInfo",
                        base_font,
                        n,
                        o
                    );
                    Some(o)
                },
                (Some(n), _) => Some(n),
                (None, _) => None,
            };
            if let Some(c) = collection {
                log::info!(
                    "Font '{}': flagged for CJK predefined-CIDFont substitution \
                     (collection {:?}); no embedded outlines, base name is an \
                     Adobe predefined CIDFont per ISO 32000-2 §9.7.5.2",
                    base_font,
                    c
                );
            }
            collection
        } else {
            if subtype == "Type0" && super::predefined_cidfont::is_predefined(&base_font).is_some()
            {
                if has_font_program && embedded_font_data.is_none() {
                    log::warn!(
                        "Font '{}': /FontFile{{,2,3}} present but the font program \
                         failed to load/decode (see warnings above); NOT substituting \
                         the bundled CJK fallback — glyphs for this font will not render",
                        base_font
                    );
                } else if !has_font_program && !matches!(encoding, Encoding::Identity) {
                    log::info!(
                        "Font '{}': Adobe predefined CIDFont without embedded outlines, \
                         but /Encoding is a non-Identity CMap — charcodes are not CIDs, \
                         so CJK substitution is skipped",
                        base_font
                    );
                }
            }
            None
        };
        let cid_font_described =
            subtype == "Type0" && Self::descendant_has_descriptor(font_dict, doc);
        let descriptor_unreadable = font_dict.get("FontDescriptor").is_some_and(|slot| {
            Self::resolve_descriptor(slot, doc).is_none_or(|d| d.as_dict().is_none())
        });
        let names_font_program = has_font_program || descriptor_unreadable;

        Ok(FontInfo {
            base_font,
            subtype,
            encoding,
            to_unicode,
            font_weight,
            flags,
            stem_v,
            ascent,
            descent,
            declared_ascent,
            declared_descent,
            embedded_font_data: embedded_font_data.map(|program| {
                match super::outline_cost::without_dot_sections(&program) {
                    Some(drawable) => Arc::new(drawable),
                    None => program,
                }
            }),
            truetype_cmap: truetype_cmap_lock,
            embedded_glyph_names: std::sync::OnceLock::new(),
            cid_unicode_guessed: std::sync::OnceLock::new(),
            load_warnings,
            cid_codes_are_glyph_ids: std::sync::OnceLock::new(),
            cid_font_described,
            names_font_program,
            is_truetype_font,
            cid_to_gid_map,
            cid_system_info,
            cid_font_type,
            font_matrix_a,
            type3_em,
            widths,
            first_char,
            last_char,
            default_width,
            cid_widths,
            cid_default_width,
            has_explicit_dw,
            cff_gid_map: None,
            cff_cid_to_gid,
            encoding_cmap,
            multi_char_map: diff_multi_char_map,
            byte_to_char_table: std::sync::OnceLock::new(),
            glyph_tables: GlyphTables {
                cff_gid_lazy,
                names_win_ansi,
                _held_cid_tables,
                ..Default::default()
            },
            type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
                std::collections::HashMap::new(),
            )),
            byte_to_width_table: std::sync::OnceLock::new(),
            weight_memo: std::sync::OnceLock::new(),
            italic_memo: std::sync::OnceLock::new(),
            std14_memo: std::sync::OnceLock::new(),
            name_flags_memo: std::sync::OnceLock::new(),
            space_width_memo: std::sync::OnceLock::new(),
            diff_glyph_names,
            base_encoding,
            wmode,
            cid_vertical_metrics,
            cid_default_vertical_metrics,
            cjk_substitution,
            missing_width,
        })
    }

    /// Parse encoding from an encoding object.
    ///
    /// Phase 3: Parse CIDSystemInfo from CIDFont dictionary
    /// Extracts Registry, Ordering, and Supplement for character collection identification
    /// Per PDF Spec ISO 32000-1:2008, Section 9.7.3
    fn parse_cidsysteminfo(
        cidfont_dict: &HashMap<String, Object>,
        doc: &PdfDocument,
    ) -> Result<CIDSystemInfo> {
        let sysinfo_obj = cidfont_dict
            .get("CIDSystemInfo")
            .ok_or_else(|| Error::ParseError {
                offset: 0,
                reason: "CIDFont missing required /CIDSystemInfo entry".to_string(),
            })?;

        // Resolve reference if needed
        let resolved = if let Some(ref_obj) = sysinfo_obj.as_reference() {
            doc.load_object(ref_obj)?
        } else {
            sysinfo_obj.clone()
        };

        let sysinfo_dict = resolved.as_dict().ok_or_else(|| Error::ParseError {
            offset: 0,
            reason: "CIDSystemInfo is not a dictionary".to_string(),
        })?;

        let registry = sysinfo_dict
            .get("Registry")
            .and_then(|obj| obj.as_string())
            .map(|s| String::from_utf8_lossy(s).to_string())
            .unwrap_or_else(|| "Unknown".to_string());

        let ordering = sysinfo_dict
            .get("Ordering")
            .and_then(|obj| obj.as_string())
            .map(|s| String::from_utf8_lossy(s).to_string())
            .unwrap_or_else(|| "Unknown".to_string());

        let supplement = sysinfo_dict
            .get("Supplement")
            .and_then(|obj| obj.as_integer())
            .unwrap_or(0) as i32;

        log::debug!(
            "CIDSystemInfo parsed: Registry={}, Ordering={}, Supplement={}",
            registry,
            ordering,
            supplement
        );

        Ok(CIDSystemInfo {
            registry,
            ordering,
            supplement,
        })
    }

    /// Whether a Type0 font's CIDFont has a /FontDescriptor (Table 117).
    fn descendant_has_descriptor(font_dict: &HashMap<String, Object>, doc: &PdfDocument) -> bool {
        let resolve = |o: &Object| match o.as_reference() {
            Some(r) => doc.load_object(r).ok(),
            None => Some(o.clone()),
        };
        font_dict
            .get("DescendantFonts")
            .and_then(resolve)
            .and_then(|a| a.as_array()?.first().cloned())
            .and_then(|d| resolve(&d))
            .is_some_and(|d| {
                d.as_dict()
                    .is_some_and(|d| d.contains_key("FontDescriptor"))
            })
    }

    /// Phase 3: Parse DescendantFonts array for Type0 fonts
    /// Extracts CIDFont dictionary and related information
    /// Per PDF Spec ISO 32000-1:2008, Section 9.7.1
    ///
    /// Returns: (CIDToGIDMap, CIDSystemInfo, CIDFontType, CIDWidths, DefaultWidth,
    ///          has_explicit_dw, TrueTypeCMap, (has_font_program, EmbeddedFontData),
    ///          raw_ascent, raw_descent, vertical_metrics, dw2)
    ///
    /// The embedded-font element pairs descriptor `/FontFile{,2,3}` key
    /// presence with the extracted bytes so callers can tell "no program"
    /// apart from "program present but failed to load/decode".
    #[allow(clippy::type_complexity)] // tuple grew incrementally; refactor deferred to a follow-up
    fn parse_descendant_fonts(
        font_dict: &HashMap<String, Object>,
        base_font: &str,
        doc: &PdfDocument,
    ) -> Result<(
        Option<CIDToGIDMap>,
        Option<CIDSystemInfo>,
        Option<String>,
        Option<HashMap<u16, f32>>,
        f32,                                   // cid_default_width
        bool,                                  // has_explicit_dw (F14/F15 fix)
        bool,                                  // the descendant's program is TrueType (its cmap)
        (bool, Option<Arc<Vec<u8>>>),          // (/FontFile{,2,3} key present, extracted data)
        Option<f32>,                           // raw_ascent from descendant FontDescriptor
        Option<f32>,                           // raw_descent from descendant FontDescriptor
        Option<HashMap<u16, VerticalMetrics>>, // /W2 per-CID vertical metrics
        VerticalMetrics,                       // /DW2 default vertical metrics (or spec defaults)
    )> {
        let descendant_obj = font_dict
            .get("DescendantFonts")
            .ok_or_else(|| Error::ParseError {
                offset: 0,
                reason: format!(
                    "Type0 font '{}' missing required /DescendantFonts entry",
                    base_font
                ),
            })?;

        // Resolve reference if needed
        let resolved = if let Some(ref_obj) = descendant_obj.as_reference() {
            doc.load_object(ref_obj)?
        } else {
            descendant_obj.clone()
        };

        let array = resolved.as_array().ok_or_else(|| Error::ParseError {
            offset: 0,
            reason: format!("Type0 font '{}': DescendantFonts is not an array", base_font),
        })?;

        if array.is_empty() {
            return Err(Error::ParseError {
                offset: 0,
                reason: format!(
                    "Type0 font '{}': DescendantFonts array is empty - must have at least 1 element",
                    base_font
                ),
            });
        }

        // Use first element (PDF spec: "Usually contains a single element")
        if array.len() > 1 {
            log::warn!(
                "Font '{}': DescendantFonts array has {} elements, using first",
                base_font,
                array.len()
            );
        }

        // accept both indirect
        // references AND direct dictionary objects in DescendantFonts.
        // PDF spec §9.7.6 mandates indirect refs, but Persian / Farsi
        // PDFs from older XeTeX / pdfTeX writers (Nazanin, Yagut,
        // Mitra, Lotus fonts) commonly inline the CIDFont dict
        // directly. Older versions rejected the inline form with
        // "DescendantFonts[0] is not a reference" and fell back to
        // Identity-H, which emits CIDs as Latin-Extended-B garbage
        // instead of mapping through the CIDSystemInfo collection.
        // Accepting the inline form gets the parser past this gate;
        // bundling the official Adobe-Persian-1-UCS2 /
        // Adobe-Arabic-1-UCS2 CMap data is a separate follow-up.
        let cidfont_obj_owned;
        let cidfont_dict = match array[0].as_reference() {
            Some(cidfont_ref) => {
                cidfont_obj_owned = doc.load_object(cidfont_ref)?;
                cidfont_obj_owned
                    .as_dict()
                    .ok_or_else(|| Error::ParseError {
                        offset: 0,
                        reason: format!("Type0 font '{}': CIDFont is not a dictionary", base_font),
                    })?
            },
            None => {
                // Inline-dict path — accept it per §9.7.6 lenient
                // reader posture.
                log::info!(
                    "Type0 font '{}': DescendantFonts[0] is a direct dictionary \
                     (non-conformant per §9.7.6 but recoverable); parsing inline",
                    base_font,
                );
                array[0].as_dict().ok_or_else(|| Error::ParseError {
                    offset: 0,
                    reason: format!(
                        "Type0 font '{}': DescendantFonts[0] is neither a reference \
                         nor a dictionary",
                        base_font
                    ),
                })?
            },
        };

        // Get CIDFont subtype (required: CIDFontType0 or CIDFontType2)
        let cid_font_type =
            doc.entry_name(cidfont_dict, "Subtype")
                .ok_or_else(|| Error::ParseError {
                    offset: 0,
                    reason: format!(
                        "Type0 font '{}': CIDFont missing required /Subtype",
                        base_font
                    ),
                })?;

        // Validate subtype
        if cid_font_type != "CIDFontType0" && cid_font_type != "CIDFontType2" {
            return Err(Error::ParseError {
                offset: 0,
                reason: format!(
                    "Type0 font '{}': Invalid CIDFontType '{}' (must be CIDFontType0 or CIDFontType2)",
                    base_font, cid_font_type
                ),
            });
        }

        // Parse CIDSystemInfo (required for all CIDFonts)
        let cid_system_info = match Self::parse_cidsysteminfo(cidfont_dict, doc) {
            Ok(info) => Some(info),
            Err(e) => {
                log::warn!(
                    "Font '{}': Failed to parse CIDSystemInfo: {}. Continuing with None.",
                    base_font,
                    e
                );
                None
            },
        };

        // Parse CIDToGIDMap (only for CIDFontType2 - TrueType-based)
        let cid_to_gid_map = if cid_font_type == "CIDFontType2" {
            match cidfont_dict.get("CIDToGIDMap") {
                None => {
                    // Default to Identity if not specified
                    log::debug!(
                        "Font '{}': CIDToGIDMap not specified, defaulting to Identity",
                        base_font
                    );
                    Some(CIDToGIDMap::Identity)
                },
                Some(cidtogid_obj) => {
                    // Handle Name object "/Identity"
                    if let Some(name) = cidtogid_obj.as_name() {
                        if name == "Identity" {
                            log::debug!("Font '{}': CIDToGIDMap is Identity", base_font);
                            Some(CIDToGIDMap::Identity)
                        } else {
                            log::warn!(
                                "Font '{}': Invalid CIDToGIDMap name '{}' (only 'Identity' is valid as name)",
                                base_font,
                                name
                            );
                            Some(CIDToGIDMap::Identity) // Fallback
                        }
                    } else if let Some(stream_ref) = cidtogid_obj.as_reference() {
                        // Handle Stream object (binary uint16 array)
                        match doc.load_object(stream_ref) {
                            Ok(stream_obj) => {
                                match doc.decode_stream_with_encryption(&stream_obj, stream_ref) {
                                    Ok(stream_data) => {
                                        // Validate stream length (must be even)
                                        if stream_data.len() % 2 != 0 {
                                            log::warn!(
                                            "Font '{}': CIDToGIDMap stream has odd length {} (must be even). Using Identity fallback.",
                                            base_font,
                                            stream_data.len()
                                        );
                                            Some(CIDToGIDMap::Identity)
                                        } else if stream_data.is_empty() {
                                            log::warn!(
                                            "Font '{}': CIDToGIDMap stream is empty. Using Identity fallback.",
                                            base_font
                                        );
                                            Some(CIDToGIDMap::Identity)
                                        } else {
                                            // Parse big-endian uint16 array
                                            let num_entries = stream_data.len() / 2;
                                            let mut map = Vec::with_capacity(num_entries);
                                            for i in 0..num_entries {
                                                let gid = u16::from_be_bytes([
                                                    stream_data[i * 2],
                                                    stream_data[i * 2 + 1],
                                                ]);
                                                map.push(gid);
                                            }
                                            log::debug!(
                                            "Font '{}': Loaded explicit CIDToGIDMap with {} entries",
                                            base_font,
                                            num_entries
                                        );
                                            Some(CIDToGIDMap::Explicit(map))
                                        }
                                    },
                                    Err(e) => {
                                        log::warn!(
                                        "Font '{}': CIDToGIDMap stream decode failed: {}. Using Identity fallback.",
                                        base_font,
                                        e
                                    );
                                        Some(CIDToGIDMap::Identity)
                                    },
                                }
                            },
                            Err(e) => {
                                log::warn!(
                                    "Font '{}': CIDToGIDMap stream object load failed: {}. Using Identity fallback.",
                                    base_font,
                                    e
                                );
                                Some(CIDToGIDMap::Identity)
                            },
                        }
                    } else {
                        log::warn!(
                            "Font '{}': CIDToGIDMap is neither Name nor Stream reference. Using Identity fallback.",
                            base_font
                        );
                        Some(CIDToGIDMap::Identity)
                    }
                },
            }
        } else {
            // CIDFontType0 (CFF/OpenType) doesn't use CIDToGIDMap
            log::debug!(
                "Font '{}': CIDFontType0 (CFF/OpenType) - no CIDToGIDMap needed",
                base_font
            );
            None
        };

        // Parse /DW (default width for CIDs) - PDF Spec Section 9.7.4.3
        // Default is 1000 if not specified
        let dw_value = cidfont_dict.get("DW").and_then(|obj| {
            // Resolve indirect reference if needed
            let resolved = if let Some(r) = obj.as_reference() {
                doc.load_object(r).ok()
            } else {
                Some(obj.clone())
            };
            resolved.and_then(|o| match &o {
                Object::Integer(i) => Some(*i as f32),
                Object::Real(r) => Some(*r as f32),
                _ => None,
            })
        });
        // F14/F15 fix: track whether /DW was explicitly present in the PDF.
        let has_explicit_dw = dw_value.is_some();
        let cid_default_width = dw_value.unwrap_or(1000.0);

        // Parse /W array (CID widths) - PDF Spec Section 9.7.4.3. The entry
        // and any element of it may be indirect (§7.3.10).
        let resolved_cidfont_dict = Self::with_resolved_metrics(cidfont_dict, doc, base_font);
        let cid_widths = Self::parse_cid_widths(&resolved_cidfont_dict, base_font);

        if cid_widths.is_some() {
            log::debug!(
                "Font '{}': Parsed CID widths - {} entries, default width {}",
                base_font,
                cid_widths.as_ref().map(|m| m.len()).unwrap_or(0),
                cid_default_width
            );
        }

        // Parse /W2 (per-CID vertical metrics) and /DW2 (default vertical
        // metrics) — ISO 32000-1 §9.7.4.3. Most fonts ship horizontal-only;
        // when /W2 is absent the per-CID HashMap is never allocated.
        let cid_vertical_metrics =
            Self::parse_cid_vertical_metrics(&resolved_cidfont_dict, base_font);
        let cid_default_vertical_metrics = Self::parse_dw2(&resolved_cidfont_dict);
        if cid_vertical_metrics.is_some() {
            log::debug!(
                "Font '{}': Parsed /W2 vertical metrics - {} entries, /DW2 defaults w1y={} v_x={} v_y={}",
                base_font,
                cid_vertical_metrics.as_ref().map(|m| m.len()).unwrap_or(0),
                cid_default_vertical_metrics.w1y,
                cid_default_vertical_metrics.v_x,
                cid_default_vertical_metrics.v_y,
            );
        }

        // Extract embedded font data from CIDFont's FontDescriptor.
        // Per PDF spec, embedded font programs for Type0 fonts live on the
        // CIDFont descendant's FontDescriptor, not on the Type0 wrapper.
        // A CIDFontType2 program read there is also where the font's
        // TrueType cmap comes from, parsed when a code first needs it.
        let (desc_has_program, desc_program, desc_truetype) =
            Self::extract_embedded_font_from_descriptor(cidfont_dict, base_font, doc);
        let descendant_truetype = cid_font_type == "CIDFontType2" && desc_truetype;
        let descendant_embedded = (desc_has_program, desc_program);

        // Extract ascent/descent from the CIDFont's FontDescriptor (§9.7.4 / Table 117).
        // The Type0 wrapper has no top-level /FontDescriptor, so these values must be
        // read from the descendant.
        let (desc_raw_ascent, desc_raw_descent) =
            Self::read_raw_ascent_descent_from_descriptor(cidfont_dict, doc);

        Ok((
            cid_to_gid_map,
            cid_system_info,
            Some(cid_font_type),
            cid_widths,
            cid_default_width,
            has_explicit_dw,
            descendant_truetype,
            descendant_embedded,
            desc_raw_ascent,
            desc_raw_descent,
            cid_vertical_metrics,
            cid_default_vertical_metrics,
        ))
    }

    /// The descendant descriptor's `/Flags` reduced to what a CID font's
    /// descriptor can be trusted for (Table 123).
    ///
    /// FixedPitch (bit 1) is kept only when the `/W` array states at least two
    /// widths and they are all equal, or the descendant has no `/W` entry at all
    /// while `/DW` is given (every
    /// glyph then has the default width; a `/W` that is present but not a usable
    /// array states nothing, so it is not uniform): CJK fonts set it for a face whose
    /// Latin glyphs are half the width of its ideographs, and a flag that
    /// disagrees with the advances would turn prose into code. Italic (bit 7)
    /// is kept as stated: subsetters commonly set Symbolic (bit 3) on any
    /// subset, so that bit says nothing about whether the slant is emphasis
    /// (Table 123 gives no such rule).
    fn cid_descendant_flags(
        flags: i32,
        widths: Option<&HashMap<u16, f32>>,
        explicit_dw: bool,
        w_absent: bool,
    ) -> i32 {
        const FIXED_PITCH: i32 = 1 << 0;
        let mut out = flags;
        // No `/W` entry with a stated `/DW`: every glyph has the default width.
        // A `/W` that is present but empty, not an array or unparseable leaves
        // the widths unknown, which is not the same statement.
        let uniform = match widths.filter(|w| !w.is_empty()) {
            None => explicit_dw && w_absent,
            Some(w) => {
                let mut it = w.values();
                it.next()
                    .is_some_and(|first| w.len() >= 2 && it.all(|v| v == first))
            },
        };
        if !uniform {
            out &= !FIXED_PITCH;
        }
        out
    }

    /// `/FontWeight` and `/Flags` of the first descendant font's descriptor
    /// (§9.7.4.1, Table 117; §9.8.1), each None when absent, and whether the
    /// descendant dictionary has no `/W` key at all.
    fn descendant_style_hints(
        font_dict: &HashMap<String, Object>,
        doc: &PdfDocument,
    ) -> (Option<i32>, Option<i32>, bool) {
        let resolve = |o: &Object| match o.as_reference() {
            Some(r) => doc.load_object(r).ok(),
            None => Some(o.clone()),
        };
        let descendant = font_dict
            .get("DescendantFonts")
            .and_then(resolve)
            .and_then(|a| a.as_array().and_then(|a| a.first().cloned()))
            .and_then(|o| resolve(&o));
        let w_absent = descendant
            .as_ref()
            .and_then(Object::as_dict)
            .is_some_and(|d| !d.contains_key("W"));
        let descriptor = descendant
            .as_ref()
            .and_then(Object::as_dict)
            .and_then(|d| d.get("FontDescriptor"))
            .and_then(|slot| Self::resolve_descriptor(slot, doc));
        let Some(desc) = descriptor.as_ref().and_then(Object::as_dict) else {
            return (None, None, w_absent);
        };
        let int = |key: &str| desc.get(key).and_then(Object::as_integer).map(|v| v as i32);
        (int("FontWeight"), int("Flags"), w_absent)
    }

    /// The name of a Type 3 font: Table 112 gives it no `/BaseFont`, and Table 122
    /// requires `/FontName` of a font descriptor. Its obsolete `/Name` is the key it
    /// goes by in the resources, no name of a face. The name only identifies the
    /// font; its glyphs and metrics are its own.
    fn type3_font_name(font_dict: &HashMap<String, Object>, doc: &PdfDocument) -> Option<String> {
        let descriptor = Self::resolve_descriptor(font_dict.get("FontDescriptor")?, doc)?;
        descriptor
            .as_dict()?
            .get("FontName")?
            .as_name()
            .filter(|name| !name.is_empty())
            .map(str::to_string)
    }

    /// The object a `/FontDescriptor` entry stands for: loaded when it is a
    /// reference, taken as it is when it is a dictionary, None otherwise. The
    /// numbers its readers take from it are put in place, as each may be an
    /// object of its own (§7.3.10); one that cannot be read is left out.
    fn resolve_descriptor(slot: &Object, doc: &PdfDocument) -> Option<Object> {
        const NUMBERS: [&str; 6] = [
            "FontWeight",
            "Flags",
            "StemV",
            "Ascent",
            "Descent",
            "MissingWidth",
        ];
        let mut descriptor = match slot.as_reference() {
            Some(r) => doc.load_object(r).ok()?,
            None => slot.as_dict().map(|_| slot.clone())?,
        };
        if let Object::Dictionary(entries) = &mut descriptor {
            for key in NUMBERS {
                let Some(value) = entries.get(key).filter(|v| v.as_reference().is_some()) else {
                    continue;
                };
                match number_of(value, doc) {
                    Some(number) => entries.insert(key.to_string(), number),
                    None => entries.remove(key),
                };
            }
        }
        Some(descriptor)
    }

    /// Read raw /Ascent and /Descent from a font dictionary's /FontDescriptor.
    /// Returns (raw_ascent, raw_descent) in PDF 1/1000-em units, or None if absent.
    /// Used to pull ascent/descent off a CIDFont descendant (§9.7.4 / Table 117).
    fn read_raw_ascent_descent_from_descriptor(
        font_dict: &HashMap<String, Object>,
        doc: &PdfDocument,
    ) -> (Option<f32>, Option<f32>) {
        let descriptor = font_dict
            .get("FontDescriptor")
            .and_then(|slot| Self::resolve_descriptor(slot, doc));
        let desc_dict = match descriptor.as_ref().and_then(Object::as_dict) {
            Some(d) => d,
            None => return (None, None),
        };
        let read_f32 = |key: &str| -> Option<f32> {
            desc_dict.get(key).and_then(|o| {
                o.as_real()
                    .map(|r| r as f32)
                    .or_else(|| o.as_integer().map(|i| i as f32))
            })
        };
        (read_f32("Ascent"), read_f32("Descent"))
    }

    /// Extract embedded font data from a font dictionary's /FontDescriptor.
    /// Checks FontFile2 (TrueType), FontFile3 (CFF/OpenType), and FontFile
    /// (Type 1), in that order, each through the document's program memo
    /// ([`Self::embedded_program`]), so a program is decoded once.
    ///
    /// Returns whether any `/FontFile*` key is present, the first program
    /// that decodes, and whether that program is the TrueType one a
    /// CIDFontType2 font reads its glyph `cmap` from (§9.9, Table 126): a
    /// `/FontFile2`, or, where no `/FontFile2` is named, a `/FontFile3` whose
    /// OpenType program holds `glyf` outlines. The `cmap` itself is parsed
    /// when a code first needs it ([`FontInfo::truetype_cmap`]).
    fn extract_embedded_font_from_descriptor(
        font_dict: &HashMap<String, Object>,
        base_font: &str,
        doc: &PdfDocument,
    ) -> (bool, Option<Arc<Vec<u8>>>, bool) {
        let Some(desc_obj) = font_dict.get("FontDescriptor") else {
            return (false, None, false);
        };
        let desc = if let Some(r) = desc_obj.as_reference() {
            match doc.load_object(r) {
                Ok(obj) => obj,
                Err(_) => return (false, None, false),
            }
        } else {
            desc_obj.clone()
        };
        let Some(desc_dict) = desc.as_dict() else {
            return (false, None, false);
        };

        let font_file_keys: [&'static str; 3] = ["FontFile2", "FontFile3", "FontFile"];
        // Key presence ≠ extraction success: callers gating on "the document
        // embeds its own outlines" must see `true` even when every present
        // stream fails to load/decode below.
        let has_font_program = font_file_keys
            .iter()
            .any(|key| desc_dict.contains_key(*key));
        for key in font_file_keys {
            let Some(ff_obj) = desc_dict.get(key) else {
                continue;
            };
            let Some(font_data) = Self::embedded_program(key, ff_obj, base_font, doc) else {
                continue;
            };
            if font_data.is_empty() {
                continue;
            }
            // Raw CFF data is read through an OpenType container whichever
            // key names it. Table 126 reserves /FontFile3 for a CFF, but a
            // producer that files one under /FontFile has still embedded a
            // CFF, and the header bytes say so. The memo wraps it
            // for every key but /FontFile2.
            let font_data = if key == "FontFile2" && is_bare_cff(&font_data) {
                log::info!(
                    "Font '{}': Wrapping raw CFF in OpenType container ({} bytes)",
                    base_font,
                    font_data.len()
                );
                Arc::new(wrap_cff_in_opentype(&font_data))
            } else {
                font_data
            };
            let truetype = key == "FontFile2"
                || (key == "FontFile3"
                    && !desc_dict.contains_key("FontFile2")
                    && has_sfnt_table(&font_data, b"glyf"));
            log::info!(
                "Font '{}': Extracted embedded font from {} ({} bytes)",
                base_font,
                key,
                font_data.len()
            );
            return (has_font_program, Some(font_data), truetype);
        }
        (has_font_program, None, false)
    }
}

/// Whether `data` is a bare CFF program: header major version 1, minor 0,
/// and a header size that fits (Adobe TN #5176 §6). Neither a Type 1 program
/// (`%!PS` or the PFB `0x80` segment byte) nor an sfnt begins this way.
fn is_bare_cff(data: &[u8]) -> bool {
    data.len() > 4 && data[0] == 1 && data[1] == 0 && (4..=data.len()).contains(&(data[2] as usize))
}

/// Whether `data` is an sfnt (TrueType or OpenType) whose table directory
/// lists `tag`.
fn has_sfnt_table(data: &[u8], tag: &[u8; 4]) -> bool {
    let Some(count) = data.get(4..6) else {
        return false;
    };
    let count = u16::from_be_bytes([count[0], count[1]]) as usize;
    (0..count).any(|i| data.get(12 + 16 * i..16 + 16 * i) == Some(&tag[..]))
}

/// Wrap raw CFF font data in a minimal OpenType container so ttf-parser can parse it.
/// Creates an OpenType font with `head` and `CFF ` tables (both required by ttf-parser).
fn wrap_cff_in_opentype(cff_data: &[u8]) -> Vec<u8> {
    let num_tables: u16 = 4; // CFF + head + hhea + maxp
    let search_range: u16 = 32; // largest power of 2 <= numTables*16 = 64 → 32 (2 tables)
    let entry_selector: u16 = 2;
    let range_shift: u16 = (num_tables * 16) - search_range;

    // The em size the CFF's charstrings are actually drawn in.
    //
    // ISO 32000-1:2008 §9.2.2 (`docs/spec/pdf.md`:8459-8461): "The
    // transformation from glyph space to text space shall be defined by the
    // font matrix. For most types of fonts, this matrix shall be predefined to
    // map 1000 units of glyph space to 1 unit of text space." *Most* — a CFF
    // may declare its own `/FontMatrix` (Adobe TN #5176, operator 12 7), and
    // subsetters from a 2048-unit-em workflow routinely emit 1/2048.
    //
    // This head table is ours, fabricated to wrap a bare CFF, and the
    // rasteriser scales every outline by `font_size / units_per_em` read from
    // it. Writing 1000 unconditionally therefore painted a 2048-unit font at
    // 2.048x its intended size. Advances were unaffected — they come from
    // `/Widths` — so the glyphs simply overlapped and smeared, which on one
    // form rendered the whole page about 21 grey levels too dark.
    //
    // Only a plain uniform scale is folded in; anything skewed, rotated or
    // non-uniform keeps the 1000 default, which is also the CFF default.
    let units_per_em: u16 = crate::fonts::cff_encoding::parse_cff_font_matrix_scale(cff_data)
        .map(|sx| (1.0 / sx).round())
        .filter(|u| (16.0..=16384.0).contains(u))
        .map(|u| u as u16)
        .unwrap_or(1000);
    let [upem_hi, upem_lo] = units_per_em.to_be_bytes();

    // Minimal head table (54 bytes) — OpenType spec required fields
    let head_table: [u8; 54] = [
        0x00, 0x01, 0x00, 0x00, // majorVersion=1, minorVersion=0
        0x00, 0x01, 0x00, 0x00, // fontRevision=1.0
        0x00, 0x00, 0x00, 0x00, // checksumAdjustment (0, will be ignored)
        0x5F, 0x0F, 0x3C, 0xF5, // magicNumber
        0x00, 0x0B, // flags (baseline at y=0, lsb at x=0, etc)
        upem_hi, upem_lo, // unitsPerEm, from the CFF's own /FontMatrix
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // created (0)
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // modified (0)
        0xFF, 0x38, // xMin = -200
        0xFF, 0x38, // yMin = -200
        0x03, 0xE8, // xMax = 1000
        0x03, 0xE8, // yMax = 1000
        0x00, 0x00, // macStyle
        0x00, 0x08, // lowestRecPPEM = 8
        0x00, 0x02, // fontDirectionHint
        0x00, 0x01, // indexToLocFormat = 1 (long)
        0x00, 0x00, // glyphDataFormat
    ];

    // Minimal hhea table (36 bytes)
    let hhea_table: [u8; 36] = [
        0x00, 0x01, 0x00, 0x00, // majorVersion=1, minorVersion=0
        0x03, 0x20, // ascender = 800
        0xFF, 0x38, // descender = -200
        0x00, 0x00, // lineGap = 0
        0x04, 0x00, // advanceWidthMax = 1024
        0x00, 0x00, // minLeftSideBearing = 0
        0x00, 0x00, // minRightSideBearing = 0
        0x04, 0x00, // xMaxExtent = 1024
        0x00, 0x01, // caretSlopeRise = 1
        0x00, 0x00, // caretSlopeRun = 0
        0x00, 0x00, // caretOffset = 0
        0x00, 0x00, // reserved
        0x00, 0x00, // reserved
        0x00, 0x00, // reserved
        0x00, 0x00, // reserved
        0x00, 0x00, // metricDataFormat = 0
        0x01, 0x00, // numberOfHMetrics = 256
    ];

    // Minimal maxp table (6 bytes for CFF fonts — version 0.5)
    let maxp_table: [u8; 6] = [
        0x00, 0x00, 0x50, 0x00, // version = 0.5 (CFF)
        0x01, 0x00, // numGlyphs = 256
    ];

    // Layout: offset table (12) + 4 table records (64) = 76 bytes header
    let header_size: u32 = 12 + (num_tables as u32) * 16;
    // Place tables: head, hhea, maxp, CFF (alphabetical by tag within each group)
    let head_offset = (header_size + 3) & !3;
    let head_len = head_table.len() as u32;
    let hhea_offset = ((head_offset + head_len) + 3) & !3;
    let hhea_len = hhea_table.len() as u32;
    let maxp_offset = ((hhea_offset + hhea_len) + 3) & !3;
    let maxp_len = maxp_table.len() as u32;
    let cff_offset = ((maxp_offset + maxp_len) + 3) & !3;
    let cff_len = cff_data.len() as u32;

    fn table_checksum(data: &[u8]) -> u32 {
        let mut sum: u32 = 0;
        for chunk in data.chunks(4) {
            let mut bytes = [0u8; 4];
            bytes[..chunk.len()].copy_from_slice(chunk);
            sum = sum.wrapping_add(u32::from_be_bytes(bytes));
        }
        sum
    }

    let mut out = Vec::with_capacity((cff_offset + cff_len) as usize);

    // Offset table (12 bytes)
    out.extend_from_slice(b"OTTO");
    out.extend_from_slice(&num_tables.to_be_bytes());
    out.extend_from_slice(&search_range.to_be_bytes());
    out.extend_from_slice(&entry_selector.to_be_bytes());
    out.extend_from_slice(&range_shift.to_be_bytes());

    // Table record: CFF (alphabetical order: CFF before head)
    out.extend_from_slice(b"CFF ");
    out.extend_from_slice(&table_checksum(cff_data).to_be_bytes());
    out.extend_from_slice(&cff_offset.to_be_bytes());
    out.extend_from_slice(&cff_len.to_be_bytes());

    // Table record: head
    out.extend_from_slice(b"head");
    out.extend_from_slice(&table_checksum(&head_table).to_be_bytes());
    out.extend_from_slice(&head_offset.to_be_bytes());
    out.extend_from_slice(&head_len.to_be_bytes());

    // Table record: hhea
    out.extend_from_slice(b"hhea");
    out.extend_from_slice(&table_checksum(&hhea_table).to_be_bytes());
    out.extend_from_slice(&hhea_offset.to_be_bytes());
    out.extend_from_slice(&hhea_len.to_be_bytes());

    // Table record: maxp
    out.extend_from_slice(b"maxp");
    out.extend_from_slice(&table_checksum(&maxp_table).to_be_bytes());
    out.extend_from_slice(&maxp_offset.to_be_bytes());
    out.extend_from_slice(&maxp_len.to_be_bytes());

    // head table data
    while out.len() < head_offset as usize {
        out.push(0);
    }
    out.extend_from_slice(&head_table);

    // hhea table data
    while out.len() < hhea_offset as usize {
        out.push(0);
    }
    out.extend_from_slice(&hhea_table);

    // maxp table data
    while out.len() < maxp_offset as usize {
        out.push(0);
    }
    out.extend_from_slice(&maxp_table);

    // Pad to CFF offset
    while out.len() < cff_offset as usize {
        out.push(0);
    }

    // CFF data
    out.extend_from_slice(cff_data);

    out
}

impl FontInfo {
    /// The writing mode an `/Encoding` gives a Type0 font: a predefined
    /// CMap's by its name, an embedded CMap's by its program's `/WMode`,
    /// else its dictionary's, else its name's (§9.7.5.3, Table 120).
    /// `program_wmode` is what the program of the embedded CMap sets, if it does.
    fn resolve_encoding_writing_mode(
        enc_obj: &Object,
        program_wmode: Option<u8>,
        doc: &PdfDocument,
    ) -> (Option<String>, u8) {
        // Case 1: /Encoding is a /Name atom — predefined CMap name.
        if let Some(name) = enc_obj.as_name() {
            let wmode = wmode_from_predefined_cmap_name(name);
            return (Some(name.to_string()), wmode);
        }

        // Case 2: /Encoding is a stream/dict — embedded CMap. The dict may
        // expose a /CMapName and the stream body may carry /WMode N def.
        let dict = enc_obj.as_dict();
        let name = dict
            .and_then(|d| d.get("CMapName"))
            .and_then(|n| n.as_name())
            .map(|s| s.to_string());

        let name_wmode = name
            .as_deref()
            .map(wmode_from_predefined_cmap_name)
            .unwrap_or(0);
        // Table 120: the stream dictionary's /WMode "shall be" the program's.
        // A program that omits it leaves the dictionary's as the statement.
        let dict_wmode = dict
            .and_then(|d| doc.entry_integer(d, "WMode"))
            .and_then(|w| u8::try_from(w).ok())
            .filter(|w| *w <= 1);
        let wmode = program_wmode.or(dict_wmode).unwrap_or(name_wmode);
        (name, wmode)
    }

    /// Parse `/DW2` from a CIDFont dictionary.
    ///
    /// Per ISO 32000-1 §9.7.4.3 the value is an array of two numbers:
    /// `[v_y_default w1y_default]`. Spec default when `/DW2` is absent is
    /// `[880 -1000]`. `/DW2` has no horizontal component: `v_x` is half each
    /// glyph's width, which [`FontInfo::get_vertical_metrics`] fills in per
    /// CID; the 500 stored here is the full-width value.
    ///
    /// Returns the parsed defaults, or [`VerticalMetrics::SPEC_DEFAULT`] when
    /// `/DW2` is missing or malformed.
    fn parse_dw2(cidfont_dict: &HashMap<String, Object>) -> VerticalMetrics {
        let Some(dw2_obj) = cidfont_dict.get("DW2") else {
            return VerticalMetrics::SPEC_DEFAULT;
        };
        let Some(arr) = dw2_obj.as_array() else {
            return VerticalMetrics::SPEC_DEFAULT;
        };
        if arr.len() < 2 {
            return VerticalMetrics::SPEC_DEFAULT;
        }
        let v_y = match &arr[0] {
            Object::Integer(i) => *i as f32,
            Object::Real(r) => *r as f32,
            _ => return VerticalMetrics::SPEC_DEFAULT,
        };
        let w1y = match &arr[1] {
            Object::Integer(i) => *i as f32,
            Object::Real(r) => *r as f32,
            _ => return VerticalMetrics::SPEC_DEFAULT,
        };
        VerticalMetrics {
            w1y,
            v_x: 500.0,
            v_y,
        }
    }

    /// `cidfont_dict` with its `/W`, `/W2` and `/DW2` arrays resolved element by
    /// element: the entry, each element of the array, and each element of an
    /// inner array, one level each. ISO 32000-1:2008 §7.3.10 lets any of
    /// them be an indirect object; producers write `/W [0 12 0 R]`.
    ///
    /// Each distinct reference is loaded once, and only what the arrays can
    /// hold is kept — a number, or at the outer level an array — so many
    /// references to one large object cost one load. The values copied out
    /// are bounded by [`MAX_RESOLVED_METRIC_VALUES`]; past it the rest of an
    /// array is left out, with a warning.
    fn with_resolved_metrics<'a>(
        cidfont_dict: &'a HashMap<String, Object>,
        doc: &crate::document::PdfDocument,
        base_font: &str,
    ) -> std::borrow::Cow<'a, HashMap<String, Object>> {
        use std::rc::Rc;
        let is_number = |o: &Object| matches!(o, Object::Integer(_) | Object::Real(_));
        let mut memo: HashMap<crate::object::ObjectRef, Rc<Object>> = HashMap::new();
        // `o` itself when direct, else what it references, reduced to what
        // `keep` accepts (anything else is null).
        let mut resolve = |o: &Object, keep: &dyn Fn(&Object) -> bool| -> Rc<Object> {
            let Object::Reference(r) = o else {
                return Rc::new(if keep(o) { o.clone() } else { Object::Null });
            };
            memo.entry(*r)
                .or_insert_with(|| {
                    Rc::new(match doc.load_object(*r) {
                        Ok(v) if keep(&v) => v,
                        _ => Object::Null,
                    })
                })
                .clone()
        };
        let number_or_array = |o: &Object| is_number(o) || o.as_array().is_some();
        let mut budget = MAX_RESOLVED_METRIC_VALUES;
        let mut resolved = std::borrow::Cow::Borrowed(cidfont_dict);
        for key in ["W", "W2", "DW2"] {
            let Some(entry) = cidfont_dict.get(key) else {
                continue;
            };
            let outer = resolve(entry, &|o| o.as_array().is_some());
            let Some(items) = outer.as_array() else {
                continue;
            };
            let mut out = Vec::with_capacity(items.len().min(budget));
            for item in items {
                if budget == 0 {
                    break;
                }
                budget -= 1;
                let item = resolve(item, &number_or_array);
                out.push(match item.as_array() {
                    Some(inner) => {
                        let take = inner.len().min(budget);
                        budget -= take;
                        Object::Array(
                            inner[..take]
                                .iter()
                                .map(|v| (*resolve(v, &is_number)).clone())
                                .collect(),
                        )
                    },
                    None => (*item).clone(),
                });
            }
            if budget == 0 {
                log::warn!(
                    "Font '{}': /{} has more than {} values; the rest are not read",
                    base_font,
                    key,
                    MAX_RESOLVED_METRIC_VALUES
                );
            }
            resolved
                .to_mut()
                .insert(key.to_string(), Object::Array(out));
        }
        resolved
    }

    /// Parse `/W2` (per-CID vertical metrics) from a CIDFont dictionary.
    ///
    /// Per ISO 32000-1 §9.7.4.3 the `/W2` array uses two forms, both of which
    /// may be intermixed within a single `/W2`:
    ///
    /// - Form A — explicit per-CID metrics:
    ///   `c [ w1y v_x v_y w1y v_x v_y … ]` — the inner array holds successive
    ///   `(w1y, v_x, v_y)` triples assigned to CIDs `c, c+1, c+2, …`.
    ///
    /// - Form B — range:
    ///   `c_first c_last w1y v_x v_y` — every CID in `c_first..=c_last`
    ///   shares the same `(w1y, v_x, v_y)`.
    ///
    /// Returns `None` when `/W2` is absent or empty, allowing callers to skip
    /// the HashMap allocation entirely on horizontal fonts.
    fn parse_cid_vertical_metrics(
        cidfont_dict: &HashMap<String, Object>,
        base_font: &str,
    ) -> Option<HashMap<u16, VerticalMetrics>> {
        let w2_obj = cidfont_dict.get("W2")?;
        let w2_array = w2_obj.as_array()?;

        if w2_array.is_empty() {
            return None;
        }

        let mut metrics: HashMap<u16, VerticalMetrics> = HashMap::new();
        let mut ranges = CidRanges::default();
        let mut i = 0;

        while i < w2_array.len() {
            let cid_start = match &w2_array[i] {
                Object::Integer(c) => *c,
                _ => {
                    log::warn!(
                        "Font '{}': /W2 array element {} is not an integer, skipping",
                        base_font,
                        i
                    );
                    i += 1;
                    continue;
                },
            };
            i += 1;

            if i >= w2_array.len() {
                break;
            }

            match &w2_array[i] {
                Object::Array(triples) => {
                    // Form A: c [ w1y v_x v_y w1y v_x v_y … ]
                    // Walk the inner array in groups of three. A triple is
                    // atomic: if any of its three elements is non-numeric
                    // we drop the WHOLE triple (advance j+=3, emitted+=1)
                    // so the CID alignment of the rest of the inner array
                    // is preserved. The original implementation advanced
                    // j by 1 on a malformed element, which silently
                    // shifted every subsequent CID by one slot.
                    let mut j = 0;
                    let mut emitted: u32 = 0;
                    let read_num = |obj: &Object| -> Option<f32> {
                        match obj {
                            Object::Integer(v) => Some(*v as f32),
                            Object::Real(v) => Some(*v as f32),
                            _ => None,
                        }
                    };
                    while j + 2 < triples.len() {
                        let triple = (
                            read_num(&triples[j]),
                            read_num(&triples[j + 1]),
                            read_num(&triples[j + 2]),
                        );
                        // Compute CID with overflow detection BEFORE writing.
                        // saturating_add(emitted) would collapse every
                        // overflowing slot onto u16::MAX; instead we stop.
                        let Some(cid) = cid_start.checked_add(i64::from(emitted)) else {
                            log::warn!(
                                "Font '{}': /W2 Form A starting at CID {} overflowed \
                                 at emitted offset {}; stopping",
                                base_font,
                                cid_start,
                                emitted
                            );
                            break;
                        };
                        if cid > i64::from(u16::MAX) {
                            log::warn!(
                                "Font '{}': /W2 Form A starting at CID {} would assign \
                                 beyond u16::MAX at emitted offset {}; stopping",
                                base_font,
                                cid_start,
                                emitted
                            );
                            break;
                        }
                        match triple {
                            (Some(w1y), Some(v_x), Some(v_y)) => {
                                // A CID below 0 is no glyph's.
                                if let Ok(cid) = u16::try_from(cid) {
                                    metrics.insert(cid, VerticalMetrics { w1y, v_x, v_y });
                                }
                            },
                            _ => {
                                log::warn!(
                                    "Font '{}': /W2 Form A triple starting at CID {} (offset \
                                     {}) is malformed; dropping it (keeping CID alignment)",
                                    base_font,
                                    cid_start,
                                    emitted
                                );
                            },
                        }
                        emitted += 1;
                        j += 3;
                    }
                    i += 1;
                },
                Object::Integer(cid_end_int) => {
                    // Form B: c_first c_last w1y v_x v_y
                    let cid_end = *cid_end_int;
                    i += 1;
                    if i + 2 >= w2_array.len() {
                        log::warn!(
                            "Font '{}': /W2 range starting at CID {} truncated",
                            base_font,
                            cid_start
                        );
                        break;
                    }
                    let read = |obj: &Object| -> Option<f32> {
                        match obj {
                            Object::Integer(v) => Some(*v as f32),
                            Object::Real(v) => Some(*v as f32),
                            _ => None,
                        }
                    };
                    let Some(w1y) = read(&w2_array[i]) else {
                        i += 3;
                        continue;
                    };
                    let Some(v_x) = read(&w2_array[i + 1]) else {
                        i += 3;
                        continue;
                    };
                    let Some(v_y) = read(&w2_array[i + 2]) else {
                        i += 3;
                        continue;
                    };
                    i += 3;
                    let metric = VerticalMetrics { w1y, v_x, v_y };
                    let Some(cids) = ranges.take(cid_start, cid_end, base_font) else {
                        break;
                    };
                    for cid in cids {
                        metrics.insert(cid, metric);
                    }
                },
                _ => {
                    log::warn!(
                        "Font '{}': /W2 array has unexpected element type after CID {}",
                        base_font,
                        cid_start
                    );
                    i += 1;
                },
            }
        }

        if metrics.is_empty() {
            None
        } else {
            Some(metrics)
        }
    }

    /// How many CIDs a `/W` array gives widths to (ISO 32000-1:2008
    /// §9.7.4.3): each `c [w1 … wn]` entry gives `n`, each `cfirst clast w`
    /// entry gives `clast - cfirst + 1`, at most the 65,536 CIDs a font has.
    /// The map of widths is sized from it, so it is filled without growing.
    fn declared_cid_widths(w_array: &[Object]) -> usize {
        let mut declared = 0usize;
        let mut k = 0;
        while k + 1 < w_array.len() {
            match (&w_array[k], &w_array[k + 1]) {
                (Object::Integer(_), Object::Array(widths)) => {
                    declared += widths.len();
                    k += 2;
                },
                (Object::Integer(first), Object::Integer(last)) => {
                    declared += usize::try_from(last.saturating_sub(*first).saturating_add(1))
                        .unwrap_or(0)
                        .min(1 << 16);
                    k += 3;
                },
                _ => k += 1,
            }
        }
        declared.min(1 << 16)
    }

    fn parse_cid_widths(
        cidfont_dict: &HashMap<String, Object>,
        base_font: &str,
    ) -> Option<HashMap<u16, f32>> {
        let w_obj = cidfont_dict.get("W")?;
        let w_array = w_obj.as_array()?;

        if w_array.is_empty() {
            return None;
        }

        let mut widths: HashMap<u16, f32> =
            HashMap::with_capacity(Self::declared_cid_widths(w_array));
        let mut ranges = CidRanges::default();
        let mut i = 0;

        while i < w_array.len() {
            // First element must be a CID (integer)
            let cid_start = match &w_array[i] {
                Object::Integer(c) => *c,
                _ => {
                    log::warn!(
                        "Font '{}': /W array element {} is not an integer, skipping",
                        base_font,
                        i
                    );
                    i += 1;
                    continue;
                },
            };
            i += 1;

            if i >= w_array.len() {
                break;
            }

            // Second element is either:
            // - An array of widths (format: c [w1 w2 ...])
            // - An integer CID end (format: cfirst clast w)
            match &w_array[i] {
                Object::Array(width_array) => {
                    // Format: c [w1 w2 ... wn]
                    for (j, width_obj) in width_array.iter().enumerate() {
                        let width = match width_obj {
                            Object::Integer(w) => *w as f32,
                            Object::Real(w) => *w as f32,
                            _ => continue,
                        };
                        let cid = cid_start.saturating_add(i64::try_from(j).unwrap_or(i64::MAX));
                        // Past the last CID a font has, no glyph takes it.
                        if let Ok(cid) = u16::try_from(cid) {
                            widths.insert(cid, width);
                        }
                    }
                    i += 1;
                },
                Object::Integer(cid_end) => {
                    // Format: cfirst clast w
                    let cid_end = *cid_end;
                    i += 1;

                    if i >= w_array.len() {
                        log::warn!(
                            "Font '{}': /W array missing width for CID range {}-{}",
                            base_font,
                            cid_start,
                            cid_end
                        );
                        break;
                    }

                    let width = match &w_array[i] {
                        Object::Integer(w) => *w as f32,
                        Object::Real(w) => *w as f32,
                        _ => {
                            log::warn!(
                                "Font '{}': /W array has invalid width for CID range {}-{}",
                                base_font,
                                cid_start,
                                cid_end
                            );
                            i += 1;
                            continue;
                        },
                    };
                    i += 1;

                    // Apply width to all CIDs in range
                    let Some(cids) = ranges.take(cid_start, cid_end, base_font) else {
                        break;
                    };
                    for cid in cids {
                        widths.insert(cid, width);
                    }
                },
                _ => {
                    log::warn!(
                        "Font '{}': /W array has unexpected element type after CID {}",
                        base_font,
                        cid_start
                    );
                    i += 1;
                },
            }
        }

        if widths.is_empty() {
            None
        } else {
            Some(widths)
        }
    }

    /// Vertical advance and origin offset for a CID, in 1000ths-of-em.
    ///
    /// Lookup order:
    /// 1. Per-CID entry from `/W2` (if `cid_vertical_metrics` is populated).
    /// 2. `/DW2` defaults (`cid_default_vertical_metrics`).
    /// 3. Spec defaults from [`VerticalMetrics::SPEC_DEFAULT`] when the font
    ///    is not a CIDFont (e.g. simple Type1/TrueType): callers that
    ///    reach this with a non-Type0 font are degenerate, but returning
    ///    spec defaults is safe.
    ///
    /// This is the vertical counterpart to [`FontInfo::get_glyph_width`] and
    /// is read on the hot path of the renderer / extractor whenever
    /// `self.wmode == 1`.
    #[inline]
    pub fn get_vertical_metrics(&self, cid: u16) -> VerticalMetrics {
        if let Some(map) = &self.cid_vertical_metrics {
            if let Some(&m) = map.get(&cid) {
                return m;
            }
        }
        // §9.7.4.3: /DW2 supplies only the vertical component; "the
        // horizontal component of the position vector shall be half the glyph
        // width" — this CID's own /W width, else /DW (Table 117).
        let mut m = self.cid_default_vertical_metrics;
        if self.subtype == "Type0" {
            let width = self.cid_width(cid).unwrap_or(self.cid_default_width);
            m.v_x = width / 2.0;
        }
        m
    }

    /// Handles both named encodings (e.g., /WinAnsiEncoding) and encoding dictionaries
    /// with /Differences arrays that override specific character codes.
    ///
    /// # PDF Spec Reference
    ///
    /// ISO 32000-1:2008, Section 9.6.6.2 - Character Encoding
    ///
    /// A /Differences array has the format:
    /// ```pdf
    /// /Encoding <<
    ///     /BaseEncoding /WinAnsiEncoding
    ///     /Differences [code1 /name1 /name2 ... codeN /nameN ...]
    /// >>
    /// ```
    ///
    /// Where integers specify starting codes, and names specify glyphs for consecutive codes.
    ///
    /// The third element of the returned tuple is the `diff_glyph_names` side
    /// map: `code → /Differences glyph name` for simple fonts (empty otherwise).
    /// It retains the authoritative glyph *name* (not the resolved char) so the
    /// punctuation-recovery interceptions in `char_to_unicode` can consult it.
    fn parse_encoding(
        enc_obj: &Object,
        doc: &PdfDocument,
        font_program_encoding: Option<(&HashMap<u8, char>, &HashMap<u8, String>)>,
    ) -> Result<(Encoding, HashMap<u8, String>, HashMap<u8, String>)> {
        let empty_map = HashMap::new();
        // Encoding can be either a name or a dictionary
        if let Some(name) = enc_obj.as_name() {
            // Standard encoding names (no /Differences ⇒ no glyph-name side map)
            match name {
                "WinAnsiEncoding" => Ok((
                    Encoding::Standard("WinAnsiEncoding".to_string()),
                    empty_map,
                    HashMap::new(),
                )),
                "MacRomanEncoding" => Ok((
                    Encoding::Standard("MacRomanEncoding".to_string()),
                    empty_map,
                    HashMap::new(),
                )),
                "MacExpertEncoding" => Ok((
                    Encoding::Standard("MacExpertEncoding".to_string()),
                    empty_map,
                    HashMap::new(),
                )),
                // Both Identity spellings collapse to one variant, and
                // `every_identity_spelling_parses_to_the_identity_variant`
                // depends on it: `char_to_unicode_uncached` has exactly one
                // CID→Unicode fallback, in the `Encoding::Identity` arm, and
                // used to have a second in the `Encoding::Standard` arm that no
                // document could reach. Producing `Standard("Identity-H")` here
                // would send such a font down neither.
                "Identity-H" | "Identity-V" => Ok((Encoding::Identity, empty_map, HashMap::new())),
                _ => Ok((Encoding::Standard(name.to_string()), empty_map, HashMap::new())),
            }
        } else if let Some(dict) = enc_obj.as_dict() {
            // Check if this is a CMap stream (Type0 font encoding reference)
            // Per PDF Spec §9.7.5.2, Type0 fonts can reference a CMap stream
            // via /Encoding. For known Adobe character collections (Japan1, GB1,
            // CNS1, Korea1), these define charcode→CID identity mappings and we
            // can resolve CIDs via predefined CID-to-Unicode tables.
            // For custom CMaps (e.g., "Prince-ArialMT-H"), we preserve the default
            // behavior since we can't parse arbitrary CMap programs yet.
            if let Some(cmap_name) = dict.get("CMapName").and_then(|n| n.as_name()) {
                // Check for Adobe standard character collection CMaps.
                // These are named like "Adobe-Japan1-2", "Adobe-Korea1-0", etc.
                // For these collections, charcode→CID is identity, and we can
                // resolve CID→Unicode via predefined tables.
                let is_adobe_collection = cmap_name.starts_with("Adobe-")
                    && (cmap_name.contains("Japan")
                        || cmap_name.contains("GB")
                        || cmap_name.contains("CNS")
                        || cmap_name.contains("Korea"));
                if is_adobe_collection {
                    log::debug!(
                        "Encoding is Adobe CMap stream (CMapName={:?}), treating as Identity",
                        cmap_name
                    );
                    return Ok((Encoding::Identity, HashMap::new(), HashMap::new()));
                }
                // For predefined PDF CMaps like "Identity-H", "Identity-V"
                if cmap_name == "Identity-H" || cmap_name == "Identity-V" {
                    return Ok((Encoding::Identity, HashMap::new(), HashMap::new()));
                }
                // Custom CMap streams (e.g., "Prince-ArialMT-H", "OneByteIdentityH")
                log::debug!(
                    "Encoding is custom CMap stream (CMapName={:?}), treating as Standard",
                    cmap_name
                );
                return Ok((
                    Encoding::Standard(cmap_name.to_string()),
                    HashMap::new(),
                    HashMap::new(),
                ));
            }

            // Custom encoding dictionary - parse /Differences array
            let mut multi_char_map: HashMap<u8, String> = HashMap::new();
            // Retain the raw /Differences glyph name per code (see field docs).
            let mut diff_glyph_names: HashMap<u8, String> = HashMap::new();

            // Step 1: Get base encoding (if specified)
            let mut encoding_map: HashMap<u8, char> = if let Some(base_enc_obj) =
                dict.get("BaseEncoding")
            {
                // Resolve indirect reference for /BaseEncoding
                let resolved_base = if let Some(obj_ref) = base_enc_obj.as_reference() {
                    doc.load_object(obj_ref).ok()
                } else {
                    None
                };
                let base_obj = resolved_base.as_ref().unwrap_or(base_enc_obj);

                if let Some(base_name) = base_obj.as_name() {
                    // Build initial encoding from base encoding
                    let mut map = HashMap::new();
                    for code in 0u8..=255 {
                        if let Some(unicode_str) = standard_encoding_lookup(base_name, code) {
                            // Convert the first character of the unicode string
                            if let Some(ch) = unicode_str.chars().next() {
                                map.insert(code, ch);
                            }
                        }
                    }
                    map
                } else {
                    HashMap::new()
                }
            } else if let Some((prog_enc, prog_multi)) = font_program_encoding {
                // PDF Spec ISO 32000-1:2008, Section 9.6.6.1:
                // "If BaseEncoding is absent and the font has a built-in encoding,
                // the built-in encoding shall be used as the base encoding."
                // A compound glyph name's code reads as all its components.
                multi_char_map.extend(prog_multi.iter().map(|(&c, t)| (c, t.clone())));
                prog_enc.clone()
            } else {
                // No base encoding specified and no font program - use StandardEncoding as default
                let mut map = HashMap::new();
                for code in 0u8..=255 {
                    if let Some(unicode_str) = standard_encoding_lookup("StandardEncoding", code) {
                        if let Some(ch) = unicode_str.chars().next() {
                            map.insert(code, ch);
                        }
                    }
                }
                map
            };

            // Step 2: Apply /Differences array if present
            if let Some(differences_obj) = dict.get("Differences") {
                log::info!("Found /Differences array in encoding dictionary");

                // Resolve indirect reference for /Differences itself
                let resolved_diff = doc.resolve_shared(differences_obj).ok();
                let diff_obj = resolved_diff.as_deref().unwrap_or(differences_obj);

                if let Some(diff_array) = diff_obj.as_array() {
                    log::info!("/Differences array has {} items", diff_array.len());
                    let mut current_code: u32 = 0;
                    if diff_array.len() > MAX_DIFFERENCES {
                        report_differences_left_out(doc, diff_array.len());
                    }

                    for item in diff_array.iter().take(MAX_DIFFERENCES) {
                        // Resolve indirect references within the array
                        let resolved_item = doc.resolve_shared(item).ok();
                        let actual_item = resolved_item.as_deref().unwrap_or(item);

                        match actual_item {
                            Object::Integer(code) => {
                                // New starting code
                                current_code = *code as u32;
                            },
                            Object::Name(glyph_name) => {
                                // Retain the authoritative glyph name for this code
                                // (ISO 32000-1 §9.6.6.1, Table 114). Kept regardless
                                // of whether it resolves to a single/compound/unknown
                                // Unicode value, so the punctuation-recovery
                                // interceptions in `char_to_unicode` can consult it.
                                if current_code <= 255 {
                                    diff_glyph_names.insert(current_code as u8, glyph_name.clone());
                                }
                                // Map glyph name to Unicode character(s)
                                if let Some(unicode_char) = glyph_name_to_unicode(glyph_name) {
                                    if current_code <= 255 {
                                        encoding_map.insert(current_code as u8, unicode_char);
                                        if is_ligature_char(unicode_char) {
                                            log::info!(
                                                "/Differences: code {} → /{} → '{}' (U+{:04X})",
                                                current_code,
                                                glyph_name,
                                                unicode_char,
                                                unicode_char as u32
                                            );
                                        }
                                    }
                                } else if let Some(unicode_string) =
                                    glyph_name_to_unicode_string(glyph_name)
                                {
                                    // Compound glyph name (e.g. f_f → "ff", f_f_i → "ffi")
                                    if current_code <= 255 {
                                        multi_char_map
                                            .insert(current_code as u8, unicode_string.clone());
                                        log::info!(
                                            "/Differences: code {} → /{} → {:?} (compound)",
                                            current_code,
                                            glyph_name,
                                            unicode_string
                                        );
                                    }
                                } else if glyph_name == ".notdef" {
                                    // §9.6.6.2: the code shows `.notdef`,
                                    // which has no character (§9.10.2), so the
                                    // base encoding's character goes. A space
                                    // stays: producers rename the space code
                                    // `.notdef` and still separate their words
                                    // with it, and readers keep it.
                                    if let Ok(code) = u8::try_from(current_code) {
                                        if encoding_map.get(&code).is_none_or(|c| *c != ' ') {
                                            encoding_map.remove(&code);
                                            multi_char_map.remove(&code);
                                        }
                                    }
                                } else {
                                    log::debug!(
                                        "Unknown glyph name '{}' at code {} in /Differences array",
                                        glyph_name,
                                        current_code
                                    );
                                }
                                current_code += 1;
                            },
                            _ => {
                                // Invalid item in /Differences array - skip
                                log::warn!(
                                    "Unexpected item in /Differences array: {}",
                                    actual_item.type_name()
                                );
                            },
                        }
                    }

                    log::debug!(
                        "Parsed /Differences array with {} custom mappings",
                        encoding_map.len()
                    );
                } else {
                    log::warn!("/Differences is not an array but {}", diff_obj.type_name());
                }
            }

            if !encoding_map.is_empty() || !multi_char_map.is_empty() {
                Ok((Encoding::Custom(encoding_map), multi_char_map, diff_glyph_names))
            } else {
                Ok((
                    Encoding::Standard("StandardEncoding".to_string()),
                    HashMap::new(),
                    diff_glyph_names,
                ))
            }
        } else {
            Ok((
                Encoding::Standard("StandardEncoding".to_string()),
                HashMap::new(),
                HashMap::new(),
            ))
        }
    }

    /// The CFF glyph of each code of a simple font with an embedded CFF
    /// program, through its encoding and `/Differences` names: the field when
    /// a caller set it, else built when first asked (`from_dict` leaves it to
    /// be), else none.
    pub fn cff_gid_map(&self) -> Option<&HashMap<u8, u16>> {
        if self.cff_gid_map.is_some() {
            return self.cff_gid_map.as_ref();
        }
        if !self.glyph_tables.cff_gid_lazy {
            return None;
        }
        self.glyph_tables
            .cff_gid
            .get_or_init(|| {
                crate::work::add(crate::work::Work::CffGidMapBuilds, 1);
                let data = self.embedded_font_data.as_ref()?;
                super::cff_encoding::parse_cff_gid_mapping_with_pdf_encoding(
                    data,
                    &self.encoding_with_its_bullets(),
                    &self.diff_glyph_names,
                )
                .inspect(|map| {
                    log::debug!(
                        "Font '{}': parsed CFF GID mapping via PDF /Encoding ({} entries)",
                        self.base_font,
                        map.len()
                    );
                })
            })
            .as_ref()
    }

    /// Bytes this font keeps resident, for the global font cache's byte
    /// budget: the embedded program, the ToUnicode CMap, the embedded code
    /// → CID CMap and the larger per-glyph tables. An estimate of heap use,
    /// not a measurement — the program dominates, and it is exact.
    pub fn retained_bytes(&self) -> usize {
        let program = self.embedded_font_data.as_ref().map_or(0, |d| d.len());
        let to_unicode = self.to_unicode.as_ref().map_or(0, |c| c.retained_bytes());
        let encoding_cmap = self
            .encoding_cmap
            .as_ref()
            .map_or(0, |m| m.retained_bytes());
        let tables = self.widths.as_ref().map_or(0, |w| w.len() * 4)
            + self.cid_widths.as_ref().map_or(0, |w| w.len() * 12)
            + self
                .cid_vertical_metrics
                .as_ref()
                .map_or(0, |w| w.len() * 20)
            + match &self.cid_to_gid_map {
                Some(CIDToGIDMap::Explicit(v)) => v.len() * 2,
                _ => 0,
            }
            + self.cff_cid_to_gid.as_ref().map_or(0, |m| m.len() * 8)
            // A map built on first read is charged at its largest (a code is
            // a byte), so the font's charge does not grow when it is built.
            + if self.glyph_tables.cff_gid_lazy && self.cff_gid_map.is_none() {
                256 * 8
            } else {
                self.cff_gid_map.as_ref().map_or(0, |m| m.len() * 8)
            }
            + self.multi_char_map.len() * 32
            + self.diff_glyph_names.len() * 32
            // One flag a code, once a caller asks which codes have a glyph.
            + self.embedded_font_data.as_ref().map_or(0, |_| 256)
            // The letters of its ligatures, charged at their most.
            + if program > 0 && self.subtype == "Type0" { MAX_LIGATURES * 32 } else { 0 };
        // What drawing keeps of the program, charged at its largest so the
        // charge does not grow once the font is cached: its parsed form (a
        // decrypted Type 1 program, or a face and its shaping tables, each
        // about the program's size) and its glyph outlines up to their cap.
        let drawn = if program > 0 {
            // The parsed program is kept for extraction too; the outlines
            // only by a build that draws.
            program
                + if cfg!(feature = "rendering") {
                    GLYPH_OUTLINES_MAX_BYTES
                } else {
                    0
                }
        } else {
            0
        };
        // The codes past the table are those of a font of many; a map keeps
        // room for twice what it holds.
        let overflow = if self.subtype == "Type0" {
            TYPE0_UNICODE_MEMO_MAX
                * (2 * std::mem::size_of::<(u32, (Option<Box<str>>, u8))>() + MAX_KEPT_TEXT_BYTES)
        } else {
            0
        };
        // The struct itself and its small tables, and the per-code text
        // table at its fixed limit.
        1024 + program
            + drawn
            + to_unicode
            + encoding_cmap
            + tables
            + UnicodeTable::MAX_BYTES
            + overflow
    }

    /// The CID a character code selects in a Type0 font (§9.7.5).
    ///
    /// See `Self::cid_of`, which takes codes of up to four bytes.
    pub fn cid_for_code(&self, code: u16) -> u16 {
        self.cid_of(u32::from(code))
    }

    /// The CID character code `code` selects in a Type0 font (§9.7.5).
    ///
    /// The `/Encoding` CMap decides: a predefined CMap of Table 118 or an
    /// embedded stream. §9.7.6.3: a code no character mapping covers takes
    /// the CMap's notdef mapping, and else CID 0. A font without a CMap
    /// (Identity-H/V, a simple font) keeps the code as the CID; a code
    /// above 0xFFFF, which no such codespace holds (an invalid code,
    /// §9.7.6.2), selects CID 0, the notdef glyph.
    /// `/CIDToGIDMap` (§9.7.4.2) and `/W` (Table 117) are indexed by the
    /// result, never by the code.
    pub(crate) fn cid_of(&self, code: u32) -> u16 {
        match &self.encoding_cmap {
            Some(m) => m.cid(code).or_else(|| m.notdef_cid(code)).unwrap_or(0),
            None => u16::try_from(code).unwrap_or(0),
        }
    }

    /// The text of `code` under a predefined CMap of Table 118 whose codes
    /// are not Unicode values — named by the font, or used by its embedded
    /// CMap — by §9.10.2 (b): code → CID through the CMap, CID → Unicode
    /// through the `Adobe-<Ordering>-UCS2` table of the collection the
    /// predefined CMap is written for. `None` for any other font, and for a
    /// code the CMap does not map.
    fn predefined_cmap_text(&self, code: u32) -> Option<String> {
        if self.subtype != "Type0" {
            return None;
        }
        let cmap = self.encoding_cmap.as_ref()?;
        let name = cmap.predefined_name()?;
        if ["UCS2", "UTF16"].iter().any(|form| name.contains(form)) {
            return None;
        }
        let (ordering, _) = super::predefined_cmap::collection_of(name)?;
        let collection = super::predefined_cidfont::CharacterCollection::from_ordering(ordering)?;
        super::cid_mappings::lookup(collection, cmap.cid(code)?)?.to_text()
    }

    /// The text of `code` through the font's CMap and its character
    /// collection's `Adobe-<Ordering>-UCS2` table (§9.10.2), the method that
    /// follows the ToUnicode CMap. `None` without a CMap, for a code it maps
    /// to the notdef CID, and for a collection the crate has no table for.
    fn collection_text(&self, code: u32) -> Option<String> {
        if let Some(text) = self.predefined_cmap_text(code) {
            return Some(text);
        }
        let cmap = self.encoding_cmap.as_ref()?;
        let cid = self.cid_of(code);
        if cid == 0 {
            return None;
        }
        let ordering = cmap
            .predefined_name()
            .and_then(super::predefined_cmap::collection_of)
            .map(|(ordering, _)| ordering.to_string())
            .or_else(|| self.cid_system_info.as_ref().map(|c| c.ordering.clone()))?;
        super::predefined_cidfont::CharacterCollection::from_ordering(&ordering)?.cid_to_text(cid)
    }

    /// The letters a ligature glyph of an embedded TrueType program is made
    /// of, for a CID that no method of ISO 32000-1:2008 §9.10.2 gives a
    /// character: the program sets the glyphs of the letters side by side, and
    /// its `cmap` names each of them. A glyph with a part that is no letter
    /// there gives nothing.
    ///
    /// Where the program has a character or a name for the whole glyph, that is
    /// its text: a letter can be drawn from the parts of others, as `ы` is. A
    /// control or a private-use character tells no text, and the letters stand.
    fn ligature_letters_for_cid(&self, cid: u16) -> Option<String> {
        if self.subtype != "Type0" {
            return None;
        }
        let gid = match &self.cid_to_gid_map {
            Some(map) => map.get_gid(cid),
            None => cid,
        };
        // Read first: it logs, and what it logs must not come from within the
        // reading of the ligatures, which a log handler may ask for.
        self.truetype_cmap()?;
        let mut cut = false;
        let ligatures = self.glyph_tables.ligatures.get_or_init(|| {
            let (ligatures, more) = self.read_ligatures();
            cut = more;
            ligatures
        });
        // Not from within either, for the same reason.
        if cut {
            log::warn!(
                "Font '{}': more than {MAX_LIGATURES} glyphs set letters side by side; \
                 no glyph past them is read as a ligature",
                self.base_font
            );
        }
        let letters = ligatures.get(&gid)?;
        let is_text = |c: char| {
            !c.is_control()
                && !matches!(c, '\u{E000}'..='\u{F8FF}' | '\u{F0000}'..='\u{10FFFF}')
                && c != char::REPLACEMENT_CHARACTER
        };
        self.truetype_cmap()
            .and_then(|cmap| cmap.get_unicode(gid))
            .map(String::from)
            .filter(|own| own.chars().all(is_text))
            .or_else(|| {
                self.embedded_name_text_for_cid(cid)
                    .filter(|own| own.chars().all(is_text))
            })
            .or_else(|| Some(letters.to_string()))
    }

    /// The letters of each glyph of the embedded program that sets glyphs of
    /// letters side by side. Letters written from right to left are left out:
    /// where they stand is not the order they are read in. At most
    /// [`MAX_LIGATURES`], with whether the program has more.
    fn read_ligatures(&self) -> (super::int_hash::IntMap<u16, Box<str>>, bool) {
        let mut ligatures = super::int_hash::IntMap::default();
        let (Some(cmap), Some(data)) = (self.truetype_cmap(), &self.embedded_font_data) else {
            return (ligatures, false);
        };
        let Ok(face) = counted_face_parse(data, 0) else {
            return (ligatures, false);
        };
        let letter = |part: u16| {
            cmap.get_unicode(part).filter(|&c| {
                c.is_alphabetic()
                    && !SPACING_MODIFIERS.contains(&c)
                    && !crate::text::rtl_detector::is_rtl_text(c as u32)
            })
        };
        for gid in 0..face.number_of_glyphs() {
            let Some(letters) = super::outline_cost::glyphs_set_side_by_side(&face, gid)
                .and_then(|parts| parts.into_iter().map(letter).collect::<Option<String>>())
            else {
                continue;
            };
            if ligatures.len() == MAX_LIGATURES {
                return (ligatures, true);
            }
            ligatures.insert(gid, letters.into_boxed_str());
        }
        (ligatures, false)
    }

    /// The text the embedded program's own name for the glyph of CID `cid`
    /// gives through the Adobe Glyph List: the CID's glyph by the CFF charset
    /// or the CIDToGIDMap (§9.7.4.2), then its `post` or charset name. `None`
    /// for CID 0, a glyph the program does not name, or a name the list does
    /// not read.
    fn embedded_name_text_for_cid(&self, cid: u16) -> Option<String> {
        if cid == 0 {
            return None;
        }
        let gid = match (&self.cff_cid_to_gid, &self.cid_to_gid_map) {
            (Some(charset), _) => *charset.get(&cid)?,
            (None, Some(map)) => map.get_gid(cid),
            (None, None) => cid,
        };
        if gid == 0 {
            return None;
        }
        super::character_mapper::glyph_name_to_unicode(self.embedded_glyph_name(gid)?)
    }

    /// The vertical metrics (§9.7.4.3) of the glyph character code `code`
    /// selects: [`Self::get_vertical_metrics`] of its CID.
    pub(crate) fn vertical_metrics_for_code(&self, code: u32) -> VerticalMetrics {
        self.get_vertical_metrics(self.cid_of(code))
    }

    /// How this composite font's codes find their `/W` CIDs; see
    /// [`CidRoute`].
    fn cid_route(&self) -> CidRoute {
        *self.glyph_tables.cid_route.get_or_init(|| {
            if self.encoding_cmap.is_some() {
                return CidRoute::Code;
            }
            let legacy = match &self.encoding {
                Encoding::Standard(name) => {
                    !(name.contains("Identity") || name.contains("UCS2") || name.contains("UTF16"))
                },
                _ => false,
            };
            let collection = self.cid_system_info.as_ref().and_then(|c| {
                super::predefined_cidfont::CharacterCollection::from_ordering(&c.ordering)
            });
            match (legacy, collection) {
                (true, Some(collection)) => CidRoute::Collection(collection),
                _ => CidRoute::Code,
            }
        })
    }

    /// The `/W` width of CID `cid` (§9.7.4.3), `None` when `/W` gives none.
    fn cid_width(&self, cid: u16) -> Option<f32> {
        let widths = self.cid_widths.as_ref()?;
        self.glyph_tables
            .cid_widths
            .get_or_init(|| CidWidthTable::new(widths))
            .get(cid)
    }

    /// The `/W` width of the glyph code `code` selects, through the CIDs
    /// [`Self::cid_route`] gives it.
    fn cid_width_for_code(&self, code: u32) -> Option<f32> {
        self.cid_widths.as_ref()?;
        match self.cid_route() {
            CidRoute::Code => self.cid_width(self.cid_of(code)),
            CidRoute::Collection(collection) => {
                // The decode is borrowed from the font's per-code table, so a
                // glyph's width allocates nothing.
                let cids = self
                    .char_to_unicode_str(code)
                    .and_then(|s| s.chars().next())
                    .map(|c| super::cid_mappings::cids_for_unicode(collection, c as u32))
                    .unwrap_or(&[]);
                if cids.is_empty() {
                    self.cid_width(self.cid_of(code))
                } else {
                    cids.iter().find_map(|&cid| self.cid_width(cid))
                }
            },
        }
    }

    /// Map a character code to a Unicode string.
    ///
    /// Priority:
    /// 1. ToUnicode CMap (most accurate)
    /// 2. Built-in encoding
    /// 3. Symbol font encoding (for Symbol/ZapfDingbats fonts)
    /// 4. Ligature expansion (for ligature characters)
    /// 5. Identity mapping (as fallback)
    ///
    /// # Arguments
    ///
    /// * `char_code` - The character code from the PDF content stream
    ///
    /// # Returns
    ///
    /// The Unicode string for this character, or None if no mapping exists.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use pdf_oxide::fonts::FontInfo;
    /// # fn example(font: &FontInfo) {
    /// if let Some(unicode) = font.char_to_unicode(0x41) {
    ///     println!("Character: {}", unicode); // Should print "A"
    /// }
    /// # }
    /// ```
    /// Convert a character code to Unicode string.
    ///
    /// Per PDF Spec ISO 32000-1:2008, Section 9.10.2 "Mapping Character Codes to Unicode Values":
    ///
    /// Priority order (STRICTLY FOLLOWED):
    /// 1. ToUnicode CMap (if present) - highest priority, NO EXCEPTIONS
    /// 2. Predefined encodings for simple fonts with standard glyphs
    /// 3. Font descriptor's symbolic flag + built-in encoding (e.g., Symbol, ZapfDingbats)
    /// 4. Font's /Encoding + /Differences
    ///
    /// IMPORTANT: We do NOT apply heuristics to override ToUnicode. If the PDF has
    /// a buggy ToUnicode CMap, that is a PDF authoring error, not our responsibility
    /// to "fix" by guessing what the author meant.
    /// Get glyph width for a character code.
    ///
    /// Returns width in 1000ths of em (PDF units) per PDF Spec ISO 32000-1:2008, Section 9.7.4.
    /// Must be multiplied by (font_size / 1000) to get actual width in user space units.
    ///
    /// # Arguments
    ///
    /// * `char_code` - Character code from PDF content stream (e.g., byte value from Tj/TJ operator)
    ///
    /// # Returns
    ///
    /// Width in 1000ths of em. Returns `default_width` if the character code is not
    /// in the widths array or if widths are not available for this font.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use pdf_oxide::fonts::FontInfo;
    ///
    /// # fn example(font: &FontInfo) {
    /// // Get width for character 'A' (code 65)
    /// let width = font.get_glyph_width(65);
    /// let font_size = 12.0;
    /// let actual_width = width * font_size / 1000.0;
    /// println!("Width of 'A' at 12pt: {:.2}pt", actual_width);
    /// # }
    /// ```
    pub fn get_glyph_width(&self, char_code: u16) -> f32 {
        self.glyph_width(u32::from(char_code))
    }

    /// [`Self::get_glyph_width`] for a character code of up to four bytes,
    /// as a Type0 font's CMap may define (§9.7.6.2).
    pub(crate) fn glyph_width(&self, code: u32) -> f32 {
        // For Type0 (CID) fonts, use /W, then /DW (Table 117, default 1000).
        if self.subtype == "Type0" {
            // §9.7.4.3 keys /W by CID, and under a non-Identity CMap the code
            // is not the CID: GBK-EUC-H puts '1' at CID 831, not 49. Looking
            // the code up missed every entry and fell to the proportional
            // default, so an ideograph advanced by half its em.
            if let Some(width) = self.cid_width_for_code(code) {
                return width;
            }
            // Table 117: a CID /W does not cover takes /DW, whose default
            // is 1000.
            return self.cid_default_width;
        }
        // Only a Type0 font's codes are wider than two bytes.
        let Ok(char_code) = u16::try_from(code) else {
            return self.default_width;
        };

        // For simple fonts, use the widths array
        if let Some(widths) = &self.widths {
            if let Some(first_char) = self.first_char {
                let index = char_code as i32 - first_char as i32;
                // Table 111: /Widths covers FirstChar..LastChar; an array
                // longer than that says nothing about the codes past it.
                let within_last = self
                    .last_char
                    .is_none_or(|last| u32::from(char_code) <= last);
                if index >= 0 && (index as usize) < widths.len() && within_last {
                    return widths[index as usize];
                }
                // A code outside FirstChar..LastChar: in a Type 3 font its
                // width "shall be 0" (Table 112); in another simple font it is
                // the descriptor's /MissingWidth, whose default is 0 (Table
                // 122). A font that gives /Widths gives its widths: a named
                // font's built-in metrics, and the guess below, are only for a
                // font that gives none.
                if self.subtype == "Type3" {
                    return 0.0;
                }
                if !widths.is_empty() {
                    return self.missing_width.unwrap_or(0.0);
                }
            }
        }
        // For standard 14 fonts without /Widths, use built-in metrics
        if let Some(w) = self.get_standard_font_width(char_code) {
            return w;
        }
        self.default_width
    }

    /// Whether the font is one whose widths a reader has without being told (§9.6.2.2).
    pub(crate) fn has_built_in_widths(&self) -> bool {
        self.get_standard_font_width(u16::from(b'A')).is_some()
    }

    /// Look up width from standard 14 font metrics when /Widths array is absent
    /// or the char code falls outside the [FirstChar, LastChar] range.
    fn get_standard_font_width(&self, char_code: u16) -> Option<f32> {
        // If a /Widths array covers this specific char code, trust it — don't override
        // with standard metrics. For chars OUTSIDE the range (including the common case
        // where space U+0020 = 32 is below a FirstChar like 66) we prefer named-font
        // metrics over the generic default_width (500), which is often too wide.
        if let Some(widths) = &self.widths {
            if let Some(first_char) = self.first_char {
                let index = char_code as i32 - first_char as i32;
                if index >= 0 && (index as usize) < widths.len() {
                    return None; // within explicit widths range – use actual width
                }
            }
        }
        if let Some(w) = self.symbolic_std14_width(char_code) {
            return Some(w);
        }
        // The name classification below is a pure function of `base_font`, but
        // this runs once per glyph — so it is resolved once and memoized.
        let std14 = (*self.std14_memo.get_or_init(|| self.classify_std14()))?;
        let is_bold = std14.is_bold;
        if std14.is_courier {
            return Some(600.0); // Monospace
        }
        let is_times = std14.is_times;
        let code = self.std14_metric_code(char_code);
        if let Some(w) = self.winansi_punctuation_width(std14, is_times, is_bold, code) {
            return Some(w);
        }
        if u8::try_from(char_code).is_ok_and(|code| self.shows_bullet_for_unused(code)) {
            return Some(350.0);
        }
        self.std14_width(std14, is_times, is_bold, code)
    }

    /// The built-in advance of `char_code` in the standard 14 Symbol or
    /// ZapfDingbats font; `None` for any other font.
    ///
    /// §9.6.2.2 has the reader supply these metrics as it does for the Latin
    /// families. Both fonts use their own built-in encodings (Annex D.5, D.6),
    /// so the tables are indexed by those codes. A `/Differences` entry selects
    /// a glyph by name; its advance is the one at the built-in code of that
    /// name ([`Self::stand_in_symbol_code`]), the glyph the code is drawn
    /// with. A name not in the font's set falls back to the built-in code that
    /// names the same character, as [`Self::std14_metric_code`] does for the
    /// Latin families, and to the code itself when no built-in code does.
    fn symbolic_std14_width(&self, char_code: u16) -> Option<f32> {
        let code = u8::try_from(char_code).ok()?;
        type Lookup<T> = fn(u8) -> Option<T>;
        let (width, unicode_for_code, unicode_for_name): (
            Lookup<f32>,
            Lookup<char>,
            fn(&str) -> Option<char>,
        ) = if self.is_adobe_symbol() {
            (super::symbol_dingbats_widths::symbol_width, symbol_encoding_lookup, |name| {
                let uni = crate::fonts::character_mapper::glyph_name_to_unicode(name)?;
                let mut chars = uni.chars();
                chars.next().filter(|_| chars.next().is_none())
            })
        } else if self.base_font_is(&["ZapfDingbats"]) {
            (
                super::symbol_dingbats_widths::zapf_dingbats_width,
                zapf_dingbats_encoding_lookup,
                super::zapf_dingbats::unicode_for_glyph_name,
            )
        } else {
            return None;
        };
        // The glyph a renamed code draws is the one at its name's built-in
        // code (`stand_in_symbol_code`), so its advance is read there too.
        let metric_code = self
            .stand_in_symbol_code(code)
            .filter(|_| self.diff_glyph_names.contains_key(&code))
            .or_else(|| {
                self.diff_glyph_names
                    .get(&code)
                    .and_then(|name| unicode_for_name(name))
                    .and_then(|ch| (0..=255u8).find(|&c| unicode_for_code(c) == Some(ch)))
            })
            .unwrap_or(code);
        width(metric_code)
    }

    /// The code whose built-in Standard-14 metric applies to `char_code`.
    ///
    /// §9.6.6.1: a `/Differences` array replaces the glyph a code selects. The
    /// metric belongs to the glyph, not to the code, so a font that remaps code
    /// 65 to `/space` must advance by Helvetica's space and not by its `A`.
    /// §9.6.2.2 is what makes this reachable at all — it is only when the
    /// dictionary omits `/Widths` that the reader supplies the metric.
    ///
    /// The built-in tables are indexed by code, so the name is resolved back to
    /// one: glyph name → Unicode (the Adobe Glyph List, already used for text
    /// extraction) → the Latin-1 code the tables share with it. A name that
    /// resolves to nothing, or to a character beyond U+00FF that no code names,
    /// falls through to the code itself — the previous behaviour, which is
    /// right for the overwhelming majority of fonts that carry no
    /// `/Differences` at all.
    ///
    /// `.notdef` resolves to nothing and therefore keeps the code's width. It
    /// paints no glyph either way; giving it a different advance would move the
    /// glyphs after it for no clause that asks for that.
    fn std14_metric_code(&self, char_code: u16) -> u8 {
        if let Some(name) = self.diff_glyph_names.get(&(char_code as u8)) {
            if let Some(uni) = crate::fonts::character_mapper::glyph_name_to_unicode(name) {
                if let Some(c) = uni.chars().next() {
                    if uni.chars().count() == 1 && (c as u32) <= 0xFF {
                        return c as u8;
                    }
                }
            }
        }
        char_code as u8
    }

    /// Standard-14 widths for the WinAnsi punctuation above ASCII.
    ///
    /// The per-family tables in [`Self::std14_width`] run from 32 to 126 and
    /// return `None` past that, so an en dash (150) or em dash (151) falls
    /// through to the generic `default_width` of 550/1000 em. Helvetica advances
    /// an em dash by a full em, so a caption reading
    /// `TABLE 66.01-11(5)-COORDINATES` measured 3.648 pt narrower than its ink
    /// — 3.600 from the em dash, 0.048 from the en dash — and the span ended
    /// short of the run beside it.
    ///
    /// ISO 32000-1:2008 §9.6.2.2 (docs/spec/pdf.md:17706) has the reader supply
    /// the metrics when a Standard-14 dictionary omits `/Widths`; §9.4.4
    /// (:17433) then spends them on the text matrix. Annex D.2 gives the code
    /// for each glyph. Values are the Adobe Core-14 AFM advances — the same
    /// argument `5d711c2e` made for completing these tables across ASCII.
    ///
    /// WinAnsiEncoding names these glyphs at these codes. StandardEncoding is
    /// admitted because Annex D.2 leaves 128..=159 unused there, so a byte in
    /// that range against a Standard-14 font is a producer writing CP1252 and
    /// the decoder already reads it that way. MacRomanEncoding *does* define
    /// that range and keeps the previous behaviour, as does any `/Differences`.
    fn winansi_punctuation_width(
        &self,
        std14: Std14Flags,
        is_times: bool,
        is_bold: bool,
        code: u8,
    ) -> Option<f32> {
        // The two encodings put these glyphs at different codes, so which
        // encoding is named decides which codes mean what. Annex D.2 lists
        // both: WinAnsi has the em dash at 151, StandardEncoding at 208.
        let is_italic = std14.is_italic || std14.is_bold_italic;
        let endash = if is_times { 500.0 } else { 556.0 };
        let emdash = if is_times && is_italic && !is_bold {
            889.0
        } else {
            1000.0
        };
        let ellipsis = emdash;
        let quotedbl = match (is_times, is_bold, is_italic) {
            (true, false, true) => 556.0,
            (true, true, true) => 500.0,
            (true, _, _) => 444.0,
            (false, true, _) => 500.0,
            (false, false, _) => 333.0,
        };
        let quotesingle = if is_times {
            333.0
        } else if is_bold {
            278.0
        } else {
            222.0
        };
        // The per-family tables are laid out in StandardEncoding, where 39 is
        // `quoteright` and 96 `quoteleft`; WinAnsiEncoding puts `quotesingle`
        // and `grave` at those codes (Annex D.2), with their own advances.
        let straight_quote = match (is_times, is_bold, is_italic) {
            (true, false, false) => 180.0,
            (true, false, true) => 214.0,
            (true, true, _) => 278.0,
            (false, true, _) => 238.0,
            (false, false, _) => 191.0,
        };
        let grave = 333.0;
        let Encoding::Standard(name) = &self.encoding else {
            return None;
        };
        Some(match (name.as_str(), code) {
            ("WinAnsiEncoding", 39) => straight_quote,
            ("WinAnsiEncoding", 96) => grave,
            // WinAnsiEncoding: the CP1252 punctuation block.
            ("WinAnsiEncoding", 150) => endash,
            ("WinAnsiEncoding", 151) => emdash,
            ("WinAnsiEncoding", 133) => ellipsis,
            ("WinAnsiEncoding", 149) => 350.0,
            ("WinAnsiEncoding", 145 | 146) => quotesingle,
            ("WinAnsiEncoding", 147 | 148) => quotedbl,
            // StandardEncoding places the same glyphs elsewhere entirely.
            ("StandardEncoding", 177) => endash,
            ("StandardEncoding", 208) => emdash,
            ("StandardEncoding", 188) => ellipsis,
            ("StandardEncoding", 183) => 350.0,
            ("StandardEncoding", 170) => quotedbl,
            ("StandardEncoding", 186) => quotedbl,
            // The rest of WinAnsiEncoding's upper half: accented letters,
            // currency and Latin-1 signs.
            ("WinAnsiEncoding", 128..=255) => {
                use crate::fonts::std14_upper_widths::{width, Face};
                let face = match (is_times, is_bold, is_italic) {
                    (false, false, _) => Face::Helvetica,
                    (false, true, _) => Face::HelveticaBold,
                    (true, false, false) => Face::TimesRoman,
                    (true, true, false) => Face::TimesBold,
                    (true, false, true) => Face::TimesItalic,
                    (true, true, true) => Face::TimesBoldItalic,
                };
                return width(face, code);
            },
            _ => return None,
        })
    }

    /// Classify `base_font` against the Standard-14 set (ISO 32000-1 Annex D).
    /// `None` when the font is not one of the width-bearing standard families.
    fn classify_std14(&self) -> Option<Std14Flags> {
        // A Type 3 font's name says nothing of its glyphs or metrics, and a
        // composite font's widths are /W and /DW whatever its name (§9.7.4.3).
        if matches!(self.subtype.as_str(), "Type3" | "Type0") {
            return None;
        }
        // The whole name must match: `HelveticaCorp-Custom` is not Helvetica.
        let name = standard14_name(&self.base_font);
        // The Windows core faces are drawn to the metrics of the standard
        // ones, so one of them without `/Widths` is measured as its
        // counterpart, as other readers do. The whole name must be one of
        // theirs: `ArialNarrow` has other widths.
        let core_family = core_truetype_family(name);
        if core_family.is_none() && !STANDARD_14.contains(&name) {
            return None;
        }
        let is_times = name.starts_with("Times");
        let is_helvetica = name.starts_with("Helvetica") || core_family == Some("Arial");
        let is_courier = name.starts_with("Courier");

        if !is_times && !is_helvetica && !is_courier {
            return None;
        }

        Some(Std14Flags {
            is_times,
            is_courier,
            is_bold: name.contains("Bold"),
            is_bold_italic: name.contains("BoldItalic"),
            is_helvetica,
            is_italic: name.contains("Italic"),
        })
    }

    /// Standard-14 width tables, keyed off the memoized classification.
    fn std14_width(
        &self,
        std14: Std14Flags,
        is_times: bool,
        is_bold: bool,
        code: u8,
    ) -> Option<f32> {
        // Times-Roman / Times-Bold / Times-BoldItalic standard widths (Adobe AFM metrics)
        if is_times {
            if std14.is_bold_italic {
                // Times-BoldItalic widths (Adobe Core 14 Fonts AFM).
                return Some(match code {
                    32 => 250.0,
                    33 => 389.0,
                    34 => 555.0,
                    35 => 500.0,
                    36 => 500.0,
                    37 => 833.0,
                    38 => 778.0,
                    39 => 333.0,
                    40 => 333.0,
                    41 => 333.0,
                    42 => 500.0,
                    43 => 570.0,
                    44 => 250.0,
                    45 => 333.0,
                    46 => 250.0,
                    47 => 278.0,
                    48..=57 => 500.0,
                    58 => 333.0,
                    59 => 333.0,
                    60 => 570.0,
                    61 => 570.0,
                    62 => 570.0,
                    63 => 500.0,
                    64 => 832.0,
                    65 => 667.0,
                    66 => 667.0,
                    67 => 667.0,
                    68 => 722.0,
                    69 => 667.0,
                    70 => 667.0,
                    71 => 722.0,
                    72 => 778.0,
                    73 => 389.0,
                    74 => 500.0,
                    75 => 667.0,
                    76 => 611.0,
                    77 => 889.0,
                    78 => 722.0,
                    79 => 722.0,
                    80 => 611.0,
                    81 => 722.0,
                    82 => 667.0,
                    83 => 556.0,
                    84 => 611.0,
                    85 => 722.0,
                    86 => 667.0,
                    87 => 889.0,
                    88 => 667.0,
                    89 => 611.0,
                    90 => 611.0,
                    91 => 333.0,
                    92 => 278.0,
                    93 => 333.0,
                    94 => 570.0,
                    95 => 500.0,
                    96 => 333.0, // StandardEncoding: quoteleft, not grave
                    97 => 500.0,
                    98 => 500.0,
                    99 => 444.0,
                    100 => 500.0,
                    101 => 444.0,
                    102 => 333.0,
                    103 => 500.0,
                    104 => 556.0,
                    105 => 278.0,
                    106 => 278.0,
                    107 => 500.0,
                    108 => 278.0,
                    109 => 778.0,
                    110 => 556.0,
                    111 => 500.0,
                    112 => 500.0,
                    113 => 500.0,
                    114 => 389.0,
                    115 => 389.0,
                    116 => 278.0,
                    117 => 556.0,
                    118 => 444.0,
                    119 => 667.0,
                    120 => 500.0,
                    121 => 444.0,
                    122 => 389.0,
                    123 => 348.0,
                    124 => 220.0,
                    125 => 348.0,
                    126 => 570.0,
                    _ => return None,
                });
            }
            if is_bold {
                // Times-Bold widths (Adobe Core 14 Fonts AFM).
                return Some(match code {
                    32 => 250.0,
                    33 => 333.0,
                    34 => 555.0,
                    35 => 500.0,
                    36 => 500.0,
                    37 => 1000.0,
                    38 => 833.0,
                    39 => 333.0,
                    40 => 333.0,
                    41 => 333.0,
                    42 => 500.0,
                    43 => 570.0,
                    44 => 250.0,
                    45 => 333.0,
                    46 => 250.0,
                    47 => 278.0,
                    48..=57 => 500.0,
                    58 => 333.0,
                    59 => 333.0,
                    60 => 570.0,
                    61 => 570.0,
                    62 => 570.0,
                    63 => 500.0,
                    64 => 930.0,
                    65 => 722.0,
                    66 => 667.0,
                    67 => 722.0,
                    68 => 722.0,
                    69 => 667.0,
                    70 => 611.0,
                    71 => 778.0,
                    72 => 778.0,
                    73 => 389.0,
                    74 => 500.0,
                    75 => 778.0,
                    76 => 667.0,
                    77 => 944.0,
                    78 => 722.0,
                    79 => 778.0,
                    80 => 611.0,
                    81 => 778.0,
                    82 => 722.0,
                    83 => 556.0,
                    84 => 667.0,
                    85 => 722.0,
                    86 => 722.0,
                    87 => 1000.0,
                    88 => 722.0,
                    89 => 722.0,
                    90 => 667.0,
                    91 => 333.0,
                    92 => 278.0,
                    93 => 333.0,
                    94 => 581.0,
                    95 => 500.0,
                    96 => 333.0, // StandardEncoding: quoteleft, not grave
                    97 => 500.0,
                    98 => 556.0,
                    99 => 444.0,
                    100 => 556.0,
                    101 => 444.0,
                    102 => 333.0,
                    103 => 500.0,
                    104 => 556.0,
                    105 => 278.0,
                    106 => 333.0,
                    107 => 556.0,
                    108 => 278.0,
                    109 => 833.0,
                    110 => 556.0,
                    111 => 500.0,
                    112 => 556.0,
                    113 => 556.0,
                    114 => 444.0,
                    115 => 389.0,
                    116 => 333.0,
                    117 => 556.0,
                    118 => 500.0,
                    119 => 722.0,
                    120 => 500.0,
                    121 => 500.0,
                    122 => 444.0,
                    123 => 394.0,
                    124 => 220.0,
                    125 => 394.0,
                    126 => 520.0,
                    _ => return None,
                });
            }
            if std14.is_italic {
                // Times-Italic widths (Adobe Core 14 Fonts AFM).
                return Some(match code {
                    32 => 250.0,
                    33 => 333.0,
                    34 => 420.0,
                    35 => 500.0,
                    36 => 500.0,
                    37 => 833.0,
                    38 => 778.0,
                    39 => 333.0,
                    40 => 333.0,
                    41 => 333.0,
                    42 => 500.0,
                    43 => 675.0,
                    44 => 250.0,
                    45 => 333.0,
                    46 => 250.0,
                    47 => 278.0,
                    48..=57 => 500.0,
                    58 => 333.0,
                    59 => 333.0,
                    60 => 675.0,
                    61 => 675.0,
                    62 => 675.0,
                    63 => 500.0,
                    64 => 920.0,
                    65 => 611.0,
                    66 => 611.0,
                    67 => 667.0,
                    68 => 722.0,
                    69 => 611.0,
                    70 => 611.0,
                    71 => 722.0,
                    72 => 722.0,
                    73 => 333.0,
                    74 => 444.0,
                    75 => 667.0,
                    76 => 556.0,
                    77 => 833.0,
                    78 => 667.0,
                    79 => 722.0,
                    80 => 611.0,
                    81 => 722.0,
                    82 => 611.0,
                    83 => 500.0,
                    84 => 556.0,
                    85 => 722.0,
                    86 => 611.0,
                    87 => 833.0,
                    88 => 611.0,
                    89 => 556.0,
                    90 => 556.0,
                    91 => 389.0,
                    92 => 278.0,
                    93 => 389.0,
                    94 => 422.0,
                    95 => 500.0,
                    96 => 333.0, // StandardEncoding: quoteleft, not grave
                    97 => 500.0,
                    98 => 500.0,
                    99 => 444.0,
                    100 => 500.0,
                    101 => 444.0,
                    102 => 278.0,
                    103 => 500.0,
                    104 => 500.0,
                    105 => 278.0,
                    106 => 278.0,
                    107 => 444.0,
                    108 => 278.0,
                    109 => 722.0,
                    110 => 500.0,
                    111 => 500.0,
                    112 => 500.0,
                    113 => 500.0,
                    114 => 389.0,
                    115 => 389.0,
                    116 => 278.0,
                    117 => 500.0,
                    118 => 444.0,
                    119 => 667.0,
                    120 => 444.0,
                    121 => 444.0,
                    122 => 389.0,
                    123 => 400.0,
                    124 => 275.0,
                    125 => 400.0,
                    126 => 541.0,
                    _ => return None,
                });
            }
            return Some(match code {
                32 => 250.0,
                33 => 333.0,
                34 => 408.0,
                35 => 500.0,
                36 => 500.0,
                37 => 833.0,
                38 => 778.0,
                39 => 333.0,
                40 => 333.0,
                41 => 333.0,
                42 => 500.0,
                43 => 564.0,
                44 => 250.0,
                45 => 333.0,
                46 => 250.0,
                47 => 278.0,
                48 => 500.0,
                49 => 500.0,
                50 => 500.0,
                51 => 500.0,
                52 => 500.0,
                53 => 500.0,
                54 => 500.0,
                55 => 500.0,
                56 => 500.0,
                57 => 500.0,
                58 => 278.0,
                59 => 278.0,
                60 => 564.0,
                61 => 564.0,
                62 => 564.0,
                63 => 444.0,
                64 => 921.0,
                65 => 722.0,
                66 => 667.0,
                67 => 667.0,
                68 => 722.0,
                69 => 611.0,
                70 => 556.0,
                71 => 722.0,
                72 => 722.0,
                73 => 333.0,
                74 => 389.0,
                75 => 722.0,
                76 => 611.0,
                77 => 889.0,
                78 => 722.0,
                79 => 722.0,
                80 => 556.0,
                81 => 722.0,
                82 => 667.0,
                83 => 556.0,
                84 => 611.0,
                85 => 722.0,
                86 => 722.0,
                87 => 944.0,
                88 => 722.0,
                89 => 722.0,
                90 => 611.0,
                91 => 333.0,
                92 => 278.0,
                93 => 333.0,
                94 => 469.0,
                95 => 500.0,
                96 => 333.0, // StandardEncoding: quoteleft, not grave
                97 => 444.0,
                98 => 500.0,
                99 => 444.0,
                100 => 500.0,
                101 => 444.0,
                102 => 333.0,
                103 => 500.0,
                104 => 500.0,
                105 => 278.0,
                106 => 278.0,
                107 => 500.0,
                108 => 278.0,
                109 => 778.0,
                110 => 500.0,
                111 => 500.0,
                112 => 500.0,
                113 => 500.0,
                114 => 333.0,
                115 => 389.0,
                116 => 278.0,
                117 => 500.0,
                118 => 500.0,
                119 => 722.0,
                120 => 500.0,
                121 => 500.0,
                122 => 444.0,
                123 => 480.0,
                124 => 200.0,
                125 => 480.0,
                126 => 541.0,
                _ => return None,
            });
        }

        // Helvetica / Helvetica-Bold standard widths (Adobe AFM metrics)
        if std14.is_helvetica {
            if is_bold {
                // Helvetica-Bold / Helvetica-BoldOblique widths (Adobe Core 14 Fonts AFM).
                return Some(match code {
                    32 => 278.0,
                    33 => 333.0,
                    34 => 474.0,
                    35 => 556.0,
                    36 => 556.0,
                    37 => 889.0,
                    38 => 722.0,
                    39 => 278.0, // StandardEncoding: quoteright, not quotesingle
                    40 => 333.0,
                    41 => 333.0,
                    42 => 389.0,
                    43 => 584.0,
                    44 => 278.0,
                    45 => 333.0,
                    46 => 278.0,
                    47 => 278.0,
                    48..=57 => 556.0,
                    58 => 333.0,
                    59 => 333.0,
                    60 => 584.0,
                    61 => 584.0,
                    62 => 584.0,
                    63 => 611.0,
                    64 => 975.0,
                    65 => 722.0,
                    66 => 722.0,
                    67 => 722.0,
                    68 => 722.0,
                    69 => 667.0,
                    70 => 611.0,
                    71 => 778.0,
                    72 => 722.0,
                    73 => 278.0,
                    74 => 556.0,
                    75 => 722.0,
                    76 => 611.0,
                    77 => 833.0,
                    78 => 722.0,
                    79 => 778.0,
                    80 => 667.0,
                    81 => 778.0,
                    82 => 722.0,
                    83 => 667.0,
                    84 => 611.0,
                    85 => 722.0,
                    86 => 667.0,
                    87 => 944.0,
                    88 => 667.0,
                    89 => 667.0,
                    90 => 611.0,
                    91 => 333.0,
                    92 => 278.0,
                    93 => 333.0,
                    94 => 584.0,
                    95 => 556.0,
                    96 => 278.0, // StandardEncoding: quoteleft, not grave
                    97 => 556.0,
                    98 => 611.0,
                    99 => 556.0,
                    100 => 611.0,
                    101 => 556.0,
                    102 => 333.0,
                    103 => 611.0,
                    104 => 611.0,
                    105 => 278.0,
                    106 => 278.0,
                    107 => 556.0,
                    108 => 278.0,
                    109 => 889.0,
                    110 => 611.0,
                    111 => 611.0,
                    112 => 611.0,
                    113 => 611.0,
                    114 => 389.0,
                    115 => 556.0,
                    116 => 333.0,
                    117 => 611.0,
                    118 => 556.0,
                    119 => 778.0,
                    120 => 556.0,
                    121 => 556.0,
                    122 => 500.0,
                    123 => 389.0,
                    124 => 280.0,
                    125 => 389.0,
                    126 => 584.0,
                    _ => return None,
                });
            }
            return Some(match code {
                32 => 278.0,
                33 => 278.0,
                34 => 355.0,
                35 => 556.0,
                36 => 556.0,
                37 => 889.0,
                38 => 667.0,
                39 => 222.0, // StandardEncoding: quoteright, not quotesingle
                40 => 333.0,
                41 => 333.0,
                42 => 389.0,
                43 => 584.0,
                44 => 278.0,
                45 => 333.0,
                46 => 278.0,
                47 => 278.0,
                48..=57 => 556.0, // digits
                58 => 278.0,
                59 => 278.0,
                60 => 584.0,
                61 => 584.0,
                62 => 584.0,
                63 => 556.0,
                64 => 1015.0,
                65 => 667.0,
                66 => 667.0,
                67 => 722.0,
                68 => 722.0,
                69 => 667.0,
                70 => 611.0,
                71 => 778.0,
                72 => 722.0,
                73 => 278.0,
                74 => 500.0,
                75 => 667.0,
                76 => 556.0,
                77 => 833.0,
                78 => 722.0,
                79 => 778.0,
                80 => 667.0,
                81 => 778.0,
                82 => 722.0,
                83 => 667.0,
                84 => 611.0,
                85 => 722.0,
                86 => 667.0,
                87 => 944.0,
                88 => 667.0,
                89 => 667.0,
                90 => 611.0,
                91 => 278.0,
                92 => 278.0,
                93 => 278.0,
                94 => 469.0,
                95 => 556.0,
                96 => 222.0, // StandardEncoding: quoteleft, not grave
                97 => 556.0,
                98 => 556.0,
                99 => 500.0,
                100 => 556.0,
                101 => 556.0,
                102 => 278.0,
                103 => 556.0,
                104 => 556.0,
                105 => 222.0,
                106 => 222.0,
                107 => 500.0,
                108 => 222.0,
                109 => 833.0,
                110 => 556.0,
                111 => 556.0,
                112 => 556.0,
                113 => 556.0,
                114 => 333.0,
                115 => 500.0,
                116 => 278.0,
                117 => 556.0,
                118 => 500.0,
                119 => 722.0,
                120 => 500.0,
                121 => 500.0,
                122 => 500.0, // Adobe AFM: Helvetica z is 500; 444 is the Times value
                123 => 334.0,
                124 => 260.0,
                125 => 334.0,
                126 => 584.0,
                _ => return None,
            });
        }
        None
    }

    /// The advance of the space glyph of an Identity-encoded Type0 font:
    /// the lowest CID its ToUnicode maps to U+0020, at that CID's /W width
    /// or /DW. `None` when no CID maps to a space, or its width is under
    /// 0.05 em (a zero-width placeholder is no word gap).
    fn identity_space_width(&self) -> Option<f32> {
        let cmap = self.to_unicode.as_ref()?.get()?;
        let cid = u16::try_from(cmap.space_code()?).ok()?;
        let w = self.cid_width(cid).unwrap_or(self.cid_default_width);
        (w.is_finite() && w >= 50.0).then_some(w)
    }

    /// Get the width of the space glyph (U+0020) in font units.
    ///
    /// Returns the width in 1000ths of em per PDF spec Section 9.7.4.
    /// Used for font-aware spacing threshold calculations.
    ///
    /// Per PDF Spec Section 9.4.4, word spacing should be based on actual font metrics
    /// rather than fixed ratios. This method returns the actual space glyph width,
    /// which is used to compute adaptive TJ offset thresholds that account for
    /// different font sizes and families.
    ///
    /// # Returns
    ///
    /// The width of the space glyph in 1000ths of em: code 0x20 in a simple
    /// font, the CID ToUnicode maps to U+0020 in an Identity-encoded Type0
    /// font. When no real space glyph is defined — a simple font with a
    /// near-zero 0x20, an Identity font with no CID mapped to a space, or
    /// another CID font with no explicit /W entry for 0x20 — returns the
    /// 0.25 em (250) typographic default.
    pub fn get_space_glyph_width(&self) -> f32 {
        *self
            .space_width_memo
            .get_or_init(|| self.space_glyph_width_uncached())
    }

    /// The space's advance, read from the font (see
    /// [`FontInfo::get_space_glyph_width`], which keeps it).
    fn space_glyph_width_uncached(&self) -> f32 {
        // The space advance feeds the caller's geometric word-gap threshold
        // (threshold = space_width × ratio); a value that is not actually the
        // space glyph's advance skews that threshold and mis-detects word
        // boundaries.
        //
        // Type0 (CID-keyed) fonts under Identity-H/V — the encoding of nearly
        // every embedded subset — map character code 0x20 to CID 32, an
        // arbitrary font-internal glyph, NOT the space. The space glyph, if
        // present, lives at a CID reached through the font's CMap / ToUnicode,
        // never at code 0x20 (ISO 32000-2 §9.7.5.2, §9.10.2). So `cid_widths`
        // keyed by 0x20 is the advance of whatever glyph sits at CID 32 —
        // frequently ~0.5 em+ (TimesNewRomanPSMT reports 563) — and feeding it
        // into the threshold makes it so wide that real justified word gaps
        // fall below it and adjacent words glue together ("All rights reserved"
        // -> "Allrightsreserved"). For Identity-encoded Type0 fonts the
        // space is the CID that ToUnicode maps to U+0020 (§9.10.3; under
        // Identity the code is the CID), at its /W width or /DW (§9.7.4.3);
        // a font with no space glyph takes the 0.25 em typographic default.
        //
        // The default stays the ceiling. A narrower space glued real word
        // gaps under the default's bar, and its own width separates them.
        // A wider one only raised the bar over gaps the reference viewers
        // read as word spaces: Arial Bold's 0.278 em space lost the space
        // after a `»` set 0.13 em before its word.
        if self.subtype == "Type0" {
            if matches!(self.encoding, Encoding::Identity) {
                return self.identity_space_width().map_or(250.0, |w| w.min(250.0));
            }
            // Non-Identity CMap (e.g. 90ms-RKSJ-H, or an embedded one): code
            // 0x20 selects its CID through the CMap (§9.7.6.2), and /W is keyed
            // by CID (§9.7.4.3), so the space is the width of that CID — not
            // of CID 0x20, which under a CMap mapping `<20>` to CID 1 is some
            // other glyph. A CMap that does not map code 0x20 gives no space.
            let space_cid = match &self.encoding_cmap {
                Some(cmap) => cmap.cid(0x20),
                None => Some(0x20),
            };
            return match space_cid.and_then(|cid| self.cid_width(cid)) {
                Some(w) if w >= 50.0 => w,
                _ => 250.0,
            };
        }
        // Space character is always code 0x20 (32) in a simple font.
        //
        // A code the /Widths array does not cover, in a font with no
        // standard-14 metrics, has no width to read: `get_glyph_width` gives
        // the missing-glyph width (/MissingWidth, else a half-em guess), which
        // is not a space. TeX subsets have no space glyph and start their
        // widths past code 32; half an em there set the threshold so wide
        // that real word gaps read as kerning (`Hereisasampletext.`).
        let covered = self
            .widths
            .as_ref()
            .zip(self.first_char)
            .is_some_and(|(w, first)| {
                0x20u32
                    .checked_sub(first)
                    .and_then(|i| usize::try_from(i).ok())
                    .is_some_and(|i| i < w.len())
            });
        // Nor is there one in a core TrueType font that gives widths and none
        // for its space: such a subset has no space glyph either, and only a
        // font without `/Widths` is measured as its standard counterpart.
        if !covered
            && (self.get_standard_font_width(0x20).is_none()
                || (self.widths.is_some()
                    && core_truetype_family(crate::fonts::unicode_decode::strip_subset_tag(
                        &self.base_font,
                    ))
                    .is_some()))
        {
            return 250.0;
        }
        let w = self.get_glyph_width(0x20);
        // Many simple subset fonts (notably shaped Arabic from Chrome /
        // browser print) omit a glyph for code 0x20 entirely, so this returns
        // ~0. A zero width collapses the threshold to 0, so *every* inter-glyph
        // kerning gap is read as a word boundary and cursive Arabic words
        // shatter into single letters. Fall back to a typographic
        // default of 0.25 em (250 font units) — the same value
        // `should_insert_space` uses when the font is absent.
        if w < 50.0 {
            250.0
        } else {
            w
        }
    }

    /// The glyph name WinAnsiEncoding gives code `gid` (ISO 32000-1:2008
    /// Annex D.2, notes 5 and 6 included), or `None` for a code it leaves
    /// undefined or one past 0xFF.
    ///
    /// It also serves as a last-resort name for a GID of a Type0 font
    /// without a ToUnicode CMap, looked up in the Adobe Glyph List.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// assert_eq!(FontInfo::gid_to_standard_glyph_name(0x41), Some("A"));
    /// assert_eq!(FontInfo::gid_to_standard_glyph_name(0x20), Some("space"));
    /// assert_eq!(FontInfo::gid_to_standard_glyph_name(0xFFFF), None);
    /// ```
    pub fn gid_to_standard_glyph_name(gid: u16) -> Option<&'static str> {
        // WinAnsiEncoding's names (Annex D.2).
        u8::try_from(gid)
            .ok()
            .and_then(super::annex_d_names::win_ansi)
    }

    /// Get the pre-computed byte→char lookup table for OneByte (simple) fonts.
    /// Built lazily on first call by running `char_to_unicode` for all 256 byte values.
    /// Does the font's own `/Encoding` already say what every byte in `bytes`
    /// means?
    ///
    /// ISO 32000-1:2008 §9.6.6.1: a `/Differences` array "shall describe the
    /// differences from the specified encoding", naming a glyph for each code
    /// it lists. A code covered by that array is not ambiguous, and a guess
    /// about the byte string — however plausible — must not overrule it.
    ///
    /// This exists for the UTF-8-in-a-simple-font recovery in the extractor,
    /// which fires when a whole slice happens to be well-formed UTF-8 decoding
    /// to a codepoint above U+00FF. An EBCDIC-through-glyph-names
    /// `/Differences` collides with that by construction: `C9 86 40` is `I`,
    /// `f`, `space` in the font's array and *also* a valid UTF-8 pair for
    /// U+0246 followed by `@`, so the recovery replaced `If ` with `Ɇ@` —
    /// a codepoint no glyph name in the font maps to.
    ///
    /// Only an explicit `/Differences` counts. A base encoding covers all 256
    /// codes by definition, so treating that as evidence would disable the
    /// recovery everywhere and reinstate the mojibake it was written for.
    pub fn encoding_explains_every_byte(&self, bytes: &[u8]) -> bool {
        match &self.encoding {
            Encoding::Custom(map) => !map.is_empty() && bytes.iter().all(|b| map.contains_key(b)),
            _ => false,
        }
    }

    /// Returns a 256-element array: non-'\0' = single printable char, '\0' = needs fallback.
    /// Control chars (except tab/newline/cr), multi-char, and \u{FFFD} are stored as '\0'.
    ///
    /// Each entry is [`Self::byte_char`] of its byte, so building the table
    /// decodes all 256 codes; a caller reading a few codes asks
    /// [`Self::byte_char`] instead.
    pub fn get_byte_to_char_table(&self) -> &[char; 256] {
        self.byte_to_char_table
            .get_or_init(|| std::array::from_fn(|i| self.byte_char(i as u8)))
    }

    /// The entry of [`Self::get_byte_to_char_table`] for one byte, decoded
    /// the first time it is asked for: the single printable character the
    /// code maps to, or `'\0'` when the caller must ask
    /// [`Self::char_to_unicode`] — a code mapping to several characters,
    /// to U+FFFD, to a control character or to nothing, and a code whose
    /// decode is reported (a guess, or no Unicode value), so that it is
    /// reported by the extraction that shows it.
    pub fn byte_char(&self, byte: u8) -> char {
        use std::sync::atomic::Ordering;
        let cell = &self.glyph_tables.byte_chars.0[usize::from(byte)];
        let stored = cell.load(Ordering::Relaxed);
        if stored != ByteChars::UNREAD {
            return char::from_u32(stored).unwrap_or('\0');
        }
        let (text, flags) = self.char_to_unicode_unreported(u32::from(byte));
        let mut c = '\0';
        if let (Some(s), 0) = (text, flags) {
            let mut chars = s.chars();
            if let (Some(first), None) = (chars.next(), chars.next()) {
                if first != '\u{FFFD}'
                    && (first >= '\x20' || first == '\t' || first == '\n' || first == '\r')
                {
                    c = first;
                }
            }
        }
        cell.store(c as u32, Ordering::Relaxed);
        c
    }

    /// Pre-computed byte→width lookup for simple (non-Type0) fonts.
    /// Returns a 256-entry array where index i = glyph width for byte i.
    /// Eliminates per-byte bounds check and subtraction in advance_position.
    #[inline]
    pub fn get_byte_to_width_table(&self) -> &[f32; 256] {
        // The same width `get_glyph_width` gives each byte, once: one rule for
        // every path (Table 111/122 for codes the /Widths do not cover,
        // §9.6.2.2 for a standard 14 font without /Widths).
        self.byte_to_width_table
            .get_or_init(|| std::array::from_fn(|code| self.get_glyph_width(code as u16)))
    }

    /// Whether this font's codes are glyph ids rather than code points, for
    /// a code §9.10.2 cannot map, decided by the font's structure.
    ///
    /// Only an embedded TrueType CIDFont with no /ToUnicode is judged. With
    /// no /CIDToGIDMap stream its CIDs are glyph indices (§9.7.4.2), and a
    /// renumbered subset's /W lists them densely from 1, every one a glyph
    /// of the embedded program: such codes are glyph ids, and reading one as
    /// a code point invents a character. A /CIDToGIDMap stream separates
    /// CIDs from glyph ids, so they may be numbered by Unicode; /W CIDs that
    /// skip numbers or run past the program's glyphs are no renumbered
    /// subset's; a non-embedded font has no glyphs to count. Those keep the
    /// CID-as-Unicode reading, a reported guess. Which scripts the codes
    /// fall in when read as code points plays no part.
    fn codes_are_glyph_ids(&self) -> bool {
        *self.cid_codes_are_glyph_ids.get_or_init(|| {
            if self.to_unicode.is_some()
                || self.cid_font_type.as_deref() != Some("CIDFontType2")
                || matches!(self.cid_to_gid_map, Some(CIDToGIDMap::Explicit(_)))
            {
                return false;
            }
            let (Some(data), Some(widths)) = (&self.embedded_font_data, &self.cid_widths) else {
                return false;
            };
            let Ok(face) = counted_face_parse(data, 0) else {
                return false;
            };
            cids_number_glyphs_densely_from_one(
                widths.keys().copied().filter(|&cid| cid != 0),
                face.number_of_glyphs(),
            )
        })
    }

    /// The character a glyph of a Windows core TrueType face names, for a
    /// TrueType CIDFont under `/Identity-H` or `/Identity-V` with no
    /// /ToUnicode, no font program and no /CIDToGIDMap stream, whose
    /// /BaseFont is Arial, Times New Roman or Courier New. Its codes are
    /// glyph indices of the face the reader is told to use (ISO 32000-1:2008
    /// §9.7.4.2), and those faces number their first 258 glyphs in the
    /// standard Macintosh order, whose names say the characters (Annex D).
    /// §9.10.2 gives such codes no mapping of its own; viewers read them
    /// this way, and read as code points they spell a shifted alphabet.
    fn core_face_glyph_text(&self, char_code: u32) -> Option<String> {
        if self.subtype != "Type0"
            || !(matches!(self.encoding, Encoding::Identity)
                || matches!(&self.encoding, Encoding::Standard(n) if n == "Identity-H" || n == "Identity-V"))
            || self.to_unicode.is_some()
            || self.cid_font_type.as_deref() != Some("CIDFontType2")
            || self.embedded_font_data.is_some()
            || matches!(self.cid_to_gid_map, Some(CIDToGIDMap::Explicit(_)))
            || !names_a_core_truetype_face(&self.base_font)
        {
            return None;
        }
        let name = crate::fonts::mac_glyph_order::MAC_STANDARD_GLYPH_ORDER
            .get(usize::try_from(char_code).ok()?)?;
        // `.notdef`, `.null` and `nonmarkingreturn` draw no character.
        if name.starts_with('.') || *name == "nonmarkingreturn" {
            return None;
        }
        glyph_name_to_unicode_string(name)
    }

    /// Whether this composite font's /ToUnicode shows that `cmap`, the
    /// `cmap` of another subset of its family, numbers this font's glyphs.
    ///
    /// A subset is a font of its own with its own glyph numbering (ISO
    /// 32000-1:2008 §9.6.4), so another subset's `cmap` describes this one's
    /// glyphs only when both kept the numbering of the face they were cut
    /// from. The /ToUnicode (§9.10.2) is the evidence: each single-character
    /// entry whose glyph `cmap` maps must land on the very character the
    /// /ToUnicode gives it, and at least two must — one agreeing glyph may
    /// agree by chance. A single entry landing elsewhere refutes it.
    pub(crate) fn tounicode_confirms_glyph_numbering(&self, cmap: &TrueTypeCMap) -> bool {
        /// The fewest agreeing entries that show the numbering is shared.
        const CONFIRMING_ENTRIES: usize = 2;
        let Some(to_unicode) = self.to_unicode.as_ref().and_then(|c| c.get()) else {
            return false;
        };
        let mut agreeing = 0;
        for (code, ch) in to_unicode.single_char_mappings() {
            let Ok(cid) = u16::try_from(code) else {
                continue;
            };
            let gid = self.cid_to_gid_map.as_ref().map_or(cid, |m| m.get_gid(cid));
            match cmap.get_unicode(gid) {
                Some(c) if c == ch => agreeing += 1,
                Some(_) => return false,
                None => {},
            }
        }
        agreeing >= CONFIRMING_ENTRIES
    }

    /// Whether the embedded TrueType program carries a `cmap` table of its
    /// own: a cmap another font lent this one is not the program's.
    pub(crate) fn embedded_program_has_cmap(&self) -> bool {
        self.embedded_font_data
            .as_ref()
            .is_some_and(|p| truetype_table(p.as_slice(), b"cmap").is_some())
    }

    /// The glyph slots of the embedded TrueType program, when it has one
    /// whose `maxp`, `head` and `loca` tables read.
    pub(crate) fn embedded_glyph_slots(&self) -> Option<GlyphSlots> {
        truetype_glyph_slots(self.embedded_font_data.as_ref()?.as_slice())
    }

    /// Whether the embedded program names any of its glyphs a character
    /// (§9.10.2 reads a glyph's name as its text): such a program is read
    /// through its own names, never through another font's `cmap`.
    pub(crate) fn embedded_program_names_a_character(&self) -> bool {
        // Fills the names, read once, when the program has any.
        let _ = self.embedded_glyph_name(0);
        self.embedded_glyph_names
            .get()
            .and_then(|names| names.as_ref())
            .is_some_and(|names| {
                names
                    .iter()
                    .flatten()
                    .any(|name| super::character_mapper::glyph_name_to_unicode(name).is_some())
            })
    }

    /// Convert a character code to Unicode string.
    ///
    /// Returns the faithful Unicode mapping per PDF Spec §9.10.2. Ligature
    /// characters (U+FB00–FB06) are preserved here; expansion into component
    /// letters is done by the text pipeline via `LigatureDecisionMaker`, which
    /// inspects surrounding context (neighboring chars, word boundaries) to
    /// decide whether to split — keeping font_dict a pure encoding layer.
    pub fn char_to_unicode(&self, char_code: u32) -> Option<String> {
        #[cfg(test)]
        OWNED_DECODES.with(|c| c.set(c.get() + 1));
        crate::work::add(crate::work::Work::GlyphTextStrings, 1);
        self.char_to_unicode_str(char_code).map(|s| s.into_owned())
    }

    /// [`Self::char_to_unicode`], borrowing the decoded text from the font
    /// where it can: the decode of a code below 65,536 is kept, and read
    /// back without a lock, a hash or an allocation.
    pub(crate) fn char_to_unicode_str(&self, char_code: u32) -> Option<std::borrow::Cow<'_, str>> {
        if let Some(entry) = self.glyph_tables.unicode.entry(char_code) {
            let (text, flags) = match entry.get() {
                Some(decoded) => decoded,
                None => {
                    // Decoded outside the cell, so a decode that asks for the
                    // same code again cannot wait on itself; a decode raced by
                    // another thread gives the same value.
                    let (text, flags) = self.decode_char_fresh(char_code);
                    if !is_short(text.as_deref()) {
                        if flags != 0 {
                            record_decode_report(self, flags);
                        }
                        return text.map(std::borrow::Cow::Owned);
                    }
                    let _ = entry.set((text.map(String::into_boxed_str), flags));
                    entry.get().expect("set above")
                },
            };
            if *flags != 0 {
                record_decode_report(self, *flags);
            }
            return text.as_deref().map(std::borrow::Cow::Borrowed);
        }
        let (result, flags) = self.char_to_unicode_unreported(char_code);
        if flags != 0 {
            record_decode_report(self, flags);
        }
        result.map(std::borrow::Cow::Owned)
    }

    /// [`Self::char_to_unicode`] and what its decode found to report
    /// ([`DECODE_GUESSED`], [`DECODE_UNMAPPED`]), without reporting it.
    fn char_to_unicode_unreported(&self, char_code: u32) -> (Option<String>, u8) {
        if let Some(entry) = self.glyph_tables.unicode.entry(char_code) {
            if let Some((text, flags)) = entry.get() {
                return (text.as_deref().map(str::to_owned), *flags);
            }
            let (text, flags) = self.decode_char_fresh(char_code);
            if is_short(text.as_deref()) {
                let _ = entry.set((text.clone().map(String::into_boxed_str), flags));
            }
            return (text, flags);
        }
        // Codes past the table: the font's overflow memo. Read and write are
        // separate lock scopes so the decode in between never holds the lock.
        if let Ok(memo) = self.glyph_tables.unicode_overflow.lock() {
            if let Some((cached, flags)) = memo.get(&char_code) {
                return (cached.as_deref().map(str::to_owned), *flags);
            }
        }
        let (result, flags) = self.decode_char_fresh(char_code);
        if let Ok(mut memo) = self.glyph_tables.unicode_overflow.lock() {
            // Bounded: past the limit a code is decoded again each time,
            // which gives the same text.
            if memo.len() < TYPE0_UNICODE_MEMO_MAX && is_short(result.as_deref()) {
                memo.insert(char_code, (result.as_deref().map(Box::from), flags));
            }
        }
        (result, flags)
    }

    /// One code's decode, with the report flags it raised and none of them
    /// recorded.
    fn decode_char_fresh(&self, char_code: u32) -> (Option<String>, u8) {
        let outer = DECODE_FLAGS.with(|g| g.replace(0));
        let result = self
            .char_to_unicode_uncached(char_code)
            .map(|s| normalize_cjk_radical_forms(&s))
            .map(|s| self.text_without_c1_controls(char_code, s));
        let flags = DECODE_FLAGS.with(|g| g.replace(outer));
        (result, flags)
    }

    /// `text` with no C1 control (U+0080 to U+009F) in it. One that means
    /// nothing in this font ([`Self::meaning_of_c1`]) is U+FFFD.
    fn text_without_c1_controls(&self, code: u32, text: String) -> String {
        let is_c1 = |c: char| ('\u{80}'..='\u{9F}').contains(&c);
        if !text.contains(is_c1) {
            return text;
        }
        let mut unmapped = false;
        let text = text
            .chars()
            .map(|c| {
                if !is_c1(c) {
                    return c;
                }
                self.meaning_of_c1(code, c).unwrap_or_else(|| {
                    unmapped = true;
                    '\u{FFFD}'
                })
            })
            .collect();
        if unmapped {
            self.note_unmapped_code();
        }
        text
    }

    /// The character a C1 control in this font's mapping stands for: that of
    /// WinAnsiEncoding's code ([`super::unicode_decode::win_ansi_for_c1`]).
    /// The codes of a font of symbols are of its own encoding (§9.6.6.1), and
    /// say nothing where that is not known. The Wingdings fonts and Webdings
    /// show characters of their own here
    /// ([`super::symbol_font_codes::wingdings_character`]).
    ///
    /// A font of symbols is known by a whole part of its name, so a subset
    /// renamed `FF10_0_Symbol_00` is one and `Geosymbol` is not.
    ///
    /// Nor does a code `/Differences` names a picture at: the name replaces the
    /// encoding's character there (§9.6.6.1, Table 114), and is none itself. A
    /// name with a figure in it (`g146`) is a number given to the glyph, and
    /// leaves the code as good a guess as any. A `/ToUnicode` entry for the
    /// code comes before its name (§9.10.2).
    ///
    /// A code WinAnsiEncoding leaves unused shows a bullet (Annex D.2, note 3)
    /// only where it is unused: not where `/Differences` puts a glyph on it.
    fn meaning_of_c1(&self, code: u32, c: char) -> Option<char> {
        let unread_name = u8::try_from(code)
            .ok()
            .and_then(|code| self.diff_glyph_names.get(&code))
            .filter(|name| *name != ".notdef" && glyph_name_to_unicode_string(name).is_none());
        let has_entry = || {
            let cmap = self.to_unicode.as_ref().and_then(|c| c.get());
            cmap.is_some_and(|cmap| cmap.get(&code).is_some())
        };
        let is_a_picture =
            unread_name.is_some_and(|name| !name.bytes().any(|b| b.is_ascii_digit()));
        if is_a_picture && !has_entry() {
            return None;
        }
        if let Some(shown) = self.wingdings_character(c) {
            return Some(shown);
        }
        let unused = u8::try_from(u32::from(c)).is_ok_and(is_unused_in_win_ansi);
        (!self.is_symbol_or_zapf_dingbats() && !(unused && unread_name.is_some()))
            .then(|| super::unicode_decode::win_ansi_for_c1(c))
    }

    /// What this font shows for a C1 control, if it is one of the Wingdings
    /// fonts or Webdings.
    fn wingdings_character(&self, c: char) -> Option<char> {
        let name = super::unicode_decode::strip_subset_tag(&self.base_font);
        super::symbol_font_codes::wingdings_character(name, c)
    }

    /// Whether a whole part of the font's name is that of Symbol or
    /// ZapfDingbats.
    fn is_symbol_or_zapf_dingbats(&self) -> bool {
        let name = super::unicode_decode::strip_subset_tag(&self.base_font);
        let is_symbol = |part: &str| {
            part.eq_ignore_ascii_case("Symbol") || part.eq_ignore_ascii_case("SymbolMT")
        };
        name.split([',', '-', ' ', '_']).any(is_symbol)
            || Self::base_font_name_is_zapf_dingbats(name)
    }

    /// The text of a code this font maps to no character
    /// ([`super::unicode_decode::unmapped_code_text`]).
    pub(crate) fn text_of_unmapped_code(&self, code: u32) -> String {
        match char::from_u32(code).filter(|c| ('\u{80}'..='\u{9F}').contains(c)) {
            Some(c) => self
                .meaning_of_c1(code, c)
                .unwrap_or('\u{FFFD}')
                .to_string(),
            None if u8::try_from(code).is_ok_and(|code| self.shows_bullet_for_unused(code)) => {
                "\u{2022}".to_string()
            },
            None => super::unicode_decode::unmapped_code_text(code),
        }
    }

    /// Mark the decode in progress as a CID read as a Unicode code point:
    /// the guess §9.10.2 leaves when no method applies. The font keeps the
    /// fact (`cid_unicode_guessed`); the extraction showing the code
    /// reports it.
    fn note_cid_unicode_guess(&self) {
        let _ = self.cid_unicode_guessed.set(());
        DECODE_FLAGS.with(|g| g.set(g.get() | DECODE_GUESSED));
    }

    /// Mark the decode in progress as finding no Unicode value for its code
    /// (§9.10.2: no method applies), so it gives U+FFFD; the extraction
    /// showing the code reports it.
    fn note_unmapped_code(&self) {
        DECODE_FLAGS.with(|g| g.set(g.get() | DECODE_UNMAPPED));
    }

    /// Count the decode in progress, of a simple font's code, as one read by
    /// guess, for the page's mapping only.
    fn note_simple_code(&self, flag: u8) {
        DECODE_FLAGS.with(|g| g.set(g.get() | flag));
    }

    /// The diagnostics loading this font raises into a document. A font
    /// served from the process-wide cache skips `from_dict`, so the loader
    /// replays these into each document that uses the font.
    pub(crate) fn load_diagnostics(&self) -> Vec<crate::extractors::warnings::Warning> {
        let mut out = Vec::new();
        if self.subtype == "Type0" && self.to_unicode.is_none() {
            out.push(missing_tounicode_warning(&self.base_font));
        }
        out.extend(self.load_warnings.iter().cloned());
        out
    }

    /// Uncached decode cascade behind [`Self::char_to_unicode`].
    fn char_to_unicode_uncached(&self, char_code: u32) -> Option<String> {
        // char_code is now u32 to support 4-byte character codes (0x00000000-0xFFFFFFFF)
        // This is backward compatible - u16 values are automatically promoted to u32

        // ==================================================================================
        // PRIORITY 1: ToUnicode CMap (PDF Spec Section 9.10.2, Method 1)
        // ==================================================================================
        //
        // Per §9.10.2: if a ToUnicode CMap is PRESENT it is the authoritative source.
        // For composite (Type0) fonts a present-but-incomplete ToUnicode means the
        // unmapped codes genuinely have no Unicode equivalent. Falling through to the
        // predefined-CMap path (Priority 3 §9.10.2) for Type0 would guess wrong CJK
        // characters and score near zero versus ground truth. Therefore:
        //
        //   • ToUnicode hit → return the mapped string (or U+FFFD if it maps to FFFD
        //     or a bare C0 control character).
        //   • ToUnicode miss AND font is Type0 → return U+FFFD, do NOT fall through.
        //   • ToUnicode miss AND font is NOT Type0 → fall through to lower priorities
        //     (simple fonts with standard encoding still benefit from further lookup).
        //
        // Fix A (§9.10.2 Priority-3 guard): implemented in the CMap-miss branch below.
        // Fix B (control-character filter): applied on CMap hits.
        if let Some(lazy_cmap) = &self.to_unicode {
            if let Some(cmap) = lazy_cmap.get() {
                let raw_unicode = cmap.get(&char_code);
                let had_hit = raw_unicode.is_some();

                // For Identity-encoded fonts, a U+FFFD (notdefrange) or a BMP
                // noncharacter (U+FFFE / U+FFFF) result is NOT a definitive
                // mapping — some producers stuff these into ToUnicode as a
                // "no glyph" placeholder (arial_unicode_ab_cidfont maps every
                // CID to U+FFFF). The CID→GID→embedded-cmap / CID-as-Unicode
                // fallback below recovers the real character, so treat them as a
                // CMap miss. Noncharacters are permanently reserved and never
                // valid text, so this can only ever improve Identity-font output.
                let effective_hit = raw_unicode.filter(|u| {
                    let is_placeholder = !u.is_empty()
                        && u.chars()
                            .all(|c| matches!(c, '\u{FFFD}' | '\u{FFFE}' | '\u{FFFF}'));
                    !(is_placeholder && matches!(self.encoding, Encoding::Identity))
                });

                if let Some(unicode) = effective_hit {
                    // Fix B: filter bare C0 control characters (U+0000–U+001F except
                    // tab/LF/CR which are legitimate whitespace in extracted text).
                    // These are never valid visible text and typically indicate a
                    // broken ToUnicode entry. Return U+FFFD and do NOT fall through
                    // even for simple fonts — the CMap explicitly mapped this code.
                    let is_c0_control = unicode
                        .chars()
                        .all(|c| matches!(c as u32, 0x00..=0x08 | 0x0B..=0x0C | 0x0E..=0x1F))
                        && !unicode.is_empty();

                    // §9.10.2: a code the CMap gives no character (U+FFFD, a
                    // control) still names its glyph through the encoding.
                    // When that glyph is the space, the character is the space:
                    // a producer that maps its word space to U+0000 drew a word
                    // space, and reading it as U+FFFD glues the words either side.
                    // Gated by the glyph name, so an unmapped letter stays
                    // U+FFFD.
                    // A symbolic font's codes select glyphs by its built-in
                    // encoding, which only `/Differences` name; there the
                    // standard encodings say nothing of the glyph.
                    let names_space = || {
                        self.subtype != "Type0"
                            && self.subtype != "Type3"
                            && u8::try_from(char_code).is_ok_and(|c| {
                                !self.is_symbolic() || self.diff_glyph_names.contains_key(&c)
                            })
                            && u8::try_from(char_code)
                                .ok()
                                .and_then(|c| self.truetype_glyph_name(c))
                                .is_some_and(|n| n == "space")
                    };
                    // It names a word break, not yet a space: whether the
                    // space shows depends on where the next glyph is set (a
                    // producer draws one and sets the next run back over it,
                    // a break opportunity inside a URL). U+200B carries the
                    // break to the span pass, which decides by that geometry.
                    if (unicode.as_ref() == "\u{FFFD}" || is_c0_control) && names_space() {
                        return Some("\u{200B}".to_string());
                    }
                    if unicode.as_ref() == "\u{FFFD}" || is_c0_control {
                        if let Some(letters) = self.ligature_letters_for_cid(self.cid_of(char_code))
                        {
                            return Some(letters);
                        }
                    }
                    if unicode.as_ref() == "\u{FFFD}" {
                        log::debug!(
                            "ToUnicode CMap has U+FFFD for code 0x{:02X} in font '{}' - returning U+FFFD",
                            char_code, self.base_font
                        );
                        return Some("\u{FFFD}".to_string());
                    } else if is_c0_control {
                        log::debug!(
                            "ToUnicode CMap maps code 0x{:04X} to C0 control char(s) in font '{}' - returning U+FFFD",
                            char_code, self.base_font
                        );
                        return Some("\u{FFFD}".to_string());
                    } else {
                        // Interception A (Item 1): glyph-name-gated punctuation
                        // recovery. When a present ToUnicode CMap resolves a code to
                        // a non-sensible symbol (e.g. U+00AC `¬`) but the font's
                        // authoritative glyph name for that code is punctuation
                        // (`period`/`comma`/`hyphen`/`minus` via /Differences or the
                        // embedded post/charset table), prefer the §9.10.2(a)+(b) AGL
                        // result. Gated so a correctly-mapped period (whose hit is
                        // already `.`) never enters here.
                        if is_non_sensible_symbol(&unicode) {
                            if let Some(glyph_name) = self.glyph_name_for_code(char_code) {
                                if let Some(punct) = punctuation_unicode_for_glyph_name(glyph_name)
                                {
                                    log::debug!(
                                        "Interception A: code 0x{:04X} ToUnicode '{}' is a non-sensible symbol; glyph name '{}' → '{}' (font '{}')",
                                        char_code, unicode, glyph_name, punct, self.base_font
                                    );
                                    return Some(punct.to_string());
                                }
                            }
                        }
                        // A private-use code point the CMap gives a glyph whose
                        // name is a character's (a TeX extension font maps its
                        // `bracelefttp` to Adobe's U+F8F1, which Unicode has
                        // encoded as U+23A7) is read as that character: the
                        // code point shows as an empty box, the name says what
                        // is drawn. A glyph named for no character keeps the
                        // code point (an icon font's own).
                        if let Some(named) =
                            self.named_character_for_private_use(char_code, &unicode)
                        {
                            return Some(named.to_string());
                        }
                        return Some(unicode.into_owned());
                    }
                } else {
                    if had_hit {
                        log::debug!(
                            "Identity font '{}': notdefrange U+FFFD treated as miss for code 0x{:04X} — falling through to CID-as-Unicode",
                            self.base_font, char_code
                        );
                    } else {
                        log::debug!(
                            "ToUnicode CMap MISS: font='{}' subtype='{}' code=0x{:04X} (cmap has {} entries)",
                            self.base_font, self.subtype, char_code, cmap.len()
                        );
                    }

                    // §9.10.2 lists its methods "in the priority given", so
                    // a code the ToUnicode CMap leaves out goes on to the
                    // next: for a composite font whose CMap maps codes to the
                    // CIDs of a registered collection, that collection's
                    // `Adobe-<Ordering>-UCS2` table; then the embedded
                    // program's own name for the glyph, as pdf.js reads a
                    // ToUnicode CMap over the program's mapping. Nothing
                    // further is tried — a guess would read as plausible but
                    // wrong text — so a code with neither is U+FFFD.
                    // Identity-encoded fonts keep their own fallback below
                    // (CID == Unicode for some producers).
                    if self.subtype == "Type0" && !matches!(self.encoding, Encoding::Identity) {
                        let text = self
                            .collection_text(char_code)
                            .or_else(|| self.embedded_name_text_for_cid(self.cid_of(char_code)))
                            .or_else(|| self.ligature_letters_for_cid(self.cid_of(char_code)));
                        log::debug!(
                            "Type0 font '{}': code 0x{:04X} not in its ToUnicode; collection gives {:?}",
                            self.base_font, char_code, text
                        );
                        return Some(text.unwrap_or_else(|| {
                            self.note_unmapped_code();
                            "\u{FFFD}".to_string()
                        }));
                    }
                }
            } else {
                log::warn!(
                    "Failed to parse lazy CMap for font '{}' - will fall back to Priority 2",
                    self.base_font
                );
            }
        } else if self.subtype == "Type0" {
            log::debug!(
                "Type0 font '{}' missing ToUnicode CMap - will fall back to Priority 2",
                self.base_font
            );
        }

        // ==================================================================================
        // PRIORITY 2: Predefined CMaps (PDF Spec Section 9.7.5.2)
        // ==================================================================================
        // Phase 3.1: Identity-H/Identity-V Predefined CMap Support
        //
        // For CID-keyed fonts (Type0 subtype), predefined CMaps provide character mapping
        // when no ToUnicode CMap is present. This is critical for CJK PDFs using standard
        // Adobe CID collections (Adobe-Identity, Adobe-GB1, Adobe-Japan1, etc.)
        //
        // Identity-H/Identity-V: The simplest predefined CMap
        // - Maps 2-byte CID directly to 2-byte Unicode code point: CID == Unicode
        // - Used with ANY font when encoding is "Identity-H" or "Identity-V"
        // - Per PDF Spec ISO 32000-1:2008 Section 9.7.5.2
        //
        // Examples:
        // - CID 0x4E00 → U+4E00 (CJK UNIFIED IDEOGRAPH "一" in Chinese/Japanese)
        // - CID 0x0041 → U+0041 (Latin Capital Letter A)
        //
        // NOTE: Identity-H/V is actually handled by checking the encoding field.
        // It is checked here for Type0 fonts to ensure it happens before other fallbacks.
        if let Some(text) = self.core_face_glyph_text(char_code) {
            return Some(text);
        }
        if self.subtype == "Type0" {
            if let Encoding::Standard(ref encoding_name) = self.encoding {
                if encoding_name == "Identity-H"
                    || encoding_name == "Identity-V"
                    || encoding_name.contains("UCS2")
                    || encoding_name.contains("UTF16")
                {
                    // For Identity-H/V: CID value IS the Unicode code point (2-byte)
                    // Valid Unicode range for 2-byte CID: 0x0000 to 0xFFFF
                    // (Standard Unicode BMP - Basic Multilingual Plane)
                    // Since char_code is u16, it's always in range [0x0000, 0xFFFF]
                    //
                    // IMPORTANT: Per PDF Spec 9.10.2, Type0 fonts require either:
                    // 1. A ToUnicode CMap, OR
                    // 2. A predefined CMap (which requires CIDSystemInfo)
                    //
                    // If neither exists, we should NOT treat Identity-H/V as valid for Type0.
                    // This prevents "identity" treatment when there's no proper CIDSystemInfo.
                    if self.cid_system_info.is_some() {
                        // For Adobe-Identity ordering, CIDs are glyph indices (GIDs),
                        // NOT Unicode code points. Try the embedded TrueType cmap first.
                        let is_identity_ordering = self
                            .cid_system_info
                            .as_ref()
                            .map(|info| info.ordering == "Identity")
                            .unwrap_or(false);

                        if is_identity_ordering {
                            // Try TrueType cmap: CID → GID → Unicode
                            if let Some(tt_cmap) = self.truetype_cmap() {
                                // A code above 0xFFFF is invalid here: CID 0.
                                let cid = u16::try_from(char_code).unwrap_or(0);
                                let gid = if let Some(ref cid_to_gid) = self.cid_to_gid_map {
                                    cid_to_gid.get_gid(cid)
                                } else {
                                    cid
                                };
                                if let Some(unicode_char) = tt_cmap.get_unicode(gid) {
                                    return Some(unicode_char.to_string());
                                }
                            }
                        }

                        // For UCS2/UTF16 encodings, char codes ARE Unicode values directly.
                        // For Identity-H/V with non-Identity ordering (e.g., Adobe-GB1),
                        // char codes are CIDs that need CID-to-Unicode lookup.
                        let is_ucs2_or_utf16 =
                            encoding_name.contains("UCS2") || encoding_name.contains("UTF16");
                        let is_non_identity_ordering = self
                            .cid_system_info
                            .as_ref()
                            .map(|info| info.ordering != "Identity")
                            .unwrap_or(false);

                        if !is_ucs2_or_utf16 && is_non_identity_ordering {
                            // Identity-H/V with CJK collection: CIDs are NOT Unicode!
                            if let Some(text) = u16::try_from(char_code)
                                .ok()
                                .and_then(|cid| predefined_cid_text(&self.cid_system_info, cid))
                            {
                                return Some(text);
                            }
                            // CID lookup failed — fall through to Priority 2b and beyond
                        } else {
                            // UCS2/UTF16 or Adobe-Identity: char code == Unicode,
                            // a four-byte UTF-16 code being a surrogate pair.
                            if let Some(unicode_char) = utf16_code_to_char(char_code) {
                                if cid_is_emittable_as_unicode(unicode_char) {
                                    if self.codes_are_glyph_ids() {
                                        self.note_cid_unicode_guess();
                                        return Some(REPLACEMENT_CHARACTER.to_string());
                                    }
                                    return Some(unicode_char.to_string());
                                }
                            }
                        }
                    } else {
                        // No CIDSystemInfo — use CID-as-Unicode as last resort.
                        // Many PDF generators assign CID values equal to Unicode code points
                        // even without proper CIDSystemInfo. MuPDF uses this fallback.
                        if let Some(unicode_char) = char::from_u32(char_code) {
                            if cid_is_emittable_as_unicode(unicode_char) {
                                if self.codes_are_glyph_ids() {
                                    self.note_cid_unicode_guess();
                                    return Some(REPLACEMENT_CHARACTER.to_string());
                                }
                                log::debug!(
                                    "Identity-H/V CID-as-Unicode fallback (no CIDSystemInfo): font='{}' CID=0x{:04X} → '{}' (U+{:04X})",
                                    self.base_font,
                                    char_code,
                                    unicode_char,
                                    unicode_char as u32
                                );
                                return Some(unicode_char.to_string());
                            }
                        }
                        log::debug!(
                            "Type0 font '{}' with {} encoding: CID 0x{:04X} is not a valid Unicode code point",
                            self.base_font,
                            encoding_name,
                            char_code
                        );
                    }
                }
            }
        }

        // ==================================================================================
        // PRIORITY 2-CMAP: a predefined CMap of Table 118 (§9.10.2 (b))
        // ==================================================================================
        // Map the code to a CID through the font's CMap, then the CID to
        // Unicode through `Adobe-<Ordering>-UCS2` for the collection the CMap
        // is written for. The legacy decoders below remain for a code the
        // CMap does not map: a vendor row the Adobe CMap leaves out.
        if let Some(text) = self.predefined_cmap_text(char_code) {
            return Some(text);
        }

        // ==================================================================================
        // PRIORITY 2a: Shift-JIS (RKSJ) direct decoding
        // ==================================================================================
        // For fonts using 90ms-RKSJ-H/V encoding, the char_code is a Shift-JIS value
        // (after byte grouping in decode_text_to_unicode). Convert directly to Unicode.
        if self.subtype == "Type0" {
            if let Encoding::Standard(ref enc) = self.encoding {
                if enc.contains("RKSJ") {
                    if let Some(unicode_char) =
                        u16::try_from(char_code).ok().and_then(shift_jis_to_unicode)
                    {
                        return Some(unicode_char.to_string());
                    }
                }
            }
        }

        // ==================================================================================
        // PRIORITY 2b: Unicode-based Predefined CMaps (Phase 3.2)
        // ==================================================================================
        // For Type0 fonts without a ToUnicode CMap: follow PDF §9.10.2 priority order.
        //
        // The spec defines two distinct encoding CMap kinds:
        //
        //   (a) Byte-encoding CMaps (GBpc-EUC-H, GB-EUC-H, B5pc-H, EUC-H, KSC-EUC-H,
        //       etc.): the value in the content stream is a raw multi-byte code in a
        //       legacy encoding (GBK, EUC-CN, Big5, EUC-JP, EUC-KR). §9.10.2 says to
        //       map char code → CID first, but those encoding CMap tables are not
        //       embedded here. Decoding the raw bytes directly with encoding_rs is
        //       equivalent (same Unicode output) and is permitted by the spec's fallback
        //       clause: "there is no way to determine … a conforming reader may choose a
        //       character code of their choosing."
        //
        //   (b) Identity CMaps and CMaps whose codes are CIDs: use the
        //       collection's Adobe-<Ordering>-UCS2 CID → Unicode table (§9.10.2).
        //
        // `decode_cjk_raw_charcode` returns None for non-byte-encoding CMaps, so
        // trying it first is safe: it is a no-op for Identity/UCS2 fonts.
        if self.subtype == "Type0" {
            let enc_name = match &self.encoding {
                Encoding::Standard(name) => name.clone(),
                Encoding::Identity => "Identity-H".to_string(),
                Encoding::Custom(_) => String::new(),
            };

            // Step (a): try direct byte decode for legacy CJK byte-encoding CMaps.
            // This is the correct primary path for GBpc-EUC-H, GB-EUC-H, B5pc-H,
            // EUC-H, KSC-EUC-H, etc. Returns None for Identity/UCS2 CMaps, in
            // which case we fall through to the CID lookup below.
            if let Some(result) =
                decode_cjk_raw_charcode(char_code, &enc_name, &self.cid_system_info)
            {
                return Some(result);
            }

            // Step (b): CID → Unicode through the collection's
            // `Adobe-<Ordering>-UCS2` table, where the code in the stream is the
            // CID. A Unicode-keyed CMap (`UniGB-UCS2-H`, `UniJIS-UTF16-V`, …)
            // carries Unicode values, not CIDs, and is not looked up here.
            let unicode_keyed = ["UCS2", "UTF16", "UTF32", "UTF8"]
                .iter()
                .any(|form| enc_name.contains(form));
            // CID 0 is the notdef glyph (§9.7.6.3), which is no text.
            let cid = self.cid_of(char_code);
            if !unicode_keyed && cid != 0 {
                if let Some(text) = predefined_cid_text(&self.cid_system_info, cid) {
                    return Some(text);
                }
            }
        }

        // ==================================================================================
        // PRIORITY 2: Predefined Encodings (PDF Spec Section 9.10.2, Method 2)
        // ==================================================================================
        // For symbolic fonts (Flags bit 3 set), the PDF spec requires us to IGNORE any
        // /Encoding entry and use the font's built-in encoding directly.
        //
        // PDF Spec ISO 32000-1:2008, Section 9.6.6.1:
        // "For symbolic fonts, the Encoding entry is ignored; characters are mapped directly
        // using their character codes to glyphs in the font."
        //
        // Common symbolic fonts: Symbol (Greek/math), ZapfDingbats (decorative)
        // The font's own `/Encoding` outranks any predefined table.
        //
        // §9.6.6.1 makes a `/Differences` array explicit evidence about what
        // this font's codes mean; a predefined table is a guess about a
        // *different* font's character set. `/BaseFont /Geosymbol` with
        // `/Differences [97 /square /triangle]` extracted `αβαβαβα` — Adobe
        // Symbol's Greek — while the same file renamed `/Geoxxxxol` extracted
        // `□△□△□△□` through its own `/Differences`. Ten bytes of a name
        // discarded a working path.
        //
        // The comment below paraphrases `pdf.md:18391` — "the font descriptor's
        // Symbolic flag is set (in which case the Encoding entry is ignored)".
        // That sentence is in **§9.6.6.4, Encodings for TrueType Fonts**; it
        // governs glyph selection through the font's own `cmap`, and the two
        // bullets after it are about the (3,0) and (1,0) subtables. It does not
        // license substituting another font's character set, and it does not
        // reach Type 3 at all — §9.6.6.3 says the opposite one sub-clause
        // earlier, making `/Encoding` required and complete there.
        // A font that says it knows no Unicode for its codes (see
        // `codes_have_no_unicode`): §9.10.2 ends with no mapping, and the
        // byte is not a character. U+FFFD, which the extractor drops and the
        // Tf handler reports once per font.
        if self.codes_have_no_unicode() {
            return Some("\u{FFFD}".to_string());
        }

        // A symbolic TrueType program with no `/Encoding` selects its glyphs
        // through its own `cmap` (§9.6.6.4); with no `/ToUnicode`, the glyph's
        // name in the program is what says which character it draws
        // (§9.10.2). A subset whose codes are glyph indices in its own glyph
        // order read through a base encoding came out shifted by that order's
        // offset (`7$.9,0` for `TAKVIM`).
        if let Some(text) = self.symbolic_truetype_glyph_name_text(char_code) {
            return Some(text);
        }

        let generic_symbol_code = self.symbol_code_named_by_a_generic_glyph(char_code);
        if self.is_symbolic()
            && (!self.differences_define_code(char_code) || generic_symbol_code.is_some())
        {
            // Symbol font: Maps character codes to Greek letters and mathematical symbols
            // Standard encoding defined in PDF spec Annex D.4
            if self.is_adobe_symbol() {
                if let Some(unicode_char) =
                    symbol_encoding_lookup(generic_symbol_code.unwrap_or(char_code as u8))
                {
                    log::debug!(
                        "Symbolic font '{}': code 0x{:02X} → '{}' (U+{:04X}) [using Symbol encoding]",
                        self.base_font,
                        char_code,
                        unicode_char,
                        unicode_char as u32
                    );
                    return Some(unicode_char.to_string());
                }
            }
            // ZapfDingbats font: Maps character codes to decorative symbols
            // Standard encoding defined in PDF spec Annex D.5
            else if self.base_font_is(&["ZapfDingbats"]) {
                if let Some(unicode_char) = zapf_dingbats_encoding_lookup(char_code as u8) {
                    log::debug!(
                        "Symbolic font '{}': code 0x{:02X} → '{}' (U+{:04X}) [using ZapfDingbats encoding]",
                        self.base_font,
                        char_code,
                        unicode_char,
                        unicode_char as u32
                    );
                    return Some(unicode_char.to_string());
                }
            }

            // For other symbolic fonts without specific encoding, fall through to /Encoding
            // (though spec says to ignore /Encoding, some PDFs may still work with it)
        }

        // ==================================================================================
        // PRIORITY 3: Font's /Encoding Entry (PDF Spec Section 9.10.2, Method 3)
        // ==================================================================================
        // For non-symbolic fonts, use the /Encoding entry which can be:
        // - A predefined encoding name (e.g., WinAnsiEncoding, MacRomanEncoding)
        // - A custom encoding dictionary with /BaseEncoding and /Differences array
        //
        // The /Differences array allows overriding specific character codes with custom
        // glyph names, which are then mapped to Unicode via the Adobe Glyph List (AGL).
        match &self.encoding {
            Encoding::Standard(name) => {
                // There is deliberately no `name == "Identity-H"` arm here.
                //
                // `parse_encoding` folds both `/Identity-H` and `/Identity-V`
                // into `Encoding::Identity` — from the encoding *name*
                // (`:2746`) and from a CMap stream whose `/CMapName` is one of
                // them (`:2774`) — so no PDF can reach this arm with an
                // Identity encoding. The arm that used to be here was
                // therefore unreachable in production, and it was a **second
                // copy** of the CID→Unicode fallback that the
                // `Encoding::Identity` arm below also implements.
                //
                // That is the defect's mechanism rather than one of its symptoms.
                // Every hardening measure landed in the live copy only — the
                // `char_code <= 0xFFFF` bound, the ToUnicode-usability gate,
                // the ordering check, the `post`-table fallback — while the
                // tests, which constructed `Encoding::Standard("Identity-H")`
                // directly, exercised the copy that never ran. Patching the
                // divergences one at a time had already failed four times.
                // The tests now build `Encoding::Identity`, the way the parser
                // does, and pass unchanged against the live path.

                // For TrueType subset fonts with no /Encoding, character codes are often
                // GIDs (glyph indices), not standard encoding values. Per PDF Spec 9.6.5.4,
                // when no /Encoding exists and the font has a (3,1) cmap, character codes
                // map through the cmap. Try TrueType cmap first for these fonts.
                if (self.subtype == "TrueType" || self.subtype == "Type1")
                    && name == "StandardEncoding"
                {
                    if let Some(tt_cmap) = self.truetype_cmap() {
                        let gid = tt_cmap
                            .code_to_gid(char_code as u16)
                            .unwrap_or(char_code as u16);
                        if let Some(unicode_char) = tt_cmap.get_unicode(gid) {
                            return Some(unicode_char.to_string());
                        }
                    }
                }

                // Predefined encodings: StandardEncoding, WinAnsiEncoding, MacRomanEncoding, etc.
                if let Some(unicode) = standard_encoding_lookup(name, char_code as u8) {
                    log::debug!(
                        "Standard encoding '{}': code 0x{:02X} → '{}'",
                        name,
                        char_code,
                        unicode
                    );
                    return Some(unicode);
                }
            },
            Encoding::Custom(map) => {
                // Custom encoding with /Differences array
                // Maps character code → glyph name → Unicode (via AGL)
                if let Some(&custom_char) = map.get(&(char_code as u8)) {
                    // The `/Differences` array named a glyph no Unicode value
                    // is known for, so the base encoding's character stood:
                    // a guess at the glyph's text (§9.10.2).
                    if self
                        .diff_glyph_names
                        .get(&(char_code as u8))
                        .is_some_and(|name| {
                            name != ".notdef"
                                && glyph_name_to_unicode(name).is_none()
                                && glyph_name_to_unicode_string(name).is_none()
                        })
                    {
                        self.note_simple_code(DECODE_COUNT_GUESSED | DECODE_NAME_UNKNOWN);
                    }
                    log::debug!(
                        "Custom encoding: code 0x{:02X} → '{}' (U+{:04X})",
                        char_code,
                        custom_char,
                        custom_char as u32
                    );

                    // Interception B (Item 1): glyph-name-gated punctuation
                    // override. If the base/program encoding resolved this code to a
                    // non-sensible symbol but the /Differences glyph name is
                    // punctuation, the name is authoritative (ISO 32000-1 §9.6.6.1) —
                    // return the AGL punctuation so a `/period`-named code always wins
                    // as `.` regardless of how the resolved char came out.
                    if is_non_sensible_symbol(&custom_char.to_string()) {
                        // Through `glyph_name_for_code`, the same accessor
                        // Interception A uses, rather than `diff_glyph_names`
                        // alone: the two interceptions ask the same question
                        // and had different answers to it. The accessor adds
                        // the embedded program's names — which A already
                        // trusts — and WinAnsi's duplicate code 0xAD, which is
                        // what carries Annex D note 5 to a font whose
                        // `/Differences` says nothing about it.
                        if let Some(glyph_name) = self.glyph_name_for_code(char_code) {
                            if let Some(punct) = punctuation_unicode_for_glyph_name(glyph_name) {
                                log::debug!(
                                    "Interception B: code 0x{:02X} resolved to non-sensible symbol '{}'; /Differences name '{}' → '{}' (font '{}')",
                                    char_code, custom_char, glyph_name, punct, self.base_font
                                );
                                return Some(punct.to_string());
                            }
                        }
                    }

                    // Handle ligatures (ff, fi, fl, ffi, ffl) by expanding to component characters
                    // This is NOT in the PDF spec but improves text extraction usability
                    if is_ligature_char(custom_char) {
                        if let Some(expanded) = expand_ligature_char(custom_char) {
                            return Some(expanded.to_string());
                        }
                    }

                    return Some(custom_char.to_string());
                }
                // Check multi_char_map for compound glyph names (e.g., f_f → "ff")
                if let Some(multi_str) = self.multi_char_map.get(&(char_code as u8)) {
                    return Some(multi_str.clone());
                }
                // A glyph-index name — `g3`, `glyph3`, `G3`, `index3` — is what
                // a TrueType subsetter writes when the glyph has no PostScript
                // name. It is not opaque: it names glyph N of the embedded
                // program, whose meaning is whatever the font's own `cmap`
                // maps to it (§9.6.6.4 resolves a simple TrueType font's codes
                // through that table when the name route fails). Left to the
                // fallbacks below, the code was read as the GID instead — code
                // 2 for `/g3` — so a subset font that encodes its word space
                // as `/Differences [2 /g3]` lost the space and fused the words
                // it separated: `SystemFeatures` on TAMReview.pdf.
                if let Some(name) = self.diff_glyph_names.get(&(char_code as u8)) {
                    // A code renamed `.notdef` has no character (§9.6.6.2,
                    // §9.10.2): no later fallback reads it as anything.
                    if name == ".notdef" {
                        return Some(String::new());
                    }
                    if let Some(gid) = glyph_index_from_name(name) {
                        if let Some(tt_cmap) = self.truetype_cmap() {
                            if let Some(unicode_char) = tt_cmap.get_unicode(gid) {
                                return Some(unicode_char.to_string());
                            }
                        }
                        // A CFF program has no cmap to ask, and the name says
                        // nothing about the character. What the glyph *does*
                        // still can: a glyph with no outline that advances the
                        // pen is a space by construction — it occupies width
                        // and marks nothing — and that is exactly the glyph a
                        // subsetter names `g3` when it re-encodes the word
                        // space at code 2. Dropping it fused the words on
                        // either side; every reference extractor keeps a
                        // separator there.
                        let program_gid = self
                            .cff_gid_map()
                            .and_then(|m| m.get(&(char_code as u8)).copied())
                            .unwrap_or(gid);
                        if self.embedded_glyph_is_blank(program_gid) == Some(true)
                            && self.get_glyph_width(char_code as u16) > 0.0
                        {
                            return Some(" ".to_string());
                        }
                    }
                }
            },
            Encoding::Identity => {
                // Identity encoding assumes char_code == Unicode, which holds
                // for a simple font and not for a Type0/CID font, whose codes
                // are CIDs selecting glyphs rather than characters.
                //
                // ISO 32000-1:2008 §9.10.2 (`docs/spec/pdf.md:19950`) is the
                // clause, and it is a priority list rather than a requirement:
                // "A conforming reader can use these methods, in the priority
                // given, to map a character code to a Unicode value", the first
                // being a /ToUnicode CMap. Only Tagged PDF is obliged — "Tagged
                // PDF documents, in particular, shall provide at least one of
                // these methods". So a composite font with a predefined
                // non-Identity CMap is extractable without /ToUnicode, and the
                // fallback below is a recovery, not a spec violation.

                if self.subtype == "Type0" {
                    // Type0 fonts: character codes are CID (glyph indices), NOT Unicode
                    // Per PDF Spec ISO 32000-1:2008 Section 9.7.4.2, when no ToUnicode CMap exists,
                    // conforming readers SHALL use the TrueType font's internal "cmap" table as fallback.
                    // This requires translating CID → GID via the CIDToGIDMap, then looking up Unicode.

                    // Translate CID → GID using the CIDToGIDMap. Both of the
                    // program's own tables — the cmap reverse lookup and the
                    // post glyph names — are keyed by GID, so it is computed
                    // once, ahead of both.
                    //
                    // A CID above 0xFFFF has no GID a u16 table can hold
                    // (Table 118 keys CIDToGIDMap by 2-byte CID), so the
                    // program's tables are skipped and the cascade continues
                    // below rather than being abandoned — an out-of-range CID
                    // has no *defined* GID, which is a reason to skip this
                    // method, not the ones after it.
                    let gid = (char_code <= 0xFFFF).then(|| match self.cid_to_gid_map {
                        Some(ref cid_to_gid) => cid_to_gid.get_gid(char_code as u16),
                        // No explicit mapping - assume Identity (CID == GID)
                        None => char_code as u16,
                    });
                    if gid.is_none() {
                        log::debug!(
                            "CID 0x{:X} in font '{}' is too large (> 0xFFFF) for CIDToGIDMap - skipping the embedded program's tables",
                            char_code,
                            self.base_font
                        );
                    }

                    if let (Some(gid), Some(tt_cmap)) = (gid, self.truetype_cmap()) {
                        if let Some(unicode_char) = tt_cmap.get_unicode(gid) {
                            log::debug!(
                                "TrueType cmap fallback SUCCESS: font='{}' CID=0x{:04X} (GID={}) → '{}' (U+{:04X})",
                                self.base_font,
                                char_code,
                                gid,
                                unicode_char,
                                unicode_char as u32
                            );
                            return Some(unicode_char.to_string());
                        } else {
                            log::debug!(
                                "TrueType cmap: GID {} not found in font '{}' (CID 0x{:04X} mapped via {})",
                                gid,
                                self.base_font,
                                char_code,
                                if self.cid_to_gid_map.is_some() {
                                    "explicit CIDToGIDMap"
                                } else {
                                    "Identity mapping"
                                }
                            );
                        }
                    }

                    // ==========================================================================
                    // PRIORITY 3c: embedded post/charset glyph name → AGL+synth
                    // ==========================================================================
                    // Per ISO 32000-1:2008 §9.10.2 fallback chain, consult the embedded font
                    // program's own glyph-name table when the TrueType `cmap` reverse lookup
                    // misses — or when there is no `cmap` to consult. Common on
                    // PowerPoint/Acrobat-exported Type0 Identity-H subset fonts that strip
                    // the Unicode `cmap` but keep `post` Format 2 names — bullets and
                    // `fi`/`fl` ligatures only recover via this path. Mirrors pdf.js /
                    // MuPDF / PDFBox 3.x behaviour. The earlier `gid_to_standard_glyph_name`
                    // (P5) only knows hardcoded ASCII-range GID → name; the post table is
                    // the font's own authoritative source.
                    //
                    // This used to sit inside the cmap branch above, so the cmap-stripped
                    // subset its comment describes never reached it.
                    if let Some(gid) = gid {
                        if let Some(glyph_name) = self.embedded_glyph_name(gid) {
                            if let Some(unicode) =
                                super::character_mapper::glyph_name_to_unicode(glyph_name)
                            {
                                log::debug!(
                                    "Priority 3c (embedded post glyph name): font='{}' CID=0x{:04X} (GID={}) → '{}' → '{}'",
                                    self.base_font,
                                    char_code,
                                    gid,
                                    glyph_name,
                                    unicode,
                                );
                                return Some(unicode);
                            } else {
                                log::debug!(
                                    "Priority 3c: font='{}' GID={} → name='{}' but AGL/synth lookup failed",
                                    self.base_font,
                                    gid,
                                    glyph_name,
                                );
                            }
                        }
                        if let Some(letters) = self.ligature_letters_for_cid(char_code as u16) {
                            return Some(letters);
                        }
                    }

                    // ==================================================================================
                    // PRIORITY 5: Adobe Glyph List Fallback (Phase 1.2)
                    // ==================================================================================
                    // When TrueType cmap fails (or is not available), try Adobe Glyph List fallback.
                    // This handles Type0 fonts with standard glyph names (e.g., Aptos, LMRoman)
                    // that don't have ToUnicode CMaps or embedded TrueType fonts.
                    //
                    // Process: CID → GID (via CIDToGIDMap) → Glyph Name → Unicode (via AGL)
                    //
                    // IMPORTANT: Only apply AGL fallback if a CIDToGIDMap is explicitly defined
                    // (even if it's Identity). This distinguishes between:
                    // - Type0 fonts with proper CIDToGIDMap (may have standard glyphs)
                    // - Malformed Type0 fonts without CIDToGIDMap (unlikely to work)
                    //
                    // Per PDF Spec ISO 32000-1:2008 Section 9.10.2:
                    // "If a ToUnicode CMap is not available, conforming readers may fall back
                    // to predefined encodings and glyph name lookup."

                    // A present-but-empty /ToUnicode (0 bfchar/bfrange) maps nothing, so it
                    // counts as absent — otherwise an Identity-ordered font with an empty CMap
                    // would suppress the fallbacks below and drop all its text.
                    let has_usable_tounicode = self
                        .to_unicode
                        .as_ref()
                        .and_then(|c| c.get())
                        .is_some_and(|cmap| !cmap.is_empty());
                    let is_identity_ordered = self
                        .cid_system_info
                        .as_ref()
                        .map(|info| info.ordering == "Identity")
                        .unwrap_or(false);

                    // The GID→AGL fallback below is a numeric *guess*: it reads the GID as a
                    // codepoint via the standard glyph-name table → AGL. It is meaningless for
                    // Identity-ordered subset fonts, whose GIDs are arbitrary — a remapped GID
                    // lands on an unrelated punctuation name (e.g. "Justin" → "J)'(i#") and would
                    // shadow the CID-as-Unicode mapping below — so it is skipped there. With a
                    // usable /ToUnicode present a code reaching here is genuinely unmapped, so the
                    // guess is suppressed entirely — prefer U+FFFD so the gap is detectable.
                    if !has_usable_tounicode && !is_identity_ordered {
                        if let Some(ref cid_to_gid) = self.cid_to_gid_map {
                            // CIDToGIDMap only works with u16 CIDs (2-byte codes)
                            if char_code > 0xFFFF {
                                log::debug!(
                                    "CID 0x{:X} in font '{}' is too large (> 0xFFFF) for CIDToGIDMap AGL fallback - skipping",
                                    char_code,
                                    self.base_font
                                );
                                // Fall through to continue fallback attempts
                            } else {
                                let gid = cid_to_gid.get_gid(char_code as u16);

                                if let Some(glyph_name) = Self::gid_to_standard_glyph_name(gid) {
                                    if let Some(&unicode_char) = ADOBE_GLYPH_LIST.get(glyph_name) {
                                        log::debug!(
                                            "Adobe Glyph List fallback SUCCESS: font='{}' CID=0x{:04X} (GID={}) → glyph '{}' → '{}' (U+{:04X})",
                                            self.base_font,
                                            char_code,
                                            gid,
                                            glyph_name,
                                            unicode_char,
                                            unicode_char as u32
                                        );
                                        return Some(unicode_char.to_string());
                                    }
                                }
                            }
                        }
                    }

                    // CID-as-Unicode fallback: many producers assign CID == Unicode codepoint.
                    // Used when there is no usable /ToUnicode, and — for Identity-ordered fonts —
                    // also for an uncovered CID 0x20 whose glyph is blank and advances: a space
                    // by construction, which producers routinely leave out of the /ToUnicode, and
                    // dropping it would wreck word boundaries. Under an Identity CMap CID 0x20 is
                    // glyph 0x20 of a subset, an arbitrary glyph, so one that draws ink is no
                    // space (§9.10.2: the /ToUnicode gives it no value). Any other uncovered CID
                    // in a font that *has* a /ToUnicode has no codepoint we can trust (e.g. a
                    // ligature subset slot), so it decodes to U+FFFD instead of a
                    // plausible-but-wrong, per-file-varying guess.
                    // A CID of a registered Adobe collection is never a code point: its
                    // value is the collection's Adobe-<Ordering>-UCS2 entry (§9.10.2),
                    // already tried above, and a CID that table lacks has none.
                    let registered_collection = self.cid_system_info.as_ref().is_some_and(|info| {
                        super::predefined_cidfont::CharacterCollection::from_ordering(
                            &info.ordering,
                        )
                        .is_some()
                    });
                    // CID 0x20 whose glyph no program can show — a font that
                    // embeds none — stays a space, as pdf.js and poppler read
                    // it, but as a reported guess: the space is what such a
                    // producer meant far more often than not, and dropping it
                    // fuses words. A glyph the program shows inked is no space.
                    let cid32_glyph_blank = (is_identity_ordered && char_code == 0x20)
                        .then(|| self.identity_cid_glyph_is_blank_advance(char_code));
                    let identity_whitespace =
                        matches!(cid32_glyph_blank, Some(Some(true)) | Some(None));
                    let whitespace_unseen = matches!(cid32_glyph_blank, Some(None));
                    if (!has_usable_tounicode && !registered_collection) || identity_whitespace {
                        if let Some(unicode_char) = char::from_u32(char_code) {
                            if cid_is_emittable_as_unicode(unicode_char) {
                                if self.codes_are_glyph_ids() {
                                    self.note_cid_unicode_guess();
                                    return Some(REPLACEMENT_CHARACTER.to_string());
                                }
                                log::debug!(
                                    "Type0 font '{}' Identity encoding CID-as-Unicode fallback: CID 0x{:04X} → '{}' (U+{:04X})",
                                    self.base_font,
                                    char_code,
                                    unicode_char,
                                    unicode_char as u32
                                );
                                if !identity_whitespace
                                    || !has_usable_tounicode
                                    || whitespace_unseen
                                {
                                    self.note_cid_unicode_guess();
                                }
                                return Some(unicode_char.to_string());
                            }
                        }
                    }
                    log::debug!(
                        "Type0 font '{}' using Identity encoding: CID 0x{:04X} could not be mapped to Unicode. \
                         Embedded font: {} bytes.",
                        self.base_font,
                        char_code,
                        self.embedded_font_data
                            .as_ref()
                            .map(|d| d.len())
                            .unwrap_or(0)
                    );
                    self.note_unmapped_code();
                    return Some("\u{FFFD}".to_string());
                }

                // For simple fonts (Type1, TrueType), Identity encoding MAY be valid
                if let Some(ch) = char::from_u32(char_code) {
                    self.note_simple_code(DECODE_COUNT_GUESSED);
                    log::debug!(
                        "Identity encoding (simple font '{}'): code 0x{:02X} → '{}' (U+{:04X})",
                        self.base_font,
                        char_code,
                        ch,
                        ch as u32
                    );
                    return Some(ch.to_string());
                }
            },
        }

        // ==================================================================================
        // PRIORITY 4: TrueType cmap fallback for simple fonts
        // ==================================================================================
        // When all encoding-based lookups fail, try the embedded TrueType cmap as a last
        // resort. For subset fonts, character codes may be GIDs that the encoding table
        // doesn't cover. The cmap provides GID → Unicode mapping.
        if self.subtype != "Type0" {
            if let Some(tt_cmap) = self.truetype_cmap() {
                // Symbolic TrueType fonts index glyphs by content byte through a
                // (3,0)/(1,0) symbol cmap, so the byte is not the GID. Resolve
                // byte→GID first; fall back to byte-as-GID when no symbol cmap.
                let gid = tt_cmap
                    .code_to_gid(char_code as u16)
                    .unwrap_or(char_code as u16);
                if let Some(unicode_char) = tt_cmap.get_unicode(gid) {
                    return Some(unicode_char.to_string());
                }
            }
        }

        // ==================================================================================
        // PRIORITY 5: Fallback - No Mapping Found
        // ==================================================================================
        // If we reach here, the character is either:
        // - A control character (0x00-0x1F, 0x7F-0x9F) - intentionally omitted
        // - A character code outside all known encodings
        // - From a malformed PDF missing encoding information
        //
        // Control characters don't have visible representations, so returning None
        // (which becomes empty string) is more appropriate than returning � (U+FFFD).
        // The show then gives the code as the code point it is
        // (`unmapped_code_text`), a guess at its text; a control code it
        // drops is not counted.
        if !(char_code < 0x20 && char_code != 0x09 || char_code == 0x7F) {
            self.note_simple_code(DECODE_COUNT_GUESSED);
        }
        log::debug!(
            "No Unicode mapping for font '{}' code=0x{:02X} (symbolic={}, encoding={:?}) - likely control char",
            self.base_font,
            char_code,
            self.is_symbolic(),
            self.encoding
        );

        // ==================================================================================
        // PRIORITY 6: Unicode Ligature Fallback
        // ==================================================================================
        // If no encoding mapping was found and the raw character code falls
        // in the Unicode ligature block (U+FB00-U+FB06), decompose into the
        // component letters. This is a pure-fallback codepath — when no
        // font data identifies the glyph, standard ligature decomposition
        // is the safest recovery. LaTeX and scientific PDF producers emit
        // these codes directly.
        let ligature_components = match char_code {
            0xFB00 => Some("ff"),
            0xFB01 => Some("fi"),
            0xFB02 => Some("fl"),
            0xFB03 => Some("ffi"),
            0xFB04 => Some("ffl"),
            0xFB05 | 0xFB06 => Some("st"),
            _ => None,
        };
        if let Some(s) = ligature_components {
            return Some(s.to_string());
        }

        None
    }

    /// Determine the font weight using a comprehensive cascade of PDF spec methods.
    ///
    /// Priority order per PDF Spec ISO 32000-1:2008:
    /// 1. FontWeight field from FontDescriptor (Table 122) - MOST RELIABLE
    /// 2. ForceBold flag (bit 19) from Flags field (Table 123)
    /// 3. Font name heuristics (fallback for legacy PDFs)
    /// 4. StemV analysis (stem thickness correlates with weight)
    ///
    /// # Returns
    ///
    /// FontWeight enum value (Thin to Black scale)
    ///
    /// # PDF Spec References
    ///
    /// - Table 122 (page 456): FontWeight values 100-900
    /// - Table 123 (page 457): ForceBold flag at bit position 19 (`1 << 18`)
    /// - Section 9.6.2: StemV field interpretation
    pub fn get_font_weight(&self) -> FontWeight {
        *self.weight_memo.get_or_init(|| self.compute_font_weight())
    }

    /// Uncached [`Self::get_font_weight`] body. Everything it reads is fixed at
    /// font-load time, so `weight_memo` can hold the answer for the font's life.
    fn compute_font_weight(&self) -> FontWeight {
        // ==================================================================================
        // PRIORITY 1: FontWeight Field (PDF Spec Table 122)
        // ==================================================================================
        // Most reliable method. If present, use directly.
        if let Some(weight_value) = self.font_weight {
            return FontWeight::from_pdf_value(weight_value);
        }

        // ==================================================================================
        // PRIORITY 2: ForceBold Flag (PDF Spec Table 123, bit position 19)
        // ==================================================================================
        // Table 123's bit positions are 1-BASED, so bit position 19 is `1 << 18`,
        // not `1 << 19`. The specification settles it arithmetically: its own
        // EXAMPLE (docs/spec/pdf.md:19533) describes a descriptor "whose Flags
        // entry has the Serif, Nonsymbolic, and ForceBold flags (bits 2, 6, and
        // 19) set" and writes it `/Flags 262178`, and
        // (1<<1) + (1<<5) + (1<<18) == 262178.
        //
        // This tested `1 << 19` — bit position 20, which Table 123 does not
        // define — so a font that set ForceBold was not detected as bold and one
        // that set the bit above it was. Spelled as a shift with the table's bit
        // position beside it, because the hex literal is what made the two
        // indistinguishable to every reader of this line.
        if let Some(flags_value) = self.flags {
            const FORCE_BOLD_BIT: i32 = 1 << 18; // Table 123 bit position 19
            if (flags_value & FORCE_BOLD_BIT) != 0 {
                log::debug!("Font '{}': ForceBold flag set (bit 19) → Bold", self.base_font);
                return FontWeight::Bold;
            }
        }

        // ==================================================================================
        // PRIORITY 3: The embedded font program's own style tables
        // ==================================================================================
        // A CIDFontType2 (and many a simple TrueType) subset arrives as
        // `/BaseFont /CIDFont+F2` with `/Flags 6` and no /FontWeight: the
        // descriptor says nothing about weight, while the program it embeds
        // carries `OS/2.usWeightClass 700`, `fsSelection` BOLD and
        // `head.macStyle` bold. Reading the name alone reported every such
        // face Normal and every emphasis on the page was lost. The program is
        // the glyph source, so its tables are evidence of the face actually
        // drawn; like the Italic flag below, it can only ADD weight that the
        // name was missing, never take away a weight the name states, so a
        // regular program under a name that says Bold still reads Bold.
        if let Some(style) = self.embedded_program_style() {
            if style.bold {
                log::debug!(
                    "Font '{}': embedded program declares weight {} / bold → {:?}",
                    self.base_font,
                    style.weight_class,
                    FontWeight::from_pdf_value(style.weight_class.max(700) as i32)
                );
                return FontWeight::from_pdf_value(style.weight_class.max(700) as i32);
            }
            if style.weight_class >= 600 {
                return FontWeight::from_pdf_value(style.weight_class as i32);
            }
        }

        // The same holds for a CFF or Type 1 program, whose weight is a name:
        // the CFF Top DICT's `Weight` or the Type 1 `FontInfo /Weight`.
        if let Some(weight) = self.embedded_program_weight_name() {
            let w = weight.to_lowercase();
            if w.contains("black") || w.contains("heavy") {
                return FontWeight::Black;
            }
            if w.contains("extrabold") || w.contains("ultrabold") {
                return FontWeight::ExtraBold;
            }
            if w.contains("semibold") || w.contains("demi") {
                return FontWeight::SemiBold;
            }
            if w.contains("bold") {
                return FontWeight::Bold;
            }
        }
        // ==================================================================================
        // PRIORITY 4: Font Name Heuristics
        // ==================================================================================
        // Fallback for fonts without FontDescriptor or with missing fields.
        // Checks for bold-indicating keywords in the font name.
        let name_lower = self.base_font.to_lowercase();
        // The face name without its subset tag (`ABCDEF+`) and split into
        // the style tokens a foundry writes after a hyphen or comma
        // (`HelveticaNeueLTStd-Bd`, `NimbusRomNo9L-Medi`, `Arial,Bold`).
        let face = name_lower
            .split_once('+')
            .map_or(name_lower.as_str(), |(_, f)| f);
        let style_tokens: Vec<&str> = face
            .split(['-', ',', '_'])
            .skip(1)
            .flat_map(|t| {
                // `BdIt`, `BoldItalic`: the weight part before an italic suffix.
                ["it", "italic", "obl", "oblique", "cn", "cond"]
                    .iter()
                    .find_map(|suf| t.strip_suffix(suf))
                    .into_iter()
                    .chain(std::iter::once(t))
                    .collect::<Vec<_>>()
            })
            .collect();
        // Abbreviated weights foundries use in a style token: Adobe/Linotype
        // `Bd`, `Blk`, `Hv`, `Sb`/`SmBd`, and URW's `Medi`, the bold cut of its
        // Nimbus faces, and ITC's `Demi` (`AvantGarde-Demi`). TeX's Computer Modern, Latin Modern and EC bold families
        // carry the weight in the family name itself: `CMBX10`, `CMB10`,
        // `CMBSY7`, `CMMIB10`, `SFBX1200`, `LMRomanDemi10`.
        if style_tokens
            .iter()
            .any(|t| matches!(*t, "blk" | "hv" | "hvy"))
        {
            return FontWeight::Black;
        }
        if style_tokens
            .iter()
            .any(|t| matches!(*t, "sb" | "smbd" | "sembd" | "demi" | "dm" | "dmbd"))
        {
            return FontWeight::SemiBold;
        }
        if style_tokens
            .iter()
            .any(|t| matches!(*t, "bd" | "bol" | "medi" | "xbd"))
        {
            return FontWeight::Bold;
        }
        // Also Euler's bold cuts (`EURB`, `EUSB`, `EUFB`), txfonts' (`rtxb`)
        // and the Berry names of the PostScript bold faces (`ptmb8r`,
        // `phvb8r`, `pplb8r`, `pncb8r`).
        const TEX_BOLD: [&str; 17] = [
            "cmbx", "cmb1", "cmb9", "cmb8", "cmbsy", "cmmib", "cmssbx", "sfbx", "sfb", "eurb",
            "eusb", "eufb", "rtxb", "ptmb", "phvb", "pplb", "pncb",
        ];
        if TEX_BOLD.iter().any(|p| face.starts_with(p)) || face.starts_with("lmromandemi") {
            return FontWeight::Bold;
        }
        // A Medium cut (`HelveticaNeueLTStd-Md`) sits between the regular
        // and the bold, and a producer that sets headings in it gives it the
        // heavy stem it draws; its stem width decides below, as it did for a
        // face whose name says nothing.
        let medium_cut = style_tokens.iter().any(|t| matches!(*t, "md" | "med"));

        // Check for explicit weight keywords in order of strength
        if name_lower.contains("black") || name_lower.contains("heavy") {
            return FontWeight::Black; // 900
        }
        if name_lower.contains("extrabold") || name_lower.contains("ultrabold") {
            return FontWeight::ExtraBold; // 800
        }
        if name_lower.contains("bold") {
            // Distinguish between "SemiBold" and "Bold"
            if name_lower.contains("semibold") || name_lower.contains("demibold") {
                return FontWeight::SemiBold; // 600
            }
            return FontWeight::Bold; // 700
        }
        if name_lower.contains("medium") {
            return FontWeight::Medium; // 500
        }
        if name_lower.contains("light") {
            if name_lower.contains("extralight") || name_lower.contains("ultralight") {
                return FontWeight::ExtraLight; // 200
            }
            return FontWeight::Light; // 300
        }
        if name_lower.contains("thin") {
            return FontWeight::Thin; // 100
        }

        // ==================================================================================
        // PRIORITY 5: StemV Analysis (EXPERIMENTAL)
        // ==================================================================================
        // StemV measures vertical stem thickness. Empirically:
        // - StemV > 110: Usually bold (700+)
        // - StemV 80-110: Medium (500-600)
        // - StemV < 80: Normal or lighter (400-)
        //
        // NOTE: This is a heuristic and may not be reliable for all fonts.
        // PDF spec does not mandate this correlation.
        //
        // Only for a font with no embedded program, and not for a face whose
        // name says it is the regular cut. A program states its own weight
        // above, and where it states none the stem width the producer wrote
        // is no evidence of one: Computer Modern Roman whose descriptors
        // claim StemV 151 (the face's stem is 69), or a regular MIonic body
        // face at StemV 129, made whole pages bold. pdf.js and MuPDF take
        // weight from the name, the flags and the program, never from StemV.
        if let Some(stem_v) = self.stem_v.filter(|_| {
            (self.embedded_font_data.is_none() || medium_cut) && !names_a_regular_face(face)
        }) {
            log::debug!("Font '{}': Using StemV analysis (StemV={})", self.base_font, stem_v);

            if stem_v > 110.0 {
                return FontWeight::Bold; // 700
            } else if stem_v >= 80.0 {
                return FontWeight::Medium; // 500
            }
            // If StemV < 80, continue to default (Normal)
        }
        if medium_cut {
            return FontWeight::Medium;
        }

        // ==================================================================================
        // DEFAULT: Normal Weight (400)
        // ==================================================================================
        // If no other method yields a weight, assume normal.
        FontWeight::Normal
    }

    /// Facts about this font that follow from its `/BaseFont` name alone,
    /// computed once per font.
    pub fn name_flags(&self) -> NameFlags {
        *self.name_flags_memo.get_or_init(|| NameFlags::of(self))
    }

    /// Check if this font is bold (convenience method).
    ///
    /// Returns true if font weight is SemiBold (600) or higher.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// if font.is_bold() {
    ///     // Apply bold markdown formatting
    /// }
    /// ```
    pub fn is_bold(&self) -> bool {
        self.get_font_weight().is_bold()
    }

    /// Return true when this font's per-glyph widths come from the PDF's
    /// `/Widths` array (for simple fonts) or `/W` array (for Type0/CID
    /// fonts), rather than from the generic 500/550/600-thousandths-of-em
    /// fallback that `FontInfo::new` uses when neither is present.
    ///
    /// Callers use this to decide whether `byte_to_width_table` is
    /// trustworthy: when it returns false, every glyph reports the same
    /// fallback advance, so bounding-box widths computed from those
    /// advances systematically over- or under-estimate the visible text
    /// extent. On affected PDFs that collapses the real gap between
    /// adjacent `Tj`-positioned words, gluing words together in
    /// `extract_text` output even though the PDF itself places them on
    /// distinct positions.
    pub fn has_explicit_widths(&self) -> bool {
        // F14 fix: return true only when the font actually has explicit width data.
        // Previously returned true for ALL Type0 fonts, which disabled gap-correction
        // for Type0 fonts with no /W or /DW — exactly the fonts that need correction.
        // Now: true when /Widths is present (simple fonts), or when /W has entries
        // (CID fonts), or when /DW was explicitly set in the CIDFont dictionary.
        self.widths.is_some() || self.cid_widths.is_some() || self.has_explicit_dw
    }

    /// Whether every glyph of a text set in this font advanced by a metric
    /// the font actually defines rather than the generic `default_width`.
    ///
    /// True when the dictionary carries widths ([`Self::has_explicit_widths`]).
    /// A Standard-14 font without `/Widths` gets its metrics from the reader
    /// (ISO 32000-1:2008 §9.6.2.2), and the built-in AFM tables are exact for
    /// what they cover: every Courier glyph, the printable ASCII range, and the
    /// WinAnsi punctuation of [`Self::winansi_punctuation_width`]. A character
    /// outside that — an accented Latin-1 letter — falls to `default_width`,
    /// and so does every glyph of a non-standard font without widths.
    ///
    /// Whether every character of the text has a listed advance is given by
    /// `all_listed`, asked only for a standard font that is not Courier: a
    /// caller that keeps the answer for a growing text adds to it as the text
    /// grows instead of reading the text again.
    pub(crate) fn advances_are_exact_given(&self, all_listed: impl FnOnce() -> bool) -> bool {
        if self.has_explicit_widths() {
            return true;
        }
        let Some(std14) = *self.std14_memo.get_or_init(|| self.classify_std14()) else {
            return false;
        };
        if std14.is_courier {
            return true;
        }
        all_listed()
    }

    /// Whether a standard font's built-in metrics give `c` its own advance.
    pub(crate) fn has_listed_advance(c: char) -> bool {
        (' '..='~').contains(&c)
            || matches!(c, '\u{2013}' | '\u{2014}' | '\u{2026}' | '\u{2022}')
            || matches!(c, '\u{2018}' | '\u{2019}' | '\u{201C}' | '\u{201D}')
    }

    /// Whether this font is italic: the descriptor's Italic flag, or failing
    /// that the name.
    ///
    /// ISO 32000-1:2008 Table 123 (`docs/spec/pdf.md:19454`) gives bit position
    /// **7** as Italic — "Glyphs have dominant vertical strokes that are
    /// slanted". Bit positions there are 1-based, so the mask is `1 << 6`.
    ///
    /// This used to read the **name only**, looking for "Italic" or "Oblique",
    /// while `self.flags` sat unread beside it. A subset font named
    /// `ABCDEF+F1` — which is most of them — reported upright however its
    /// descriptor was written. That is the defect's mechanism exactly: the
    /// descriptor states the fact and the code guesses from the name instead,
    /// which is why that issue says to check the whole of Table 123 while
    /// fixing the Serif bit.
    ///
    /// **The two sources are ORed rather than the flag winning outright**, and
    /// deliberately. The flag is authoritative *evidence for* italic; a clear
    /// flag on a font named `Arial-Italic` is a producer inconsistency, not a
    /// statement that the font is upright, and there are more of those than
    /// there are fonts whose name lies the other way. So this can only add
    /// italics that were being missed, never remove one that was being
    /// reported — which is what keeps the change from moving documents that
    /// were already right. `is_symbolic` takes the opposite shape because
    /// there the flag settles a genuine either/or that the spec makes mutually
    /// exclusive with Nonsymbolic.
    pub fn is_italic(&self) -> bool {
        *self.italic_memo.get_or_init(|| {
            const ITALIC_BIT: i32 = 1 << 6; // Table 123 bit position 7
            if self.flags.is_some_and(|f| (f & ITALIC_BIT) != 0) {
                return true;
            }
            // The embedded program's own tables — `OS/2.fsSelection` ITALIC
            // or OBLIQUE, `head.macStyle` italic, a non-zero `post`
            // italicAngle — for the anonymised subset whose descriptor
            // carries neither the flag nor a telling name. Same OR shape as
            // the flag: it can only add an italic that was being missed.
            if self.embedded_program_style().is_some_and(|s| s.italic) {
                return true;
            }
            let name_lower = self.base_font.to_lowercase();
            name_lower.contains("italic") || name_lower.contains("oblique")
        })
    }

    /// Weight and slant as the embedded TrueType / OpenType program states
    /// them, or `None` when there is no program or it is not an sfnt.
    ///
    /// `OS/2.usWeightClass` and the BOLD / ITALIC / OBLIQUE bits of
    /// `fsSelection`, and the `post` italic angle; `head.macStyle` bits 0
    /// (bold) and 1 (italic) only for a program with no OS/2 table. A Type 1 or bare CFF
    /// program (FontFile / FontFile3) has none of these tables and yields
    /// `None`, which leaves the descriptor and the name to decide as before.
    /// The weight a bare CFF or Type 1 embedded program names: the CFF Top
    /// DICT's `Weight`, or the Type 1 cleartext `/Weight (…)` of its
    /// `FontInfo` dictionary. `None` for any other program or none.
    fn embedded_program_weight_name(&self) -> Option<String> {
        let data = self.embedded_font_data.as_ref()?;
        if data.first() == Some(&1) {
            return crate::fonts::cff_encoding::parse_cff_weight_name(data);
        }
        // Type 1: the cleartext part before `eexec`, PFB segment header or not.
        let clear_end = data
            .windows(5)
            .position(|w| w == b"eexec")
            .unwrap_or(data.len().min(8192));
        let clear = String::from_utf8_lossy(&data[..clear_end]);
        if !clear.contains("FontType") && !clear.starts_with("%!") {
            return None;
        }
        let at = clear.find("/Weight")?;
        let rest = &clear[at + "/Weight".len()..];
        let open = rest.find('(')?;
        let close = rest[open + 1..].find(')')?;
        Some(rest[open + 1..open + 1 + close].trim().to_string())
    }

    fn embedded_program_style(&self) -> Option<EmbeddedProgramStyle> {
        let data = self.embedded_font_data.as_ref()?;
        let face = counted_face_parse(data, 0).ok()?;
        let os2 = face.tables().os2;
        let mac_style = face
            .raw_face()
            .table(ttf_parser::Tag::from_bytes(b"head"))
            .filter(|t| t.len() >= 46)
            .map(|t| u16::from_be_bytes([t[44], t[45]]))
            .unwrap_or(0);
        let weight_class = os2.map(|t| t.weight().to_number()).unwrap_or(400);
        // OS/2 decides where the program has it: `fsSelection` and
        // `macStyle` are meant to agree, and where a producer leaves them
        // contradicting each other OpenType makes OS/2 the authority. A
        // regular face with a stray `macStyle` bold bit is regular.
        // `macStyle` speaks only for a program without OS/2.
        let (bold, italic) = match os2 {
            Some(t) => (t.is_bold(), face.is_italic() || face.is_oblique()),
            None => ((mac_style & 0x1) != 0, (mac_style & 0x2) != 0),
        };
        Some(EmbeddedProgramStyle {
            weight_class,
            bold,
            italic,
        })
    }

    /// Whether the font's codes have no Unicode by any of §9.10.2's methods,
    /// on the font's own say-so: a symbolic TrueType with no `/Encoding`
    /// whose `/ToUnicode` CMap is present and maps nothing — the producer
    /// declaring it knows no Unicode for these codes — whose embedded
    /// program has no Unicode `cmap` subtable to reach a character through
    /// and no `post` names to look one up by. Quartz writes a figure label's
    /// subset this way: codes 33, 34, 35 … assigned to glyphs in order of
    /// first use, a (1,0) table, an empty ToUnicode. Reading such a code as
    /// the Latin character of its byte value produced a substitution cipher
    /// of the label interleaved with the page's text.
    ///
    /// A font with no `/ToUnicode` at all makes no claim and is not caught
    /// here: its (1,0) table is usually Mac Roman and the byte reading is
    /// usually right.
    pub(crate) fn codes_have_no_unicode(&self) -> bool {
        if !self.is_truetype_font
            || !matches!(&self.encoding, Encoding::Standard(name) if name == "SymbolicBuiltIn")
        {
            return false;
        }
        let Some(lazy) = &self.to_unicode else {
            return false;
        };
        let Some(cmap) = lazy.get() else {
            return false;
        };
        if !cmap.is_empty()
            || self
                .truetype_cmap()
                .is_some_and(|tt| tt.has_unicode_subtable())
        {
            return false;
        }
        self.embedded_font_data.is_some() && !self.embedded_program_has_glyph_names()
    }

    /// The text a code of a symbolic TrueType font with no `/Encoding` draws,
    /// read from its embedded program: the glyph the code selects through
    /// the program's `cmap` ([`Self::simple_truetype_gid`], §9.6.6.4), then
    /// that glyph's name in the program, then the character the name stands
    /// for (§9.10.2). `None` for Adobe Symbol and ZapfDingbats, whose built-in
    /// encodings are known; for a code past one byte; and wherever the
    /// program selects no glyph or names it with no character, so that the
    /// next method decides.
    fn symbolic_truetype_glyph_name_text(&self, char_code: u32) -> Option<String> {
        if !self.is_truetype_font
            || !matches!(&self.encoding, Encoding::Standard(name) if name == "SymbolicBuiltIn")
            || self.is_adobe_symbol()
            || self.base_font_is(&["ZapfDingbats"])
        {
            return None;
        }
        let code = u8::try_from(char_code).ok()?;
        // Every code's glyph with one parse of the program: the program was
        // parsed again for each code asked about.
        let gids = self.glyph_tables.symbolic_gids.get_or_init(|| {
            let data = self
                .embedded_font_data
                .as_deref()
                .filter(|d| !d.is_empty())?;
            let face = counted_face_parse(data, 0).ok()?;
            Some(Box::new(std::array::from_fn(|c| self.simple_truetype_gid(&face, c as u8))))
        });
        let gid = gids.as_ref()?[usize::from(code)]?;
        let name = self.embedded_glyph_name(gid)?;
        // A name of digits only is no glyph name (§9.10.2 reads names through
        // the glyph list), and a name in U+F000..U+F0FF is the symbol-font
        // convention for "the glyph of code xx", not a character: both are
        // left to the methods after this one, which read the code itself.
        if name.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let text = glyph_name_to_unicode_string(name)?;
        if text.chars().all(|c| ('\u{F000}'..='\u{F0FF}').contains(&c)) {
            return None;
        }
        Some(text)
    }

    /// Whether the embedded program names any glyph (`post` Format 2 or a
    /// CFF charset); `false` for `post` Format 3, a stripped table or no
    /// program.
    pub(crate) fn embedded_program_has_glyph_names(&self) -> bool {
        if let Some(names) = self.embedded_glyph_names.get() {
            return names.is_some();
        }
        // The table of names is built when a name is asked for; whether
        // there is one is answered once from the tables, stopping at the
        // first named glyph.
        *self.glyph_tables.has_glyph_names.get_or_init(|| {
            #[cfg(test)]
            GLYPH_NAME_SCANS.with(|n| n.set(n.get() + 1));
            let Some(data) = self.embedded_font_data.as_ref().filter(|d| !d.is_empty()) else {
                return false;
            };
            let Ok(face) = counted_face_parse(data, 0) else {
                return false;
            };
            let names = EmbeddedNames::new(&face);
            (0..face.number_of_glyphs()).any(|g| names.usable_name(g).is_some())
        })
    }

    /// Check if this is a symbolic font based on FontDescriptor flags.
    ///
    /// Symbolic fonts (bit 3 set in /Flags) contain glyphs outside the Adobe standard
    /// Latin character set. For symbolic fonts, the PDF spec requires ignoring any
    /// Encoding entry and using direct character code mapping to the font's built-in encoding.
    ///
    /// Common symbolic fonts: Symbol, ZapfDingbats
    ///
    /// ISO 32000-1:2008 Table 123 (`docs/spec/pdf.md:19454`) — font flags.
    /// Bit 3: Symbolic - Font contains glyphs outside Adobe standard Latin character set
    /// Bit 6: Nonsymbolic - Font uses Adobe standard Latin character set (mutually exclusive with bit 3)
    pub fn is_symbolic(&self) -> bool {
        // Priority 1: Check FontDescriptor /Flags bit 3
        if let Some(flags_value) = self.flags {
            // Bit 3 = 0x04 (1 << 2, since bits are numbered starting at 1 in PDF spec)
            const SYMBOLIC_BIT: i32 = 1 << 2; // Bit 3
            return (flags_value & SYMBOLIC_BIT) != 0;
        }

        // Priority 2: fall back to the font's name — but only as an **exact**
        // base name, and never for a Type 3 font.
        //
        // A substring test decided this twice over: `is_symbolic()` said yes
        // because the name contains "symbol", and the Symbol-table branch said
        // yes for the same reason. `/Geosymbol`, `MySymbolFont` and
        // `LMMathSymbols10` are unrelated fonts; §9.6.6.1 says a symbolic
        // font's built-in encoding is "unique to each font", so knowing a font
        // is symbolic never tells you *which* table to use.
        //
        // A Type 3 exclusion was drafted here too — §9.6.6.3 makes `/Encoding`
        // required and complete for Type 3 — and removed again because **no
        // test could reach it**: exact matching already keeps `/Geosymbol` out,
        // and a Type 3 that names Adobe Symbol exactly is covered by the
        // `/Differences` guard above. A Type 3 with no `/Encoding` at all is
        // malformed by §9.6.6.3, and falling back is then as good an answer as
        // any. Shipping the branch anyway would have been code no evidence
        // justified.
        self.is_adobe_symbol() || self.base_font_is(&["ZapfDingbats"])
    }

    /// Does this font's `/BaseFont` name the given base exactly, allowing for a
    /// subset prefix?
    ///
    /// The same test `downgrade_known_unembeddable_fonts` uses on the
    /// compliance path (`compliance/converter.rs`), where
    /// `downgrade_rejects_substring_match` already pins that `MySymbolFont`
    /// must not match `Symbol`. Two paths were answering one question two ways.
    /// Whether a `/BaseFont` names the standard-14 ZapfDingbats, its subset
    /// (`ABCDEF+ZapfDingbats`) or a style-suffixed spelling of it.
    fn base_font_name_is_zapf_dingbats(base_font: &str) -> bool {
        let name = base_font.split('+').next_back().unwrap_or(base_font);
        let family = name
            .split([',', '-'])
            .next()
            .unwrap_or(name)
            .to_ascii_lowercase();
        family == "zapfdingbats" || family == "dingbats"
    }

    /// Is this Adobe's Symbol font, by name: `Symbol`, or `SymbolMT`, the name
    /// the same font goes by in Windows-produced files, each with or without a
    /// subset tag. The name is matched whole, so `Geosymbol` is not Symbol.
    fn is_adobe_symbol(&self) -> bool {
        self.base_font_is(&["Symbol", "SymbolMT"])
    }

    /// The code in Symbol's built-in encoding that a `/Differences` name of
    /// the form `c87` stands for, when this is the Symbol font. A producer that
    /// subsets Symbol names each glyph for the code it had, `c<code>`; the
    /// name is in no standard set, so the code is read in Annex D.5's table.
    /// A layout-independent producer convention, not a rule of the
    /// specification: the specification's §9.10.2 has no mapping for the name.
    fn symbol_code_named_by_a_generic_glyph(&self, char_code: u32) -> Option<u8> {
        if !self.is_adobe_symbol() {
            return None;
        }
        let code = u8::try_from(char_code).ok()?;
        let digits = self.diff_glyph_names.get(&code)?.strip_prefix('c')?;
        if digits.is_empty() || digits.len() > 3 || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        digits.parse::<u8>().ok()
    }

    /// The built-in code the stand-in face of a non-embedded Symbol or
    /// ZapfDingbats font draws for `code`. The stand-ins key their glyphs by
    /// the fonts' built-in codes (Annexes D.5 and D.6). A `/Differences` name
    /// selects the glyph of that name (§9.6.6.2), and the built-in encoding
    /// gives the name one code, so the name is read back to it. A code the
    /// array does not name is its own built-in code. `None` when the name is
    /// no glyph of the font's built-in set, so no code draws it, and when the
    /// font is not recognised as Symbol or ZapfDingbats by name, so its names
    /// cannot be read.
    pub(crate) fn stand_in_symbol_code(&self, code: u8) -> Option<u8> {
        let Some(name) = self.diff_glyph_names.get(&code) else {
            return Some(code);
        };
        if Self::base_font_name_is_zapf_dingbats(&self.base_font) {
            return super::zapf_dingbats::code_for_glyph_name(name);
        }
        if !self.is_adobe_symbol() {
            return None;
        }
        super::symbol_names::code_for_glyph_name(name).or_else(|| {
            self.symbol_code_named_by_a_generic_glyph(u32::from(code))
                .filter(|&c| super::symbol_names::has_code(c))
        })
    }

    fn base_font_is(&self, bases: &[&str]) -> bool {
        // A Type 3 font draws its own glyphs, whatever it is called.
        if self.subtype == "Type3" {
            return false;
        }
        // `base` is all of the name, or what follows its last `+`.
        bases.iter().any(|&base| {
            self.base_font
                .strip_suffix(base)
                .is_some_and(|tag| tag.is_empty() || tag.ends_with('+'))
        })
    }

    /// The character collection a composite font's CIDs belong to — the
    /// `/CIDSystemInfo` `/Ordering` (§9.7.3, Table 116): `GB1`, `CNS1`,
    /// `Japan1`, `Korea1`, `Identity`, or a producer's own name.
    pub fn character_collection(&self) -> Option<&str> {
        self.cid_system_info.as_ref().map(|c| c.ordering.as_str())
    }

    /// Did the file's `/Differences` array name a glyph for this code?
    ///
    /// **`diff_glyph_names`, not the `Encoding::Custom` map.** The Custom map is
    /// the *resolved* encoding and is filled from the base encoding as well as
    /// from `/Differences`, so testing it treats "StandardEncoding says `b`" as
    /// though the file had said it. Measured: a `/Symbol` font with
    /// `/Differences [97 /square]` then extracted `"□b"` — code 97 right, code
    /// 98 downgraded from `β` to `b`, because the guard suppressed the Symbol
    /// table for a code the file never overrode.
    ///
    /// `diff_glyph_names` keeps only what the `/Differences` array actually
    /// assigned (§9.6.6.1, Table 114), which is exactly the explicit evidence
    /// this guard is meant to defer to.
    fn differences_define_code(&self, char_code: u32) -> bool {
        u8::try_from(char_code).is_ok_and(|c| self.diff_glyph_names.contains_key(&c))
    }

    /// Get character from encoding (custom or standard).
    ///
    /// Custom encoding support
    ///
    /// This method normalizes a raw character code through the font's encoding,
    /// converting it to the actual Unicode character. This ensures word boundary
    /// detection works on real characters, not raw byte codes.
    ///
    /// Per PDF Spec ISO 32000-1:2008, Section 9.6.6:
    /// - Custom encodings with /Differences override standard encodings
    /// - Standard encodings have well-defined mappings
    /// - Identity encoding passes codes through as-is
    ///
    /// # Arguments
    ///
    /// * `code` - The raw byte value from the PDF content stream
    ///
    /// # Returns
    ///
    /// The normalized Unicode character, or None if no mapping exists
    ///
    /// # Examples
    ///
    /// ```ignore
    /// use pdf_oxide::fonts::FontInfo;
    ///
    /// let font_info = /* ... load font ... */;
    /// if let Some(ch) = font_info.get_encoded_char(0x64) {
    ///     println!("Code 0x64 maps to: {}", ch);
    /// }
    /// ```
    pub fn get_encoded_char(&self, code: u8) -> Option<char> {
        match &self.encoding {
            Encoding::Custom(mappings) => {
                // Custom encoding: use explicit character mappings
                mappings.get(&code).copied()
            },
            Encoding::Standard(_encoding_name) => {
                // Standard encoding: for now, assume ToUnicode CMap handles this
                // If we need explicit standard encoding tables, add them here
                // For basic ASCII range, we can pass through
                if code < 128 {
                    Some(code as char)
                } else {
                    None
                }
            },
            Encoding::Identity => {
                // Identity encoding: code == Unicode (for CID fonts)
                // For single-byte codes, treat as Unicode
                if code < 128 {
                    Some(code as char)
                } else {
                    None
                }
            },
        }
    }

    /// Check if font has custom encoding.
    ///
    /// Custom encoding support
    ///
    /// Returns true if the font uses a custom encoding with /Differences array,
    /// which overrides standard encoding for specific character codes.
    ///
    /// # Returns
    ///
    /// true if the font has a custom encoding, false otherwise
    ///
    /// # Examples
    ///
    /// ```ignore
    /// use pdf_oxide::fonts::FontInfo;
    ///
    /// let font_info = /* ... load font ... */;
    /// if font_info.has_custom_encoding() {
    ///     println!("Font uses custom encoding");
    /// }
    /// ```
    pub fn has_custom_encoding(&self) -> bool {
        matches!(self.encoding, Encoding::Custom(_))
    }
}

/// Map a PDF glyph name to a Unicode character.
///
/// This function implements the Adobe Glyph List (AGL) specification,
/// which defines standard mappings from PostScript glyph names to Unicode.
/// This is essential for parsing /Differences arrays in custom encodings.
///
/// # Arguments
///
/// * `glyph_name` - The PostScript glyph name (e.g., "bullet", "emdash", "Aacute")
///
/// # Returns
///
/// The corresponding Unicode character, or None if the glyph name is not recognized.
///
/// # References
///
/// - Adobe Glyph List Specification: https://github.com/adobe-type-tools/agl-specification
/// - PDF 32000-1:2008, Section 9.6.6.2 (Differences Arrays)
///
/// # Examples
///
/// ```ignore
/// # use pdf_oxide::fonts::font_dict::glyph_name_to_unicode;
/// assert_eq!(glyph_name_to_unicode("bullet"), Some('•'));
/// assert_eq!(glyph_name_to_unicode("emdash"), Some('—'));
/// assert_eq!(glyph_name_to_unicode("A"), Some('A'));
/// assert_eq!(glyph_name_to_unicode("unknown"), None);
/// ```ignore
///
/// Extended glyph names from TeX/math fonts (MSAM, MSBM, Computer Modern, etc.)
/// not present in the standard Adobe Glyph List.
static TEX_MATH_GLYPH_NAMES: phf::Map<&'static str, char> = phf::phf_map! {
    // AMS math symbols (MSAM10, MSBM10)
    "square" => '\u{25A1}',           // WHITE SQUARE
    "squaredot" => '\u{22A1}',        // SQUARED DOT OPERATOR
    "blacksquare" => '\u{25A0}',      // BLACK SQUARE
    "dblarrowup" => '\u{21C8}',       // UPWARDS PAIRED ARROWS
    "dblarrowdwn" => '\u{21CA}',      // DOWNWARDS PAIRED ARROWS
    "dblarrowleft" => '\u{21C7}',     // LEFTWARDS PAIRED ARROWS
    "dblarrowright" => '\u{21C9}',    // RIGHTWARDS PAIRED ARROWS
    "triangle" => '\u{25B3}',         // WHITE UP-POINTING TRIANGLE
    "triangledown" => '\u{25BD}',     // WHITE DOWN-POINTING TRIANGLE
    "triangleleft" => '\u{25C1}',     // WHITE LEFT-POINTING TRIANGLE
    "triangleright" => '\u{25B7}',    // WHITE RIGHT-POINTING TRIANGLE
    "blacktriangle" => '\u{25B2}',    // BLACK UP-POINTING TRIANGLE
    "blacktriangledown" => '\u{25BC}',// BLACK DOWN-POINTING TRIANGLE
    "blacktriangleleft" => '\u{25C0}',// BLACK LEFT-POINTING TRIANGLE
    "blacktriangleright" => '\u{25B6}',// BLACK RIGHT-POINTING TRIANGLE
    "diamond" => '\u{25C7}',          // WHITE DIAMOND
    "blackdiamond" => '\u{25C6}',     // BLACK DIAMOND
    "circle" => '\u{25CB}',           // WHITE CIRCLE
    "bullet1" => '\u{2219}',          // BULLET OPERATOR
    "star" => '\u{22C6}',             // STAR OPERATOR
    "bigstar" => '\u{2605}',          // BLACK STAR
    "checkmark" => '\u{2713}',        // CHECK MARK
    "maltese" => '\u{2720}',          // MALTESE CROSS
    // TeX arrows
    "arrowleft" => '\u{2190}',        // LEFTWARDS ARROW
    "arrowright" => '\u{2192}',       // RIGHTWARDS ARROW
    "arrowup" => '\u{2191}',          // UPWARDS ARROW
    "arrowdown" => '\u{2193}',        // DOWNWARDS ARROW
    "arrowboth" => '\u{2194}',        // LEFT RIGHT ARROW
    "arrowdblup" => '\u{21D1}',       // UPWARDS DOUBLE ARROW
    "arrowdbldown" => '\u{21D3}',     // DOWNWARDS DOUBLE ARROW
    "arrowdblleft" => '\u{21D0}',     // LEFTWARDS DOUBLE ARROW
    "arrowdblright" => '\u{21D2}',    // RIGHTWARDS DOUBLE ARROW
    "arrowdblboth" => '\u{21D4}',     // LEFT RIGHT DOUBLE ARROW
    // TeX math operators
    "langle" => '\u{27E8}',           // MATHEMATICAL LEFT ANGLE BRACKET
    "rangle" => '\u{27E9}',           // MATHEMATICAL RIGHT ANGLE BRACKET
    "lfloor" => '\u{230A}',           // LEFT FLOOR
    "rfloor" => '\u{230B}',           // RIGHT FLOOR
    "lceil" => '\u{2308}',            // LEFT CEILING
    "rceil" => '\u{2309}',            // RIGHT CEILING
    "emptyset" => '\u{2205}',         // EMPTY SET
    "infty" => '\u{221E}',            // INFINITY (alias)
    "nabla" => '\u{2207}',            // NABLA
    "partial" => '\u{2202}',          // PARTIAL DIFFERENTIAL
    "forall" => '\u{2200}',           // FOR ALL
    "exists" => '\u{2203}',           // THERE EXISTS
    "neg" => '\u{00AC}',              // NOT SIGN
    "backslash" => '\u{005C}',        // REVERSE SOLIDUS
    "prime" => '\u{2032}',            // PRIME
    "natural" => '\u{266E}',          // MUSIC NATURAL SIGN
    "flat" => '\u{266D}',             // MUSIC FLAT SIGN
    "sharp" => '\u{266F}',            // MUSIC SHARP SIGN
    // The math extension font's (CMEX) wide accents, codes 0x62–0x67: the
    // glyphs `\widehat` and `\widetilde` set over a letter. They are a
    // circumflex and a tilde at three widths; read as the spacing forms, so
    // one drawn over its letter is composed with it like any other accent
    // and one over nothing is still a visible accent rather than the `b`
    // or `e` the code reads as in WinAnsi.
    "hatwide" => '\u{02C6}',          // MODIFIER LETTER CIRCUMFLEX ACCENT
    "hatwider" => '\u{02C6}',
    "hatwidest" => '\u{02C6}',
    "tildewide" => '\u{02DC}',        // SMALL TILDE
    "tildewider" => '\u{02DC}',
    "tildewidest" => '\u{02DC}',
};

/// Convert a Shift-JIS encoded byte sequence (1 or 2 bytes) to a Unicode character.
/// Uses the encoding_rs crate for correct, complete Shift-JIS decoding.
fn shift_jis_to_unicode(code: u16) -> Option<char> {
    let bytes = if code <= 0xFF {
        vec![code as u8]
    } else {
        vec![(code >> 8) as u8, (code & 0xFF) as u8]
    };
    let (decoded, _, had_errors) = encoding_rs::SHIFT_JIS.decode(&bytes);
    if had_errors {
        return None;
    }
    let mut chars = decoded.chars();
    let c = chars.next()?;
    // Ensure only one character was produced
    if chars.next().is_some() {
        return None;
    }
    Some(c)
}

/// `Equivalent_Unified_Ideograph` for the two CJK radical blocks: CJK Radicals
/// Supplement (U+2E80–2EFF) and Kangxi Radicals (U+2F00–2FDF).
///
/// Generated from the Unicode Character Database file of the same name, which
/// exists precisely to say which radical is "visually identical or
/// near-identical" to which unified ideograph. 328 entries; sorted, so the
/// lookup below can binary-search.
const EQUIVALENT_UNIFIED_IDEOGRAPH: &[(u32, u32)] = &[
    (0x2E81, 0x5382),
    (0x2E82, 0x4E5B),
    (0x2E83, 0x4E5A),
    (0x2E84, 0x4E59),
    (0x2E85, 0x4EBB),
    (0x2E86, 0x5182),
    (0x2E87, 0x20628),
    (0x2E88, 0x5200),
    (0x2E89, 0x5202),
    (0x2E8A, 0x535C),
    (0x2E8B, 0x353E),
    (0x2E8C, 0x5C0F),
    (0x2E8D, 0x5C10),
    (0x2E8E, 0x5140),
    (0x2E8F, 0x5C23),
    (0x2E90, 0x5C22),
    (0x2E91, 0x21BC2),
    (0x2E92, 0x5DF3),
    (0x2E93, 0x5E7A),
    (0x2E94, 0x5F51),
    (0x2E95, 0x2B739),
    (0x2E96, 0x5FC4),
    (0x2E97, 0x5FC3),
    (0x2E98, 0x624C),
    (0x2E99, 0x6535),
    (0x2E9B, 0x65E1),
    (0x2E9C, 0x65E5),
    (0x2E9D, 0x6708),
    (0x2E9E, 0x6B7A),
    (0x2E9F, 0x6BCD),
    (0x2EA0, 0x6C11),
    (0x2EA1, 0x6C35),
    (0x2EA2, 0x6C3A),
    (0x2EA3, 0x706C),
    (0x2EA4, 0x722B),
    (0x2EA5, 0x722C),
    (0x2EA6, 0x4E2C),
    (0x2EA7, 0x725B),
    (0x2EA8, 0x72AD),
    (0x2EA9, 0x738B),
    (0x2EAA, 0x24D14),
    (0x2EAB, 0x76EE),
    (0x2EAC, 0x793A),
    (0x2EAD, 0x793B),
    (0x2EAE, 0x25AD7),
    (0x2EAF, 0x7CF9),
    (0x2EB0, 0x7E9F),
    (0x2EB1, 0x7F53),
    (0x2EB2, 0x7F52),
    (0x2EB3, 0x34C1),
    (0x2EB4, 0x5197),
    (0x2EB5, 0x2626B),
    (0x2EB6, 0x7F8A),
    (0x2EB7, 0x2634C),
    (0x2EB8, 0x2634B),
    (0x2EB9, 0x8002),
    (0x2EBA, 0x8080),
    (0x2EBB, 0x807F),
    (0x2EBC, 0x8089),
    (0x2EBD, 0x26951),
    (0x2EBE, 0x8279),
    (0x2EBF, 0x827A),
    (0x2EC0, 0x827B),
    (0x2EC1, 0x864E),
    (0x2EC2, 0x8864),
    (0x2EC3, 0x8980),
    (0x2EC4, 0x897F),
    (0x2EC5, 0x89C1),
    (0x2EC6, 0x89D2),
    (0x2EC7, 0x278B2),
    (0x2EC8, 0x8BA0),
    (0x2EC9, 0x8D1D),
    (0x2ECA, 0x27FB7),
    (0x2ECB, 0x8F66),
    (0x2ECC, 0x8FB6),
    (0x2ECD, 0x8FB7),
    (0x2ECE, 0x8FB8),
    (0x2ECF, 0x9091),
    (0x2ED0, 0x9485),
    (0x2ED1, 0x9577),
    (0x2ED2, 0x9578),
    (0x2ED3, 0x957F),
    (0x2ED4, 0x95E8),
    (0x2ED5, 0x28E0F),
    (0x2ED6, 0x961D),
    (0x2ED7, 0x96E8),
    (0x2ED8, 0x9752),
    (0x2ED9, 0x97E6),
    (0x2EDA, 0x9875),
    (0x2EDB, 0x98CE),
    (0x2EDC, 0x98DE),
    (0x2EDD, 0x98DF),
    (0x2EDE, 0x2967F),
    (0x2EDF, 0x98E0),
    (0x2EE0, 0x9963),
    (0x2EE1, 0x29810),
    (0x2EE2, 0x9A6C),
    (0x2EE3, 0x9AA8),
    (0x2EE4, 0x9B3C),
    (0x2EE5, 0x9C7C),
    (0x2EE6, 0x9E1F),
    (0x2EE7, 0x5364),
    (0x2EE8, 0x9EA6),
    (0x2EE9, 0x9EC4),
    (0x2EEA, 0x9EFE),
    (0x2EEB, 0x6589),
    (0x2EEC, 0x9F50),
    (0x2EED, 0x6B6F),
    (0x2EEE, 0x9F7F),
    (0x2EEF, 0x7ADC),
    (0x2EF0, 0x9F99),
    (0x2EF1, 0x9F9C),
    (0x2EF2, 0x4E80),
    (0x2EF3, 0x9F9F),
    (0x2F00, 0x4E00),
    (0x2F01, 0x4E28),
    (0x2F02, 0x4E36),
    (0x2F03, 0x4E3F),
    (0x2F04, 0x4E59),
    (0x2F05, 0x4E85),
    (0x2F06, 0x4E8C),
    (0x2F07, 0x4EA0),
    (0x2F08, 0x4EBA),
    (0x2F09, 0x513F),
    (0x2F0A, 0x5165),
    (0x2F0B, 0x516B),
    (0x2F0C, 0x5182),
    (0x2F0D, 0x5196),
    (0x2F0E, 0x51AB),
    (0x2F0F, 0x51E0),
    (0x2F10, 0x51F5),
    (0x2F11, 0x5200),
    (0x2F12, 0x529B),
    (0x2F13, 0x52F9),
    (0x2F14, 0x5315),
    (0x2F15, 0x531A),
    (0x2F16, 0x5338),
    (0x2F17, 0x5341),
    (0x2F18, 0x535C),
    (0x2F19, 0x5369),
    (0x2F1A, 0x5382),
    (0x2F1B, 0x53B6),
    (0x2F1C, 0x53C8),
    (0x2F1D, 0x53E3),
    (0x2F1E, 0x56D7),
    (0x2F1F, 0x571F),
    (0x2F20, 0x58EB),
    (0x2F21, 0x5902),
    (0x2F22, 0x590A),
    (0x2F23, 0x5915),
    (0x2F24, 0x5927),
    (0x2F25, 0x5973),
    (0x2F26, 0x5B50),
    (0x2F27, 0x5B80),
    (0x2F28, 0x5BF8),
    (0x2F29, 0x5C0F),
    (0x2F2A, 0x5C22),
    (0x2F2B, 0x5C38),
    (0x2F2C, 0x5C6E),
    (0x2F2D, 0x5C71),
    (0x2F2E, 0x5DDB),
    (0x2F2F, 0x5DE5),
    (0x2F30, 0x5DF1),
    (0x2F31, 0x5DFE),
    (0x2F32, 0x5E72),
    (0x2F33, 0x5E7A),
    (0x2F34, 0x5E7F),
    (0x2F35, 0x5EF4),
    (0x2F36, 0x5EFE),
    (0x2F37, 0x5F0B),
    (0x2F38, 0x5F13),
    (0x2F39, 0x5F50),
    (0x2F3A, 0x5F61),
    (0x2F3B, 0x5F73),
    (0x2F3C, 0x5FC3),
    (0x2F3D, 0x6208),
    (0x2F3E, 0x6236),
    (0x2F3F, 0x624B),
    (0x2F40, 0x652F),
    (0x2F41, 0x6534),
    (0x2F42, 0x6587),
    (0x2F43, 0x6597),
    (0x2F44, 0x65A4),
    (0x2F45, 0x65B9),
    (0x2F46, 0x65E0),
    (0x2F47, 0x65E5),
    (0x2F48, 0x66F0),
    (0x2F49, 0x6708),
    (0x2F4A, 0x6728),
    (0x2F4B, 0x6B20),
    (0x2F4C, 0x6B62),
    (0x2F4D, 0x6B79),
    (0x2F4E, 0x6BB3),
    (0x2F4F, 0x6BCB),
    (0x2F50, 0x6BD4),
    (0x2F51, 0x6BDB),
    (0x2F52, 0x6C0F),
    (0x2F53, 0x6C14),
    (0x2F54, 0x6C34),
    (0x2F55, 0x706B),
    (0x2F56, 0x722A),
    (0x2F57, 0x7236),
    (0x2F58, 0x723B),
    (0x2F59, 0x723F),
    (0x2F5A, 0x7247),
    (0x2F5B, 0x7259),
    (0x2F5C, 0x725B),
    (0x2F5D, 0x72AC),
    (0x2F5E, 0x7384),
    (0x2F5F, 0x7389),
    (0x2F60, 0x74DC),
    (0x2F61, 0x74E6),
    (0x2F62, 0x7518),
    (0x2F63, 0x751F),
    (0x2F64, 0x7528),
    (0x2F65, 0x7530),
    (0x2F66, 0x758B),
    (0x2F67, 0x7592),
    (0x2F68, 0x7676),
    (0x2F69, 0x767D),
    (0x2F6A, 0x76AE),
    (0x2F6B, 0x76BF),
    (0x2F6C, 0x76EE),
    (0x2F6D, 0x77DB),
    (0x2F6E, 0x77E2),
    (0x2F6F, 0x77F3),
    (0x2F70, 0x793A),
    (0x2F71, 0x79B8),
    (0x2F72, 0x79BE),
    (0x2F73, 0x7A74),
    (0x2F74, 0x7ACB),
    (0x2F75, 0x7AF9),
    (0x2F76, 0x7C73),
    (0x2F77, 0x7CF8),
    (0x2F78, 0x7F36),
    (0x2F79, 0x7F51),
    (0x2F7A, 0x7F8A),
    (0x2F7B, 0x7FBD),
    (0x2F7C, 0x8001),
    (0x2F7D, 0x800C),
    (0x2F7E, 0x8012),
    (0x2F7F, 0x8033),
    (0x2F80, 0x807F),
    (0x2F81, 0x8089),
    (0x2F82, 0x81E3),
    (0x2F83, 0x81EA),
    (0x2F84, 0x81F3),
    (0x2F85, 0x81FC),
    (0x2F86, 0x820C),
    (0x2F87, 0x821B),
    (0x2F88, 0x821F),
    (0x2F89, 0x826E),
    (0x2F8A, 0x8272),
    (0x2F8B, 0x8278),
    (0x2F8C, 0x864D),
    (0x2F8D, 0x866B),
    (0x2F8E, 0x8840),
    (0x2F8F, 0x884C),
    (0x2F90, 0x8863),
    (0x2F91, 0x897E),
    (0x2F92, 0x898B),
    (0x2F93, 0x89D2),
    (0x2F94, 0x8A00),
    (0x2F95, 0x8C37),
    (0x2F96, 0x8C46),
    (0x2F97, 0x8C55),
    (0x2F98, 0x8C78),
    (0x2F99, 0x8C9D),
    (0x2F9A, 0x8D64),
    (0x2F9B, 0x8D70),
    (0x2F9C, 0x8DB3),
    (0x2F9D, 0x8EAB),
    (0x2F9E, 0x8ECA),
    (0x2F9F, 0x8F9B),
    (0x2FA0, 0x8FB0),
    (0x2FA1, 0x8FB5),
    (0x2FA2, 0x9091),
    (0x2FA3, 0x9149),
    (0x2FA4, 0x91C6),
    (0x2FA5, 0x91CC),
    (0x2FA6, 0x91D1),
    (0x2FA7, 0x9577),
    (0x2FA8, 0x9580),
    (0x2FA9, 0x961C),
    (0x2FAA, 0x96B6),
    (0x2FAB, 0x96B9),
    (0x2FAC, 0x96E8),
    (0x2FAD, 0x9751),
    (0x2FAE, 0x975E),
    (0x2FAF, 0x9762),
    (0x2FB0, 0x9769),
    (0x2FB1, 0x97CB),
    (0x2FB2, 0x97ED),
    (0x2FB3, 0x97F3),
    (0x2FB4, 0x9801),
    (0x2FB5, 0x98A8),
    (0x2FB6, 0x98DB),
    (0x2FB7, 0x98DF),
    (0x2FB8, 0x9996),
    (0x2FB9, 0x9999),
    (0x2FBA, 0x99AC),
    (0x2FBB, 0x9AA8),
    (0x2FBC, 0x9AD8),
    (0x2FBD, 0x9ADF),
    (0x2FBE, 0x9B25),
    (0x2FBF, 0x9B2F),
    (0x2FC0, 0x9B32),
    (0x2FC1, 0x9B3C),
    (0x2FC2, 0x9B5A),
    (0x2FC3, 0x9CE5),
    (0x2FC4, 0x9E75),
    (0x2FC5, 0x9E7F),
    (0x2FC6, 0x9EA5),
    (0x2FC7, 0x9EBB),
    (0x2FC8, 0x9EC3),
    (0x2FC9, 0x9ECD),
    (0x2FCA, 0x9ED1),
    (0x2FCB, 0x9EF9),
    (0x2FCC, 0x9EFD),
    (0x2FCD, 0x9F0E),
    (0x2FCE, 0x9F13),
    (0x2FCF, 0x9F20),
    (0x2FD0, 0x9F3B),
    (0x2FD1, 0x9F4A),
    (0x2FD2, 0x9F52),
    (0x2FD3, 0x9F8D),
    (0x2FD4, 0x9F9C),
    (0x2FD5, 0x9FA0),
];

/// Normalize CJK radical "presentation" codepoints to their canonical unified
/// ideograph: CJK Radicals Supplement (U+2E80–2EFF) and Kangxi Radicals
/// (U+2F00–2FDF). These blocks hold the radical glyphs used in dictionaries and
/// are never part of running text — but a font cmap that maps a glyph shared
/// between a radical and its ideograph to the *radical* codepoint (and a
/// GID→Unicode reverse lookup that then prefers it) surfaces e.g. 欠→⽋, 立→⽴.
///
/// **This used NFKC, and NFKC does not do this job.** It carries all 214
/// assigned Kangxi Radicals to their ideographs, and exactly **2 of the 115**
/// assigned CJK Radicals Supplement codepoints — so for that whole block the
/// guard silently did nothing. That is the block the bad CID table entries
/// landed in: CID 2664 yielded U+2ED8 (⻘), which NFKC leaves untouched, where
/// the document says U+9752 (青).
///
/// `Equivalent_Unified_Ideograph` is the property that actually means what this
/// function wants, and covers both blocks. Only chars inside the two radical
/// blocks are touched, so legitimate text (including fullwidth forms) is
/// unchanged. Fast-path returns the input untouched when it contains no
/// radical-block char.
fn normalize_cjk_radical_forms(s: &str) -> String {
    fn is_radical(c: char) -> bool {
        // The two blocks are contiguous, so one range covers both.
        matches!(c as u32, 0x2E80..=0x2FDF)
    }
    fn unified(c: char) -> Option<char> {
        let cp = c as u32;
        EQUIVALENT_UNIFIED_IDEOGRAPH
            .binary_search_by_key(&cp, |&(r, _)| r)
            .ok()
            .and_then(|i| char::from_u32(EQUIVALENT_UNIFIED_IDEOGRAPH[i].1))
    }
    if !s.chars().any(is_radical) {
        return s.to_string();
    }
    s.chars()
        .map(|c| {
            if is_radical(c) {
                unified(c).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

/// The diagnostic for a Type0 font with no `/ToUnicode` (§9.10.2), raised
/// by `from_dict` and replayed on a cache hit.
fn missing_tounicode_warning(base_font: &str) -> crate::extractors::warnings::Warning {
    crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::ToUnicodeMissing,
        page: None,
        message: format!("Type0 font '{base_font}' has no ToUnicode entry!"),
        spec_section: Some("9.10.2"),
    }
}

/// A decode read its code as a Unicode code point by guess.
const DECODE_GUESSED: u8 = 1;
/// A decode found no Unicode value for its code and gave U+FFFD.
const DECODE_UNMAPPED: u8 = 2;
/// A simple font's code was read by guess (a `/Differences` glyph name with
/// no Unicode value kept the base encoding's character, an Identity code was
/// read as a code point, or a code no method maps is shown as the code point
/// it is): counted for the page's mapping, not reported.
const DECODE_COUNT_GUESSED: u8 = 4;
/// Of those, a code whose `/Differences` glyph name has no Unicode value: the
/// base encoding's character may be another than the glyph shown, and that is
/// reported.
const DECODE_NAME_UNKNOWN: u8 = 8;

/// What one extraction's decodes found out about a font's codes, for its
/// report (see [`CidGuessScope`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CodeReport {
    /// Some code was read as a Unicode code point, a guess.
    pub guessed: bool,
    /// The font's codes are glyph ids, so its guesses gave U+FFFD.
    pub glyph_ids: bool,
    /// Some code had no Unicode value from any method and gave U+FFFD.
    pub unmapped: bool,
    /// Some code shown is a glyph `/Differences` names by a name with no
    /// Unicode value, and gave the base encoding's character.
    pub name_unknown: bool,
    /// How many codes shown had no Unicode value from any method.
    pub unmapped_codes: u32,
    /// How many codes shown were read as Unicode code points by guess.
    pub guessed_codes: u32,
}

thread_local! {
    /// What the `char_to_unicode` decode running on this thread found:
    /// [`DECODE_GUESSED`] and [`DECODE_UNMAPPED`].
    static DECODE_FLAGS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };

    /// The fonts whose decodes are reported, by base font name; one map per
    /// open [`CidGuessScope`] on this thread, innermost last.
    static CID_GUESS_SCOPES: std::cell::RefCell<Vec<HashMap<String, CodeReport>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Record that `font` read a code by guess, in the innermost open scope.
/// With no scope open nothing is kept: no extraction is there to report it.
fn record_decode_report(font: &FontInfo, flags: u8) {
    let guessed = flags & DECODE_GUESSED != 0;
    let glyph_ids = guessed && font.cid_codes_are_glyph_ids.get() == Some(&true);
    CID_GUESS_SCOPES.with(|scopes| {
        if let Some(top) = scopes.borrow_mut().last_mut() {
            let seen = top.entry(font.base_font.clone()).or_default();
            seen.guessed |= guessed;
            seen.glyph_ids |= glyph_ids;
            seen.unmapped |= flags & DECODE_UNMAPPED != 0;
            seen.name_unknown |= flags & DECODE_NAME_UNKNOWN != 0;
            if flags & DECODE_UNMAPPED != 0 {
                seen.unmapped_codes = seen.unmapped_codes.saturating_add(1);
            }
            if flags & (DECODE_GUESSED | DECODE_COUNT_GUESSED) != 0 {
                seen.guessed_codes = seen.guessed_codes.saturating_add(1);
            }
        }
    });
}

/// The fonts whose codes one extraction read as Unicode code points by
/// guess. The guess is a property of the codes an extraction shows, not of
/// the font, which a process-wide cache shares between documents: a scope
/// collects the guesses made on this thread while it is open, so each
/// extraction reports its own and no other's.
pub(crate) struct CidGuessScope {
    depth: usize,
    open: bool,
}

impl CidGuessScope {
    /// Open a scope; guesses made on this thread until it is finished or
    /// dropped are recorded in it.
    pub(crate) fn begin() -> Self {
        let depth = CID_GUESS_SCOPES.with(|scopes| {
            let mut scopes = scopes.borrow_mut();
            scopes.push(HashMap::new());
            scopes.len()
        });
        Self { depth, open: true }
    }

    /// Close the scope and return, by base font name, what the decodes made
    /// while it was open found out about each font's codes.
    pub(crate) fn finish(mut self) -> HashMap<String, CodeReport> {
        self.open = false;
        Self::close(self.depth)
    }

    fn close(depth: usize) -> HashMap<String, CodeReport> {
        CID_GUESS_SCOPES.with(|scopes| {
            let mut scopes = scopes.borrow_mut();
            let found = if scopes.len() >= depth {
                std::mem::take(&mut scopes[depth - 1])
            } else {
                HashMap::new()
            };
            scopes.truncate(depth - 1);
            found
        })
    }
}

/// The codes counted so far in the innermost open scope on this thread, as
/// `(unmapped, guessed)`, summed over its fonts: a form's share of a page's
/// counts is the difference across it.
pub(crate) fn open_scope_code_counts() -> (u32, u32) {
    CID_GUESS_SCOPES.with(|scopes| {
        scopes.borrow().last().map_or((0, 0), |top| {
            top.values().fold((0u32, 0u32), |(u, g), r| {
                (u.saturating_add(r.unmapped_codes), g.saturating_add(r.guessed_codes))
            })
        })
    })
}

/// Add codes counted earlier (a cached form shown again without decoding) to
/// the innermost open scope on this thread, so a form enclosing the replay
/// counts them as its own. Kept under a name no font has; no report is made
/// for it.
pub(crate) fn add_to_open_scope(unmapped: u32, guessed: u32) {
    CID_GUESS_SCOPES.with(|scopes| {
        if let Some(top) = scopes.borrow_mut().last_mut() {
            let seen = top.entry(REPLAYED_CODES.to_string()).or_default();
            seen.unmapped_codes = seen.unmapped_codes.saturating_add(unmapped);
            seen.guessed_codes = seen.guessed_codes.saturating_add(guessed);
        }
    });
}

/// The scope key under which codes replayed from a cache are counted.
pub(crate) const REPLAYED_CODES: &str = "\u{0}replayed";

impl Drop for CidGuessScope {
    fn drop(&mut self) {
        if self.open {
            Self::close(self.depth);
        }
    }
}

pub(crate) fn glyph_name_to_unicode(glyph_name: &str) -> Option<char> {
    // Priority 1: Adobe Glyph List (AGL) lookup - O(1) with perfect hash
    // PDF Spec: ISO 32000-1:2008, Section 9.10.2
    if let Some(&unicode_char) = super::adobe_glyph_list::ADOBE_GLYPH_LIST.get(glyph_name) {
        return Some(unicode_char);
    }

    // Priority 1b: Extended glyph names from TeX/math fonts (MSAM, MSBM, etc.)
    // These are well-known glyph names not in the standard AGL but common in
    // academic/mathematical PDFs generated by TeX/LaTeX.
    if let Some(&unicode_char) = TEX_MATH_GLYPH_NAMES.get(glyph_name) {
        return Some(unicode_char);
    }

    // Priority 2: Parse "uniXXXX" format (e.g., uni0041 -> A)
    // Common in custom fonts and font subsets
    if glyph_name.starts_with("uni") && glyph_name.len() == 7 {
        if let Ok(code_point) = u32::from_str_radix(&glyph_name[3..], 16) {
            if let Some(c) = char::from_u32(code_point) {
                return Some(c);
            }
        }
    }

    // Priority 3: Parse "uXXXX" format (e.g., u0041 -> A)
    // Alternative format used by some PDF generators
    if glyph_name.starts_with('u') && glyph_name.len() >= 5 {
        if let Ok(code_point) = u32::from_str_radix(&glyph_name[1..], 16) {
            if let Some(c) = char::from_u32(code_point) {
                return Some(c);
            }
        }
    }

    // A name joined by underscores (`f_f_i`, `T_h`) names a sequence of
    // characters (AGL specification section 2), which a single `char` cannot
    // hold. It is answered by `glyph_name_to_unicode_string`; keeping its
    // first component here would read `f_f_i` as `f`.
    if glyph_name.contains('_') {
        return None;
    }

    // Priority 5 (follow-up): delegate to the unified fallback chain
    // in `character_mapper::glyph_name_to_unicode`. The newer chain adds:
    //   - Variant-suffix stripping (`A.sc`, `bullet.alt`, `fi.001`) — common in
    //     subset fonts where producers append stylistic-variant tags.
    //   - Stricter `uniXXXX` (exactly 4 hex, no control chars) and `uXXXXX`
    //     (4..6 hex, no surrogates, no control chars) validation.
    // This brings simple-font / Type1 / CFF / Differences-array callers (which
    // route through this `font_dict::glyph_name_to_unicode` entry) onto the
    // same fallback chain as the Type0 Identity-H path. Inline-
    // image font streams (PDF spec §8.9.7) that resolve glyph names by this
    // path inherit the same behaviour transparently — no separate inline-image
    // codepath exists in this crate; inline images per spec carry only image
    // data, but any future inline-image font-resolution callsite will use this
    // unified chain by construction.
    if let Some(unicode_str) = super::character_mapper::glyph_name_to_unicode(glyph_name) {
        // The newer chain returns `String` (to allow multi-codepoint AGL
        // entries like ligatures, though current AGL values are all single
        // BMP codepoints). For the legacy `Option<char>` surface we only
        // forward if the result is exactly one `char` — multi-codepoint
        // results are handled by `glyph_name_to_unicode_string` below.
        let mut chars = unicode_str.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            return Some(c);
        }
    }

    // Last of all: an all-decimal glyph name, read as a character code.
    //
    // **This is a producer convention adopted on judgement, not a spec rule**,
    // and the issue that reports it says so. `/65` is in no standard set —
    // Annex D's Latin, Expert, Symbol and ZapfDingbats sets are the predefined
    // ones (`pdf.md:41281` ff.) — and §9.10.2's `/Differences` tier
    // (`pdf.md:19962`) is explicitly conditioned on an array that "includes
    // only character names taken from the Adobe standard Latin character set
    // and the set of named characters in the Symbol font", which `/65` fails.
    // The §9.10.2 algorithm therefore terminates with no mapping, and
    // `pdf.md:18405`'s "a conforming reader may supply a mapping of its
    // choosing" is scoped to §9.6.6.4 TrueType glyph selection, so it does not
    // authorise this either. It is our decision, recorded as one.
    //
    // **The placement is the safety argument.** Every standard table above has
    // already been consulted, so a legitimately-named glyph can never be
    // reinterpreted as a number: `/one` is U+0031 through the AGL long before
    // reaching here, not U+0001.
    //
    // Without it the name resolves to `None`, the code is never inserted into
    // `encoding_map`, decode misses every tier, and `resolve_char` hands the
    // *character code* to `fallback_char_to_unicode` — so a `/Differences`
    // beginning `[0 /65 /99 …]` emits codes 0, 1, 2 … as characters. That is
    // why the reported symptom reads as control soup rather than as mis-mapped
    // letters, and it is the same emission path as an earlier defect.
    //
    // Only `gNN`, `cidNN` and `indexNN` are deliberately **not** handled: those
    // name a glyph *index*, which is a different question with a different
    // answer, and inferring a character from one would be a guess about the
    // font's internal ordering.
    //
    // A simple font's character code is one byte (§9.6.1), so a name past
    // 255 is no character code of the font: a four-digit name such as
    // `/3001`, read as decimal, is a letter of a script the font never
    // drew. Such a name is declined like any other unknown one.
    if !glyph_name.is_empty() && glyph_name.bytes().all(|b| b.is_ascii_digit()) {
        if let Some(c) = glyph_name
            .parse::<u32>()
            .ok()
            .filter(|&code| code <= 0xFF)
            .and_then(char::from_u32)
        {
            // An inferred mapping to a control character is never what a
            // producer meant, and emitting one is the defect fixed at the
            // span level. Decline rather than infer.
            if !c.is_control() && !crate::fonts::unicode_decode::is_unicode_noncharacter(c as u32) {
                log::debug!("Glyph name '{glyph_name}' read as character code U+{:04X}", c as u32);
                return Some(c);
            }
        }
    }

    // Unknown glyph name - not in AGL and not a recognized format
    log::debug!("Unknown glyph name not in Adobe Glyph List: '{}'", glyph_name);
    None
}

/// The glyph index a subsetter's placeholder glyph name carries: `g3`,
/// `glyph3`, `G3` or `index3` → 3. `None` for any other name, including a
/// bare number or one of these prefixes with no digits.
pub(crate) fn glyph_index_from_name(name: &str) -> Option<u16> {
    let digits = ["glyph", "index", "g", "G"]
        .iter()
        .find_map(|prefix| name.strip_prefix(prefix))?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// The Windows core TrueType family a font name (without a subset tag) is one
/// of the four faces of, in the spellings producers write: `Arial`,
/// `ArialMT`, `Arial,Bold`, `Arial-BoldItalicMT`, `TimesNewRomanPS-BoldMT`.
/// `None` for any other style word, which may name a face of other widths.
fn core_truetype_family(name: &str) -> Option<&'static str> {
    let (family, style) = name.split_once([',', '-']).unwrap_or((name, ""));
    let style = style.strip_suffix("MT").unwrap_or(style);
    if !matches!(style, "" | "Regular" | "Bold" | "Italic" | "BoldItalic") {
        return None;
    }
    let family = family.strip_suffix("MT").unwrap_or(family);
    let family = family.strip_suffix("PS").unwrap_or(family);
    ["Arial", "TimesNewRoman", "CourierNew"]
        .into_iter()
        .find(|known| *known == family)
}

/// Whether a /BaseFont names a face of the Windows core TrueType families
/// Arial, Times New Roman or Courier New, past any subset tag and the style
/// after a comma or hyphen (`TimesNewRoman,Bold`, `ArialMT`,
/// `CourierNewPS-BoldMT`).
fn names_a_core_truetype_face(base_font: &str) -> bool {
    let name = crate::fonts::unicode_decode::strip_subset_tag(base_font);
    let family = name.split([',', '-']).next().unwrap_or(name);
    let family = family.strip_suffix("MT").unwrap_or(family);
    let family = family.strip_suffix("PS").unwrap_or(family);
    matches!(family, "Arial" | "TimesNewRoman" | "CourierNew")
}

/// Resolve a glyph name to a Unicode string, handling names that stand for
/// several characters.
///
/// Like `glyph_name_to_unicode`, and also, per the Adobe Glyph List
/// specification section 2: the part of the name before its first period is
/// split at underscores and each component maps on its own, the results
/// concatenated (`f_f_i` → "ffi", `T_h.alt` → "Th"); a `uni` component may
/// carry several groups of four hex digits (`uni00660069` → "fi"). A name
/// any component of which has no mapping gives `None`: a partial reading
/// would be a plausible but wrong text.
pub(crate) fn glyph_name_to_unicode_string(glyph_name: &str) -> Option<String> {
    // Try single char lookup first
    if let Some(ch) = glyph_name_to_unicode(glyph_name) {
        return Some(ch.to_string());
    }

    let base = glyph_name.split('.').next().unwrap_or(glyph_name);
    if !base.is_empty() && (base.contains('_') || base.starts_with("uni")) {
        // Every component must map; a name with one that does not is left
        // to the fallback below, not cut short.
        let joined: Option<String> = base
            .split('_')
            .map(|part| {
                uni_component_sequence(part)
                    .or_else(|| glyph_name_to_unicode(part).map(String::from))
            })
            .collect();
        if let Some(result) = joined.filter(|r| !r.is_empty()) {
            return Some(result);
        }
    }

    // Final fallback (follow-up): unified chain — variant-suffix
    // stripping + strict uniXXXX / uXXXXX synth. Returns the full `String` shape
    // (multi-codepoint AGL entries are forwarded unchanged).
    super::character_mapper::glyph_name_to_unicode(glyph_name)
}

/// The entries of a code → text map that are one character each.
pub(crate) fn single_char_entries(map: &HashMap<u8, String>) -> HashMap<u8, char> {
    map.iter()
        .filter_map(|(&code, text)| {
            let mut chars = text.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => Some((code, c)),
                _ => None,
            }
        })
        .collect()
}

/// The entries of a code → text map that are several characters each: the
/// codes of compound glyph names.
fn multi_char_entries(map: &HashMap<u8, String>) -> HashMap<u8, String> {
    map.iter()
        .filter(|(_, text)| text.chars().nth(1).is_some())
        .map(|(&code, text)| (code, text.clone()))
        .collect()
}

/// The characters of a `uni` glyph-name component carrying one or more
/// groups of four hex digits (AGL specification section 2): `uni0041` → "A",
/// `uni00660069` → "fi". `None` when the digits are not whole groups, or a
/// group is a surrogate or a control character.
fn uni_component_sequence(component: &str) -> Option<String> {
    let hex = component.strip_prefix("uni")?;
    if hex.is_empty() || !hex.len().is_multiple_of(4) || !hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return None;
    }
    let mut out = String::new();
    for i in (0..hex.len()).step_by(4) {
        let cp = u32::from_str_radix(&hex[i..i + 4], 16).ok()?;
        let c = char::from_u32(cp).filter(|c| !c.is_control())?;
        out.push(c);
    }
    Some(out)
}

/// AGL Unicode for the closed set of punctuation glyph names that the Item 1
/// fix recovers (ISO 32000-1 §9.10.2(a)+(b)). Restricted deliberately to these
/// four names — generalising to all AGL names would re-introduce regression risk
/// against fonts whose ToUnicode is genuinely authoritative.
///
/// `period`→`"."`, `comma`→`","`, `hyphen`→`"-"`, `minus`→`"\u{2212}"`;
/// anything else → `None`.
fn punctuation_unicode_for_glyph_name(name: &str) -> Option<&'static str> {
    match name {
        "period" => Some("."),
        "comma" => Some(","),
        // Annex D note 5 (`docs/spec/pdf.md:41814`): WinAnsiEncoding duplicates
        // the hyphen at octal 255 (0xAD), and "it shall be typographically the
        // same as hyphen". Producers spell that glyph several ways; all of them
        // are the same mark.
        "hyphen" | "sfthyphen" | "softhyphen" | "uni00AD" => Some("-"),
        "minus" => Some("\u{2212}"),
        _ => None,
    }
}

/// True iff `s` is a single character that is a "non-sensible symbol" — i.e. a
/// symbol/arrow/math glyph that is clearly not the punctuation a `period`/
/// `comma`/`hyphen`/`minus` glyph name denotes. This gates the Item 1
/// interceptions so they fire only when an upstream decode produced a wrong
/// symbol (e.g. U+00AC `¬` or an arrow/math char) for a punctuation-named code.
///
/// Covers the Latin-1 supplement symbol range (U+00A1..=U+00BF, which includes
/// U+00AC `¬`) and the arrow/math/symbol blocks (U+2190..=U+2BFF). Returns
/// `false` for `.`, `,`, `-`, ASCII digits, and any alphabetic letter.
fn is_non_sensible_symbol(s: &str) -> bool {
    let mut chars = s.chars();
    let (Some(c), None) = (chars.next(), chars.next()) else {
        // Empty or multi-char strings are not single non-sensible symbols.
        return false;
    };
    // Sensible by construction: letters and ASCII digits/punctuation.
    if c.is_alphabetic() || c.is_ascii_digit() || c.is_ascii_punctuation() {
        return false;
    }
    let cp = c as u32;
    // Latin-1 supplement symbol range (¬ = U+00AC, etc.) and the
    // arrow / mathematical-operator / misc-symbol blocks.
    matches!(cp, 0x00A1..=0x00BF | 0x2190..=0x2BFF)
}

// Removed old implementation - replaced with compact AGL lookup above
// Old code: ~350 lines of match arms with ~200 hardcoded glyphs
// New code: 4281 glyphs from official Adobe Glyph List via perfect hash map
#[allow(dead_code)]
fn _old_glyph_name_to_unicode_removed() {
    // This function body intentionally left empty.
    // The old match-based implementation has been replaced with
    // a lookup in the complete Adobe Glyph List static map.
    // See super::adobe_glyph_list::ADOBE_GLYPH_LIST for the new implementation.
}

// Old implementation removed - was 350+ lines of hardcoded match arms
// Now using complete Adobe Glyph List with 4281 entries from adobe_glyph_list module

/// Check if a character is a ligature.
///
/// This function identifies Unicode ligature characters (U+FB00 to U+FB06)
/// that are commonly used in PDFs for typographic ligatures.
///
/// # Arguments
///
/// * `c` - The character to check
///
/// # Returns
///
/// `true` if the character is a ligature, `false` otherwise.
///
/// # Examples
///
/// ```ignore
/// # use pdf_oxide::fonts::font_dict::is_ligature_char;
/// assert_eq!(is_ligature_char('ﬁ'), true); // U+FB01
/// assert_eq!(is_ligature_char('ﬂ'), true); // U+FB02
/// assert_eq!(is_ligature_char('A'), false);
/// ```ignore
fn is_ligature_char(c: char) -> bool {
    matches!(
        c,
        'ﬀ' |  // ff  - U+FB00
        'ﬁ' |  // fi  - U+FB01
        'ﬂ' |  // fl  - U+FB02
        'ﬃ' |  // ffi - U+FB03
        'ﬄ' |  // ffl - U+FB04
        'ﬅ' |  // st (long s + t) - U+FB05
        'ﬆ' // st - U+FB06
    )
}

/// Expand a ligature character to its ASCII equivalent.
///
/// This function handles the Unicode ligature characters (U+FB00 to U+FB06)
/// and expands them to their multi-character ASCII equivalents.
///
/// # Arguments
///
/// * `c` - The character to potentially expand
///
/// # Returns
///
/// The expanded string if `c` is a ligature, None otherwise.
///
/// # Examples
///
/// ```ignore
/// # use pdf_oxide::fonts::font_dict::expand_ligature_char;
/// assert_eq!(expand_ligature_char('ﬁ'), Some("fi"));
/// assert_eq!(expand_ligature_char('ﬂ'), Some("fl"));
/// assert_eq!(expand_ligature_char('A'), None);
/// ```ignore
fn expand_ligature_char(c: char) -> Option<&'static str> {
    match c {
        'ﬀ' => Some("ff"),  // U+FB00
        'ﬁ' => Some("fi"),  // U+FB01
        'ﬂ' => Some("fl"),  // U+FB02
        'ﬃ' => Some("ffi"), // U+FB03
        'ﬄ' => Some("ffl"), // U+FB04
        'ﬅ' => Some("st"),  // U+FB05 (long s + t)
        'ﬆ' => Some("st"),  // U+FB06
        _ => None,
    }
}

/// The Unicode character a code denotes in the Symbol font's built-in
/// encoding (ISO 32000-1:2008 Annex D.5), or `None` for a code the encoding
/// leaves unused (0x00–0x1F, 0x7F–0x9F, 0xF0, 0xFF).
///
/// Generated from Annex D.5's code-to-glyph-name table, each name mapped by
/// the Adobe Glyph List, with two departures made for text extraction: the
/// Greek `Delta`, `Omega` and `mu` stay Greek letters (Adobe's Symbol-to-
/// Unicode table does the same) rather than the increment, ohm and micro
/// signs, and the glyphs the AGL puts in the private use area — the serif
/// and sans-serif ©®™, and the bracket, brace, integral and arrow pieces — map
/// to the characters they draw (©®™, U+239B–U+23AD, U+23AE, U+23D0, U+23AF,
/// and U+203E for `radicalex`).
fn symbol_encoding_lookup(code: u8) -> Option<char> {
    match code {
        0x20 => Some('\u{0020}'), // space
        0x21 => Some('\u{0021}'), // exclam
        0x22 => Some('\u{2200}'), // universal
        0x23 => Some('\u{0023}'), // numbersign
        0x24 => Some('\u{2203}'), // existential
        0x25 => Some('\u{0025}'), // percent
        0x26 => Some('\u{0026}'), // ampersand
        0x27 => Some('\u{220B}'), // suchthat
        0x28 => Some('\u{0028}'), // parenleft
        0x29 => Some('\u{0029}'), // parenright
        0x2A => Some('\u{2217}'), // asteriskmath
        0x2B => Some('\u{002B}'), // plus
        0x2C => Some('\u{002C}'), // comma
        0x2D => Some('\u{2212}'), // minus
        0x2E => Some('\u{002E}'), // period
        0x2F => Some('\u{002F}'), // slash
        0x30 => Some('\u{0030}'), // zero
        0x31 => Some('\u{0031}'), // one
        0x32 => Some('\u{0032}'), // two
        0x33 => Some('\u{0033}'), // three
        0x34 => Some('\u{0034}'), // four
        0x35 => Some('\u{0035}'), // five
        0x36 => Some('\u{0036}'), // six
        0x37 => Some('\u{0037}'), // seven
        0x38 => Some('\u{0038}'), // eight
        0x39 => Some('\u{0039}'), // nine
        0x3A => Some('\u{003A}'), // colon
        0x3B => Some('\u{003B}'), // semicolon
        0x3C => Some('\u{003C}'), // less
        0x3D => Some('\u{003D}'), // equal
        0x3E => Some('\u{003E}'), // greater
        0x3F => Some('\u{003F}'), // question
        0x40 => Some('\u{2245}'), // congruent
        0x41 => Some('\u{0391}'), // Alpha
        0x42 => Some('\u{0392}'), // Beta
        0x43 => Some('\u{03A7}'), // Chi
        0x44 => Some('\u{0394}'), // Delta
        0x45 => Some('\u{0395}'), // Epsilon
        0x46 => Some('\u{03A6}'), // Phi
        0x47 => Some('\u{0393}'), // Gamma
        0x48 => Some('\u{0397}'), // Eta
        0x49 => Some('\u{0399}'), // Iota
        0x4A => Some('\u{03D1}'), // theta1
        0x4B => Some('\u{039A}'), // Kappa
        0x4C => Some('\u{039B}'), // Lambda
        0x4D => Some('\u{039C}'), // Mu
        0x4E => Some('\u{039D}'), // Nu
        0x4F => Some('\u{039F}'), // Omicron
        0x50 => Some('\u{03A0}'), // Pi
        0x51 => Some('\u{0398}'), // Theta
        0x52 => Some('\u{03A1}'), // Rho
        0x53 => Some('\u{03A3}'), // Sigma
        0x54 => Some('\u{03A4}'), // Tau
        0x55 => Some('\u{03A5}'), // Upsilon
        0x56 => Some('\u{03C2}'), // sigma1
        0x57 => Some('\u{03A9}'), // Omega
        0x58 => Some('\u{039E}'), // Xi
        0x59 => Some('\u{03A8}'), // Psi
        0x5A => Some('\u{0396}'), // Zeta
        0x5B => Some('\u{005B}'), // bracketleft
        0x5C => Some('\u{2234}'), // therefore
        0x5D => Some('\u{005D}'), // bracketright
        0x5E => Some('\u{22A5}'), // perpendicular
        0x5F => Some('\u{005F}'), // underscore
        0x60 => Some('\u{203E}'), // radicalex
        0x61 => Some('\u{03B1}'), // alpha
        0x62 => Some('\u{03B2}'), // beta
        0x63 => Some('\u{03C7}'), // chi
        0x64 => Some('\u{03B4}'), // delta
        0x65 => Some('\u{03B5}'), // epsilon
        0x66 => Some('\u{03C6}'), // phi
        0x67 => Some('\u{03B3}'), // gamma
        0x68 => Some('\u{03B7}'), // eta
        0x69 => Some('\u{03B9}'), // iota
        0x6A => Some('\u{03D5}'), // phi1
        0x6B => Some('\u{03BA}'), // kappa
        0x6C => Some('\u{03BB}'), // lambda
        0x6D => Some('\u{03BC}'), // mu
        0x6E => Some('\u{03BD}'), // nu
        0x6F => Some('\u{03BF}'), // omicron
        0x70 => Some('\u{03C0}'), // pi
        0x71 => Some('\u{03B8}'), // theta
        0x72 => Some('\u{03C1}'), // rho
        0x73 => Some('\u{03C3}'), // sigma
        0x74 => Some('\u{03C4}'), // tau
        0x75 => Some('\u{03C5}'), // upsilon
        0x76 => Some('\u{03D6}'), // omega1
        0x77 => Some('\u{03C9}'), // omega
        0x78 => Some('\u{03BE}'), // xi
        0x79 => Some('\u{03C8}'), // psi
        0x7A => Some('\u{03B6}'), // zeta
        0x7B => Some('\u{007B}'), // braceleft
        0x7C => Some('\u{007C}'), // bar
        0x7D => Some('\u{007D}'), // braceright
        0x7E => Some('\u{223C}'), // similar
        0xA0 => Some('\u{20AC}'), // Euro
        0xA1 => Some('\u{03D2}'), // Upsilon1
        0xA2 => Some('\u{2032}'), // minute
        0xA3 => Some('\u{2264}'), // lessequal
        0xA4 => Some('\u{2044}'), // fraction
        0xA5 => Some('\u{221E}'), // infinity
        0xA6 => Some('\u{0192}'), // florin
        0xA7 => Some('\u{2663}'), // club
        0xA8 => Some('\u{2666}'), // diamond
        0xA9 => Some('\u{2665}'), // heart
        0xAA => Some('\u{2660}'), // spade
        0xAB => Some('\u{2194}'), // arrowboth
        0xAC => Some('\u{2190}'), // arrowleft
        0xAD => Some('\u{2191}'), // arrowup
        0xAE => Some('\u{2192}'), // arrowright
        0xAF => Some('\u{2193}'), // arrowdown
        0xB0 => Some('\u{00B0}'), // degree
        0xB1 => Some('\u{00B1}'), // plusminus
        0xB2 => Some('\u{2033}'), // second
        0xB3 => Some('\u{2265}'), // greaterequal
        0xB4 => Some('\u{00D7}'), // multiply
        0xB5 => Some('\u{221D}'), // proportional
        0xB6 => Some('\u{2202}'), // partialdiff
        0xB7 => Some('\u{2022}'), // bullet
        0xB8 => Some('\u{00F7}'), // divide
        0xB9 => Some('\u{2260}'), // notequal
        0xBA => Some('\u{2261}'), // equivalence
        0xBB => Some('\u{2248}'), // approxequal
        0xBC => Some('\u{2026}'), // ellipsis
        0xBD => Some('\u{23D0}'), // arrowvertex
        0xBE => Some('\u{23AF}'), // arrowhorizex
        0xBF => Some('\u{21B5}'), // carriagereturn
        0xC0 => Some('\u{2135}'), // aleph
        0xC1 => Some('\u{2111}'), // Ifraktur
        0xC2 => Some('\u{211C}'), // Rfraktur
        0xC3 => Some('\u{2118}'), // weierstrass
        0xC4 => Some('\u{2297}'), // circlemultiply
        0xC5 => Some('\u{2295}'), // circleplus
        0xC6 => Some('\u{2205}'), // emptyset
        0xC7 => Some('\u{2229}'), // intersection
        0xC8 => Some('\u{222A}'), // union
        0xC9 => Some('\u{2283}'), // propersuperset
        0xCA => Some('\u{2287}'), // reflexsuperset
        0xCB => Some('\u{2284}'), // notsubset
        0xCC => Some('\u{2282}'), // propersubset
        0xCD => Some('\u{2286}'), // reflexsubset
        0xCE => Some('\u{2208}'), // element
        0xCF => Some('\u{2209}'), // notelement
        0xD0 => Some('\u{2220}'), // angle
        0xD1 => Some('\u{2207}'), // gradient
        0xD2 => Some('\u{00AE}'), // registerserif
        0xD3 => Some('\u{00A9}'), // copyrightserif
        0xD4 => Some('\u{2122}'), // trademarkserif
        0xD5 => Some('\u{220F}'), // product
        0xD6 => Some('\u{221A}'), // radical
        0xD7 => Some('\u{22C5}'), // dotmath
        0xD8 => Some('\u{00AC}'), // logicalnot
        0xD9 => Some('\u{2227}'), // logicaland
        0xDA => Some('\u{2228}'), // logicalor
        0xDB => Some('\u{21D4}'), // arrowdblboth
        0xDC => Some('\u{21D0}'), // arrowdblleft
        0xDD => Some('\u{21D1}'), // arrowdblup
        0xDE => Some('\u{21D2}'), // arrowdblright
        0xDF => Some('\u{21D3}'), // arrowdbldown
        0xE0 => Some('\u{25CA}'), // lozenge
        0xE1 => Some('\u{2329}'), // angleleft
        0xE2 => Some('\u{00AE}'), // registersans
        0xE3 => Some('\u{00A9}'), // copyrightsans
        0xE4 => Some('\u{2122}'), // trademarksans
        0xE5 => Some('\u{2211}'), // summation
        0xE6 => Some('\u{239B}'), // parenlefttp
        0xE7 => Some('\u{239C}'), // parenleftex
        0xE8 => Some('\u{239D}'), // parenleftbt
        0xE9 => Some('\u{23A1}'), // bracketlefttp
        0xEA => Some('\u{23A2}'), // bracketleftex
        0xEB => Some('\u{23A3}'), // bracketleftbt
        0xEC => Some('\u{23A7}'), // bracelefttp
        0xED => Some('\u{23A8}'), // braceleftmid
        0xEE => Some('\u{23A9}'), // braceleftbt
        0xEF => Some('\u{23AA}'), // braceex
        0xF1 => Some('\u{232A}'), // angleright
        0xF2 => Some('\u{222B}'), // integral
        0xF3 => Some('\u{2320}'), // integraltp
        0xF4 => Some('\u{23AE}'), // integralex
        0xF5 => Some('\u{2321}'), // integralbt
        0xF6 => Some('\u{239E}'), // parenrighttp
        0xF7 => Some('\u{239F}'), // parenrightex
        0xF8 => Some('\u{23A0}'), // parenrightbt
        0xF9 => Some('\u{23A4}'), // bracketrighttp
        0xFA => Some('\u{23A5}'), // bracketrightex
        0xFB => Some('\u{23A6}'), // bracketrightbt
        0xFC => Some('\u{23AB}'), // bracerighttp
        0xFD => Some('\u{23AC}'), // bracerightmid
        0xFE => Some('\u{23AD}'), // bracerightbt
        _ => None,
    }
}

/// Look up a character in the ZapfDingbats built-in encoding.
///
/// ISO 32000-1:2008 Annex D.6, "ZapfDingbats Set and Encoding"; the table is
/// [`super::zapf_dingbats::ZAPF_DINGBATS`]. A hand-kept copy that lived here
/// stopped at octal 172 and had the geometric shapes of octal 154–172 one
/// glyph off.
fn zapf_dingbats_encoding_lookup(code: u8) -> Option<char> {
    super::zapf_dingbats::unicode_for_code(code)
}

/// May a CID be emitted as the Unicode character its numeric value names?
///
/// The three CID-as-Unicode arms above all answer "the producer assigned
/// CID == codepoint", which is a real and common convention. It is not a
/// licence to emit whatever `char::from_u32` accepts: `char` is a Unicode
/// *scalar value*, which rejects surrogates and anything above U+10FFFF and
/// **nothing else**.
///
/// Two classes have to be excluded, for different reasons:
///
/// - **Control characters** (bar the space, which producers routinely omit
///   from `/ToUnicode` and which is reliably U+0020). A control is not text.
/// - **Noncharacters** — permanently reserved by Unicode, never for
///   interchange, and excluded from XML 1.0's `Char` production, so one of them
///   makes the whole `.html` surface unparseable by a conforming reader.
///
/// One predicate for all three arms, so a fourth cannot drift from them — which
/// is how the noncharacter case survived the control-character case being fixed.
/// U+FFFD, the character a code with no Unicode mapping extracts as.
const REPLACEMENT_CHARACTER: char = '\u{FFFD}';

/// Whether `cids` (CID 0 left out) are exactly 1..=N for some N, each below
/// `glyph_count`: the glyph indices of a subset renumbered from 1.
fn cids_number_glyphs_densely_from_one(cids: impl Iterator<Item = u16>, glyph_count: u16) -> bool {
    let mut count = 0usize;
    let mut max = 0u16;
    for cid in cids {
        count += 1;
        max = max.max(cid);
    }
    count > 0 && usize::from(max) == count && max < glyph_count
}

fn cid_is_emittable_as_unicode(c: char) -> bool {
    (!c.is_control() || c == ' ')
        && !crate::fonts::unicode_decode::is_unicode_noncharacter(c as u32)
}

/// The Unicode character a PDFDocEncoding byte denotes (ISO 32000-1:2008
/// Annex D.3, Table D.2), or `None` for a code the table marks Undefined.
///
/// PDFDocEncoding is not ASCII plus Latin-1: 0x18–0x1F are the spacing
/// accents, 0xA0 is the euro sign, and the C0 controls other than tab, line
/// feed and carriage return, 0x7F, 0x9F and 0xAD are Undefined.
pub fn pdfdoc_encoding_lookup(code: u8) -> Option<char> {
    match code {
        // Tab, line feed and carriage return are the only C0 codes defined.
        0x09 | 0x0A | 0x0D => Some(code as char),
        0x00..=0x17 => None,
        0x18 => Some('\u{02D8}'), // breve
        0x19 => Some('\u{02C7}'), // caron
        0x1A => Some('\u{02C6}'), // circumflex
        0x1B => Some('\u{02D9}'), // dotaccent
        0x1C => Some('\u{02DD}'), // hungarumlaut
        0x1D => Some('\u{02DB}'), // ogonek
        0x1E => Some('\u{02DA}'), // ring
        0x1F => Some('\u{02DC}'), // tilde
        0x20..=0x7E => Some(code as char),
        0x7F => None,

        // PDFDocEncoding special range (128-159)
        0x80 => Some('•'),        // bullet
        0x81 => Some('†'),        // dagger
        0x82 => Some('‡'),        // daggerdbl
        0x83 => Some('…'),        // ellipsis
        0x84 => Some('—'),        // emdash
        0x85 => Some('–'),        // endash
        0x86 => Some('ƒ'),        // florin
        0x87 => Some('⁄'),        // fraction
        0x88 => Some('‹'),        // guilsinglleft
        0x89 => Some('›'),        // guilsinglright
        0x8A => Some('−'),        // minus (different from hyphen!)
        0x8B => Some('‰'),        // perthousand
        0x8C => Some('„'),        // quotedblbase
        0x8D => Some('\u{201C}'), // quotedblleft
        0x8E => Some('\u{201D}'), // quotedblright
        0x8F => Some('\u{2018}'), // quoteleft (left single quotation mark)
        0x90 => Some('\u{2019}'), // quoteright (right single quotation mark)
        0x91 => Some('‚'),        // quotesinglbase
        0x92 => Some('™'),        // trademark
        0x93 => Some('ﬁ'),        // fi ligature
        0x94 => Some('ﬂ'),        // fl ligature
        0x95 => Some('Ł'),        // Lslash
        0x96 => Some('Œ'),        // OE
        0x97 => Some('Š'),        // Scaron
        0x98 => Some('Ÿ'),        // Ydieresis
        0x99 => Some('Ž'),        // Zcaron
        0x9A => Some('ı'),        // dotlessi
        0x9B => Some('ł'),        // lslash
        0x9C => Some('œ'),        // oe
        0x9D => Some('š'),        // scaron
        0x9E => Some('ž'),        // zcaron
        0x9F => None,             // undefined

        0xA0 => Some('\u{20AC}'), // Euro
        0xAD => None,
        // The rest of 0xA1-0xFF is ISO Latin-1.
        0xA1..=0xFF => Some(code as char),
    }
}

/// Look up a character in a standard PDF encoding.
///
/// This function provides support for standard PDF encodings including
/// PDFDocEncoding, WinAnsiEncoding, StandardEncoding, and MacRomanEncoding.
///
/// # Arguments
///
/// * `encoding` - The encoding name (e.g., "WinAnsiEncoding", "PDFDocEncoding")
/// * `code` - The character code (0-255)
///
/// # Returns
///
/// Whether an embedded font program's built-in `/Encoding` (`prog_enc`,
/// code→char) looks like a re-indexed subset **cipher** rather than a
/// meaningful text encoding to overlay on the producer-declared named base
/// `std_name`.
///
/// A real encoding (a few non-standard slots over a named base, e.g. space at
/// 0xCA) agrees with the named base on most of the codes they share; a subset
/// cipher — the font's own arbitrary glyph ordering — agrees on almost none,
/// and overlaying it would rewrite every mapped code into mojibake. Decide by
/// agreement: of the codes present in both, fewer than half resolving to the
/// same character means cipher. Empty overlap is treated as NOT a cipher (no
/// evidence either way; keep the prior overlay behaviour).
fn builtin_encoding_looks_like_cipher(prog_enc: &HashMap<u8, char>, std_name: &str) -> bool {
    let (mut agree, mut overlap) = (0u32, 0u32);
    #[expect(clippy::iter_over_hash_type, reason = "counts only")]
    for (&code, &ch) in prog_enc {
        if let Some(us) = standard_encoding_lookup(std_name, code) {
            if let Some(sc) = us.chars().next() {
                overlap += 1;
                if sc == ch {
                    agree += 1;
                }
            }
        }
    }
    overlap > 0 && (agree as f32 / overlap as f32) < 0.5
}

/// ISO 32000-1 Annex D.4: the codes of MacExpertEncoding and the expert
/// glyph each selects.
const MAC_EXPERT_ENCODING: &[(u8, &str)] = &[
    (0o040, "space"),
    (0o041, "exclamsmall"),
    (0o042, "Hungarumlautsmall"),
    (0o043, "centoldstyle"),
    (0o044, "dollaroldstyle"),
    (0o045, "dollarsuperior"),
    (0o046, "ampersandsmall"),
    (0o047, "Acutesmall"),
    (0o050, "parenleftsuperior"),
    (0o051, "parenrightsuperior"),
    (0o052, "twodotenleader"),
    (0o053, "onedotenleader"),
    (0o054, "comma"),
    (0o055, "hyphen"),
    (0o056, "period"),
    (0o057, "fraction"),
    (0o060, "zerooldstyle"),
    (0o061, "oneoldstyle"),
    (0o062, "twooldstyle"),
    (0o063, "threeoldstyle"),
    (0o064, "fouroldstyle"),
    (0o065, "fiveoldstyle"),
    (0o066, "sixoldstyle"),
    (0o067, "sevenoldstyle"),
    (0o070, "eightoldstyle"),
    (0o071, "nineoldstyle"),
    (0o072, "colon"),
    (0o073, "semicolon"),
    (0o075, "threequartersemdash"),
    (0o077, "questionsmall"),
    (0o104, "Ethsmall"),
    (0o107, "onequarter"),
    (0o110, "onehalf"),
    (0o111, "threequarters"),
    (0o112, "oneeighth"),
    (0o113, "threeeighths"),
    (0o114, "fiveeighths"),
    (0o115, "seveneighths"),
    (0o116, "onethird"),
    (0o117, "twothirds"),
    (0o126, "ff"),
    (0o127, "fi"),
    (0o130, "fl"),
    (0o131, "ffi"),
    (0o132, "ffl"),
    (0o133, "parenleftinferior"),
    (0o135, "parenrightinferior"),
    (0o136, "Circumflexsmall"),
    (0o137, "hypheninferior"),
    (0o140, "Gravesmall"),
    (0o141, "Asmall"),
    (0o142, "Bsmall"),
    (0o143, "Csmall"),
    (0o144, "Dsmall"),
    (0o145, "Esmall"),
    (0o146, "Fsmall"),
    (0o147, "Gsmall"),
    (0o150, "Hsmall"),
    (0o151, "Ismall"),
    (0o152, "Jsmall"),
    (0o153, "Ksmall"),
    (0o154, "Lsmall"),
    (0o155, "Msmall"),
    (0o156, "Nsmall"),
    (0o157, "Osmall"),
    (0o160, "Psmall"),
    (0o161, "Qsmall"),
    (0o162, "Rsmall"),
    (0o163, "Ssmall"),
    (0o164, "Tsmall"),
    (0o165, "Usmall"),
    (0o166, "Vsmall"),
    (0o167, "Wsmall"),
    (0o170, "Xsmall"),
    (0o171, "Ysmall"),
    (0o172, "Zsmall"),
    (0o173, "colonmonetary"),
    (0o174, "onefitted"),
    (0o175, "rupiah"),
    (0o176, "Tildesmall"),
    (0o201, "asuperior"),
    (0o202, "centsuperior"),
    (0o207, "Aacutesmall"),
    (0o210, "Agravesmall"),
    (0o211, "Acircumflexsmall"),
    (0o212, "Adieresissmall"),
    (0o213, "Atildesmall"),
    (0o214, "Aringsmall"),
    (0o215, "Ccedillasmall"),
    (0o216, "Eacutesmall"),
    (0o217, "Egravesmall"),
    (0o220, "Ecircumflexsmall"),
    (0o221, "Edieresissmall"),
    (0o222, "Iacutesmall"),
    (0o223, "Igravesmall"),
    (0o224, "Icircumflexsmall"),
    (0o225, "Idieresissmall"),
    (0o226, "Ntildesmall"),
    (0o227, "Oacutesmall"),
    (0o230, "Ogravesmall"),
    (0o231, "Ocircumflexsmall"),
    (0o232, "Odieresissmall"),
    (0o233, "Otildesmall"),
    (0o234, "Uacutesmall"),
    (0o235, "Ugravesmall"),
    (0o236, "Ucircumflexsmall"),
    (0o237, "Udieresissmall"),
    (0o241, "eightsuperior"),
    (0o242, "fourinferior"),
    (0o243, "threeinferior"),
    (0o244, "sixinferior"),
    (0o245, "eightinferior"),
    (0o246, "seveninferior"),
    (0o247, "Scaronsmall"),
    (0o251, "centinferior"),
    (0o252, "twoinferior"),
    (0o254, "Dieresissmall"),
    (0o256, "Caronsmall"),
    (0o257, "osuperior"),
    (0o260, "fiveinferior"),
    (0o262, "commainferior"),
    (0o263, "periodinferior"),
    (0o264, "Yacutesmall"),
    (0o266, "dollarinferior"),
    (0o271, "Thornsmall"),
    (0o273, "nineinferior"),
    (0o274, "zeroinferior"),
    (0o275, "Zcaronsmall"),
    (0o276, "AEsmall"),
    (0o277, "Oslashsmall"),
    (0o300, "questiondownsmall"),
    (0o301, "oneinferior"),
    (0o302, "Lslashsmall"),
    (0o311, "Cedillasmall"),
    (0o317, "OEsmall"),
    (0o320, "figuredash"),
    (0o321, "hyphensuperior"),
    (0o326, "exclamdownsmall"),
    (0o330, "Ydieresissmall"),
    (0o332, "onesuperior"),
    (0o333, "twosuperior"),
    (0o334, "threesuperior"),
    (0o335, "foursuperior"),
    (0o336, "fivesuperior"),
    (0o337, "sixsuperior"),
    (0o340, "sevensuperior"),
    (0o341, "ninesuperior"),
    (0o342, "zerosuperior"),
    (0o344, "esuperior"),
    (0o345, "rsuperior"),
    (0o346, "tsuperior"),
    (0o351, "isuperior"),
    (0o352, "ssuperior"),
    (0o353, "dsuperior"),
    (0o361, "lsuperior"),
    (0o362, "Ogoneksmall"),
    (0o363, "Brevesmall"),
    (0o364, "Macronsmall"),
    (0o365, "bsuperior"),
    (0o366, "nsuperior"),
    (0o367, "msuperior"),
    (0o370, "commasuperior"),
    (0o371, "periodsuperior"),
    (0o372, "Dotaccentsmall"),
    (0o373, "Ringsmall"),
];

/// The glyph name a MacExpertEncoding code selects (Annex D.4).
pub(crate) fn mac_expert_byte_to_name(code: u8) -> Option<&'static str> {
    MAC_EXPERT_ENCODING
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, n)| *n)
}

/// The text of a MacExpertEncoding code (Annex D.1: "Conforming readers
/// shall have a predefined encoding named MacExpertEncoding"). The expert
/// set's small capitals, oldstyle figures and the like sit at Adobe's
/// corporate-use code points U+F7xx, each the expert form of U+00xx —
/// `Asmall` U+F761 is `a`, `centoldstyle` U+F7A2 is `¢` — so they are read
/// as that character; the few at U+F6xx are read by their base glyph name
/// (`Hungarumlautsmall` → `Hungarumlaut`).
fn mac_expert_lookup(code: u8) -> Option<String> {
    let (_, name) = MAC_EXPERT_ENCODING.iter().find(|(c, _)| *c == code)?;
    let ch = glyph_name_to_unicode(name);
    match ch.map(|c| c as u32) {
        Some(cp @ 0xF700..=0xF7FF) => char::from_u32(cp - 0xF700).map(|c| c.to_string()),
        Some(0xE000..=0xF8FF) | None => {
            let base = ["small", "oldstyle", "superior", "inferior"]
                .iter()
                .find_map(|suffix| name.strip_suffix(suffix))?;
            glyph_name_to_unicode(base)
                .filter(|c| !(0xE000..=0xF8FF).contains(&(*c as u32)))
                .map(|c| c.to_string())
        },
        Some(_) => ch.map(|c| c.to_string()),
    }
}

/// The vertical extent, in ems, of the glyph of this name in each of the faces
/// the renderer draws a font with that is neither embedded nor installed.
fn stand_in_ink_extents(name: &str) -> impl Iterator<Item = (f32, f32)> {
    use super::bundled::{DEJAVU_SANS, DEJAVU_SANS_BOLD};
    static FACES: std::sync::LazyLock<Vec<ttf_parser::Face<'static>>> =
        std::sync::LazyLock::new(|| {
            let programs = [DEJAVU_SANS, DEJAVU_SANS_BOLD].into_iter();
            programs
                .filter_map(|program| counted_face_parse(program, 0).ok())
                .collect()
        });
    let character = glyph_name_to_unicode(name);
    FACES.iter().filter_map(move |face| {
        let ink = face.glyph_bounding_box(face.glyph_index(character?)?)?;
        let em = f32::from(face.units_per_em());
        Some((f32::from(ink.y_min) / em, f32::from(ink.y_max) / em))
    })
}

/// The glyph a `cmap` subtable of this platform and encoding gives `code`.
fn gid_in_subtable(
    face: &ttf_parser::Face<'_>,
    platform: ttf_parser::PlatformId,
    encoding: u16,
    code: u32,
) -> Option<u16> {
    let subtables = face.tables().cmap?.subtables;
    subtables
        .into_iter()
        .filter(|s| s.platform_id == platform && s.encoding_id == encoding)
        .find_map(|s| s.glyph_index(code))
        .map(|glyph| glyph.0)
        .filter(|&glyph| glyph != 0)
}

/// The glyph of a name in a TrueType program (ISO 32000-1:2008 §9.6.6.4): by
/// its character in (3,1), by its Mac OS Roman code in (1,0), then by the name
/// itself in `post`.
fn truetype_gid_of_name(face: &ttf_parser::Face<'_>, name: &str) -> Option<u16> {
    use ttf_parser::PlatformId;
    glyph_name_to_unicode(name)
        .and_then(|c| gid_in_subtable(face, PlatformId::Windows, 1, u32::from(c)))
        .or_else(|| {
            (0..=255)
                .find(|&code| super::annex_d_names::mac_roman(code) == Some(name))
                .and_then(|code| gid_in_subtable(face, PlatformId::Macintosh, 0, u32::from(code)))
        })
        .or_else(|| {
            face.glyph_index_by_name(name)
                .map(|glyph| glyph.0)
                .filter(|&glyph| glyph != 0)
        })
}

/// Whether WinAnsiEncoding leaves `code` unused and so maps it to its bullet:
/// "all unused codes greater than 40" octal (ISO 32000-1:2008 Annex D.2,
/// note 3).
pub(crate) fn is_unused_in_win_ansi(code: u8) -> bool {
    code > 0o40 && super::annex_d_names::win_ansi(code).is_none()
}

/// The Unicode string for this character, or None if not in the encoding.
fn standard_encoding_lookup(encoding: &str, code: u8) -> Option<String> {
    match encoding {
        "MacExpertEncoding" => mac_expert_lookup(code),
        "PDFDocEncoding" => {
            // PDFDocEncoding: superset of ISO Latin-1 with special 128-159 range
            pdfdoc_encoding_lookup(code).map(|c| c.to_string())
        },
        "WinAnsiEncoding" => {
            // ASCII printable range (32-126)
            if (32..=126).contains(&code) {
                return Some((code as char).to_string());
            }

            // WinAnsiEncoding extended range (128-255)
            // Based on Windows-1252 encoding
            let unicode = match code {
                0x80 => '\u{20AC}', // Euro sign
                0x82 => '\u{201A}', // Single low-9 quotation mark
                0x83 => '\u{0192}', // Latin small letter f with hook
                0x84 => '\u{201E}', // Double low-9 quotation mark
                0x85 => '\u{2026}', // Horizontal ellipsis
                0x86 => '\u{2020}', // Dagger
                0x87 => '\u{2021}', // Double dagger
                0x88 => '\u{02C6}', // Modifier letter circumflex accent
                0x89 => '\u{2030}', // Per mille sign
                0x8A => '\u{0160}', // Latin capital letter S with caron
                0x8B => '\u{2039}', // Single left-pointing angle quotation mark
                0x8C => '\u{0152}', // Latin capital ligature OE
                0x8E => '\u{017D}', // Latin capital letter Z with caron
                0x91 => '\u{2018}', // Left single quotation mark
                0x92 => '\u{2019}', // Right single quotation mark
                0x93 => '\u{201C}', // Left double quotation mark
                0x94 => '\u{201D}', // Right double quotation mark
                0x95 => '\u{2022}', // Bullet
                0x96 => '\u{2013}', // En dash
                0x97 => '\u{2014}', // Em dash
                0x98 => '\u{02DC}', // Small tilde
                0x99 => '\u{2122}', // Trade mark sign
                0x9A => '\u{0161}', // Latin small letter s with caron
                0x9B => '\u{203A}', // Single right-pointing angle quotation mark
                0x9C => '\u{0153}', // Latin small ligature oe
                0x9E => '\u{017E}', // Latin small letter z with caron
                0x9F => '\u{0178}', // Latin capital letter Y with diaeresis
                // 0xA0-0xFF: Direct mapping to Unicode (ISO-8859-1)
                _ if code >= 0xA0 => char::from_u32(code as u32)?,
                _ => return None,
            };
            Some(unicode.to_string())
        },
        "StandardEncoding" => {
            // PostScript StandardEncoding per PDF Spec ISO 32000-1:2008, Annex D, Table D.1
            // NOTE: StandardEncoding differs significantly from ISO-8859-1 in the 0xA0-0xFF range.
            // Using ISO-8859-1 fallback here would produce wrong characters for ligatures,
            // smart quotes, accents, and other typographic characters.
            if (32..=126).contains(&code) {
                // Codes 32–126 match ASCII except the two quotes (Annex D.2):
                // 0x27 is "quoteright" → U+2019 and 0x60 is "quoteleft" →
                // U+2018. All other printable ASCII codes are identity-mapped.
                let ch = match code {
                    0x27 => '\u{2019}', // quoteright
                    0x60 => '\u{2018}', // quoteleft
                    _ => code as char,
                };
                Some(ch.to_string())
            } else {
                let unicode = match code {
                    // 0xA0-0xAF
                    0xA1 => '\u{00A1}', // exclamdown
                    0xA2 => '\u{00A2}', // cent
                    0xA3 => '\u{00A3}', // sterling
                    0xA4 => '\u{2044}', // fraction (NOT currency ¤)
                    0xA5 => '\u{00A5}', // yen
                    0xA6 => '\u{0192}', // florin (NOT broken bar)
                    0xA7 => '\u{00A7}', // section
                    0xA8 => '\u{00A4}', // currency (NOT dieresis)
                    0xA9 => '\u{0027}', // quotesingle (NOT copyright)
                    0xAA => '\u{201C}', // quotedblleft (NOT ordfeminine)
                    0xAB => '\u{00AB}', // guillemotleft
                    0xAC => '\u{2039}', // guilsinglleft (NOT not-sign)
                    0xAD => '\u{203A}', // guilsinglright (NOT soft-hyphen)
                    0xAE => '\u{FB01}', // fi ligature (NOT registered)
                    0xAF => '\u{FB02}', // fl ligature (NOT macron)
                    // 0xB0-0xBF
                    0xB1 => '\u{2013}', // endash (NOT plus-minus)
                    0xB2 => '\u{2020}', // dagger (NOT superscript 2)
                    0xB3 => '\u{2021}', // daggerdbl (NOT superscript 3)
                    0xB4 => '\u{00B7}', // periodcentered (NOT acute accent)
                    0xB6 => '\u{00B6}', // paragraph
                    0xB7 => '\u{2022}', // bullet (NOT middle dot)
                    0xB8 => '\u{201A}', // quotesinglbase (NOT cedilla)
                    0xB9 => '\u{201E}', // quotedblbase (NOT superscript 1)
                    0xBA => '\u{201D}', // quotedblright (NOT ordmasculine)
                    0xBB => '\u{00BB}', // guillemotright
                    0xBC => '\u{2026}', // ellipsis (NOT one quarter)
                    0xBD => '\u{2030}', // perthousand (NOT one half)
                    0xBF => '\u{00BF}', // questiondown
                    // 0xC0-0xCF — accent marks and modifiers
                    0xC1 => '\u{0060}', // grave (NOT A-grave)
                    0xC2 => '\u{00B4}', // acute (NOT A-circumflex)
                    0xC3 => '\u{02C6}', // circumflex (NOT A-tilde)
                    0xC4 => '\u{02DC}', // tilde (NOT A-dieresis)
                    0xC5 => '\u{00AF}', // macron (NOT A-ring)
                    0xC6 => '\u{02D8}', // breve (NOT AE)
                    0xC7 => '\u{02D9}', // dotaccent (NOT C-cedilla)
                    0xC8 => '\u{00A8}', // dieresis (NOT E-grave)
                    0xCA => '\u{02DA}', // ring (NOT E-circumflex)
                    0xCB => '\u{00B8}', // cedilla (NOT E-dieresis)
                    0xCD => '\u{02DD}', // hungarumlaut (NOT I-acute)
                    0xCE => '\u{02DB}', // ogonek (NOT I-circumflex)
                    0xCF => '\u{02C7}', // caron (NOT I-dieresis)
                    // 0xD0 — em dash
                    0xD0 => '\u{2014}', // emdash (NOT Eth)
                    // 0xE0-0xEF — uppercase special chars
                    0xE1 => '\u{00C6}', // AE (NOT a-acute)
                    0xE3 => '\u{00AA}', // ordfeminine (NOT a-tilde)
                    0xE8 => '\u{0141}', // Lslash (NOT e-grave)
                    0xE9 => '\u{00D8}', // Oslash (NOT e-acute)
                    0xEA => '\u{0152}', // OE (NOT e-circumflex)
                    0xEB => '\u{00BA}', // ordmasculine (NOT e-dieresis)
                    // 0xF0-0xFF — lowercase special chars
                    0xF1 => '\u{00E6}', // ae (NOT n-tilde)
                    0xF5 => '\u{0131}', // dotlessi (NOT o-tilde)
                    0xF8 => '\u{0142}', // lslash (NOT o-stroke)
                    0xF9 => '\u{00F8}', // oslash (NOT u-grave)
                    0xFA => '\u{0153}', // oe (NOT u-acute)
                    0xFB => '\u{00DF}', // germandbls (NOT u-circumflex)
                    _ => return None,
                };
                Some(unicode.to_string())
            }
        },
        "MacRomanEncoding" => {
            // ASCII range is the same
            if (32..=126).contains(&code) {
                Some((code as char).to_string())
            } else {
                // Complete Mac OS Roman encoding per PDF Spec ISO 32000-1:2008, Annex D, Table D.2
                let unicode = match code {
                    // 0x80-0x9F: Accented letters
                    0x80 => '\u{00C4}', // Adieresis
                    0x81 => '\u{00C5}', // Aring
                    0x82 => '\u{00C7}', // Ccedilla
                    0x83 => '\u{00C9}', // Eacute
                    0x84 => '\u{00D1}', // Ntilde
                    0x85 => '\u{00D6}', // Odieresis
                    0x86 => '\u{00DC}', // Udieresis
                    0x87 => '\u{00E1}', // aacute
                    0x88 => '\u{00E0}', // agrave
                    0x89 => '\u{00E2}', // acircumflex
                    0x8A => '\u{00E4}', // adieresis
                    0x8B => '\u{00E3}', // atilde
                    0x8C => '\u{00E5}', // aring
                    0x8D => '\u{00E7}', // ccedilla
                    0x8E => '\u{00E9}', // eacute
                    0x8F => '\u{00E8}', // egrave
                    0x90 => '\u{00EA}', // ecircumflex
                    0x91 => '\u{00EB}', // edieresis
                    0x92 => '\u{00ED}', // iacute
                    0x93 => '\u{00EC}', // igrave
                    0x94 => '\u{00EE}', // icircumflex
                    0x95 => '\u{00EF}', // idieresis
                    0x96 => '\u{00F1}', // ntilde
                    0x97 => '\u{00F3}', // oacute
                    0x98 => '\u{00F2}', // ograve
                    0x99 => '\u{00F4}', // ocircumflex
                    0x9A => '\u{00F6}', // odieresis
                    0x9B => '\u{00F5}', // otilde
                    0x9C => '\u{00FA}', // uacute
                    0x9D => '\u{00F9}', // ugrave
                    0x9E => '\u{00FB}', // ucircumflex
                    0x9F => '\u{00FC}', // udieresis
                    // 0xA0-0xBF: Symbols and punctuation (NOT Latin-1!)
                    0xA0 => '\u{2020}', // dagger (NOT NBSP)
                    0xA1 => '\u{00B0}', // degree (NOT inverted exclamation)
                    0xA2 => '\u{00A2}', // cent
                    0xA3 => '\u{00A3}', // sterling
                    0xA4 => '\u{00A7}', // section (NOT currency sign)
                    0xA5 => '\u{2022}', // bullet (NOT yen)
                    0xA6 => '\u{00B6}', // paragraph (NOT broken bar)
                    0xA7 => '\u{00DF}', // germandbls (NOT section)
                    0xA8 => '\u{00AE}', // registered (NOT dieresis)
                    0xA9 => '\u{00A9}', // copyright
                    0xAA => '\u{2122}', // trademark (NOT ordfeminine)
                    0xAB => '\u{00B4}', // acute (NOT guillemotleft)
                    0xAC => '\u{00A8}', // dieresis (NOT logical not)
                    0xAD => '\u{2260}', // notequal (NOT soft hyphen)
                    0xAE => '\u{00C6}', // AE (NOT registered)
                    0xAF => '\u{00D8}', // Oslash (NOT macron)
                    0xB0 => '\u{221E}', // infinity (NOT degree)
                    0xB1 => '\u{00B1}', // plusminus
                    0xB2 => '\u{2264}', // lessequal (NOT superscript 2)
                    0xB3 => '\u{2265}', // greaterequal (NOT superscript 3)
                    0xB4 => '\u{00A5}', // yen (NOT acute)
                    0xB5 => '\u{00B5}', // mu
                    0xB6 => '\u{2202}', // partialdiff (NOT paragraph)
                    0xB7 => '\u{2211}', // summation (NOT middle dot)
                    0xB8 => '\u{220F}', // product (NOT cedilla)
                    0xB9 => '\u{03C0}', // pi (NOT superscript 1)
                    0xBA => '\u{222B}', // integral (NOT ordmasculine)
                    0xBB => '\u{00AA}', // ordfeminine (NOT guillemotright)
                    0xBC => '\u{00BA}', // ordmasculine (NOT one quarter)
                    0xBD => '\u{2126}', // Omega (NOT one half)
                    0xBE => '\u{00E6}', // ae (NOT three quarters)
                    0xBF => '\u{00F8}', // oslash (NOT inverted question)
                    // 0xC0-0xCF: More symbols and accented capitals
                    0xC0 => '\u{00BF}', // questiondown
                    0xC1 => '\u{00A1}', // exclamdown
                    0xC2 => '\u{00AC}', // logicalnot
                    0xC3 => '\u{221A}', // radical
                    0xC4 => '\u{0192}', // florin
                    0xC5 => '\u{2248}', // approxequal
                    0xC6 => '\u{2206}', // Delta
                    0xC7 => '\u{00AB}', // guillemotleft
                    0xC8 => '\u{00BB}', // guillemotright
                    0xC9 => '\u{2026}', // ellipsis
                    0xCA => '\u{00A0}', // nonbreakingspace
                    0xCB => '\u{00C0}', // Agrave
                    0xCC => '\u{00C3}', // Atilde
                    0xCD => '\u{00D5}', // Otilde
                    0xCE => '\u{0152}', // OE
                    0xCF => '\u{0153}', // oe
                    // 0xD0-0xDF: Dashes, quotes, ligatures
                    0xD0 => '\u{2013}', // endash
                    0xD1 => '\u{2014}', // emdash
                    0xD2 => '\u{201C}', // quotedblleft
                    0xD3 => '\u{201D}', // quotedblright
                    0xD4 => '\u{2018}', // quoteleft
                    0xD5 => '\u{2019}', // quoteright
                    0xD6 => '\u{00F7}', // divide
                    0xD7 => '\u{25CA}', // lozenge
                    0xD8 => '\u{00FF}', // ydieresis
                    0xD9 => '\u{0178}', // Ydieresis
                    0xDA => '\u{2044}', // fraction
                    // Annex D.2 note 1: MacRomanEncoding keeps code 333 as
                    // currency, not the Euro later Mac OS Roman put there.
                    0xDB => '\u{00A4}', // currency
                    0xDC => '\u{2039}', // guilsinglleft
                    0xDD => '\u{203A}', // guilsinglright
                    0xDE => '\u{FB01}', // fi ligature
                    0xDF => '\u{FB02}', // fl ligature
                    // 0xE0-0xEF: More symbols and accented capitals
                    0xE0 => '\u{2021}', // daggerdbl
                    0xE1 => '\u{00B7}', // periodcentered
                    0xE2 => '\u{201A}', // quotesinglbase
                    0xE3 => '\u{201E}', // quotedblbase
                    0xE4 => '\u{2030}', // perthousand
                    0xE5 => '\u{00C2}', // Acircumflex
                    0xE6 => '\u{00CA}', // Ecircumflex
                    0xE7 => '\u{00C1}', // Aacute
                    0xE8 => '\u{00CB}', // Edieresis
                    0xE9 => '\u{00C8}', // Egrave
                    0xEA => '\u{00CD}', // Iacute
                    0xEB => '\u{00CE}', // Icircumflex
                    0xEC => '\u{00CF}', // Idieresis
                    0xED => '\u{00CC}', // Igrave
                    0xEE => '\u{00D3}', // Oacute
                    0xEF => '\u{00D4}', // Ocircumflex
                    // 0xF0-0xFF: More accented and special chars
                    0xF0 => '\u{F8FF}', // Apple logo (private use area)
                    0xF1 => '\u{00D2}', // Ograve
                    0xF2 => '\u{00DA}', // Uacute
                    0xF3 => '\u{00DB}', // Ucircumflex
                    0xF4 => '\u{00D9}', // Ugrave
                    0xF5 => '\u{0131}', // dotlessi
                    0xF6 => '\u{02C6}', // circumflex
                    0xF7 => '\u{02DC}', // tilde
                    0xF8 => '\u{00AF}', // macron
                    0xF9 => '\u{02D8}', // breve
                    0xFA => '\u{02D9}', // dotaccent
                    0xFB => '\u{02DA}', // ring
                    0xFC => '\u{00B8}', // cedilla
                    0xFD => '\u{02DD}', // hungarumlaut
                    0xFE => '\u{02DB}', // ogonek
                    0xFF => '\u{02C7}', // caron
                    _ => return None,
                };
                Some(unicode.to_string())
            }
        },
        _ => {
            // Unknown encoding, try identity mapping for ASCII
            if code.is_ascii() && code >= 32 {
                Some((code as char).to_string())
            } else {
                None
            }
        },
    }
}

/// Decode a raw CJK multi-byte character code to Unicode using legacy encodings.
///
/// For Type0 fonts using named CJK CMaps (e.g., "GBK-EUC-H", "GB-EUC-H",
/// "ETen-B5-H", "EUC-H", "KSC-EUC-H"), the value read from the content
/// stream is NOT an Adobe CID — it is a raw multi-byte encoding value (GBK,
/// EUC-CN, Big5, EUC-JP, or EUC-KR). A predefined CMap of Table 118 maps it
/// to a CID first (`FontInfo::predefined_cmap_text`); this decoder is the
/// fallback for a code the CMap leaves out, such as a vendor row, and for a
/// CMap name outside Table 118. CNS-EUC carries EUC-TW codes, which no
/// decoder here reads, so it has no fallback.
fn decode_cjk_raw_charcode(
    char_code: u32,
    enc_name: &str,
    cid_system_info: &Option<CIDSystemInfo>,
) -> Option<String> {
    // The legacy encodings decoded here are one or two bytes per code.
    if char_code > 0xFFFF || enc_name.starts_with("CNS-EUC") {
        return None;
    }
    let ordering = cid_system_info
        .as_ref()
        .map(|i| i.ordering.as_str())
        .unwrap_or("");

    // CORPUS-3: the bare Adobe predefined CMaps "H"/"V" are (overwhelmingly)
    // Adobe-Japan1-H/V and carry JIS X 0208 codes in GL form (both bytes
    // 0x21–0x7E). encoding_rs decodes EUC-JP (high bit set), so lift GL→EUC by
    // OR-ing 0x8080, then decode. Recovers non-embedded Japanese (noembed-jis7:
    // "あいうえお" was emitted as garbage "CACCCECGCI").
    if (enc_name == "H" || enc_name == "V") && (ordering == "Japan1" || ordering.is_empty()) {
        let hi = (char_code >> 8) & 0xFF;
        let lo = char_code & 0xFF;
        if (0x21..=0x7E).contains(&hi) && (0x21..=0x7E).contains(&lo) {
            let euc = [(hi | 0x80) as u8, (lo | 0x80) as u8];
            let (decoded, _, errors) = encoding_rs::EUC_JP.decode(&euc);
            if !errors {
                let r = decoded.replace('\u{FFFD}', "");
                if !r.is_empty() {
                    return Some(r);
                }
            }
        }
        // ASCII range (single-byte-ish codes 0x20–0x7E) pass through as-is.
        if char_code <= 0x7E {
            if let Some(c) = char::from_u32(char_code) {
                return Some(c.to_string());
            }
        }
    }

    // Determine which legacy encoding applies based on the CMap name and ordering.
    // CMap names that imply raw legacy encoding (not CID-keyed identity):
    let enc: Option<&'static encoding_rs::Encoding> = if enc_name.contains("GBK")
        || enc_name.contains("GB-")
        || enc_name.contains("GBpc")
        || (enc_name.contains("EUC") && (ordering == "GB1" || enc_name.starts_with("GB")))
    {
        Some(encoding_rs::GBK)
    } else if enc_name.contains("B5") {
        Some(encoding_rs::BIG5)
    } else if enc_name.contains("EUC") && ordering == "Japan1" {
        Some(encoding_rs::EUC_JP)
    } else if (enc_name.contains("KSC") || enc_name.contains("KSCms")) && ordering == "Korea1" {
        Some(encoding_rs::EUC_KR)
    } else {
        None
    };

    let enc = enc?;

    // Reconstruct the raw bytes of the code, big-endian. These CMaps are
    // mixed-width (§9.7.5.2): a code below 0x100 is the one byte the content
    // stream held, and padding it to two decoded `31` as "\0" followed by
    // "1".
    let two = [((char_code >> 8) & 0xFF) as u8, (char_code & 0xFF) as u8];
    let bytes: &[u8] = if char_code < 0x100 {
        &two[1..]
    } else {
        &two[..]
    };

    let (decoded, _, errors) = enc.decode(bytes);
    if errors {
        return None;
    }
    // Skip the replacement character U+FFFD (decoding failed)
    let result = decoded.replace('\u{FFFD}', "");
    if result.is_empty() {
        None
    } else {
        Some(result)
    }
}

/// The text a CID stands for in the character collection that
/// `cid_system_info` names.
///
/// A registered Adobe collection maps the CID through its
/// `Adobe-<Ordering>-UCS2` CMap (ISO 32000-1:2008 §9.10.2); the value may be
/// a sequence of code points. Adobe-Arabic-1 / Adobe-Persian-1 CIDFonts
/// without /ToUnicode (Nazanin, Yagut, Mitra, Lotus) use the §9.10.3 step-3
/// identity fallback of `lookup_adobe_arabic`. `None` for a CID the
/// collection does not map, and for Identity and private orderings.
fn predefined_cid_text(cid_system_info: &Option<CIDSystemInfo>, cid: u16) -> Option<String> {
    let ordering = cid_system_info.as_ref()?.ordering.as_str();
    if let Some(collection) =
        super::predefined_cidfont::CharacterCollection::from_ordering(ordering)
    {
        return collection.cid_to_text(cid);
    }
    match ordering {
        "Arabic" | "Persian" => crate::fonts::cid_mappings::lookup_adobe_arabic(cid)
            .and_then(char::from_u32)
            .map(String::from),
        _ => None,
    }
}

/// The character a UTF-16 character code denotes: a two-byte code is the
/// code unit itself, a four-byte code a surrogate pair (high unit first).
fn utf16_code_to_char(code: u32) -> Option<char> {
    if code <= 0xFFFF {
        return char::from_u32(code);
    }
    let (high, low) = (code >> 16, code & 0xFFFF);
    if !(0xD800..=0xDBFF).contains(&high) || !(0xDC00..=0xDFFF).contains(&low) {
        return None;
    }
    char::from_u32(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00))
}

/// Ascent/descent (as fractions of em) for the 14 standard PDF fonts.
/// Values from Adobe AFM files; used when no FontDescriptor is present.
fn standard_font_metrics(base_font: &str) -> Option<(f32, f32)> {
    // Strip subset prefix (e.g. "ABCDEF+Courier" -> "Courier")
    let name = if let Some(pos) = base_font.find('+') {
        &base_font[pos + 1..]
    } else {
        base_font
    };
    match name {
        "Courier" | "Courier-Bold" | "Courier-Oblique" | "Courier-BoldOblique" => {
            Some((0.629, -0.157))
        },
        "Helvetica" | "Helvetica-Bold" | "Helvetica-Oblique" | "Helvetica-BoldOblique" => {
            Some((0.718, -0.207))
        },
        "Times-Roman" => Some((0.683, -0.217)),
        "Times-Bold" => Some((0.676, -0.205)),
        "Times-Italic" => Some((0.683, -0.205)),
        "Times-BoldItalic" => Some((0.683, -0.205)),
        "Symbol" => Some((1.010, -0.293)),
        "ZapfDingbats" => Some((0.820, -0.143)),
        _ => None,
    }
}

/// Whether a face name (subset tag removed, lowercase) names a regular,
/// non-bold cut: a `Regular`, `Roman`, `Book`, `Normal` or `Light` style, or
/// one of TeX's regular Computer Modern, Latin Modern, EC and AMS families.
fn names_a_regular_face(face: &str) -> bool {
    const STYLE: [&str; 7] = ["regular", "regu", "roman", "book", "normal", "light", "-lt"];
    const TEX_REGULAR: [&str; 17] = [
        "cmr", "cmmi", "cmsy", "cmti", "cmsl", "cmtt", "cmss", "cmex", "cmcsc", "sfrm", "sfti",
        "sfsl", "sftt", "sfss", "msam", "msbm", "eufm",
    ];
    (STYLE.iter().any(|w| face.contains(w)) || TEX_REGULAR.iter().any(|p| face.starts_with(p)))
        && !face.contains("bold")
}

/// The number that `value` is or refers to (§7.3.10).
fn number_of(value: &Object, doc: &PdfDocument) -> Option<Object> {
    let is_number = |value: &Object| matches!(value, Object::Integer(_) | Object::Real(_));
    match value.as_reference() {
        Some(reference) => {
            let value = doc.load_object_shared(reference).ok()?;
            is_number(&value).then(|| Object::clone(&value))
        },
        None => is_number(value).then(|| value.clone()),
    }
}

/// The dictionary of a Type 3 font with the numbers of its `/FontMatrix` and `/FontBBox` in place.
/// Each array and each number in it may be an object of its own (§7.3.10); an array with one that
/// is no number or cannot be read is left out, as none of its other numbers can be told by place.
pub(crate) fn type3_with_numbers_in_place<'a>(
    font_dict: &'a HashMap<String, Object>,
    doc: &PdfDocument,
) -> std::borrow::Cow<'a, HashMap<String, Object>> {
    let is_reference = |object: &Object| object.as_reference().is_some();
    let holds_references = |key: &&str| {
        font_dict.get(*key).is_some_and(|value| {
            let items = value.as_array();
            is_reference(value) || items.is_some_and(|items| items.iter().any(is_reference))
        })
    };
    let mut font = std::borrow::Cow::Borrowed(font_dict);
    for key in ["FontMatrix", "FontBBox"]
        .into_iter()
        .filter(holds_references)
    {
        // The longer of the two has six numbers.
        let array = font_dict[key].as_reference().map_or_else(
            || Some(Arc::new(font_dict[key].clone())),
            |r| doc.load_object_shared(r).ok(),
        );
        let numbers = array.and_then(|array| {
            let numbers = array
                .as_array()?
                .iter()
                .take(7)
                .map(|item| number_of(item, doc));
            numbers.collect::<Option<Vec<Object>>>()
        });
        match numbers {
            Some(numbers) => font
                .to_mut()
                .insert(key.to_string(), Object::Array(numbers)),
            None => font.to_mut().remove(key),
        };
    }
    font
}

/// A Type 3 font's `/FontMatrix` element `a`: the horizontal component a
/// glyph width keeps in text space (§9.2.4, Table 112). Zero for a matrix
/// that rotates by 90 degrees, whose glyphs then do not advance; only a
/// missing or non-finite value falls back to the Type 1 scale, 0.001.
fn type3_font_matrix_a(font_dict: &HashMap<String, Object>) -> f32 {
    let m: Vec<f32> = font_dict
        .get("FontMatrix")
        .and_then(|obj| obj.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| {
                    v.as_real()
                        .map(|r| r as f32)
                        .or_else(|| v.as_integer().map(|i| i as f32))
                })
                .collect()
        })
        .unwrap_or_default();
    // A rotated matrix has a = 0 and advances nothing along x; a singular or
    // malformed one maps no glyph to text space at all (§9.2.4), so it takes
    // the standard 1/1000 em scale rather than collapsing every advance.
    match m.as_slice() {
        [a, b, c, d, ..] => {
            if m.iter().all(|v| v.is_finite()) && a * d - b * c != 0.0 {
                *a
            } else {
                0.001
            }
        },
        // A short array is read for its first number, as before.
        [a, ..] if a.is_finite() => *a,
        _ => 0.001,
    }
}

/// The text-space height of a Type 3 font's glyphs per unit of font size,
/// where its `FontMatrix` is not the standard `[0.001 0 0 0.001 0 0]`:
/// `|FontBBox height × FontMatrix d|`. ISO 32000-1:2008 defines no em for a
/// Type 3 font (§9.6.5: its glyphs are drawn under the font matrix in text
/// space), so the bounding box stands for one, as other readers take it.
/// `None` for the standard matrix (the font size is the em, as for every
/// other font), a rotated or singular matrix, or a missing or empty box.
fn type3_glyph_height(font_dict: &HashMap<String, Object>) -> Option<f32> {
    let nums = |key: &str| -> Vec<f32> {
        font_dict
            .get(key)
            .and_then(|obj| obj.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| {
                        v.as_real()
                            .map(|r| r as f32)
                            .or_else(|| v.as_integer().map(|i| i as f32))
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let m = nums("FontMatrix");
    let [a, b, c, d, ..] = m.as_slice() else {
        return None;
    };
    let standard = (a - 0.001).abs() < 1e-6 && (d - 0.001).abs() < 1e-6;
    if standard || *b != 0.0 || *c != 0.0 || !m.iter().all(|v| v.is_finite()) || *d == 0.0 {
        return None;
    }
    let bbox = nums("FontBBox");
    let [_, lly, _, ury, ..] = bbox.as_slice() else {
        return None;
    };
    let h = ((ury - lly) * d).abs();
    (h.is_finite() && h > 0.0).then_some(h)
}

impl FontInfo {
    /// The size a run of this font is drawn at, for a text font size `tfs`
    /// already scaled to user space as `size`: `size` for every font but a
    /// Type 3 font with its own em ([`FontInfo::type3_em`]) set at a font
    /// size of one or less, whose glyphs' height is `size × type3_em`. A
    /// Type 3 font set at a larger size is taken to give its glyphs in
    /// units of the size already.
    pub fn drawn_size(&self, tfs: f32, size: f32) -> f32 {
        match self.type3_em {
            Some(em) if tfs.abs() <= 1.0 => size * em,
            _ => size,
        }
    }
}

/// [`ttf_parser::Face::parse`], counted: the font program is parsed for its
/// tables on each call.
fn counted_face_parse(
    data: &[u8],
    index: u32,
) -> std::result::Result<ttf_parser::Face<'_>, ttf_parser::FaceParsingError> {
    crate::work::add(crate::work::Work::FontProgramParses, 1);
    super::cmap_cost::parse_face(data, index)
}

#[cfg(test)]
#[path = "_tests/font_dict__tests.rs"]
mod tests;

#[cfg(test)]
thread_local! {
    /// How many times `FontInfo::from_dict` was handed an object that is not a
    /// dictionary on this thread: the parses of a font that cannot be built,
    /// which a test of the failure cache counts.
    pub(crate) static NON_DICTIONARY_PARSES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// Scans of an embedded program for whether it names any glyph, on this
    /// thread, which a test counts.
    pub(crate) static GLYPH_NAME_SCANS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[path = "_tests/font_dict__outline_bytes_tests.rs"]
mod outline_bytes_tests;
