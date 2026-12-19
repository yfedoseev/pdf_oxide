/// TrueType cmap table extraction for font character mapping
///
/// This module extracts Unicode mappings from TrueType font cmap tables,
/// providing a fallback for Type0 fonts missing ToUnicode CMaps.
///
/// The cmap table maps glyph IDs (GIDs) to Unicode code points.
/// We support formats 4 (BMP), 6 (trimmed), and 12 (Unicode full).
use super::int_hash::IntMap;
use byteorder::{BigEndian, ReadBytesExt};
use std::io::Cursor;

/// Mac Roman (platform 1, encoding 0) high-half → Unicode mapping.
///
/// Bytes 0x00..0x7F are identical to ASCII and are handled by the caller.
/// This table covers 0x80..0xFF per Apple's Mac Roman → Unicode reference.
#[rustfmt::skip]
const MAC_ROMAN_HIGH: [char; 128] = [
    'Ä', 'Å', 'Ç', 'É', 'Ñ', 'Ö', 'Ü', 'á',
    'à', 'â', 'ä', 'ã', 'å', 'ç', 'é', 'è',
    'ê', 'ë', 'í', 'ì', 'î', 'ï', 'ñ', 'ó',
    'ò', 'ô', 'ö', 'õ', 'ú', 'ù', 'û', 'ü',
    '†', '°', '¢', '£', '§', '•', '¶', 'ß',
    '®', '©', '™', '´', '¨', '≠', 'Æ', 'Ø',
    '∞', '±', '≤', '≥', '¥', 'µ', '∂', '∑',
    '∏', 'π', '∫', 'ª', 'º', 'Ω', 'æ', 'ø',
    '¿', '¡', '¬', '√', 'ƒ', '≈', '∆', '«',
    '»', '…', '\u{00A0}', 'À', 'Ã', 'Õ', 'Œ', 'œ',
    '–', '—', '\u{201C}', '\u{201D}', '\u{2018}', '\u{2019}', '÷', '◊',
    'ÿ', 'Ÿ', '⁄', '€', '‹', '›', 'ﬁ', 'ﬂ',
    '‡', '·', '‚', '„', '‰', 'Â', 'Ê', 'Á',
    'Ë', 'È', 'Í', 'Î', 'Ï', 'Ì', 'Ó', 'Ô',
    '\u{F8FF}', 'Ò', 'Ú', 'Û', 'Ù', 'ı', 'ˆ', '˜',
    '¯', '˘', '˙', '˚', '¸', '˝', '˛', 'ˇ',
];

/// Mac OS Arabic (the `(1,4)` cmap encoding), 0x80..0xFF, from Apple's
/// published ARABIC.TXT mapping; 0x20..0x7F are ASCII there too (the table's
/// left-right/right-left variants of the punctuation map to the same code
/// points).
#[rustfmt::skip]
const MAC_ARABIC_HIGH: [u16; 128] = [
    0x00C4, 0x00A0, 0x00C7, 0x00C9, 0x00D1, 0x00D6, 0x00DC, 0x00E1,
    0x00E0, 0x00E2, 0x00E4, 0x06BA, 0x00AB, 0x00E7, 0x00E9, 0x00E8,
    0x00EA, 0x00EB, 0x00ED, 0x2026, 0x00EE, 0x00EF, 0x00F1, 0x00F3,
    0x00BB, 0x00F4, 0x00F6, 0x00F7, 0x00FA, 0x00F9, 0x00FB, 0x00FC,
    0x0020, 0x0021, 0x0022, 0x0023, 0x0024, 0x066A, 0x0026, 0x0027,
    0x0028, 0x0029, 0x002A, 0x002B, 0x060C, 0x002D, 0x002E, 0x002F,
    0x0660, 0x0661, 0x0662, 0x0663, 0x0664, 0x0665, 0x0666, 0x0667,
    0x0668, 0x0669, 0x003A, 0x061B, 0x003C, 0x003D, 0x003E, 0x061F,
    0x274A, 0x0621, 0x0622, 0x0623, 0x0624, 0x0625, 0x0626, 0x0627,
    0x0628, 0x0629, 0x062A, 0x062B, 0x062C, 0x062D, 0x062E, 0x062F,
    0x0630, 0x0631, 0x0632, 0x0633, 0x0634, 0x0635, 0x0636, 0x0637,
    0x0638, 0x0639, 0x063A, 0x005B, 0x005C, 0x005D, 0x005E, 0x005F,
    0x0640, 0x0641, 0x0642, 0x0643, 0x0644, 0x0645, 0x0646, 0x0647,
    0x0648, 0x0649, 0x064A, 0x064B, 0x064C, 0x064D, 0x064E, 0x064F,
    0x0650, 0x0651, 0x0652, 0x067E, 0x0679, 0x0686, 0x06D5, 0x06A4,
    0x06AF, 0x0688, 0x0691, 0x007B, 0x007C, 0x007D, 0x0698, 0x06D2,
];

/// The Unicode character for a Mac OS Arabic code, or `None` for a control.
fn mac_arabic_to_unicode(code: u32) -> Option<char> {
    match code {
        0x20..=0x7F => char::from_u32(code),
        0x80..=0xFF => char::from_u32(MAC_ARABIC_HIGH[(code - 0x80) as usize] as u32),
        _ => None,
    }
}

#[inline]
fn mac_roman_to_unicode(byte: u8) -> char {
    debug_assert!(byte >= 0x80);
    MAC_ROMAN_HIGH[(byte - 0x80) as usize]
}

/// Represents a TrueType cmap table extracted from an embedded font
#[derive(Debug, Clone)]
pub struct TrueTypeCMap {
    /// Mapping from Glyph ID to Unicode character
    ///
    /// Shared: a font that takes another's cmap, having none of its own,
    /// and every clone of the font hold the one map.
    gid_to_unicode: std::sync::Arc<IntMap<u16, char>>,
    /// Content-byte → GID, from a `(3,0)`/`(1,0)` subtable. Empty unless the
    /// font is symbolic-style; lets decode do byte→GID before GID→Unicode.
    symbol_code_to_gid: std::sync::Arc<IntMap<u32, u16>>,
    /// Whether `gid_to_unicode` was read from a Unicode subtable —
    /// `(3,10)`, `(3,1)` or `(0,3)` — or, failing one, from a byte-keyed
    /// `(1,0)`/`(3,0)` table whose codes are taken for characters.
    unicode_subtable: bool,
}

impl TrueTypeCMap {
    /// Parse TrueType cmap table from font data
    ///
    /// The TrueType sfnt structure contains a directory of tables.
    /// We locate the 'cmap' table and parse the best available subtable.
    ///
    /// Priority for cmap subtables:
    /// 1. Platform 3 (Windows), Encoding 10 (Unicode full repertoire) - supports all Unicode
    /// 2. Platform 3 (Windows), Encoding 1 (Unicode BMP) - supports basic multilingual plane
    /// 3. Platform 0 (Unicode), Encoding 3 - fallback to old Unicode platform
    pub fn from_font_data(data: &[u8]) -> Result<Self, String> {
        let mut cursor = Cursor::new(data);

        // Parse sfnt header to locate table directory
        let (num_tables, search_range, entry_selector, range_shift) =
            Self::parse_sfnt_header(&mut cursor)?;

        // Find cmap table entry in the directory
        let cmap_offset = Self::find_cmap_table(
            &mut cursor,
            num_tables,
            search_range,
            entry_selector,
            range_shift,
        )?;

        // Parse cmap table and find the best subtable
        cursor.set_position(cmap_offset as u64);
        let cmap_version = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read cmap version: {}", e))?;

        if cmap_version != 0 {
            return Err(format!("Unsupported cmap table version: {}", cmap_version));
        }

        let num_subtables = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read cmap subtable count: {}", e))?;

        // Read all subtable records and pick the best Unicode subtable for the
        // GID→Unicode map.
        let mut best_subtable: Option<(u32, u32, u32)> = None; // (platform_id, encoding_id, offset)
        let mut best_priority = -1i32;

        for _ in 0..num_subtables {
            let platform_id = cursor
                .read_u16::<BigEndian>()
                .map_err(|e| format!("Failed to read platform ID: {}", e))?;
            let encoding_id = cursor
                .read_u16::<BigEndian>()
                .map_err(|e| format!("Failed to read encoding ID: {}", e))?;
            let offset = cursor
                .read_u32::<BigEndian>()
                .map_err(|e| format!("Failed to read subtable offset: {}", e))?;

            let priority = match (platform_id, encoding_id) {
                (3, 10) => 30, // Windows, Unicode full repertoire
                (3, 1) => 20,  // Windows, Unicode BMP
                (0, 3) => 10,  // Unicode platform, Unicode 2.0
                // Macintosh Arabic: not Unicode, but its codes translate
                // exactly, which a symbol or unknown subtable's do not.
                (1, 4) => 5,
                _ => 0,
            };

            if priority > best_priority {
                best_priority = priority;
                best_subtable = Some((platform_id as u32, encoding_id as u32, offset));
            }
        }

        let (platform_id, encoding_id, subtable_offset) =
            best_subtable.ok_or_else(|| "No suitable cmap subtable found".to_string())?;

        log::debug!(
            "TrueType cmap: selected platform={} encoding={} offset={}",
            platform_id,
            encoding_id,
            subtable_offset
        );

        cursor.set_position((cmap_offset + subtable_offset) as u64);
        let mac_arabic = (platform_id, encoding_id) == (1, 4);
        let mut gid_to_unicode = Self::parse_cmap_subtable(&mut cursor, mac_arabic)?;
        // A Mac Arabic subtable is keyed by Mac Arabic codes; read as
        // characters, 0xC7 (ALEF) came out as a Latin letter or symbol.
        if mac_arabic {
            gid_to_unicode = gid_to_unicode
                .into_iter()
                .filter_map(|(gid, code)| mac_arabic_to_unicode(code as u32).map(|c| (gid, c)))
                .collect();
        }

        // Undo the symbol-PUA offset when the reverse map came from a `(3,0)`
        // subtable.
        //
        // A `(3,0)` cmap is a *symbol* cmap: §9.6.6.4 (`pdf.md:18396`) has the
        // reader look up `0xF000 + code` there, and `build_symbol_code_to_gid`
        // does exactly that when building `code → gid`. The offset is a
        // selector for a **glyph description** — nothing licenses it as a
        // character value — but the reverse map inserted the raw code point, so
        // `get_unicode(gid)` returned U+F02B where the character is `'+'`
        // (0x2B) and U+F03D where it is `'='`. A one-directional convention:
        // applied on the way in, never undone on the way out.
        //
        // §9.6.6.4 lets a symbol cmap live in any of four ranges — 0x0000,
        // 0xF000, 0xF100, 0xF200 — so all three offsets are stripped, and a
        // font whose `(3,0)` cmap genuinely occupies 0x0000..0x00FF is
        // untouched.
        if (platform_id, encoding_id) == (3, 0) {
            gid_to_unicode = gid_to_unicode
                .into_iter()
                .map(|(gid, ch)| {
                    let c = ch as u32;
                    let stripped = match c {
                        0xF000..=0xF2FF => c & 0x00FF,
                        _ => c,
                    };
                    (gid, char::from_u32(stripped).unwrap_or(ch))
                })
                .collect();
        }

        Ok(TrueTypeCMap {
            gid_to_unicode: std::sync::Arc::new(gid_to_unicode),
            // Symbolic fonts index glyphs by content byte, not GID — build
            // byte→GID from the (3,0)/(1,0) subtable so decode can do that hop.
            symbol_code_to_gid: std::sync::Arc::new(Self::build_symbol_code_to_gid(data)),
            unicode_subtable: best_priority > 0,
        })
    }

    /// Build a content-byte→GID map from the font's `(3,0)` symbol or `(1,0)`
    /// Macintosh cmap subtable, resolving the `0xF000` symbol-PUA offset at build
    /// time. Reuses `ttf-parser` (already a dependency). Empty when the font has
    /// no such subtable or fails to parse — decode then treats the byte as a GID.
    fn build_symbol_code_to_gid(data: &[u8]) -> IntMap<u32, u16> {
        use ttf_parser::PlatformId;
        let mut map = IntMap::default();
        let Ok(face) = ttf_parser::Face::parse(data, 0) else {
            return map;
        };
        let Some(cmap) = face.tables().cmap else {
            return map;
        };
        let mut chosen = None;
        let mut best = 0;
        for sub in cmap.subtables {
            let pri = match (sub.platform_id, sub.encoding_id) {
                (PlatformId::Windows, 0) => 2,   // symbol
                (PlatformId::Macintosh, 0) => 1, // Roman
                _ => 0,
            };
            if pri > best {
                best = pri;
                chosen = Some(sub);
            }
        }
        if let Some(sub) = chosen {
            for code in 0u32..256 {
                if let Some(gid) = sub
                    .glyph_index(code)
                    .or_else(|| sub.glyph_index(0xF000 | code))
                {
                    map.insert(code, gid.0);
                }
            }
        }
        map
    }

    /// Whether the GID→Unicode map came from a Unicode subtable. A map read
    /// from a byte-keyed `(1,0)` or `(3,0)` table takes each code for the
    /// character of its byte value, which a font that assigns codes in order
    /// of first use makes false.
    pub fn has_unicode_subtable(&self) -> bool {
        self.unicode_subtable
    }

    /// Content-byte → GID via the font's symbol/Mac cmap. `None` when the font
    /// has no such subtable (decode then falls back to treating the byte as a GID).
    pub fn code_to_gid(&self, code: u16) -> Option<u16> {
        self.symbol_code_to_gid.get(&(code as u32)).copied()
    }

    /// Get Unicode character for a glyph ID
    pub fn get_unicode(&self, gid: u16) -> Option<char> {
        self.gid_to_unicode.get(&gid).copied()
    }

    /// Every glyph this cmap maps, with its character; each glyph once.
    pub(crate) fn glyph_chars(&self) -> impl Iterator<Item = (u16, char)> + '_ {
        self.gid_to_unicode.iter().map(|(&gid, &c)| (gid, c))
    }

    /// Get the number of glyph mappings
    pub fn len(&self) -> usize {
        self.gid_to_unicode.len()
    }

    /// Check if cmap is empty
    pub fn is_empty(&self) -> bool {
        self.gid_to_unicode.is_empty()
    }

    /// A cmap read from a Unicode subtable holding exactly these glyph →
    /// character pairs, for tests that need one without a font program.
    #[cfg(test)]
    pub(crate) fn from_gid_to_unicode(pairs: &[(u16, char)]) -> Self {
        Self {
            gid_to_unicode: std::sync::Arc::new(pairs.iter().copied().collect()),
            symbol_code_to_gid: std::sync::Arc::default(),
            unicode_subtable: true,
        }
    }

    /// [`Self::from_gid_to_unicode`] read from a byte-keyed symbol or
    /// Mac-roman subtable: its values are codes, not characters.
    #[cfg(test)]
    pub(crate) fn from_gid_to_byte_codes(pairs: &[(u16, char)]) -> Self {
        Self {
            unicode_subtable: false,
            ..Self::from_gid_to_unicode(pairs)
        }
    }

    // ==================================================================================
    // Private Helper Methods
    // ==================================================================================

    fn parse_sfnt_header(cursor: &mut Cursor<&[u8]>) -> Result<(u16, u16, u16, u16), String> {
        // Read sfnt version (4 bytes - can be 0x00010000 for TrueType or "OTTO" for OpenType)
        let version = cursor
            .read_u32::<BigEndian>()
            .map_err(|e| format!("Failed to read sfnt version: {}", e))?;

        // 0x00010000 = TrueType, 0x4F54544F = OpenType (OTTO), 0x74727565 = Apple TrueType ("true")
        if version != 0x00010000 && version != 0x4F54544F && version != 0x74727565 {
            // 0x4F54544F = "OTTO" (OpenType)
            return Err(format!("Invalid sfnt version: 0x{:08X}", version));
        }

        let num_tables = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read table count: {}", e))?;
        let search_range = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read search range: {}", e))?;
        let entry_selector = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read entry selector: {}", e))?;
        let range_shift = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read range shift: {}", e))?;

        Ok((num_tables, search_range, entry_selector, range_shift))
    }

    fn find_cmap_table(
        cursor: &mut Cursor<&[u8]>,
        num_tables: u16,
        _search_range: u16,
        _entry_selector: u16,
        _range_shift: u16,
    ) -> Result<u32, String> {
        // Linear search through table directory for 'cmap' tag (0x636D6170)
        const CMAP_TAG: u32 = 0x636D6170;

        for _ in 0..num_tables {
            let tag = cursor
                .read_u32::<BigEndian>()
                .map_err(|e| format!("Failed to read table tag: {}", e))?;
            let _checksum = cursor
                .read_u32::<BigEndian>()
                .map_err(|e| format!("Failed to read table checksum: {}", e))?;
            let offset = cursor
                .read_u32::<BigEndian>()
                .map_err(|e| format!("Failed to read table offset: {}", e))?;
            let _length = cursor
                .read_u32::<BigEndian>()
                .map_err(|e| format!("Failed to read table length: {}", e))?;

            if tag == CMAP_TAG {
                return Ok(offset);
            }
        }

        Err("cmap table not found in font".to_string())
    }

    /// `raw_codes`: return a format 0 table's byte codes as they are, for a
    /// caller that maps them through a code page other than Mac Roman.
    fn parse_cmap_subtable(
        cursor: &mut Cursor<&[u8]>,
        raw_codes: bool,
    ) -> Result<IntMap<u16, char>, String> {
        let format = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read cmap format: {}", e))?;

        match format {
            0 => Self::parse_cmap_format0(cursor, raw_codes),
            4 => Self::parse_cmap_format4(cursor),
            6 => Self::parse_cmap_format6(cursor),
            12 => Self::parse_cmap_format12(cursor),
            _ => Err(format!("Unsupported cmap format: {}", format)),
        }
    }

    /// Parse cmap format 0 (legacy 1-byte indexed, Mac Roman era).
    ///
    /// Structure per Apple TrueType reference (subtable length 262):
    ///   u16 format       (already read by caller — 2 bytes)
    ///   u16 length       (262: 2+2+2+256)
    ///   u16 language
    ///   u8  glyphIdArray[256]   — glyphId for each byte code 0..255
    ///
    /// Microsoft Office subset fonts (Calibri, Times New Roman subsets in
    /// Word/Excel exports) still ship with a format-0 cmap for the `(1,0)`
    /// Macintosh encoding alongside their `(3,1)` Unicode cmap. When the
    /// Unicode cmap is missing or malformed we fall back to this one; the
    /// byte code acts as the Mac Roman character code.
    ///
    /// Benchmark canary: ~8 MS Office corpus fixtures previously logged
    /// "Unsupported cmap format: 0" warnings and lost font glyph mapping
    /// as a consequence (B9).
    fn parse_cmap_format0(
        cursor: &mut Cursor<&[u8]>,
        raw_codes: bool,
    ) -> Result<IntMap<u16, char>, String> {
        let _length = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read format 0 length: {}", e))?;
        let _language = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read format 0 language: {}", e))?;

        let mut glyph_ids = [0u8; 256];
        std::io::Read::read_exact(cursor, &mut glyph_ids)
            .map_err(|e| format!("Failed to read format 0 glyphIdArray: {}", e))?;

        let mut gid_to_unicode = IntMap::default();
        for (byte, &gid) in glyph_ids.iter().enumerate() {
            if gid == 0 {
                continue;
            }
            // ASCII pass-through for 0x00..0x7F (Mac Roman lower half is
            // identical to ASCII). Above 0x7F we route through the Mac
            // Roman → Unicode table so byte 0x8A (a-umlaut in Mac Roman)
            // maps to U+00E4 instead of U+008A.
            let ch = if byte < 0x80 || raw_codes {
                char::from_u32(byte as u32)
            } else {
                Some(mac_roman_to_unicode(byte as u8))
            };
            if let Some(ch) = ch {
                gid_to_unicode.insert(gid as u16, ch);
            }
        }
        Ok(gid_to_unicode)
    }

    /// Parse cmap format 4 (BMP - supports characters U+0000 to U+FFFF)
    fn parse_cmap_format4(cursor: &mut Cursor<&[u8]>) -> Result<IntMap<u16, char>, String> {
        let _length = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read format 4 length: {}", e))?
            as u32;
        let _language = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read format 4 language: {}", e))?;

        let seg_count_x2 = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read segCountX2: {}", e))?
            as usize;
        let seg_count = seg_count_x2 / 2;

        // Skip binary search parameters
        let _search_range = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read searchRange: {}", e))?;
        let _entry_selector = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read entrySelector: {}", e))?;
        let _range_shift = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read rangeShift: {}", e))?;

        // Read segment arrays
        let mut end_codes = vec![0u16; seg_count];
        for i in 0..seg_count {
            end_codes[i] = cursor
                .read_u16::<BigEndian>()
                .map_err(|e| format!("Failed to read endCode[{}]: {}", i, e))?;
        }

        // Reserved pad
        let _reserved = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read reserved pad: {}", e))?;

        let mut start_codes = vec![0u16; seg_count];
        for i in 0..seg_count {
            start_codes[i] = cursor
                .read_u16::<BigEndian>()
                .map_err(|e| format!("Failed to read startCode[{}]: {}", i, e))?;
        }

        let mut id_deltas = vec![0i16; seg_count];
        for i in 0..seg_count {
            id_deltas[i] = cursor
                .read_i16::<BigEndian>()
                .map_err(|e| format!("Failed to read idDelta[{}]: {}", i, e))?;
        }

        // id_range_offsets require special parsing - just read as array
        let mut id_range_offsets = vec![0u16; seg_count];
        for i in 0..seg_count {
            id_range_offsets[i] = cursor
                .read_u16::<BigEndian>()
                .map_err(|e| format!("Failed to read idRangeOffset[{}]: {}", i, e))?;
        }

        // Read remaining bytes as glyphIdArray (used when idRangeOffset != 0)
        let mut glyph_id_array = Vec::new();
        while let Ok(val) = cursor.read_u16::<BigEndian>() {
            glyph_id_array.push(val);
        }

        // Build character to GID mappings
        let mut gid_to_unicode = IntMap::default();
        // Segments are sorted and disjoint, so together they cover at most the
        // 65,536 codes of the BMP; a table that overlaps its segments past
        // that is malformed and its excess is not walked.
        let mut budget: u32 = 0x1_0000;

        for seg in 0..seg_count {
            let start = start_codes[seg] as u32;
            let end = end_codes[seg] as u32;
            let id_delta = id_deltas[seg] as i32;

            for char_code in start..=end {
                if char_code == 0xFFFF {
                    break; // End segment marker
                }
                if budget == 0 {
                    break;
                }
                budget -= 1;

                let gid = if id_range_offsets[seg] == 0 {
                    // Simple formula: GID = charCode + idDelta
                    (char_code as i32 + id_delta) as u16
                } else {
                    // Per TrueType spec: index into glyphIdArray
                    // offset = idRangeOffset[i]/2 + (charCode - startCode[i]) + i - segCount
                    // An offset that points before the glyphIdArray (into the
                    // idRangeOffset array itself) maps nothing.
                    let offset = ((id_range_offsets[seg] as usize) / 2
                        + (char_code as usize - start as usize)
                        + seg)
                        .checked_sub(seg_count);
                    if let Some(raw) = offset.and_then(|o| glyph_id_array.get(o).copied()) {
                        if raw != 0 {
                            (raw as i32 + id_delta) as u16
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                };

                if gid != 0 {
                    if let Some(ch) = char::from_u32(char_code) {
                        gid_to_unicode.insert(gid, ch);
                    }
                }
            }
        }

        Ok(gid_to_unicode)
    }

    /// Parse cmap format 6 (trimmed table)
    fn parse_cmap_format6(cursor: &mut Cursor<&[u8]>) -> Result<IntMap<u16, char>, String> {
        let _length = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read format 6 length: {}", e))?;
        let _language = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read format 6 language: {}", e))?;

        let first_code = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read firstCode: {}", e))?;
        let count = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read entryCount: {}", e))? as usize;

        let mut gid_to_unicode = IntMap::default();

        for i in 0..count {
            let gid = cursor
                .read_u16::<BigEndian>()
                .map_err(|e| format!("Failed to read glyphId[{}]: {}", i, e))?;

            let char_code = first_code as u32 + i as u32;
            if let Some(ch) = char::from_u32(char_code) {
                gid_to_unicode.insert(gid, ch);
            }
        }

        Ok(gid_to_unicode)
    }

    /// Parse cmap format 12 (segmented coverage - supports full Unicode)
    fn parse_cmap_format12(cursor: &mut Cursor<&[u8]>) -> Result<IntMap<u16, char>, String> {
        // Skip reserved bytes
        let _reserved = cursor
            .read_u16::<BigEndian>()
            .map_err(|e| format!("Failed to read reserved: {}", e))?;

        let _length = cursor
            .read_u32::<BigEndian>()
            .map_err(|e| format!("Failed to read format 12 length: {}", e))?;
        let _language = cursor
            .read_u32::<BigEndian>()
            .map_err(|e| format!("Failed to read format 12 language: {}", e))?;

        let num_groups = cursor
            .read_u32::<BigEndian>()
            .map_err(|e| format!("Failed to read numGroups: {}", e))?
            as usize;

        let mut gid_to_unicode = IntMap::default();
        // Groups do not overlap, so together they map at most every Unicode
        // scalar value once; a table that asks for more is malformed and its
        // excess is not walked. Each group is also bounded by the codes a
        // `char` can hold and the glyph IDs a `u16` can name: a group spanning
        // every 32-bit code, repeated, iterated trillions of times.
        let mut budget: u32 = 0x11_0000;

        for _ in 0..num_groups {
            let start_char_code = cursor
                .read_u32::<BigEndian>()
                .map_err(|e| format!("Failed to read startCharCode: {}", e))?;
            let end_char_code = cursor
                .read_u32::<BigEndian>()
                .map_err(|e| format!("Failed to read endCharCode: {}", e))?;
            let start_gid = cursor
                .read_u32::<BigEndian>()
                .map_err(|e| format!("Failed to read startGlyphId: {}", e))?;

            let end = end_char_code.min(0x10_FFFF);
            if start_char_code > end || start_gid > 0xFFFF || budget == 0 {
                continue;
            }
            let span = (end - start_char_code)
                .min(0xFFFF - start_gid)
                .min(budget - 1);
            budget -= span + 1;
            for offset in 0..=span {
                let gid = (start_gid + offset) as u16;
                if let Some(ch) = char::from_u32(start_char_code + offset) {
                    gid_to_unicode.insert(gid, ch);
                }
            }
        }

        Ok(gid_to_unicode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use byteorder::{BigEndian, WriteBytesExt};

    /// Build a minimal TrueType font with a cmap format 4 table.
    fn build_truetype_with_cmap_format4(mappings: &[(u16, u16)]) -> Vec<u8> {
        build_truetype_with_cmap_format4_enc(mappings, 1)
    }

    /// As above, with an explicit Windows encoding id — `1` for Unicode BMP,
    /// `0` for a **symbol** cmap, whose codes carry the 0xF000 offset.
    fn build_truetype_with_cmap_format4_enc(mappings: &[(u16, u16)], encoding_id: u16) -> Vec<u8> {
        // We need: sfnt header + table directory (1 table: cmap) + cmap table
        let mut data = Vec::new();

        // ---- sfnt header ----
        data.write_u32::<BigEndian>(0x00010000).unwrap(); // TrueType version
        data.write_u16::<BigEndian>(1).unwrap(); // numTables = 1
        data.write_u16::<BigEndian>(16).unwrap(); // searchRange
        data.write_u16::<BigEndian>(0).unwrap(); // entrySelector
        data.write_u16::<BigEndian>(0).unwrap(); // rangeShift

        // ---- table directory (1 entry) ----
        let cmap_offset: u32 = 12 + 16; // sfnt header (12) + 1 table record (16)
        data.write_u32::<BigEndian>(0x636D6170).unwrap(); // 'cmap' tag
        data.write_u32::<BigEndian>(0).unwrap(); // checksum (unused)
        data.write_u32::<BigEndian>(cmap_offset).unwrap(); // offset
        data.write_u32::<BigEndian>(0).unwrap(); // length (unused)

        // ---- cmap table header ----
        data.write_u16::<BigEndian>(0).unwrap(); // version
        data.write_u16::<BigEndian>(1).unwrap(); // numSubtables = 1

        // subtable record: platform=3 (Windows), encoding=1 (Unicode BMP)
        let subtable_offset: u32 = 4 + 8; // cmap header (4) + 1 record (8)
        data.write_u16::<BigEndian>(3).unwrap(); // platformID
        data.write_u16::<BigEndian>(encoding_id).unwrap(); // encodingID
        data.write_u32::<BigEndian>(subtable_offset).unwrap();

        // ---- cmap format 4 subtable ----
        // Build segments from mappings. Each mapping is (charCode, gid).
        // For simplicity, create one segment per mapping + the sentinel 0xFFFF segment.
        let mut segments: Vec<(u16, u16, i16)> = Vec::new(); // (start, end, delta)
        for &(char_code, gid) in mappings {
            let delta = gid as i16 - char_code as i16;
            segments.push((char_code, char_code, delta));
        }
        segments.push((0xFFFF, 0xFFFF, 1)); // sentinel

        let seg_count = segments.len();
        let seg_count_x2 = (seg_count * 2) as u16;

        data.write_u16::<BigEndian>(4).unwrap(); // format
                                                 // length placeholder (we'll fill in later)
        let length_pos = data.len();
        data.write_u16::<BigEndian>(0).unwrap(); // length
        data.write_u16::<BigEndian>(0).unwrap(); // language

        data.write_u16::<BigEndian>(seg_count_x2).unwrap();
        data.write_u16::<BigEndian>(0).unwrap(); // searchRange
        data.write_u16::<BigEndian>(0).unwrap(); // entrySelector
        data.write_u16::<BigEndian>(0).unwrap(); // rangeShift

        // endCode array
        for seg in &segments {
            data.write_u16::<BigEndian>(seg.1).unwrap();
        }
        // reserved pad
        data.write_u16::<BigEndian>(0).unwrap();
        // startCode array
        for seg in &segments {
            data.write_u16::<BigEndian>(seg.0).unwrap();
        }
        // idDelta array
        for seg in &segments {
            data.write_i16::<BigEndian>(seg.2).unwrap();
        }
        // idRangeOffset array (all zeros = use delta formula)
        for _ in &segments {
            data.write_u16::<BigEndian>(0).unwrap();
        }

        // Fill in format 4 length
        let fmt4_start = length_pos - 2; // format field
        let fmt4_len = data.len() - fmt4_start;
        let len_bytes = (fmt4_len as u16).to_be_bytes();
        data[length_pos] = len_bytes[0];
        data[length_pos + 1] = len_bytes[1];

        data
    }

    /// A Macintosh Arabic `(1,4)` subtable keys glyphs by Mac-Arabic codes,
    /// not Unicode: 0xC7 is ALEF (U+0627) and 0xE3 is KAF (U+0643). A font
    /// with no Unicode subtable beside it decoded its text as the Latin and
    /// symbol characters those bytes name in other code pages.
    #[test]
    fn test_a_mac_arabic_subtable_maps_codes_through_mac_arabic() {
        // platformID at bytes 32..34, encodingID at 34..36 (sfnt header 12,
        // one table record 16, cmap header 4).
        let as_mac_arabic = |mut font: Vec<u8>| {
            font[32..34].copy_from_slice(&1u16.to_be_bytes());
            font[34..36].copy_from_slice(&4u16.to_be_bytes());
            font
        };
        let mut ids = [0u8; 256];
        ids[0xC7] = 5;
        ids[0xE3] = 6;
        ids[b'A' as usize] = 7;
        let cmap =
            TrueTypeCMap::from_font_data(&as_mac_arabic(build_truetype_with_cmap_format0(ids)))
                .expect("format 0");
        assert_eq!(cmap.get_unicode(5), Some('\u{0627}'));
        assert_eq!(cmap.get_unicode(6), Some('\u{0643}'));
        assert_eq!(cmap.get_unicode(7), Some('A'));

        let cmap = TrueTypeCMap::from_font_data(&as_mac_arabic(build_truetype_with_cmap_format4(
            &[(0xC7, 9)],
        )))
        .expect("format 4");
        assert_eq!(cmap.get_unicode(9), Some('\u{0627}'));
    }

    /// Build a minimal TrueType font with a cmap format 0 table.
    /// `glyph_ids` is the 256-entry byte → glyph id array.
    fn build_truetype_with_cmap_format0(glyph_ids: [u8; 256]) -> Vec<u8> {
        let mut data = Vec::new();

        // sfnt header
        data.write_u32::<BigEndian>(0x00010000).unwrap();
        data.write_u16::<BigEndian>(1).unwrap(); // numTables
        data.write_u16::<BigEndian>(16).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();

        // table directory
        let cmap_offset: u32 = 12 + 16;
        data.write_u32::<BigEndian>(0x636D6170).unwrap(); // 'cmap'
        data.write_u32::<BigEndian>(0).unwrap(); // checksum
        data.write_u32::<BigEndian>(cmap_offset).unwrap();
        data.write_u32::<BigEndian>(0).unwrap(); // length

        // cmap table header
        data.write_u16::<BigEndian>(0).unwrap(); // version
        data.write_u16::<BigEndian>(1).unwrap(); // numSubtables = 1

        // Use platform (1, 0) — Macintosh / Roman — so the parser routes
        // directly through the format-0 path.
        let subtable_offset: u32 = 4 + 8;
        data.write_u16::<BigEndian>(1).unwrap(); // platformID = Macintosh
        data.write_u16::<BigEndian>(0).unwrap(); // encodingID = Roman
        data.write_u32::<BigEndian>(subtable_offset).unwrap();

        // ---- cmap format 0 subtable ----
        data.write_u16::<BigEndian>(0).unwrap(); // format
        data.write_u16::<BigEndian>(262).unwrap(); // length (fixed for format 0)
        data.write_u16::<BigEndian>(0).unwrap(); // language
        data.extend_from_slice(&glyph_ids);

        data
    }

    /// Build a minimal TrueType font with a cmap format 6 table.
    fn build_truetype_with_cmap_format6(first_code: u16, gids: &[u16]) -> Vec<u8> {
        let mut data = Vec::new();

        // sfnt header
        data.write_u32::<BigEndian>(0x00010000).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(16).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();

        // table directory
        let cmap_offset: u32 = 12 + 16;
        data.write_u32::<BigEndian>(0x636D6170).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        data.write_u32::<BigEndian>(cmap_offset).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();

        // cmap header
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(3).unwrap(); // platform 3
        data.write_u16::<BigEndian>(1).unwrap(); // encoding 1
        data.write_u32::<BigEndian>(4 + 8).unwrap();

        // format 6
        data.write_u16::<BigEndian>(6).unwrap(); // format
        data.write_u16::<BigEndian>((10 + gids.len() * 2) as u16)
            .unwrap(); // length
        data.write_u16::<BigEndian>(0).unwrap(); // language
        data.write_u16::<BigEndian>(first_code).unwrap();
        data.write_u16::<BigEndian>(gids.len() as u16).unwrap();
        for &gid in gids {
            data.write_u16::<BigEndian>(gid).unwrap();
        }

        data
    }

    /// Build a minimal TrueType font with a cmap format 12 table.
    fn build_truetype_with_cmap_format12(groups: &[(u32, u32, u32)]) -> Vec<u8> {
        let mut data = Vec::new();

        // sfnt header
        data.write_u32::<BigEndian>(0x00010000).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(16).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();

        // table directory
        let cmap_offset: u32 = 12 + 16;
        data.write_u32::<BigEndian>(0x636D6170).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        data.write_u32::<BigEndian>(cmap_offset).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();

        // cmap header
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(3).unwrap(); // platform 3
        data.write_u16::<BigEndian>(10).unwrap(); // encoding 10 (full repertoire)
        data.write_u32::<BigEndian>(4 + 8).unwrap();

        // format 12
        data.write_u16::<BigEndian>(12).unwrap(); // format
        data.write_u16::<BigEndian>(0).unwrap(); // reserved
        data.write_u32::<BigEndian>((16 + groups.len() * 12) as u32)
            .unwrap(); // length
        data.write_u32::<BigEndian>(0).unwrap(); // language
        data.write_u32::<BigEndian>(groups.len() as u32).unwrap();
        for &(start, end, start_gid) in groups {
            data.write_u32::<BigEndian>(start).unwrap();
            data.write_u32::<BigEndian>(end).unwrap();
            data.write_u32::<BigEndian>(start_gid).unwrap();
        }

        data
    }

    /// A standalone cmap format-4 subtable body (format … idRangeOffset), one
    /// segment per `(code, gid)` mapping plus the `0xFFFF` sentinel.
    fn fmt4_subtable(mappings: &[(u16, u16)]) -> Vec<u8> {
        let mut segs: Vec<(u16, u16, i16)> = mappings
            .iter()
            .map(|&(c, g)| (c, c, (g as i32 - c as i32) as i16))
            .collect();
        segs.push((0xFFFF, 0xFFFF, 1));
        let mut s = Vec::new();
        s.write_u16::<BigEndian>(4).unwrap(); // format
        let len_pos = s.len();
        s.write_u16::<BigEndian>(0).unwrap(); // length placeholder
        s.write_u16::<BigEndian>(0).unwrap(); // language
        s.write_u16::<BigEndian>((segs.len() * 2) as u16).unwrap(); // segCountX2
        for _ in 0..3 {
            s.write_u16::<BigEndian>(0).unwrap(); // searchRange/entrySelector/rangeShift
        }
        for seg in &segs {
            s.write_u16::<BigEndian>(seg.1).unwrap(); // endCode
        }
        s.write_u16::<BigEndian>(0).unwrap(); // reserved pad
        for seg in &segs {
            s.write_u16::<BigEndian>(seg.0).unwrap(); // startCode
        }
        for seg in &segs {
            s.write_i16::<BigEndian>(seg.2).unwrap(); // idDelta
        }
        for _ in &segs {
            s.write_u16::<BigEndian>(0).unwrap(); // idRangeOffset
        }
        let len = (s.len() as u16).to_be_bytes();
        s[len_pos] = len[0];
        s[len_pos + 1] = len[1];
        s
    }

    /// Two-subtable cmap: a `(3,1)` Unicode subtable and a `(3,0)` symbol one.
    fn cmap_two_subtables(unicode: &[(u16, u16)], symbol: &[(u16, u16)]) -> Vec<u8> {
        let body_uni = fmt4_subtable(unicode);
        let body_sym = fmt4_subtable(symbol);
        let off_uni = 4 + 2 * 8; // version+numTables + 2 encoding records
        let off_sym = off_uni + body_uni.len();
        let mut t = Vec::new();
        t.write_u16::<BigEndian>(0).unwrap(); // version
        t.write_u16::<BigEndian>(2).unwrap(); // numTables
        for (plat, enc, off) in [(3u16, 1u16, off_uni), (3, 0, off_sym)] {
            t.write_u16::<BigEndian>(plat).unwrap();
            t.write_u16::<BigEndian>(enc).unwrap();
            t.write_u32::<BigEndian>(off as u32).unwrap();
        }
        t.extend(body_uni);
        t.extend(body_sym);
        t
    }

    /// Assemble an sfnt from `(tag, data)` tables — sorted by tag (the directory
    /// is binary-searched), 4-byte aligned. Just enough for `ttf-parser`.
    fn assemble(mut tables: Vec<(u32, Vec<u8>)>) -> Vec<u8> {
        tables.sort_by_key(|(tag, _)| *tag);
        let mut out = Vec::new();
        out.write_u32::<BigEndian>(0x0001_0000).unwrap(); // sfnt version
        out.write_u16::<BigEndian>(tables.len() as u16).unwrap();
        for _ in 0..3 {
            out.write_u16::<BigEndian>(0).unwrap(); // searchRange/entrySelector/rangeShift
        }
        let mut offset = 12 + tables.len() * 16;
        for (tag, data) in &tables {
            out.write_u32::<BigEndian>(*tag).unwrap();
            out.write_u32::<BigEndian>(0).unwrap(); // checksum (unchecked)
            out.write_u32::<BigEndian>(offset as u32).unwrap();
            out.write_u32::<BigEndian>(data.len() as u32).unwrap();
            offset += (data.len() + 3) & !3;
        }
        for (_, data) in &tables {
            out.extend_from_slice(data);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        out
    }

    /// Regression for the symbolic-font Ç→Ê bug, exercising the real
    /// `from_font_data` → `ttf-parser` extraction path. The content byte is NOT
    /// the GID: the `(3,0)` subtable maps byte 3 → GID 2 (the `Ç` glyph), while
    /// the byte used directly as a GID hits GID 3 → `Ê` (the old behaviour).
    #[test]
    fn symbolic_byte_resolves_via_symbol_cmap() {
        // head/hhea/maxp are the minimum ttf-parser's Face::parse requires.
        let mut head = Vec::new();
        head.write_u16::<BigEndian>(1).unwrap(); // majorVersion
        head.write_u16::<BigEndian>(0).unwrap(); // minorVersion
        head.write_u32::<BigEndian>(0).unwrap(); // fontRevision
        head.write_u32::<BigEndian>(0).unwrap(); // checkSumAdjustment
        head.write_u32::<BigEndian>(0x5F0F_3CF5).unwrap(); // magicNumber
        head.write_u16::<BigEndian>(0).unwrap(); // flags
        head.write_u16::<BigEndian>(1000).unwrap(); // unitsPerEm (offset 18)
        head.write_u64::<BigEndian>(0).unwrap(); // created
        head.write_u64::<BigEndian>(0).unwrap(); // modified
        for v in [0i16, 0, 1000, 1000, 0, 0, 0, 0, 0] {
            head.write_i16::<BigEndian>(v).unwrap(); // xMin..glyphDataFormat (incl. indexToLocFormat=0)
        }
        assert_eq!(head.len(), 54);

        let mut hhea = Vec::new();
        hhea.write_u16::<BigEndian>(1).unwrap(); // majorVersion
        hhea.write_u16::<BigEndian>(0).unwrap(); // minorVersion
        for v in [800i16, -200, 0, 1000, 0, 0, 1000, 1, 0, 0, 0, 0, 0, 0, 0] {
            hhea.write_i16::<BigEndian>(v).unwrap();
        }
        hhea.write_u16::<BigEndian>(1).unwrap(); // numberOfHMetrics (offset 34)
        assert_eq!(hhea.len(), 36);

        let mut maxp = Vec::new();
        maxp.write_u32::<BigEndian>(0x0000_5000).unwrap(); // version 0.5
        maxp.write_u16::<BigEndian>(4).unwrap(); // numGlyphs

        let cmap = cmap_two_subtables(&[(0x00C7, 2), (0x00CA, 3)], &[(3, 2)]);
        let font = assemble(vec![
            (0x6865_6164, head), // 'head'
            (0x6868_6561, hhea), // 'hhea'
            (0x6D61_7870, maxp), // 'maxp'
            (0x636D_6170, cmap), // 'cmap'
        ]);

        let parsed = TrueTypeCMap::from_font_data(&font).expect("parse synthetic font");
        assert_eq!(parsed.code_to_gid(3), Some(2)); // byte → GID via (3,0)
        assert_eq!(parsed.get_unicode(2), Some('Ç')); // fixed: byte → GID → Unicode
        assert_eq!(parsed.get_unicode(3), Some('Ê')); // old byte-as-GID path was wrong
        assert_eq!(parsed.code_to_gid(99), None); // no symbol entry → fallback to byte-as-GID
    }

    #[test]
    fn test_sfnt_header_parsing() {
        // Valid TrueType with empty cmap format 4
        let data = build_truetype_with_cmap_format4(&[]);
        let cmap = TrueTypeCMap::from_font_data(&data).unwrap();
        assert!(cmap.is_empty());
    }

    #[test]
    fn test_invalid_sfnt_version() {
        let mut data = vec![0u8; 100];
        // Invalid version bytes
        data[0] = 0xFF;
        data[1] = 0xFF;
        data[2] = 0xFF;
        data[3] = 0xFF;
        let result = TrueTypeCMap::from_font_data(&data);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Invalid sfnt version"));
    }

    #[test]
    fn test_opentype_version_accepted() {
        // Build data with OTTO version
        let mut data = build_truetype_with_cmap_format4(&[(65, 1)]); // 'A' -> gid 1
                                                                     // Replace version with OTTO (0x4F54544F)
        data[0] = 0x4F;
        data[1] = 0x54;
        data[2] = 0x54;
        data[3] = 0x4F;
        let result = TrueTypeCMap::from_font_data(&data);
        assert!(result.is_ok());
    }

    #[test]
    fn test_apple_truetype_version_accepted() {
        let mut data = build_truetype_with_cmap_format4(&[(65, 1)]);
        // Replace version with "true" (0x74727565)
        data[0] = 0x74;
        data[1] = 0x72;
        data[2] = 0x75;
        data[3] = 0x65;
        let result = TrueTypeCMap::from_font_data(&data);
        assert!(result.is_ok());
    }

    #[test]
    fn test_no_cmap_table() {
        let mut data = Vec::new();
        // sfnt header with 1 table but NOT cmap
        data.write_u32::<BigEndian>(0x00010000).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(16).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        // table record for 'head' (not 'cmap')
        data.write_u32::<BigEndian>(0x68656164).unwrap(); // 'head'
        data.write_u32::<BigEndian>(0).unwrap();
        data.write_u32::<BigEndian>(28).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();

        let result = TrueTypeCMap::from_font_data(&data);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("cmap table not found"));
    }

    #[test]
    fn test_format4_basic_ascii() {
        // Map A(65)->1, B(66)->2, C(67)->3
        let data = build_truetype_with_cmap_format4(&[(65, 1), (66, 2), (67, 3)]);
        let cmap = TrueTypeCMap::from_font_data(&data).unwrap();
        assert_eq!(cmap.len(), 3);
        assert_eq!(cmap.get_unicode(1), Some('A'));
        assert_eq!(cmap.get_unicode(2), Some('B'));
        assert_eq!(cmap.get_unicode(3), Some('C'));
        assert_eq!(cmap.get_unicode(4), None);
    }

    #[test]
    fn test_format4_extended_unicode() {
        // Map some non-ASCII: é(233)->10, ñ(241)->11
        let data = build_truetype_with_cmap_format4(&[(233, 10), (241, 11)]);
        let cmap = TrueTypeCMap::from_font_data(&data).unwrap();
        assert_eq!(cmap.get_unicode(10), Some('é'));
        assert_eq!(cmap.get_unicode(11), Some('ñ'));
    }

    #[test]
    fn test_format6_basic() {
        // Format 6: first_code=65, gids=[1, 2, 3] -> maps A->gid1, B->gid2, C->gid3
        let data = build_truetype_with_cmap_format6(65, &[1, 2, 3]);
        let cmap = TrueTypeCMap::from_font_data(&data).unwrap();
        assert_eq!(cmap.len(), 3);
        assert_eq!(cmap.get_unicode(1), Some('A'));
        assert_eq!(cmap.get_unicode(2), Some('B'));
        assert_eq!(cmap.get_unicode(3), Some('C'));
    }

    #[test]
    fn test_format6_non_zero_first_code() {
        // Start at code 48 ('0') for digits
        let data = build_truetype_with_cmap_format6(48, &[10, 11, 12]);
        let cmap = TrueTypeCMap::from_font_data(&data).unwrap();
        assert_eq!(cmap.get_unicode(10), Some('0'));
        assert_eq!(cmap.get_unicode(11), Some('1'));
        assert_eq!(cmap.get_unicode(12), Some('2'));
    }

    /// A format 4 table from raw segments `(start, end, idDelta,
    /// idRangeOffset)`, sentinel included by the caller, and a glyphIdArray.
    fn build_truetype_with_cmap_format4_raw(
        segments: &[(u16, u16, i16, u16)],
        glyph_ids: &[u16],
    ) -> Vec<u8> {
        let mut data = Vec::new();
        data.write_u32::<BigEndian>(0x00010000).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(16).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u32::<BigEndian>(0x636D6170).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        data.write_u32::<BigEndian>(12 + 16).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(3).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u32::<BigEndian>(4 + 8).unwrap();
        data.write_u16::<BigEndian>(4).unwrap();
        let len = 16 + segments.len() * 8 + glyph_ids.len() * 2;
        data.write_u16::<BigEndian>(len as u16).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>((segments.len() * 2) as u16)
            .unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        for s in segments {
            data.write_u16::<BigEndian>(s.1).unwrap();
        }
        data.write_u16::<BigEndian>(0).unwrap();
        for s in segments {
            data.write_u16::<BigEndian>(s.0).unwrap();
        }
        for s in segments {
            data.write_i16::<BigEndian>(s.2).unwrap();
        }
        for s in segments {
            data.write_u16::<BigEndian>(s.3).unwrap();
        }
        for g in glyph_ids {
            data.write_u16::<BigEndian>(*g).unwrap();
        }
        data
    }

    /// Parse on another thread and give up after `secs`: an unbounded group
    /// span never returns.
    fn parse_within(data: Vec<u8>, secs: u64) -> Result<TrueTypeCMap, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(TrueTypeCMap::from_font_data(&data));
        });
        rx.recv_timeout(std::time::Duration::from_secs(secs))
            .expect("the cmap must parse in bounded time")
    }

    /// A format 12 group maps a run of codes to a run of glyph IDs. Glyph IDs
    /// are 16-bit and codes stop at U+10FFFF, and groups do not overlap, so a
    /// table's groups span at most the Unicode range. A group spanning every
    /// 32-bit code, repeated a thousand times, iterated 4.3 × 10^12 times.
    #[test]
    fn test_format12_groups_are_bounded_by_what_they_can_map() {
        let groups = vec![(0u32, 0xFFFF_FFFFu32, 1u32); 1000];
        let cmap = parse_within(build_truetype_with_cmap_format12(&groups), 20).unwrap();
        assert!(cmap.len() <= 0x1_0000);
    }

    /// A group whose start glyph ID is near `u32::MAX` overflowed the glyph ID
    /// it computed for its second code.
    #[test]
    fn test_format12_glyph_ids_past_the_last_are_not_computed() {
        let cmap =
            parse_within(build_truetype_with_cmap_format12(&[(65, 70, 0xFFFF_FFFE)]), 20).unwrap();
        assert!(cmap.len() <= 6);
    }

    /// `idRangeOffset / 2 + (code - start) + segment - segCount` underflowed
    /// for an offset that points into the idRangeOffset array itself: code 65
    /// here lands on segment 1's own idRangeOffset entry and maps nothing,
    /// while code 66 lands on glyphIdArray[0] and maps to glyph 7.
    #[test]
    fn test_format4_range_offset_below_the_array_maps_nothing() {
        let data = build_truetype_with_cmap_format4_raw(
            &[(65, 66, 0, 2), (0xFFFF, 0xFFFF, 1, 0)],
            &[7, 8],
        );
        let cmap = parse_within(data, 20).unwrap();
        assert_eq!(cmap.get_unicode(7), Some('B'));
        assert_eq!(cmap.len(), 1, "code 65 maps nothing");
    }

    #[test]
    fn test_format12_basic() {
        // One group: chars 65-67 -> gids 1-3
        let data = build_truetype_with_cmap_format12(&[(65, 67, 1)]);
        let cmap = TrueTypeCMap::from_font_data(&data).unwrap();
        assert_eq!(cmap.len(), 3);
        assert_eq!(cmap.get_unicode(1), Some('A'));
        assert_eq!(cmap.get_unicode(2), Some('B'));
        assert_eq!(cmap.get_unicode(3), Some('C'));
    }

    #[test]
    fn test_format12_multiple_groups() {
        let data = build_truetype_with_cmap_format12(&[
            (65, 67, 1),  // A-C -> gids 1-3
            (48, 50, 10), // 0-2 -> gids 10-12
        ]);
        let cmap = TrueTypeCMap::from_font_data(&data).unwrap();
        assert_eq!(cmap.len(), 6);
        assert_eq!(cmap.get_unicode(1), Some('A'));
        assert_eq!(cmap.get_unicode(10), Some('0'));
        assert_eq!(cmap.get_unicode(12), Some('2'));
    }

    #[test]
    fn test_get_unicode_missing() {
        let data = build_truetype_with_cmap_format4(&[(65, 1)]);
        let cmap = TrueTypeCMap::from_font_data(&data).unwrap();
        assert_eq!(cmap.get_unicode(999), None);
    }

    #[test]
    fn test_len_and_is_empty() {
        let data_empty = build_truetype_with_cmap_format4(&[]);
        let cmap_empty = TrueTypeCMap::from_font_data(&data_empty).unwrap();
        assert_eq!(cmap_empty.len(), 0);
        assert!(cmap_empty.is_empty());

        let data_one = build_truetype_with_cmap_format4(&[(65, 1)]);
        let cmap_one = TrueTypeCMap::from_font_data(&data_one).unwrap();
        assert_eq!(cmap_one.len(), 1);
        assert!(!cmap_one.is_empty());
    }

    #[test]
    fn test_cmap_format0_byte_indexed() {
        // Build a format-0 cmap where byte code 0x41 ('A') maps to gid 10,
        // 0x42 ('B') to gid 11, and everything else is 0 (.notdef).
        let mut gids = [0u8; 256];
        gids[0x41] = 10;
        gids[0x42] = 11;
        gids[0x7A] = 50;
        let data = build_truetype_with_cmap_format0(gids);
        let cmap = TrueTypeCMap::from_font_data(&data).expect("format 0 parse");
        assert_eq!(cmap.get_unicode(10), Some('A'));
        assert_eq!(cmap.get_unicode(11), Some('B'));
        assert_eq!(cmap.get_unicode(50), Some('z'));
        // Absent glyphs map to nothing.
        assert_eq!(cmap.get_unicode(99), None);
    }

    #[test]
    fn test_cmap_format0_mac_roman_high_half() {
        // Byte 0x8A in Mac Roman is 'ä' (U+00E4), not raw 0x8A.
        let mut gids = [0u8; 256];
        gids[0x41] = 10; // 'A' — ASCII pass-through
        gids[0x8A] = 20; // 'ä' via Mac Roman table
        gids[0xA5] = 30; // '•' bullet via Mac Roman
        let data = build_truetype_with_cmap_format0(gids);
        let cmap = TrueTypeCMap::from_font_data(&data).expect("format 0 parse");
        assert_eq!(cmap.get_unicode(10), Some('A'));
        assert_eq!(
            cmap.get_unicode(20),
            Some('ä'),
            "Mac Roman 0x8A must map to U+00E4 (a-umlaut), not raw 0x8A"
        );
        assert_eq!(cmap.get_unicode(30), Some('•'));
    }

    #[test]
    fn test_cmap_format0_rejects_truncated() {
        // 256-byte array but declared length wrong → truncated.
        let mut data = Vec::new();
        data.write_u32::<BigEndian>(0x00010000).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(16).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        let cmap_offset: u32 = 12 + 16;
        data.write_u32::<BigEndian>(0x636D6170).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        data.write_u32::<BigEndian>(cmap_offset).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u32::<BigEndian>(4 + 8).unwrap();
        data.write_u16::<BigEndian>(0).unwrap(); // format
                                                 // Declare the correct length (262) but only append 8 bytes of
                                                 // glyphIdArray instead of 256 — parser should detect the
                                                 // truncation via read_exact.
        data.write_u16::<BigEndian>(262).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.extend_from_slice(&[0u8; 8]);
        let result = TrueTypeCMap::from_font_data(&data);
        assert!(result.is_err());
    }

    #[test]
    fn test_unsupported_cmap_format() {
        let mut data = Vec::new();
        // sfnt header
        data.write_u32::<BigEndian>(0x00010000).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(16).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        // cmap table directory entry
        let cmap_offset: u32 = 12 + 16;
        data.write_u32::<BigEndian>(0x636D6170).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        data.write_u32::<BigEndian>(cmap_offset).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        // cmap header
        data.write_u16::<BigEndian>(0).unwrap(); // version
        data.write_u16::<BigEndian>(1).unwrap(); // 1 subtable
        data.write_u16::<BigEndian>(3).unwrap(); // platform 3
        data.write_u16::<BigEndian>(1).unwrap(); // encoding 1
        data.write_u32::<BigEndian>(4 + 8).unwrap(); // subtable offset
                                                     // format 2 (unsupported)
        data.write_u16::<BigEndian>(2).unwrap();

        let result = TrueTypeCMap::from_font_data(&data);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Unsupported cmap format"));
    }

    #[test]
    fn test_unsupported_cmap_version() {
        let mut data = Vec::new();
        // sfnt header
        data.write_u32::<BigEndian>(0x00010000).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(16).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        // cmap table directory entry
        let cmap_offset: u32 = 12 + 16;
        data.write_u32::<BigEndian>(0x636D6170).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        data.write_u32::<BigEndian>(cmap_offset).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        // cmap header with invalid version
        data.write_u16::<BigEndian>(99).unwrap(); // version != 0

        let result = TrueTypeCMap::from_font_data(&data);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .contains("Unsupported cmap table version"));
    }

    #[test]
    fn test_no_suitable_subtable() {
        let mut data = Vec::new();
        // sfnt header
        data.write_u32::<BigEndian>(0x00010000).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(16).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        // cmap table directory entry
        let cmap_offset: u32 = 12 + 16;
        data.write_u32::<BigEndian>(0x636D6170).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        data.write_u32::<BigEndian>(cmap_offset).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        // cmap header with 0 subtables
        data.write_u16::<BigEndian>(0).unwrap(); // version
        data.write_u16::<BigEndian>(0).unwrap(); // 0 subtables

        let result = TrueTypeCMap::from_font_data(&data);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("No suitable cmap subtable"));
    }

    #[test]
    fn test_truncated_data() {
        // Just a few bytes - not even a valid header
        let data = vec![0u8; 4];
        let result = TrueTypeCMap::from_font_data(&data);
        assert!(result.is_err());
    }

    #[test]
    fn test_clone_and_debug() {
        let data = build_truetype_with_cmap_format4(&[(65, 1)]);
        let cmap = TrueTypeCMap::from_font_data(&data).unwrap();
        let cloned = cmap.clone();
        assert_eq!(cloned.get_unicode(1), Some('A'));
        let debug = format!("{:?}", cmap);
        assert!(debug.contains("TrueTypeCMap"));
    }

    #[test]
    fn test_platform_priority_windows_full_over_bmp() {
        // Build a font with 2 subtables: platform 3/encoding 1 and 3/10
        // The 3/10 (full) should be preferred
        let mut data = Vec::new();

        // sfnt header
        data.write_u32::<BigEndian>(0x00010000).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u16::<BigEndian>(16).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();
        data.write_u16::<BigEndian>(0).unwrap();

        let cmap_offset: u32 = 12 + 16;
        data.write_u32::<BigEndian>(0x636D6170).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();
        data.write_u32::<BigEndian>(cmap_offset).unwrap();
        data.write_u32::<BigEndian>(0).unwrap();

        // cmap header with 2 subtables
        data.write_u16::<BigEndian>(0).unwrap(); // version
        data.write_u16::<BigEndian>(2).unwrap(); // 2 subtables

        // Both point to same subtable (format 12) for simplicity
        let subtable_off: u32 = 4 + 8 * 2; // cmap header + 2 records
                                           // Record 1: platform 3, encoding 1
        data.write_u16::<BigEndian>(3).unwrap();
        data.write_u16::<BigEndian>(1).unwrap();
        data.write_u32::<BigEndian>(subtable_off).unwrap();
        // Record 2: platform 3, encoding 10 (higher priority)
        data.write_u16::<BigEndian>(3).unwrap();
        data.write_u16::<BigEndian>(10).unwrap();
        data.write_u32::<BigEndian>(subtable_off).unwrap();

        // format 12 subtable: one group: A(65)->gid1
        data.write_u16::<BigEndian>(12).unwrap();
        data.write_u16::<BigEndian>(0).unwrap(); // reserved
        data.write_u32::<BigEndian>(28).unwrap(); // length
        data.write_u32::<BigEndian>(0).unwrap(); // language
        data.write_u32::<BigEndian>(1).unwrap(); // 1 group
        data.write_u32::<BigEndian>(65).unwrap();
        data.write_u32::<BigEndian>(65).unwrap();
        data.write_u32::<BigEndian>(1).unwrap();

        let cmap = TrueTypeCMap::from_font_data(&data).unwrap();
        assert_eq!(cmap.get_unicode(1), Some('A'));
    }

    /// A `(3,0)` symbol cmap's reverse map must not report the PUA offset as
    /// the character.
    ///
    /// §9.6.6.4 (`pdf.md:18396`) has the reader look up `0xF000 + code` in a
    /// symbol cmap, and `build_symbol_code_to_gid` does exactly that on the way
    /// in. The offset selects a **glyph description**; it is not a character
    /// value. Reported symptoms were U+F02B where the character is `'+'` (0x2B)
    /// and U+F03D where it is `'='` (0x3D) — the code with 0xF0 prepended.
    #[test]
    fn test_a_symbol_cmap_reverse_map_strips_the_pua_offset() {
        // gid 1 <- 0xF02B ('+'), gid 2 <- 0xF03D ('=')
        let font = build_truetype_with_cmap_format4_enc(&[(0xF02B, 1), (0xF03D, 2)], 0);
        let cmap = TrueTypeCMap::from_font_data(&font).expect("parse");
        assert_eq!(cmap.get_unicode(1), Some('+'), "0xF02B is '+' with 0xF0 prepended");
        assert_eq!(cmap.get_unicode(2), Some('='), "0xF03D is '=' with 0xF0 prepended");
    }

    /// §9.6.6.4 permits a symbol cmap in any of four ranges, 0x0000 among them.
    /// A `(3,0)` font whose codes are genuinely 0x0000..0x00FF must be left
    /// exactly as it is — the control that stops the fix being "mask every code
    /// with 0x00FF".
    #[test]
    fn test_a_symbol_cmap_already_in_the_low_range_is_unchanged() {
        let font = build_truetype_with_cmap_format4_enc(&[(0x2B, 1), (0x3D, 2)], 0);
        let cmap = TrueTypeCMap::from_font_data(&font).expect("parse");
        assert_eq!(cmap.get_unicode(1), Some('+'));
        assert_eq!(cmap.get_unicode(2), Some('='));
    }

    /// The other control: a `(3,1)` Unicode cmap is not a symbol cmap, and a
    /// code in the Private Use Area there is the character the font means.
    /// Stripping it would corrupt every icon font.
    #[test]
    fn test_a_unicode_cmap_keeps_its_private_use_codepoints() {
        let font = build_truetype_with_cmap_format4_enc(&[(0xF02B, 1)], 1);
        let cmap = TrueTypeCMap::from_font_data(&font).expect("parse");
        assert_eq!(
            cmap.get_unicode(1),
            char::from_u32(0xF02B),
            "a (3,1) cmap's U+F02B is a deliberate PUA assignment, not an offset"
        );
    }
}
