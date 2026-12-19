//! Font descriptors (ISO 32000-1 §9.8): the metrics and attributes a font
//! dictionary describes its font with, including the subset and style data
//! of Tables 122, 124 and 125.

use crate::object::Object;
use std::collections::HashMap;

/// One font of a page with its descriptor.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct PageFontDescriptor {
    /// The font's name in the page's `/Font` resources.
    pub resource: String,
    /// `/BaseFont`.
    pub base_font: Option<String>,
    /// `/Subtype`: `Type1`, `TrueType`, `Type0`, `Type3`, ...
    pub subtype: Option<String>,
    /// The font descriptor: the font's own, or for a Type 0 font its
    /// descendant CIDFont's.
    pub descriptor: FontDescriptor,
}

/// A font descriptor's entries (Tables 122 and 124), defaults applied.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct FontDescriptor {
    /// `/FontName`.
    pub font_name: Option<String>,
    /// `/FontFamily`.
    pub font_family: Option<String>,
    /// `/FontStretch`: `Normal`, `Condensed`, `Expanded`, ...
    pub font_stretch: Option<String>,
    /// `/FontWeight`: 100 to 900.
    pub font_weight: Option<f64>,
    /// `/Flags` (§9.8.2).
    pub flags: u32,
    /// `/FontBBox`.
    pub font_bbox: Option<[f64; 4]>,
    /// `/ItalicAngle`.
    pub italic_angle: f64,
    /// `/Ascent`.
    pub ascent: f64,
    /// `/Descent`.
    pub descent: f64,
    /// `/Leading` (default 0).
    pub leading: f64,
    /// `/CapHeight`.
    pub cap_height: f64,
    /// `/XHeight` (default 0).
    pub x_height: f64,
    /// `/StemV`.
    pub stem_v: f64,
    /// `/StemH` (default 0).
    pub stem_h: f64,
    /// `/AvgWidth` (default 0).
    pub avg_width: f64,
    /// `/MaxWidth` (default 0).
    pub max_width: f64,
    /// `/MissingWidth` (default 0).
    pub missing_width: f64,
    /// `/CharSet` (Type 1): the glyph names a subset defines.
    pub char_set: Vec<String>,
    /// `/CIDSet` (CIDFonts): the bitmap of CIDs a subset holds, CID 0 the
    /// high bit of the first byte.
    #[serde(serialize_with = "crate::read_json::base64_opt")]
    pub cid_set: Option<Vec<u8>>,
    /// `/Style /Panose` (Table 125): the 12-byte PANOSE classification.
    #[serde(serialize_with = "crate::read_json::base64_opt")]
    pub panose: Option<Vec<u8>>,
    /// `/Lang`: the font's language (RFC 3066).
    pub lang: Option<String>,
    /// `/FD`: per glyph class, the entries overriding this descriptor.
    pub glyph_classes: Vec<(String, FontDescriptor)>,
}

impl FontDescriptor {
    /// Read a font descriptor; `resolve` loads an indirect value and
    /// `stream_bytes` decodes a stream.
    pub(crate) fn from_dict(
        dict: &HashMap<String, Object>,
        resolve: &impl Fn(&Object) -> Object,
        stream_bytes: &impl Fn(&Object) -> Option<Vec<u8>>,
        depth: usize,
    ) -> Self {
        let get = |k: &str| dict.get(k).map(resolve);
        let number = |k: &str| match get(k) {
            Some(Object::Integer(i)) => Some(i as f64),
            Some(Object::Real(r)) => Some(r),
            _ => None,
        };
        let name = |k: &str| get(k).and_then(|n| n.as_name().map(str::to_string));
        let bytes = |o: Option<Object>| o.and_then(|s| s.as_string().map(<[u8]>::to_vec));
        let font_bbox = match get("FontBBox") {
            Some(Object::Array(b)) => b
                .iter()
                .map(|n| match resolve(n) {
                    Object::Integer(i) => Some(i as f64),
                    Object::Real(r) => Some(r),
                    _ => None,
                })
                .collect::<Option<Vec<f64>>>()
                .and_then(|b| <[f64; 4]>::try_from(b).ok()),
            _ => None,
        };
        // Table 122: CharSet lists names in PDF name syntax, `/a/b/c`.
        let char_set = bytes(get("CharSet"))
            .map(|s| {
                String::from_utf8_lossy(&s)
                    .split('/')
                    .map(str::trim)
                    .filter(|n| !n.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let cid_set = dict.get("CIDSet").and_then(stream_bytes);
        let panose = match get("Style") {
            Some(Object::Dictionary(style)) => bytes(style.get("Panose").map(resolve)),
            _ => None,
        };
        // FD's values override this descriptor for a glyph class; a nested
        // FD is not meaningful, so one level is read.
        let mut glyph_classes: Vec<(String, FontDescriptor)> = match get("FD") {
            Some(Object::Dictionary(fd)) if depth == 0 => fd
                .iter()
                .filter_map(|(class, d)| match resolve(d) {
                    Object::Dictionary(d) => Some((
                        class.clone(),
                        FontDescriptor::from_dict(&d, resolve, stream_bytes, depth + 1),
                    )),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        glyph_classes.sort_by(|a, b| a.0.cmp(&b.0));
        FontDescriptor {
            font_name: name("FontName"),
            font_family: bytes(get("FontFamily"))
                .map(|f| crate::text_string::decode_text_string(&f)),
            font_stretch: name("FontStretch"),
            font_weight: number("FontWeight"),
            flags: get("Flags")
                .and_then(|f| f.as_integer())
                .and_then(|f| u32::try_from(f).ok())
                .unwrap_or(0),
            font_bbox,
            italic_angle: number("ItalicAngle").unwrap_or(0.0),
            ascent: number("Ascent").unwrap_or(0.0),
            descent: number("Descent").unwrap_or(0.0),
            leading: number("Leading").unwrap_or(0.0),
            cap_height: number("CapHeight").unwrap_or(0.0),
            x_height: number("XHeight").unwrap_or(0.0),
            stem_v: number("StemV").unwrap_or(0.0),
            stem_h: number("StemH").unwrap_or(0.0),
            avg_width: number("AvgWidth").unwrap_or(0.0),
            max_width: number("MaxWidth").unwrap_or(0.0),
            missing_width: number("MissingWidth").unwrap_or(0.0),
            char_set,
            cid_set,
            panose,
            lang: name("Lang"),
            glyph_classes,
        }
    }
}
