//! Prepress data a page carries for preseparated output (ISO 32000-1 §14.11): its
//! separation dictionary, the colours a viewer draws page-boundary guidelines
//! in, the description of a printer's mark, a trap network's bookkeeping and the
//! OPI dictionary of an image proxy.
//!
//! Read-only. None of the box styles, marks, traps and OPI entries changes what a
//! page shows: a viewer uses the box styles to draw guides, a production tool uses
//! the rest to understand the file. An OPI dictionary names the high-resolution
//! image a workflow was meant to swap in for the proxy; this crate shows the proxy,
//! as the standard has a reader that does not run OPI do.

use crate::object::Object;

/// A page's separation dictionary (§14.11.4, Table 364): the page is one
/// plate of a preseparated document.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct SeparationInfo {
    /// `/Pages`: the 0-based indices of the pages that are the separations
    /// of the same document page, this one included. A reference to an
    /// object that is not a page is left out.
    pub pages: Vec<usize>,
    /// `/DeviceColorant`: the colorant this separation is rendered with,
    /// such as `Cyan` or `PANTONE 35 CV`.
    pub device_colorant: String,
    /// `/ColorSpace`: the Separation or DeviceN colour space that maps the
    /// colorant to the other colorants, resolved; `None` when absent.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub color_space: Option<Object>,
}

use std::collections::{BTreeMap, HashMap};

use crate::document::PdfDocument;
use crate::error::Result;

/// The most entries read from any one array or dictionary here.
const MAX_ENTRIES: usize = 4096;

fn number(o: &Object) -> Option<f32> {
    o.as_real()
        .map(|v| v as f32)
        .or_else(|| o.as_integer().map(|v| v as f32))
        .filter(|v| v.is_finite())
}

fn numbers(entry: Option<&Object>, doc: &PdfDocument, max: usize) -> Vec<f32> {
    let Some(array) = entry.and_then(|o| doc.resolve_object(o).ok()) else {
        return Vec::new();
    };
    array
        .as_array()
        .map(|items| {
            items
                .iter()
                .take(max)
                .filter_map(|o| doc.resolve_object(o).ok())
                .filter_map(|o| number(&o))
                .collect()
        })
        .unwrap_or_default()
}

fn names(entry: Option<&Object>, doc: &PdfDocument) -> Vec<String> {
    let Some(array) = entry.and_then(|o| doc.resolve_object(o).ok()) else {
        return Vec::new();
    };
    array
        .as_array()
        .map(|items| {
            items
                .iter()
                .take(MAX_ENTRIES)
                .filter_map(|o| doc.resolve_object(o).ok())
                .filter_map(|o| o.as_name().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn text(entry: Option<&Object>, doc: &PdfDocument) -> Option<String> {
    let resolved = doc.resolve_object(entry?).ok()?;
    resolved
        .as_string()
        .map(crate::optional_content::decode_pdf_text_string)
}

/// How a guideline is stroked (Table 361, `/S`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
pub enum GuidelineStyle {
    /// `S`, the default.
    #[default]
    Solid,
    /// `D`.
    Dashed,
}

/// How to draw the guideline of one page boundary (Table 361).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct BoxStyle {
    /// `/C`: the colour's red, green and blue components, default black.
    pub color: [f32; 3],
    /// `/W`: the line width in points, default 1.
    pub width: f32,
    /// `/S`: solid or dashed, default solid.
    pub style: GuidelineStyle,
    /// `/D`: the dash array, default `[3]`; used when the style is dashed.
    pub dash: Vec<f32>,
}

impl BoxStyle {
    fn from_dict(d: &HashMap<String, Object>, doc: &PdfDocument) -> Self {
        let color = numbers(d.get("C"), doc, 3);
        let color = match color.as_slice() {
            [r, g, b] => [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)],
            _ => [0.0, 0.0, 0.0],
        };
        let width = d
            .get("W")
            .and_then(|o| doc.resolve_object(o).ok())
            .as_ref()
            .and_then(number)
            .filter(|w| *w >= 0.0)
            .unwrap_or(1.0);
        let style = match d
            .get("S")
            .and_then(|o| doc.resolve_object(o).ok())
            .as_ref()
            .and_then(Object::as_name)
        {
            Some("D") => GuidelineStyle::Dashed,
            _ => GuidelineStyle::Solid,
        };
        let dash = numbers(d.get("D"), doc, 64);
        let dash = if dash.is_empty() || dash.iter().any(|v| *v < 0.0) {
            vec![3.0]
        } else {
            dash
        };
        Self {
            color,
            width,
            style,
            dash,
        }
    }
}

/// A page's box colour information dictionary (Table 360): how a viewer
/// draws the guidelines of each page boundary but the media box. A boundary
/// the page does not name takes the viewer's own settings, so is `None`.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct BoxColorInfo {
    /// `/CropBox`.
    pub crop_box: Option<BoxStyle>,
    /// `/BleedBox`.
    pub bleed_box: Option<BoxStyle>,
    /// `/TrimBox`.
    pub trim_box: Option<BoxStyle>,
    /// `/ArtBox`.
    pub art_box: Option<BoxStyle>,
}

/// What a printer's mark form says of itself (Table 363).
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct PrinterMarkForm {
    /// `/MarkStyle`: the mark in words, for presentation to a user.
    pub mark_style: Option<String>,
    /// `/Colorants`: colorant name to its `Separation` colour space, as
    /// written. Sorted by name.
    pub colorants: BTreeMap<String, Object>,
}

/// The bookkeeping of a trap network annotation (Table 366): what it is
/// valid for.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct TrapNetworkAnnotation {
    /// `/LastModified`, the date as written.
    pub last_modified: Option<String>,
    /// `/Version`: how many objects the networks were generated from (the
    /// objects are the ones whose change makes the networks stale).
    pub version_objects: Option<usize>,
    /// `/AnnotStates`: the appearance state of each annotation of the page
    /// when the networks were made; `None` for an annotation without one.
    pub annot_states: Option<Vec<Option<String>>>,
    /// `/FontFauxing`: how many fonts were replaced by substitutes.
    pub fauxed_fonts: usize,
}

/// What a trap network appearance stream says of its colorants (Table 367).
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct TrapNetworkAppearance {
    /// `/PCM`: the process colour model the network assumed.
    pub process_colour_model: Option<String>,
    /// `/SeparationColorNames`.
    pub separation_color_names: Vec<String>,
    /// `/TrapStyles`: a description for the user.
    pub trap_styles: Option<String>,
}

/// Which version of OPI a dictionary is (Table 371).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpiVersion {
    /// OPI 1.3, under the key `/1.3`.
    V1_3,
    /// OPI 2.0, under the key `/2.0`.
    V2_0,
}

/// The OPI dictionary of an image or form XObject (§14.11.7): the proxy's
/// description of the high-resolution image it stands for.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OpiDictionary {
    /// The version the dictionary is.
    pub version: OpiVersion,
    /// `/F`: the file specification of the image, as written.
    pub file: Option<Object>,
    /// `/MainImage` (2.0) or `/ID` (1.3): a name for the image.
    pub image_name: Option<String>,
    /// `/Size`: the pixel size of the full image.
    pub size: Option<[f32; 2]>,
    /// `/CropRect`: the part of it used, left, top, right, bottom in pixels.
    pub crop_rect: Option<[f32; 4]>,
    /// `/Position` (1.3): the corners of the image on the page.
    pub position: Option<[f32; 8]>,
    /// `/Overprint`.
    pub overprint: Option<bool>,
    /// Every other entry, as written, sorted by key.
    pub other: BTreeMap<String, Object>,
}

fn dict_of(entry: Option<&Object>, doc: &PdfDocument) -> Option<HashMap<String, Object>> {
    match doc.resolve_object(entry?).ok()? {
        Object::Dictionary(d) => Some(d),
        _ => None,
    }
}

impl OpiDictionary {
    /// Read the OPI dictionary of an XObject whose stream dictionary is
    /// `xobject`, preferring OPI 2.0 when both versions are given.
    pub fn from_xobject(xobject: &HashMap<String, Object>, doc: &PdfDocument) -> Option<Self> {
        let opi = dict_of(xobject.get("OPI"), doc)?;
        let (version, body) = match (dict_of(opi.get("2.0"), doc), dict_of(opi.get("1.3"), doc)) {
            (Some(b), _) => (OpiVersion::V2_0, b),
            (None, Some(b)) => (OpiVersion::V1_3, b),
            (None, None) => return None,
        };
        let size = numbers(body.get("Size"), doc, 2);
        let crop = numbers(body.get("CropRect"), doc, 4);
        let position = numbers(body.get("Position"), doc, 8);
        let image_name = match version {
            OpiVersion::V2_0 => text(body.get("MainImage"), doc),
            OpiVersion::V1_3 => text(body.get("ID"), doc),
        };
        let mut other: BTreeMap<String, Object> = BTreeMap::new();
        let mut keys: Vec<&String> = body.keys().collect();
        keys.sort();
        for key in keys.into_iter().take(MAX_ENTRIES) {
            if !matches!(
                key.as_str(),
                "F" | "MainImage" | "ID" | "Size" | "CropRect" | "Position" | "Overprint"
            ) {
                other.insert(key.clone(), body[key].clone());
            }
        }
        Some(Self {
            version,
            file: body.get("F").and_then(|o| doc.resolve_object(o).ok()),
            image_name,
            size: <[f32; 2]>::try_from(size).ok(),
            crop_rect: <[f32; 4]>::try_from(crop).ok(),
            position: <[f32; 8]>::try_from(position).ok(),
            overprint: body
                .get("Overprint")
                .and_then(|o| doc.resolve_object(o).ok())
                .and_then(|o| o.as_bool()),
            other,
        })
    }
}

impl PrinterMarkForm {
    /// Read the printer's mark entries of a form XObject's dictionary.
    pub fn from_form(form: &HashMap<String, Object>, doc: &PdfDocument) -> Self {
        let mut colorants = BTreeMap::new();
        if let Some(d) = dict_of(form.get("Colorants"), doc) {
            let mut keys: Vec<&String> = d.keys().collect();
            keys.sort();
            for key in keys.into_iter().take(MAX_ENTRIES) {
                if let Ok(cs) = doc.resolve_object(&d[key]) {
                    colorants.insert(key.clone(), cs);
                }
            }
        }
        Self {
            mark_style: text(form.get("MarkStyle"), doc),
            colorants,
        }
    }
}

impl TrapNetworkAnnotation {
    /// Read the trap network entries of an annotation dictionary.
    pub fn from_annotation(annot: &HashMap<String, Object>, doc: &PdfDocument) -> Self {
        let count = |key: &str| {
            annot
                .get(key)
                .and_then(|o| doc.resolve_object(o).ok())
                .and_then(|o| o.as_array().map(Vec::len))
        };
        let annot_states = annot
            .get("AnnotStates")
            .and_then(|o| doc.resolve_object(o).ok())
            .and_then(|o| {
                o.as_array().map(|items| {
                    items
                        .iter()
                        .take(MAX_ENTRIES)
                        .map(|s| {
                            doc.resolve_object(s)
                                .ok()
                                .and_then(|n| n.as_name().map(str::to_string))
                        })
                        .collect()
                })
            });
        Self {
            last_modified: text(annot.get("LastModified"), doc),
            version_objects: count("Version"),
            annot_states,
            fauxed_fonts: count("FontFauxing").unwrap_or(0),
        }
    }
}

impl TrapNetworkAppearance {
    /// Read the entries of a trap network appearance stream's dictionary.
    pub fn from_stream(stream: &HashMap<String, Object>, doc: &PdfDocument) -> Self {
        Self {
            process_colour_model: stream
                .get("PCM")
                .and_then(|o| doc.resolve_object(o).ok())
                .and_then(|o| o.as_name().map(str::to_string)),
            separation_color_names: names(stream.get("SeparationColorNames"), doc),
            trap_styles: text(stream.get("TrapStyles"), doc),
        }
    }
}

impl PdfDocument {
    /// A page's box colour information (§14.11.2.2), if it has any.
    pub fn page_box_color_info(&self, page_index: usize) -> Result<Option<BoxColorInfo>> {
        let page = self.get_page(page_index)?;
        let Some(info) = page
            .as_dict()
            .and_then(|d| dict_of(d.get("BoxColorInfo"), self))
        else {
            return Ok(None);
        };
        let style = |key: &str| dict_of(info.get(key), self).map(|d| BoxStyle::from_dict(&d, self));
        Ok(Some(BoxColorInfo {
            crop_box: style("CropBox"),
            bleed_box: style("BleedBox"),
            trim_box: style("TrimBox"),
            art_box: style("ArtBox"),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pdf_with_page_entries(page_extra: &str) -> Vec<u8> {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] {page_extra} >>"),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        pdf
    }

    #[test]
    fn box_styles_are_read_with_their_defaults() {
        let doc = PdfDocument::from_bytes(pdf_with_page_entries(
            "/BoxColorInfo << /TrimBox << /C [1 0 0] /W 2 /S /D /D [4 2] >> /ArtBox << >> >>",
        ))
        .unwrap();
        let info = doc.page_box_color_info(0).unwrap().expect("info");
        let trim = info.trim_box.expect("trim");
        assert_eq!(trim.color, [1.0, 0.0, 0.0]);
        assert_eq!(trim.width, 2.0);
        assert_eq!(trim.style, GuidelineStyle::Dashed);
        assert_eq!(trim.dash, vec![4.0, 2.0]);
        let art = info.art_box.expect("art");
        assert_eq!(art.color, [0.0, 0.0, 0.0]);
        assert_eq!(art.width, 1.0);
        assert_eq!(art.style, GuidelineStyle::Solid);
        assert_eq!(art.dash, vec![3.0]);
        assert!(info.crop_box.is_none() && info.bleed_box.is_none());
    }

    #[test]
    fn a_page_without_box_colour_information_has_none() {
        let doc = PdfDocument::from_bytes(pdf_with_page_entries("")).unwrap();
        assert!(doc.page_box_color_info(0).unwrap().is_none());
    }

    #[test]
    fn a_hostile_style_falls_back_to_the_defaults() {
        let doc = PdfDocument::from_bytes(pdf_with_page_entries(
            "/BoxColorInfo << /TrimBox << /C [5 -3] /W -4 /D [-1 2] >> >>",
        ))
        .unwrap();
        let trim = doc
            .page_box_color_info(0)
            .unwrap()
            .unwrap()
            .trim_box
            .unwrap();
        assert_eq!(trim.color, [0.0, 0.0, 0.0]);
        assert_eq!(trim.width, 1.0);
        assert_eq!(trim.dash, vec![3.0]);
    }

    fn doc() -> PdfDocument {
        PdfDocument::from_bytes(pdf_with_page_entries("")).unwrap()
    }

    fn dict(entries: Vec<(&str, Object)>) -> HashMap<String, Object> {
        entries
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect()
    }

    #[test]
    fn a_printer_marks_style_and_colorants_are_read() {
        let separation = Object::Array(vec![
            Object::Name("Separation".into()),
            Object::Name("Spot".into()),
        ]);
        let form = dict(vec![
            ("MarkStyle", Object::String(b"Colour bar".to_vec())),
            ("Colorants", Object::Dictionary(dict(vec![("Spot", separation.clone())]))),
        ]);
        let mark = PrinterMarkForm::from_form(&form, &doc());
        assert_eq!(mark.mark_style.as_deref(), Some("Colour bar"));
        assert_eq!(mark.colorants.get("Spot"), Some(&separation));
    }

    #[test]
    fn a_trap_network_annotation_and_appearance_are_read() {
        let annot = dict(vec![
            ("LastModified", Object::String(b"D:20200101000000Z".to_vec())),
            ("FontFauxing", Object::Array(vec![Object::Null, Object::Null])),
            ("AnnotStates", Object::Array(vec![Object::Name("On".into()), Object::Null])),
        ]);
        let t = TrapNetworkAnnotation::from_annotation(&annot, &doc());
        assert_eq!(t.last_modified.as_deref(), Some("D:20200101000000Z"));
        assert_eq!(t.fauxed_fonts, 2);
        assert_eq!(t.annot_states, Some(vec![Some("On".to_string()), None]));
        assert!(t.version_objects.is_none());
        let stream = dict(vec![
            ("PCM", Object::Name("DeviceCMYK".into())),
            ("SeparationColorNames", Object::Array(vec![Object::Name("Spot1".into())])),
            ("TrapStyles", Object::String(b"Default traps".to_vec())),
        ]);
        let a = TrapNetworkAppearance::from_stream(&stream, &doc());
        assert_eq!(a.process_colour_model.as_deref(), Some("DeviceCMYK"));
        assert_eq!(a.separation_color_names, vec!["Spot1".to_string()]);
        assert_eq!(a.trap_styles.as_deref(), Some("Default traps"));
    }

    #[test]
    fn an_opi_dictionary_prefers_version_two_and_keeps_the_rest() {
        let v2 = dict(vec![
            ("Version", Object::Real(2.0)),
            ("MainImage", Object::String(b"hires.tif".to_vec())),
            ("Size", Object::Array(vec![Object::Integer(800), Object::Integer(600)])),
            ("Overprint", Object::Boolean(true)),
            ("Inks", Object::Name("full_color".into())),
        ]);
        let v13 = dict(vec![("ID", Object::String(b"old".to_vec()))]);
        let xobject = dict(vec![(
            "OPI",
            Object::Dictionary(dict(vec![
                ("2.0", Object::Dictionary(v2)),
                ("1.3", Object::Dictionary(v13)),
            ])),
        )]);
        let opi = OpiDictionary::from_xobject(&xobject, &doc()).expect("opi");
        assert_eq!(opi.version, OpiVersion::V2_0);
        assert_eq!(opi.image_name.as_deref(), Some("hires.tif"));
        assert_eq!(opi.size, Some([800.0, 600.0]));
        assert_eq!(opi.overprint, Some(true));
        assert!(opi.other.contains_key("Inks") && opi.other.contains_key("Version"));
        assert!(OpiDictionary::from_xobject(&dict(vec![]), &doc()).is_none());
    }
}
