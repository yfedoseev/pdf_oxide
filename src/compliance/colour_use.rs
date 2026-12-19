//! Every colour a document's content uses, and the colour space family of
//! each, for the checks that restrict colour: PDF/X-1a allows no RGB, and
//! PDF/A lets a device colour space be used only under a matching output
//! intent.
//!
//! A colour comes from more than named colour spaces: `rg`/`RG`, `k`/`K` and
//! `g`/`G` set DeviceRGB, DeviceCMYK and DeviceGray without naming them
//! (§8.6.8), `cs`/`CS` name a space through the resources' `/ColorSpace`,
//! and images, inline images and shadings carry their own. All of it inside
//! every form, appearance, pattern and Type 3 glyph, which the resource walk
//! reaches.

use crate::content::operators::Operator;
use crate::document::PdfDocument;
use crate::object::Object;

use super::resources::{resolve_dict, walk_resources_with};

/// The family of a colour space, as far as colour restrictions care.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    DeviceGray,
    DeviceRgb,
    DeviceCmyk,
    CalGray,
    CalRgb,
    Lab,
    /// ICCBased, with its number of components.
    Icc(i64),
    Separation,
    DeviceN,
    Pattern,
    Other,
}

impl Family {
    /// An RGB space, device or calibrated: what PDF/X-1a forbids.
    pub(crate) fn is_rgb(self) -> bool {
        matches!(self, Family::DeviceRgb | Family::CalRgb | Family::Icc(3))
    }

    /// A device space, which PDF/A allows only under an output intent.
    pub(crate) fn is_device(self) -> bool {
        matches!(self, Family::DeviceGray | Family::DeviceRgb | Family::DeviceCmyk)
    }
}

/// One use of a colour space.
#[derive(Debug, Clone)]
pub(crate) struct ColourUse {
    /// Where, e.g. "page 2 / Form XObject Fm1".
    pub location: String,
    /// How, e.g. "rg operator", "image Im1", "colour space CS0".
    pub how: String,
    pub family: Family,
}

/// Every colour use in the document, and every place that could not be read.
pub(crate) fn colour_uses(doc: &PdfDocument) -> (Vec<ColourUse>, Vec<String>) {
    let walk = walk_resources_with(doc, true);
    let mut unreadable = walk.unreadable;
    let mut uses = Vec::new();
    for scope in &walk.scopes {
        let resources = &scope.resources;
        let mut add = |how: String, family: Family| {
            uses.push(ColourUse {
                location: scope.location.clone(),
                how,
                family,
            });
        };
        // Shadings and shading patterns a scope holds, used or not: a shading
        // is painted by `sh` or through a pattern set by `scn`.
        for category in ["Shading", "Pattern"] {
            let Some(map) = resources.get(category).and_then(|c| resolve_dict(doc, c)) else {
                continue;
            };
            let mut names: Vec<&String> = map.keys().collect();
            names.sort();
            for name in names {
                let Some(d) = resolve_dict(doc, &map[name]) else {
                    continue;
                };
                let shading = if category == "Pattern" {
                    match d.get("Shading").and_then(|s| resolve_dict(doc, s)) {
                        Some(s) => s,
                        None => continue,
                    }
                } else {
                    d
                };
                if let Some(cs) = shading.get("ColorSpace") {
                    add(format!("shading {name}"), family(doc, cs, resources));
                }
            }
        }
        for data in &scope.content {
            let ops = match crate::content::parser::parse_content_stream(data) {
                Ok(ops) => ops,
                Err(e) => {
                    unreadable.push(format!("{} content ({e})", scope.location));
                    continue;
                },
            };
            for op in ops {
                match op {
                    Operator::SetFillRgb { .. } => add("rg operator".into(), Family::DeviceRgb),
                    Operator::SetStrokeRgb { .. } => add("RG operator".into(), Family::DeviceRgb),
                    Operator::SetFillCmyk { .. } => add("k operator".into(), Family::DeviceCmyk),
                    Operator::SetStrokeCmyk { .. } => add("K operator".into(), Family::DeviceCmyk),
                    Operator::SetFillGray { .. } => add("g operator".into(), Family::DeviceGray),
                    Operator::SetStrokeGray { .. } => add("G operator".into(), Family::DeviceGray),
                    Operator::SetFillColorSpace { name }
                    | Operator::SetStrokeColorSpace { name } => {
                        let f = family(doc, &Object::Name(name.clone()), resources);
                        add(format!("colour space {name}"), f);
                    },
                    Operator::Do { name } => {
                        let image = resources
                            .get("XObject")
                            .and_then(|x| resolve_dict(doc, x))
                            .and_then(|x| x.get(&name).and_then(|i| resolve_dict(doc, i)));
                        if let Some(image) = image {
                            if image.get("Subtype").and_then(Object::as_name) == Some("Image") {
                                if let Some(cs) = image.get("ColorSpace") {
                                    add(format!("image {name}"), family(doc, cs, resources));
                                }
                            }
                        }
                    },
                    Operator::InlineImage { dict, .. } => {
                        if let Some(cs) = dict.get("CS").or_else(|| dict.get("ColorSpace")) {
                            // §8.9.7 Table 94: inline abbreviations for the device spaces.
                            let cs = match cs.as_name() {
                                Some("G") => Object::Name("DeviceGray".into()),
                                Some("RGB") => Object::Name("DeviceRGB".into()),
                                Some("CMYK") => Object::Name("DeviceCMYK".into()),
                                _ => cs.clone(),
                            };
                            add("inline image".into(), family(doc, &cs, resources));
                        }
                    },
                    _ => {},
                }
            }
        }
    }
    (uses, unreadable)
}

/// The family of the colour space `cs`: a name of a family, a name in the
/// resources' `/ColorSpace`, an array, or a reference to one. An Indexed
/// space is its base's family.
fn family(
    doc: &PdfDocument,
    cs: &Object,
    resources: &std::collections::HashMap<String, Object>,
) -> Family {
    family_depth(doc, cs, resources, 0)
}

fn family_depth(
    doc: &PdfDocument,
    cs: &Object,
    resources: &std::collections::HashMap<String, Object>,
    depth: u8,
) -> Family {
    if depth > 8 {
        return Family::Other;
    }
    let cs = match cs {
        Object::Reference(r) => match doc.load_object(*r) {
            Ok(o) => o,
            Err(_) => return Family::Other,
        },
        other => other.clone(),
    };
    match &cs {
        Object::Name(n) => match n.as_str() {
            "DeviceGray" | "G" => Family::DeviceGray,
            "DeviceRGB" | "RGB" => Family::DeviceRgb,
            "DeviceCMYK" | "CMYK" => Family::DeviceCmyk,
            "Pattern" => Family::Pattern,
            other => match resources
                .get("ColorSpace")
                .and_then(|c| resolve_dict(doc, c))
                .and_then(|c| c.get(other).cloned())
            {
                Some(named) => family_depth(doc, &named, resources, depth + 1),
                None => Family::Other,
            },
        },
        Object::Array(a) => match a.first().and_then(Object::as_name) {
            Some("CalGray") => Family::CalGray,
            Some("CalRGB") => Family::CalRgb,
            Some("Lab") => Family::Lab,
            Some("ICCBased") => {
                let n = a
                    .get(1)
                    .and_then(|s| resolve_dict(doc, s))
                    .and_then(|d| d.get("N").and_then(Object::as_integer))
                    .unwrap_or(0);
                Family::Icc(n)
            },
            Some("Indexed" | "I") => match a.get(1) {
                Some(base) => family_depth(doc, base, resources, depth + 1),
                None => Family::Other,
            },
            Some("Separation") => Family::Separation,
            Some("DeviceN") => Family::DeviceN,
            Some("Pattern") => Family::Pattern,
            Some(name) => family_depth(doc, &Object::Name(name.to_string()), resources, depth + 1),
            None => Family::Other,
        },
        _ => Family::Other,
    }
}
