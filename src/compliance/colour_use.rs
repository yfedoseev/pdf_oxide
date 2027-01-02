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

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use crate::document::PdfDocument;
use crate::object::Object;

use super::content_use::ContentStep;
use super::resources::{resolve_dict, ListsSeen, ResourceWalk};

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
    pub location: Arc<str>,
    /// How, e.g. "rg operator", "image Im1", "colour space CS0".
    pub how: Cow<'static, str>,
    pub family: Family,
}

/// Every colour use in `walk`, which read the document's content, and every
/// place that could not be read.
pub(crate) fn colour_uses(doc: &PdfDocument, walk: &ResourceWalk) -> (Vec<ColourUse>, Vec<String>) {
    let mut unreadable: Vec<String> = walk.unreadable().map(str::to_string).collect();
    let mut uses = Vec::new();
    let mut lists = ListsSeen::default();
    for scope in &walk.scopes {
        let resources = &scope.resources;
        let mut add = |how: Cow<'static, str>, family: Family| {
            uses.push(ColourUse {
                location: scope.location.clone(),
                how,
                family,
            });
        };
        // Shadings and shading patterns a scope holds, used or not: a shading
        // is painted by `sh` or through a pattern set by `scn`.
        for category in ["Shading", "Pattern"] {
            if !lists.is_new_with(resources, category, "ColorSpace") {
                continue;
            }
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
                    add(format!("shading {name}").into(), family(doc, cs, resources));
                }
            }
        }
        // Content sets the same few spaces and paints the same images again and
        // again; each is looked up once in a scope.
        let mut spaces: HashMap<&str, Family> = HashMap::new();
        let mut images: HashMap<&str, Option<Family>> = HashMap::new();
        for content in &scope.content {
            if let Some(why) = &content.unparsed {
                unreadable.push(format!("{} content ({why})", scope.location));
            }
            for step in &content.steps {
                match step {
                    ContentStep::DeviceColour(operator, family) => {
                        add(Cow::Borrowed(operator), *family);
                    },
                    ContentStep::ColourSpace(name) => {
                        let family = *spaces
                            .entry(name)
                            .or_insert_with(|| family(doc, &Object::Name(name.clone()), resources));
                        add(format!("colour space {name}").into(), family);
                    },
                    ContentStep::XObject(name) => {
                        let family = *images
                            .entry(name)
                            .or_insert_with(|| image_family(doc, name, resources));
                        if let Some(family) = family {
                            add(format!("image {name}").into(), family);
                        }
                    },
                    ContentStep::InlineImage(dict) => {
                        if let Some(cs) = dict.get("CS").or_else(|| dict.get("ColorSpace")) {
                            // `family` knows the abbreviations of Table 94.
                            add("inline image".into(), family(doc, cs, resources));
                        }
                    },
                }
            }
        }
    }
    (uses, unreadable)
}

/// The family of the colour space of the image `name`, or `None` where the
/// XObject is no image or states no colour space.
fn image_family(
    doc: &PdfDocument,
    name: &str,
    resources: &HashMap<String, Object>,
) -> Option<Family> {
    let xobjects = resolve_dict(doc, resources.get("XObject")?)?;
    let image = resolve_dict(doc, xobjects.get(name)?)?;
    if image.get("Subtype").and_then(Object::as_name) != Some("Image") {
        return None;
    }
    Some(family(doc, image.get("ColorSpace")?, resources))
}

/// The family of the colour space `cs`: a name of a family, a name in the
/// resources' `/ColorSpace`, an array, or a reference to one. An Indexed
/// space is its base's family.
fn family(doc: &PdfDocument, cs: &Object, resources: &HashMap<String, Object>) -> Family {
    family_depth(doc, cs, resources, 0)
}

fn family_depth(
    doc: &PdfDocument,
    cs: &Object,
    resources: &HashMap<String, Object>,
    depth: u8,
) -> Family {
    if depth > 8 {
        return Family::Other;
    }
    let Ok(cs) = doc.resolve_shared(cs) else {
        return Family::Other;
    };
    match &*cs {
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
