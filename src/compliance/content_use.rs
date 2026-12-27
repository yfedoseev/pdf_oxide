//! What the compliance checks ask of a content stream: the colours it sets,
//! what it paints by name, its inline images, and the text it shows. One
//! parse of a stream answers all of them, and the parsed operators are not
//! kept.

use std::collections::{HashMap, HashSet};

use crate::content::operators::{Operator, TextElement};
use crate::object::Object;

use super::colour_use::Family;

type Dict = HashMap<String, Object>;

/// How much of the content a walk of the resources reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ContentRead {
    /// None: the check asks about resources alone.
    Nothing,
    /// What the content draws and in which colours.
    Drawing,
    /// That, and the strings it shows with each font.
    DrawingAndText,
}

/// The entries of an inline image's dictionary that a check asks for, each with
/// its abbreviation (§8.9.7, Table 93).
const INLINE_IMAGE_ENTRIES: [&str; 6] = [
    "BitsPerComponent",
    "BPC",
    "ColorSpace",
    "CS",
    "Interpolate",
    "I",
];

/// Something a content stream does that a check asks about.
#[derive(Debug, Clone)]
pub(crate) enum ContentStep {
    /// An operator that sets a device colour (§8.6.8), e.g. "rg operator".
    DeviceColour(&'static str, Family),
    /// The name `cs` or `CS` selects.
    ColourSpace(String),
    /// The name `Do` paints.
    XObject(String),
    /// An inline image: the [`INLINE_IMAGE_ENTRIES`] of its dictionary.
    InlineImage(Dict),
}

/// What one content stream does.
#[derive(Debug, Clone, Default)]
pub(crate) struct ContentUse {
    /// In the order of the content: each colour operator, each name and each
    /// kind of inline image once, however often the content repeats it.
    pub steps: Vec<ContentStep>,
    /// Whether the `PS` operator is used.
    pub has_postscript: bool,
    /// The strings shown, by the resource name of the font in force. Empty
    /// unless the walk read [`ContentRead::DrawingAndText`].
    pub shown: HashMap<String, HashSet<Vec<u8>>>,
    /// Why the content could not be parsed.
    pub unparsed: Option<String>,
}

impl ContentUse {
    /// Parse `data`, the decoded content stream.
    pub(crate) fn read(data: &[u8], read: ContentRead) -> Self {
        let mut content = Self::default();
        let operators = match crate::content::parser::parse_content_stream(data) {
            Ok(operators) => operators,
            Err(e) => {
                content.unparsed = Some(e.to_string());
                return content;
            },
        };
        let mut font: Option<String> = None;
        let mut seen = Seen::default();
        for operator in operators {
            if read == ContentRead::DrawingAndText {
                content.note_text(&operator, &mut font);
            }
            match operator {
                Operator::Other { name, .. } => content.has_postscript |= name == "PS",
                other => content
                    .steps
                    .extend(step(other).filter(|step| seen.is_new(step))),
            }
        }
        content
    }

    fn note_text(&mut self, operator: &Operator, font: &mut Option<String>) {
        let mut show = |text: &[u8]| {
            if let Some(font) = &font {
                let shown = self.shown.entry(font.clone()).or_default();
                if !shown.contains(text) {
                    shown.insert(text.to_vec());
                }
            }
        };
        match operator {
            Operator::Tj { text }
            | Operator::Quote { text }
            | Operator::DoubleQuote { text, .. } => show(text),
            Operator::TJ { array } => {
                for element in array {
                    if let TextElement::String(text) = element {
                        show(text);
                    }
                }
            },
            Operator::Tf { font: name, .. } => *font = Some(name.clone()),
            _ => {},
        }
    }

    /// The names the content paints with `Do`.
    pub(crate) fn drawn_names(&self) -> impl Iterator<Item = &str> {
        self.steps.iter().filter_map(|step| match step {
            ContentStep::XObject(name) => Some(name.as_str()),
            _ => None,
        })
    }

    /// The content's inline images, one of each kind.
    pub(crate) fn inline_images(&self) -> impl Iterator<Item = &Dict> {
        self.steps.iter().filter_map(|step| match step {
            ContentStep::InlineImage(dict) => Some(dict),
            _ => None,
        })
    }
}

/// The steps a content stream has taken. Content sets the same few colours
/// and names again and again, and a check asks which there are, not how often.
#[derive(Default)]
struct Seen {
    colours: HashSet<&'static str>,
    spaces: HashSet<String>,
    xobjects: HashSet<String>,
    /// By the key [`write_dictionary_key`] writes for their entries.
    inline_images: HashSet<String>,
}

impl Seen {
    fn is_new(&mut self, step: &ContentStep) -> bool {
        let first = |names: &mut HashSet<String>, name: &String| {
            !names.contains(name) && names.insert(name.clone())
        };
        match step {
            ContentStep::DeviceColour(operator, _) => self.colours.insert(operator),
            ContentStep::ColourSpace(name) => first(&mut self.spaces, name),
            ContentStep::XObject(name) => first(&mut self.xobjects, name),
            ContentStep::InlineImage(dict) => {
                let mut key = String::new();
                write_dictionary_key(dict, &mut key);
                self.inline_images.insert(key)
            },
        }
    }
}

/// Write what is the same for equal objects and for no others: a number keeps
/// its type, and a dictionary's entries are in the order of their keys, since
/// the order of a hash map differs between equal dictionaries.
fn write_key(object: &Object, key: &mut String) {
    match object {
        Object::Dictionary(dict) => write_dictionary_key(dict, key),
        Object::Array(items) => {
            key.push('[');
            for item in items {
                write_key(item, key);
                key.push(',');
            }
            key.push(']');
        },
        other => key.push_str(&format!("{other:?}")),
    }
}

fn write_dictionary_key(dict: &Dict, key: &mut String) {
    let mut entries: Vec<_> = dict.iter().collect();
    entries.sort_unstable_by_key(|(name, _)| *name);
    key.push('{');
    for (name, value) in entries {
        key.push_str(&format!("{name:?}:"));
        write_key(value, key);
        key.push(',');
    }
    key.push('}');
}

fn step(operator: Operator) -> Option<ContentStep> {
    Some(match operator {
        Operator::SetFillRgb { .. } => ContentStep::DeviceColour("rg operator", Family::DeviceRgb),
        Operator::SetStrokeRgb { .. } => {
            ContentStep::DeviceColour("RG operator", Family::DeviceRgb)
        },
        Operator::SetFillCmyk { .. } => ContentStep::DeviceColour("k operator", Family::DeviceCmyk),
        Operator::SetStrokeCmyk { .. } => {
            ContentStep::DeviceColour("K operator", Family::DeviceCmyk)
        },
        Operator::SetFillGray { .. } => ContentStep::DeviceColour("g operator", Family::DeviceGray),
        Operator::SetStrokeGray { .. } => {
            ContentStep::DeviceColour("G operator", Family::DeviceGray)
        },
        Operator::SetFillColorSpace { name } | Operator::SetStrokeColorSpace { name } => {
            ContentStep::ColourSpace(name)
        },
        Operator::Do { name } => ContentStep::XObject(name),
        Operator::InlineImage { mut dict, .. } => ContentStep::InlineImage(
            INLINE_IMAGE_ENTRIES
                .iter()
                .filter_map(|entry| dict.remove_entry(*entry))
                .collect(),
        ),
        _ => return None,
    })
}

#[cfg(test)]
#[path = "_tests/content_use__tests.rs"]
mod tests;
