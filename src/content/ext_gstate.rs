//! The graphics-state parameters an ExtGState dictionary sets that operators
//! also set (ISO 32000-1:2008 §8.4.5, Table 58).
//!
//! `LW`, `LC`, `LJ`, `ML`, `D`, `RI` and `FL` are the parameters of the `w`,
//! `J`, `j`, `M`, `d`, `ri` and `i` operators, and `Font` (`[font size]`) is
//! equivalent to `Tf`. The renderer applies them on `gs`; the text extractor
//! reads only the font ([`font_of`]), the one entry that changes text. The
//! transparency and overprint entries only the renderer uses are read in
//! `rendering::ext_gstate`.

#[cfg(any(feature = "rendering", test))]
use crate::content::graphics_state::GraphicsState;
use crate::document::PdfDocument;
use crate::object::{Object, ObjectRef};
use std::collections::HashMap;

/// The Table 58 parameters an ExtGState dictionary gives, each `None` when
/// the dictionary leaves it out (and `gs` leaves it unchanged).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ExtGStateParams {
    pub(crate) line_width: Option<f32>,
    pub(crate) line_cap: Option<u8>,
    pub(crate) line_join: Option<u8>,
    pub(crate) miter_limit: Option<f32>,
    /// `/D [dash_array dash_phase]`.
    pub(crate) dash: Option<(Vec<f32>, f32)>,
    /// The dash array was longer than the path extractor keeps
    /// ([`crate::extractors::paths::MAX_DASH_ENTRIES`]) and `dash` is the
    /// solid line it records for such an array.
    pub(crate) dash_too_long: bool,
    pub(crate) rendering_intent: Option<String>,
    pub(crate) flatness: Option<f32>,
    /// `/SM`: the smoothness tolerance, within 0 to 1 (§10.6.3).
    pub(crate) smoothness: Option<f32>,
    /// `/SA`: automatic stroke adjustment (§10.6.5).
    pub(crate) stroke_adjust: Option<bool>,
    /// `/Font [font size]`: the font dictionary, by reference, and its size.
    /// The caller selects it as `Tf` would, since fonts are held by name.
    pub(crate) font: Option<(ObjectRef, f32)>,
}

/// A dash pattern as read: the lengths, the phase, and whether the array was
/// longer than the path extractor keeps (then the lengths are empty, a solid line).
pub(crate) type DashRead = (Vec<f32>, f32, bool);

fn number(o: &Object) -> Option<f32> {
    o.as_real()
        .map(|v| v as f32)
        .or_else(|| o.as_integer().map(|v| v as f32))
}

impl ExtGStateParams {
    /// `/D [array phase]`. Read from where it is written when it is written
    /// in place; when the value or its array is an indirect object the answer
    /// is kept for the document by that object, so an array of any length is
    /// read once and not at each use.
    fn read_dash(&mut self, value: &Object, doc: &PdfDocument) {
        let dash = match value {
            // The pair is an object of its own: what is read from it is its
            // alone, and kept under it.
            Object::Reference(r) => {
                doc.cached_dash((*r, false), || Self::read_dash_value(value, doc))
            },
            // Written in place with the lengths in an indirect array: the
            // lengths are the array's, kept under it, and the phase is this
            // state's own, read at each use.
            Object::Array(parts) => match parts.as_slice() {
                [Object::Reference(r), phase] => {
                    let phase = doc.resolve_object(phase).ok().as_ref().and_then(number);
                    let lengths = doc.cached_dash((*r, true), || {
                        Self::read_dash_lengths(&Object::Reference(*r), doc)
                            .map(|(lengths, too_long)| (lengths, 0.0, too_long))
                    });
                    match (lengths, phase) {
                        (Some((lengths, _, too_long)), Some(phase)) => {
                            Some((lengths, if too_long { 0.0 } else { phase }, too_long))
                        },
                        _ => None,
                    }
                },
                _ => Self::read_dash_value(value, doc),
            },
            _ => Self::read_dash_value(value, doc),
        };
        if let Some((lengths, phase, too_long)) = dash {
            self.dash = Some((lengths, phase));
            self.dash_too_long = too_long;
        }
    }

    fn read_dash_value(value: &Object, doc: &PdfDocument) -> Option<DashRead> {
        let resolved;
        let parts = match value {
            Object::Array(parts) => parts,
            other => {
                resolved = doc.resolve_object(other).ok()?;
                resolved.as_array()?
            },
        };
        let [array, phase] = parts.as_slice() else {
            return None;
        };
        // The phase is checked whatever the array's length.
        let phase = number(&doc.resolve_object(phase).ok()?)?;
        let resolved_array;
        let array = match array {
            Object::Array(_) => array,
            other => {
                resolved_array = doc.resolve_object(other).ok()?;
                &resolved_array
            },
        };
        let (lengths, too_long) = Self::dash_lengths_of(array, doc)?;
        Some((lengths, if too_long { 0.0 } else { phase }, too_long))
    }

    /// The lengths of the dash array `array` names, and whether it was longer
    /// than the path extractor keeps (then they are empty, a solid line).
    fn read_dash_lengths(array: &Object, doc: &PdfDocument) -> Option<(Vec<f32>, bool)> {
        let resolved = doc.resolve_object(array).ok()?;
        Self::dash_lengths_of(&resolved, doc)
    }

    fn dash_lengths_of(array: &Object, doc: &PdfDocument) -> Option<(Vec<f32>, bool)> {
        let items = array.as_array()?;
        // Past the limit the path extractor records a solid line, and the same
        // is said here before the entries are read.
        if items.len() > crate::extractors::paths::MAX_DASH_ENTRIES {
            return Some((Vec::new(), true));
        }
        let lengths = items
            .iter()
            .map(|v| doc.resolve_object(v).ok().as_ref().and_then(number))
            .collect::<Option<Vec<f32>>>()?;
        Some((lengths, false))
    }

    /// Read the entries of ExtGState dictionary `dict`, resolving indirect
    /// values (§7.3.10). An entry of the wrong type is left out. The
    /// dictionary is walked once and its keys matched by name: a state names
    /// a few entries, and a drawing may read thousands of them.
    pub(crate) fn parse(dict: &HashMap<String, Object>, doc: &PdfDocument) -> Self {
        crate::work::add(crate::work::Work::ExtGStateParses, 1);
        let resolve = |v: &Object| doc.resolve_object(v).ok();
        // Table 58: the cap and join styles are 0, 1 or 2 (Tables 54, 55).
        let style = |v: &Object| {
            resolve(v)
                .and_then(|o| o.as_integer())
                .and_then(|v| u8::try_from(v).ok())
                .filter(|v| *v <= 2)
        };
        let mut params = ExtGStateParams::default();
        #[expect(
            clippy::iter_over_hash_type,
            reason = "each entry sets a field of its own, whatever the order"
        )]
        for (key, value) in dict {
            match key.as_str() {
                // §8.4.3.2: a width below 0 is forced into range (Annex C).
                "LW" => {
                    params.line_width = resolve(value).as_ref().and_then(number).map(|w| w.max(0.0))
                },
                "LC" => params.line_cap = style(value),
                "LJ" => params.line_join = style(value),
                "ML" => params.miter_limit = resolve(value).as_ref().and_then(number),
                "D" => params.read_dash(value, doc),
                "RI" => {
                    params.rendering_intent =
                        resolve(value).and_then(|o| o.as_name().map(str::to_string))
                },
                "FL" => params.flatness = resolve(value).as_ref().and_then(number),
                // §10.6.3: a tolerance is a fraction of the colour range; a
                // value outside it is taken at the nearest end.
                "SM" => {
                    params.smoothness = resolve(value)
                        .as_ref()
                        .and_then(number)
                        .filter(|v| v.is_finite())
                        .map(|v| v.clamp(0.0, 1.0))
                },
                "SA" => params.stroke_adjust = resolve(value).and_then(|o| o.as_bool()),
                // `/Font` holds the font dictionary itself, which must be
                // indirect (Table 58), and a size.
                "Font" => params.font = font_entry(value, doc),
                _ => {},
            }
        }
        params
    }

    /// Set the parameters this dictionary gives on `gs`, as their operators
    /// would. The font is the caller's to select.
    #[cfg(any(feature = "rendering", test))]
    pub(crate) fn apply(&self, gs: &mut GraphicsState) {
        if let Some(w) = self.line_width {
            gs.line_width = w;
        }
        if let Some(c) = self.line_cap {
            gs.line_cap = c;
        }
        if let Some(j) = self.line_join {
            gs.line_join = j;
        }
        if let Some(m) = self.miter_limit {
            gs.miter_limit = m;
        }
        if let Some((array, phase)) = &self.dash {
            gs.set_dash_pattern(array, *phase);
        }
        if let Some(ri) = &self.rendering_intent {
            gs.rendering_intent = ri.clone();
        }
        if let Some(fl) = self.flatness {
            gs.flatness = fl;
        }
        if let Some(sm) = self.smoothness {
            gs.smoothness = sm;
        }
        if let Some(sa) = self.stroke_adjust {
            gs.stroke_adjust = sa;
        }
    }
}

/// The `/Font` entry's value (Table 58): the font dictionary, which must be
/// indirect, and a size.
fn font_entry(value: &Object, doc: &PdfDocument) -> Option<(ObjectRef, f32)> {
    match doc.resolve_object(value).ok()?.as_array()?.as_slice() {
        [Object::Reference(r), size] => Some((*r, number(&doc.resolve_object(size).ok()?)?)),
        _ => None,
    }
}

/// The font an ExtGState dictionary sets (`/Font`, Table 58), read without
/// the rest of it: the reader of text needs no stroke parameter.
pub(crate) fn font_of(
    dict: &HashMap<String, Object>,
    doc: &PdfDocument,
) -> Option<(ObjectRef, f32)> {
    font_entry(dict.get("Font")?, doc)
}

/// The ExtGState dictionary resource `name` names in `resources`: shared
/// from the object cache when the entry is a reference, so a page setting
/// one state on every `gs` does not copy it each time. `None` when it is not
/// a dictionary.
pub(crate) fn ext_gstate_dict(
    resources: &Object,
    name: &str,
    doc: &PdfDocument,
) -> Option<std::sync::Arc<Object>> {
    let states = resources.as_dict()?.get("ExtGState")?;
    let entry = doc.dictionary_entry(states, name)?;
    let state = match entry.as_reference() {
        Some(r) => doc.load_object_shared(r).ok()?,
        None => std::sync::Arc::new(entry),
    };
    state.as_dict().is_some().then_some(state)
}

#[cfg(test)]
#[path = "_tests/ext_gstate__tests.rs"]
mod tests;
