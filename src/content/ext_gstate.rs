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
mod tests {
    #[test]
    fn test_a_dash_array_past_the_limit_is_a_solid_line_and_one_within_it_is_read() {
        let doc = doc();
        let dash = |n: usize| {
            let mut d = HashMap::new();
            let items: Vec<Object> = (0..n).map(|_| Object::Integer(1)).collect();
            d.insert(
                "D".to_string(),
                Object::Array(vec![Object::Array(items), Object::Integer(0)]),
            );
            ExtGStateParams::parse(&d, &doc).dash
        };
        let limit = crate::extractors::paths::MAX_DASH_ENTRIES;
        assert_eq!(dash(limit + 1), Some((Vec::new(), 0.0)));
        assert_eq!(dash(2).map(|d| d.0.len()), Some(2));
    }

    #[test]
    fn test_a_dash_past_the_limit_is_flagged_and_its_phase_is_still_checked() {
        let doc = doc();
        let long: Vec<Object> = (0..crate::extractors::paths::MAX_DASH_ENTRIES + 1)
            .map(|_| Object::Integer(1))
            .collect();
        let state = |phase: Object, items: Vec<Object>| {
            let mut d = HashMap::new();
            d.insert("D".to_string(), Object::Array(vec![Object::Array(items), phase]));
            ExtGStateParams::parse(&d, &doc)
        };
        let too_long = state(Object::Integer(0), long.clone());
        assert!(too_long.dash_too_long);
        assert!(!state(Object::Integer(0), vec![Object::Integer(2)]).dash_too_long);
        // A phase that is not a number leaves the entry out, whatever the length.
        let bad = state(Object::Name("x".to_string()), long);
        assert!(bad.dash.is_none() && !bad.dash_too_long);
    }

    use super::*;

    /// A document whose object 3 is the array `[4 2]`.
    fn doc() -> PdfDocument {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "[4 2]",
        ];
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        PdfDocument::from_bytes(pdf).unwrap()
    }

    fn dict(entries: &[(&str, Object)]) -> HashMap<String, Object> {
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    /// Table 58 `/SM` and `/SA` are read and set on the state; an `/SM`
    /// outside 0 to 1 is taken at the nearest end and a mistyped entry is
    /// left out.
    #[test]
    fn test_smoothness_and_stroke_adjustment_are_read_and_applied() {
        let doc = doc();
        let p = ExtGStateParams::parse(
            &dict(&[("SM", Object::Real(0.25)), ("SA", Object::Boolean(true))]),
            &doc,
        );
        assert_eq!(p.smoothness, Some(0.25));
        assert_eq!(p.stroke_adjust, Some(true));
        let mut gs = GraphicsState::new();
        assert!(!gs.stroke_adjust, "Table 58: /SA is initially false");
        p.apply(&mut gs);
        assert_eq!((gs.smoothness, gs.stroke_adjust), (0.25, true));
        let far = ExtGStateParams::parse(&dict(&[("SM", Object::Integer(7))]), &doc);
        assert_eq!(far.smoothness, Some(1.0));
        let bad = ExtGStateParams::parse(
            &dict(&[("SM", Object::Name("x".into())), ("SA", Object::Integer(1))]),
            &doc,
        );
        assert_eq!((bad.smoothness, bad.stroke_adjust), (None, None));
    }

    /// §8.4.3.2: a negative `/LW` is forced into range, to 0.
    #[test]
    fn test_negative_line_width_is_forced_to_zero() {
        let doc = doc();
        let p = ExtGStateParams::parse(&dict(&[("LW", Object::Real(-2.0))]), &doc);
        assert_eq!(p.line_width, Some(0.0));
    }

    /// Each key of Table 58 that an operator also sets is read and applied.
    #[test]
    fn test_each_line_parameter_is_read_and_applied() {
        let doc = doc();
        let p = ExtGStateParams::parse(
            &dict(&[
                ("LW", Object::Real(2.5)),
                ("LC", Object::Integer(1)),
                ("LJ", Object::Integer(2)),
                ("ML", Object::Integer(7)),
                (
                    "D",
                    Object::Array(vec![
                        Object::Reference(ObjectRef::new(3, 0)),
                        Object::Integer(1),
                    ]),
                ),
                ("RI", Object::Name("Saturation".into())),
                ("FL", Object::Integer(3)),
                (
                    "Font",
                    Object::Array(vec![
                        Object::Reference(ObjectRef::new(9, 0)),
                        Object::Integer(12),
                    ]),
                ),
            ]),
            &doc,
        );
        assert_eq!(p.line_width, Some(2.5));
        assert_eq!(p.line_cap, Some(1));
        assert_eq!(p.line_join, Some(2));
        assert_eq!(p.miter_limit, Some(7.0));
        assert_eq!(p.dash, Some((vec![4.0, 2.0], 1.0)), "the dash array resolved");
        assert_eq!(p.rendering_intent.as_deref(), Some("Saturation"));
        assert_eq!(p.flatness, Some(3.0));
        assert_eq!(p.font, Some((ObjectRef::new(9, 0), 12.0)));

        let mut gs = GraphicsState::new();
        p.apply(&mut gs);
        assert_eq!(gs.line_width, 2.5);
        assert_eq!((gs.line_cap, gs.line_join, gs.miter_limit), (1, 2, 7.0));
        assert_eq!(gs.dash_pattern, (vec![4.0, 2.0], 1.0));
        assert_eq!(gs.rendering_intent, "Saturation");
        assert_eq!(gs.flatness, 3.0);
    }

    /// Absent or malformed entries leave the state as it was.
    #[test]
    fn test_absent_and_malformed_entries_change_nothing() {
        let doc = doc();
        let p = ExtGStateParams::parse(
            &dict(&[
                ("LC", Object::Integer(5)),
                ("D", Object::Array(vec![Object::Integer(3)])),
                ("Font", Object::Array(vec![Object::Name("F1".into()), Object::Integer(12)])),
            ]),
            &doc,
        );
        assert_eq!(p, ExtGStateParams::default());
        let mut gs = GraphicsState::new();
        let before = format!("{gs:?}");
        p.apply(&mut gs);
        assert_eq!(format!("{gs:?}"), before);
    }
}
