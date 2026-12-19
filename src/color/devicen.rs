//! The attributes dictionary of a `DeviceN` colour space (ISO 32000-1:2008
//! §8.6.6.5, Tables 71 to 73).
//!
//! A `DeviceN` array is `[/DeviceN names alternate tintTransform attributes]`.
//! The attributes say how the space is meant to be treated (`/Subtype`), what
//! each spot colorant looks like alone (`/Colorants`), which names are the
//! components of a process colour space (`/Process`), and how its inks mix
//! when the tint transform is not used (`/MixingHints`). This module reads
//! them into a typed value; consumers decide what to do with them.

use std::collections::BTreeMap;

use crate::object::Object;

/// The most entries read from any one dictionary or array of the attributes:
/// a hostile file cannot make the reader do work in proportion to its size.
const MAX_ENTRIES: usize = 4096;

/// How the space is to be treated (Table 71, `/Subtype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DeviceNSubtype {
    /// `/DeviceN`, the default.
    #[default]
    DeviceN,
    /// `/NChannel`: the other entries are required, not optional.
    NChannel,
}

/// The process colour space whose components are among the names (Table 72).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DeviceNProcess {
    /// `/ColorSpace`, as written (a name or an array).
    pub color_space: Object,
    /// `/Components`: the names of its components, in order.
    pub components: Vec<String>,
}

/// The mixing hints (Table 73).
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct DeviceNMixingHints {
    /// `/Solidities`: colorant name to a number from 0 to 1; the key
    /// `Default` is the value for a colorant not named.
    pub solidities: BTreeMap<String, f32>,
    /// `/PrintingOrder`: the order in which the inks are laid down.
    pub printing_order: Vec<String>,
    /// `/DotGain`: colorant name to the function (as written) that maps a
    /// tint to the tint after dot gain; the key `Default` is for the rest.
    pub dot_gain: BTreeMap<String, Object>,
}

/// The attributes dictionary of a `DeviceN` colour space.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct DeviceNAttributes {
    /// `/Subtype`.
    pub subtype: DeviceNSubtype,
    /// `/Colorants`: colorant name to the `Separation` colour space (as
    /// written) that describes that colorant alone. Sorted by name.
    pub colorants: BTreeMap<String, Object>,
    /// `/Process`, when the space has process components.
    pub process: Option<DeviceNProcess>,
    /// `/MixingHints`, when present.
    pub mixing_hints: Option<DeviceNMixingHints>,
}

impl DeviceNAttributes {
    /// The attributes of a `DeviceN` colour space array, or `None` when
    /// `space` is not a `DeviceN` array or carries no attributes dictionary.
    /// `resolve` follows an indirect reference to the object it names.
    pub fn from_space(space: &Object, resolve: &dyn Fn(&Object) -> Option<Object>) -> Option<Self> {
        let array = resolved(space, resolve)?;
        let items = array.as_array()?;
        if items.first().and_then(Object::as_name) != Some("DeviceN") {
            return None;
        }
        let attrs = resolved(items.get(4)?, resolve)?;
        Some(Self::from_dict(attrs.as_dict()?, resolve))
    }

    /// Read an attributes dictionary.
    pub fn from_dict(
        dict: &std::collections::HashMap<String, Object>,
        resolve: &dyn Fn(&Object) -> Option<Object>,
    ) -> Self {
        let subtype = match dict
            .get("Subtype")
            .and_then(|o| resolved(o, resolve))
            .as_ref()
            .and_then(Object::as_name)
        {
            Some("NChannel") => DeviceNSubtype::NChannel,
            _ => DeviceNSubtype::DeviceN,
        };
        let mut colorants = BTreeMap::new();
        if let Some(Object::Dictionary(d)) =
            dict.get("Colorants").and_then(|o| resolved(o, resolve))
        {
            // Sorted by name before the cap, so which entries survive does
            // not depend on the dictionary's iteration order.
            let mut names: Vec<&String> = d.keys().collect();
            names.sort();
            for name in names.into_iter().take(MAX_ENTRIES) {
                if let Some(cs) = d.get(name).and_then(|o| resolved(o, resolve)) {
                    colorants.insert(name.clone(), cs);
                }
            }
        }
        let process = dict
            .get("Process")
            .and_then(|o| resolved(o, resolve))
            .and_then(|o| match o {
                Object::Dictionary(d) => Some(d),
                _ => None,
            })
            .and_then(|d| {
                let color_space = d.get("ColorSpace").and_then(|o| resolved(o, resolve))?;
                let components = names_of(d.get("Components"), resolve);
                Some(DeviceNProcess {
                    color_space,
                    components,
                })
            });
        let mixing_hints = dict
            .get("MixingHints")
            .and_then(|o| resolved(o, resolve))
            .and_then(|o| match o {
                Object::Dictionary(d) => Some(d),
                _ => None,
            })
            .map(|d| mixing_hints(&d, resolve));
        Self {
            subtype,
            colorants,
            process,
            mixing_hints,
        }
    }

    /// The solidity of an ink, from 0 (transparent) to 1 (opaque): its entry
    /// in `/Solidities`, else the `Default` entry, else 0 (Table 73).
    pub fn solidity(&self, colorant: &str) -> f32 {
        let Some(hints) = &self.mixing_hints else {
            return 0.0;
        };
        hints
            .solidities
            .get(colorant)
            .or_else(|| hints.solidities.get("Default"))
            .copied()
            .unwrap_or(0.0)
    }
}

fn mixing_hints(
    d: &std::collections::HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
) -> DeviceNMixingHints {
    let mut hints = DeviceNMixingHints::default();
    if let Some(Object::Dictionary(s)) = d.get("Solidities").and_then(|o| resolved(o, resolve)) {
        let mut names: Vec<&String> = s.keys().collect();
        names.sort();
        for name in names.into_iter().take(MAX_ENTRIES) {
            let value = s.get(name).and_then(|o| resolved(o, resolve));
            let number = value.as_ref().and_then(|v| {
                v.as_real()
                    .map(|r| r as f32)
                    .or_else(|| v.as_integer().map(|i| i as f32))
            });
            // A solidity is a number from 0 to 1; anything else is not one.
            if let Some(n) = number.filter(|n| n.is_finite()) {
                hints.solidities.insert(name.clone(), n.clamp(0.0, 1.0));
            }
        }
    }
    hints.printing_order = names_of(d.get("PrintingOrder"), resolve);
    if let Some(Object::Dictionary(g)) = d.get("DotGain").and_then(|o| resolved(o, resolve)) {
        let mut names: Vec<&String> = g.keys().collect();
        names.sort();
        for name in names.into_iter().take(MAX_ENTRIES) {
            if let Some(f) = g.get(name).and_then(|o| resolved(o, resolve)) {
                hints.dot_gain.insert(name.clone(), f);
            }
        }
    }
    hints
}

/// The names in an array entry, in order; anything else in it is skipped.
fn names_of(entry: Option<&Object>, resolve: &dyn Fn(&Object) -> Option<Object>) -> Vec<String> {
    let Some(array) = entry.and_then(|o| resolved(o, resolve)) else {
        return Vec::new();
    };
    array
        .as_array()
        .map(|items| {
            items
                .iter()
                .take(MAX_ENTRIES)
                .filter_map(|o| resolved(o, resolve))
                .filter_map(|o| o.as_name().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// `object` with a reference followed once.
fn resolved(object: &Object, resolve: &dyn Fn(&Object) -> Option<Object>) -> Option<Object> {
    match object {
        Object::Reference(_) => resolve(object),
        other => Some(other.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn name(s: &str) -> Object {
        Object::Name(s.to_string())
    }

    fn dict(entries: Vec<(&str, Object)>) -> Object {
        Object::Dictionary(
            entries
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        )
    }

    fn none(_: &Object) -> Option<Object> {
        None
    }

    fn space(attrs: Object) -> Object {
        Object::Array(vec![
            name("DeviceN"),
            Object::Array(vec![name("Cyan"), name("Spot1")]),
            name("DeviceCMYK"),
            Object::Null,
            attrs,
        ])
    }

    #[test]
    fn colorants_process_and_mixing_hints_are_read() {
        let separation = Object::Array(vec![name("Separation"), name("Spot1")]);
        let attrs = dict(vec![
            ("Subtype", name("NChannel")),
            ("Colorants", dict(vec![("Spot1", separation.clone())])),
            (
                "Process",
                dict(vec![
                    ("ColorSpace", name("DeviceCMYK")),
                    ("Components", Object::Array(vec![name("Cyan")])),
                ]),
            ),
            (
                "MixingHints",
                dict(vec![
                    (
                        "Solidities",
                        dict(vec![
                            ("Spot1", Object::Real(1.0)),
                            ("Default", Object::Real(0.25)),
                            ("Bad", Object::Real(7.0)),
                        ]),
                    ),
                    ("PrintingOrder", Object::Array(vec![name("Cyan"), name("Spot1")])),
                ]),
            ),
        ]);
        let a = DeviceNAttributes::from_space(&space(attrs), &none).expect("attributes");
        assert_eq!(a.subtype, DeviceNSubtype::NChannel);
        assert_eq!(a.colorants.get("Spot1"), Some(&separation));
        let process = a.process.as_ref().expect("process");
        assert_eq!(process.components, vec!["Cyan".to_string()]);
        let hints = a.mixing_hints.as_ref().expect("hints");
        assert_eq!(hints.printing_order, vec!["Cyan".to_string(), "Spot1".to_string()]);
        assert_eq!(a.solidity("Spot1"), 1.0);
        assert_eq!(a.solidity("Cyan"), 0.25, "the Default entry covers a colorant not named");
        assert_eq!(a.solidity("Bad"), 1.0, "a solidity is a number from 0 to 1");
    }

    #[test]
    fn without_a_default_a_colorant_not_named_is_transparent() {
        let attrs = dict(vec![(
            "MixingHints",
            dict(vec![("Solidities", dict(vec![("Spot1", Object::Real(0.5))]))]),
        )]);
        let a = DeviceNAttributes::from_space(&space(attrs), &none).expect("attributes");
        assert_eq!(a.subtype, DeviceNSubtype::DeviceN);
        assert_eq!(a.solidity("Other"), 0.0);
    }

    #[test]
    fn a_space_that_is_not_devicen_or_has_no_attributes_has_none() {
        assert!(DeviceNAttributes::from_space(&name("DeviceCMYK"), &none).is_none());
        let bare = Object::Array(vec![
            name("DeviceN"),
            Object::Array(vec![name("A")]),
            name("DeviceGray"),
            Object::Null,
        ]);
        assert!(DeviceNAttributes::from_space(&bare, &none).is_none());
        let other = Object::Array(vec![name("Separation"), name("A")]);
        assert!(DeviceNAttributes::from_space(&other, &none).is_none());
    }

    #[test]
    fn references_are_followed_once_and_a_dangling_one_drops_the_entry() {
        let target = Object::Reference(crate::object::ObjectRef::new(9, 0));
        let resolve = |o: &Object| -> Option<Object> {
            match o {
                Object::Reference(r) if r.id == 9 => Some(dict(vec![("Spot1", Object::Null)])),
                _ => None,
            }
        };
        let attrs = dict(vec![
            ("Colorants", target.clone()),
            ("MixingHints", Object::Reference(crate::object::ObjectRef::new(10, 0))),
        ]);
        let a = DeviceNAttributes::from_space(&space(attrs), &resolve).expect("attributes");
        assert!(a.colorants.contains_key("Spot1"));
        assert!(a.mixing_hints.is_none());
    }

    #[test]
    fn the_entries_read_from_a_dictionary_are_bounded() {
        let mut big: HashMap<String, Object> = HashMap::new();
        for i in 0..(MAX_ENTRIES + 500) {
            big.insert(format!("C{i:05}"), Object::Null);
        }
        let attrs = dict(vec![("Colorants", Object::Dictionary(big))]);
        let a = DeviceNAttributes::from_space(&space(attrs), &none).expect("attributes");
        assert_eq!(a.colorants.len(), MAX_ENTRIES);
        assert!(a.colorants.contains_key("C00000"), "the first names by sort order are kept");
    }
}
