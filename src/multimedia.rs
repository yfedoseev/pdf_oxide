//! Multimedia read side (ISO 32000-1:2008 §13.2–§13.4): a sound stream's
//! parameters (Table 294), a movie dictionary and its activation (Tables 295
//! and 296), and the rendition tree a rendition action plays (§13.2.3,
//! Tables 271–284).
//!
//! Each structure keeps the entries the tables define as typed fields, with
//! their defaults, and keeps the dictionaries this crate does not model
//! (media play and screen parameters, the MH and BE dictionaries) as their
//! resolved objects, so nothing is dropped.
//!
//! A rendition tree is read through selector renditions and media-clip
//! sections, which nest; a tree deeper than `MAX_RENDITION_DEPTH`, with
//! more than `MAX_RENDITION_NODES` nodes, or that refers back to a node
//! already on its path is cut there and the cut is reported.

use crate::object::{Object, ObjectRef};
use std::collections::HashMap;

/// How deep a rendition tree is read: selector renditions inside selector
/// renditions, media-clip sections inside sections.
pub const MAX_RENDITION_DEPTH: usize = 32;

/// How many renditions and media clips one tree may hold in all.
pub const MAX_RENDITION_NODES: usize = 1024;

/// A sound stream's parameters (Table 294).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct SoundParams {
    /// `/R`: samples per second. Required; `None` when absent or not a number.
    pub rate: Option<f64>,
    /// `/C`: sound channels (default 1).
    pub channels: i64,
    /// `/B`: bits per sample value per channel (default 8).
    pub bits: i64,
    /// `/E`: the encoding format, `Raw` (the default), `Signed`, `muLaw` or
    /// `ALaw`.
    pub encoding: String,
    /// `/CO`: the sound compression format, if any.
    pub compression: Option<String>,
    /// `/CP`: the compression parameters, resolved.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub compression_parameters: Option<Object>,
}

/// What a movie shows before it plays (Table 295 `/Poster`).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub enum Poster {
    /// No poster (`false`, the default).
    None,
    /// The movie's own first frame (`true`).
    FromMovie,
    /// An image XObject.
    Image(Option<ObjectRef>),
}

/// A movie dictionary (Table 295).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct MovieInfo {
    /// `/F`: the file containing the movie, as its file specification string
    /// when it is one, else `None` (see [`MovieInfo::file_object`]).
    pub file: Option<String>,
    /// `/F` resolved, whatever form it takes (string or dictionary).
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub file_object: Option<Object>,
    /// `/Aspect`: the width and height of the bounding box, in pixels.
    pub aspect: Option<(i64, i64)>,
    /// `/Rotate`: degrees clockwise, a multiple of 90 (default 0).
    pub rotate: i64,
    /// `/Poster`.
    pub poster: Poster,
}

/// A movie activation dictionary (Table 296), read with its defaults; an
/// annotation's `/A true` reads as all defaults.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct MovieActivation {
    /// `/Start`: where the movie starts (a time value, resolved); `None` is
    /// its beginning.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub start: Option<Object>,
    /// `/Duration`: how long it plays; `None` is to its end.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub duration: Option<Object>,
    /// `/Rate`: the play rate, negative to play backwards (default 1.0).
    pub rate: f64,
    /// `/Volume`: from -1.0 to 1.0, negative values muted (default 1.0).
    pub volume: f64,
    /// `/ShowControls` (default false).
    pub show_controls: bool,
    /// `/Mode`: `Once` (the default), `Open`, `Repeat` or `Palindrome`.
    pub mode: String,
    /// `/Synchronous` (default false).
    pub synchronous: bool,
    /// `/FWScale`: the floating window's scale, numerator and denominator.
    pub floating_window_scale: Option<(i64, i64)>,
    /// `/FWPosition`: the floating window's position (default 0.5 0.5).
    pub floating_window_position: (f64, f64),
}

/// One node of a rendition tree (§13.2.3).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub enum Rendition {
    /// A media rendition (`/S /MR`, Table 271).
    Media(Box<MediaRendition>),
    /// A selector rendition (`/S /SR`, Table 272): the first of its
    /// renditions a player can play is played.
    Selector {
        /// `/N`: its name.
        name: Option<String>,
        /// `/R`: the renditions to choose from, in order.
        renditions: Vec<Rendition>,
        /// `/MH`, resolved.
        #[serde(serialize_with = "crate::read_json::object_opt")]
        must_honour: Option<Object>,
        /// `/BE`, resolved.
        #[serde(serialize_with = "crate::read_json::object_opt")]
        best_effort: Option<Object>,
    },
    /// A rendition of another `/S`, kept resolved.
    Other {
        /// Its `/S`.
        subtype: String,
        /// The dictionary.
        #[serde(serialize_with = "crate::read_json::object_opt")]
        dictionary: Option<Object>,
    },
}

/// A media rendition (Table 271).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct MediaRendition {
    /// `/N`: its name.
    pub name: Option<String>,
    /// `/C`: the media clip it plays.
    pub clip: Option<MediaClip>,
    /// `/P`: the media play parameters (Table 279), resolved.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub play_parameters: Option<Object>,
    /// `/SP`: the media screen parameters (Table 282), resolved.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub screen_parameters: Option<Object>,
    /// `/MH` (§13.2.2): what a player must honour, resolved.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub must_honour: Option<Object>,
    /// `/BE`, resolved.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub best_effort: Option<Object>,
}

/// A media clip (§13.2.4).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub enum MediaClip {
    /// Media clip data (`/S /MCD`, Table 274).
    Data(Box<MediaClipData>),
    /// A media clip section (`/S /MCS`, Table 277): part of another clip.
    Section {
        /// `/N`: its name.
        name: Option<String>,
        /// `/D`: the clip it is part of.
        clip: Option<Box<MediaClip>>,
        /// `/Alt`: alternate text, as (language, text) pairs.
        alternate_text: Vec<(String, String)>,
        /// `/MH`, resolved: where the section begins and ends.
        #[serde(serialize_with = "crate::read_json::object_opt")]
        must_honour: Option<Object>,
        /// `/BE`, resolved.
        #[serde(serialize_with = "crate::read_json::object_opt")]
        best_effort: Option<Object>,
    },
    /// A clip of another `/S`, kept resolved.
    Other {
        /// Its `/S`.
        subtype: String,
        /// The dictionary.
        #[serde(serialize_with = "crate::read_json::object_opt")]
        dictionary: Option<Object>,
    },
}

/// Media clip data (Tables 274 to 276).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct MediaClipData {
    /// `/N`: its name.
    pub name: Option<String>,
    /// `/D`: the data, a file specification or a form XObject, resolved.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub data: Option<Object>,
    /// `/CT`: the content type (MIME type).
    pub content_type: Option<String>,
    /// `/P` `/TF`: the temporary-file permission (Table 275), default
    /// `TEMPNEVER`.
    pub temp_file: String,
    /// `/Alt`: alternate text, as (language, text) pairs.
    pub alternate_text: Vec<(String, String)>,
    /// `/PL`: the media players (§13.2.7), resolved.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub players: Option<Object>,
    /// `/MH` (Table 276): what a player must honour, resolved.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub must_honour: Option<Object>,
    /// `/BE`, resolved.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub best_effort: Option<Object>,
}

/// Resolves an object one level: a reference to what it names, anything else
/// to itself; `None` when a reference cannot be loaded.
pub(crate) type Resolve<'a> = dyn Fn(&Object) -> Option<Object> + 'a;

fn number(o: Option<Object>) -> Option<f64> {
    match o? {
        Object::Integer(i) => Some(i as f64),
        Object::Real(r) => Some(r),
        _ => None,
    }
}

fn integer_pair(o: Option<Object>, resolve: &Resolve<'_>) -> Option<(i64, i64)> {
    let arr = o?;
    let arr = arr.as_array()?;
    match arr.as_slice() {
        [a, b] => Some((resolve(a)?.as_integer()?, resolve(b)?.as_integer()?)),
        _ => None,
    }
}

fn text(o: Option<Object>) -> Option<String> {
    match o? {
        Object::String(s) => Some(crate::text_string::decode_text_string(&s)),
        _ => None,
    }
}

fn name(o: Option<Object>) -> Option<String> {
    o?.as_name().map(str::to_string)
}

fn get(dict: &HashMap<String, Object>, key: &str, resolve: &Resolve<'_>) -> Option<Object> {
    dict.get(key).and_then(resolve)
}

/// A media clip's `/Alt` (Tables 274 and 277): (language, text) pairs.
fn alternate_text(dict: &HashMap<String, Object>, resolve: &Resolve<'_>) -> Vec<(String, String)> {
    match get(dict, "Alt", resolve) {
        Some(Object::Array(a)) => a
            .chunks(2)
            .filter_map(|pair| match pair {
                [lang, t] => Some((
                    text(resolve(lang)).unwrap_or_default(),
                    text(resolve(t)).unwrap_or_default(),
                )),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// A sound stream's parameters, from its dictionary.
pub(crate) fn sound_params(dict: &HashMap<String, Object>, resolve: &Resolve<'_>) -> SoundParams {
    SoundParams {
        rate: number(get(dict, "R", resolve)),
        channels: get(dict, "C", resolve)
            .and_then(|o| o.as_integer())
            .unwrap_or(1),
        bits: get(dict, "B", resolve)
            .and_then(|o| o.as_integer())
            .unwrap_or(8),
        encoding: name(get(dict, "E", resolve)).unwrap_or_else(|| "Raw".to_string()),
        compression: name(get(dict, "CO", resolve)),
        compression_parameters: get(dict, "CP", resolve),
    }
}

/// A movie dictionary, read.
pub(crate) fn movie_info(dict: &HashMap<String, Object>, resolve: &Resolve<'_>) -> MovieInfo {
    let file_object = get(dict, "F", resolve);
    let file = text(file_object.clone());
    let poster = match dict.get("Poster") {
        Some(Object::Reference(r)) => match resolve(&Object::Reference(*r)) {
            Some(Object::Boolean(true)) => Poster::FromMovie,
            Some(Object::Boolean(false)) | None => Poster::None,
            Some(_) => Poster::Image(Some(*r)),
        },
        Some(Object::Boolean(true)) => Poster::FromMovie,
        Some(Object::Stream { .. }) => Poster::Image(None),
        _ => Poster::None,
    };
    MovieInfo {
        file,
        file_object,
        aspect: integer_pair(get(dict, "Aspect", resolve), resolve),
        rotate: get(dict, "Rotate", resolve)
            .and_then(|o| o.as_integer())
            .unwrap_or(0),
        poster,
    }
}

/// A movie activation, from an annotation's or action's `/A`: `false` is
/// none, `true` or a missing entry the defaults, a dictionary its entries.
pub(crate) fn movie_activation(
    a: Option<Object>,
    resolve: &Resolve<'_>,
) -> Option<MovieActivation> {
    let empty = HashMap::new();
    let dict = match &a {
        Some(Object::Boolean(false)) => return None,
        Some(Object::Dictionary(d)) => d,
        _ => &empty,
    };
    let position = get(dict, "FWPosition", resolve)
        .and_then(|o| {
            let arr = o.as_array()?.clone();
            match arr.as_slice() {
                [x, y] => Some((number(resolve(x))?, number(resolve(y))?)),
                _ => None,
            }
        })
        .unwrap_or((0.5, 0.5));
    Some(MovieActivation {
        start: get(dict, "Start", resolve),
        duration: get(dict, "Duration", resolve),
        rate: number(get(dict, "Rate", resolve)).unwrap_or(1.0),
        volume: number(get(dict, "Volume", resolve)).unwrap_or(1.0),
        show_controls: matches!(get(dict, "ShowControls", resolve), Some(Object::Boolean(true))),
        mode: name(get(dict, "Mode", resolve)).unwrap_or_else(|| "Once".to_string()),
        synchronous: matches!(get(dict, "Synchronous", resolve), Some(Object::Boolean(true))),
        floating_window_scale: integer_pair(get(dict, "FWScale", resolve), resolve),
        floating_window_position: position,
    })
}

/// Reads one rendition tree, bounded in depth, size and cycles.
pub(crate) struct TreeReader<'a> {
    resolve: &'a Resolve<'a>,
    nodes: usize,
    /// How many nodes are open, inline or by reference.
    depth: usize,
    path: Vec<ObjectRef>,
    /// Why the tree was cut, when it was.
    pub(crate) cut: Option<String>,
}

impl<'a> TreeReader<'a> {
    pub(crate) fn new(resolve: &'a Resolve<'a>) -> Self {
        Self {
            resolve,
            nodes: 0,
            depth: 0,
            path: Vec::new(),
            cut: None,
        }
    }

    /// Enters a node: `None` when the tree must be cut here, else its
    /// dictionary and whether a reference was pushed on the path.
    fn enter(&mut self, o: &Object) -> Option<(HashMap<String, Object>, bool)> {
        if self.cut.is_some() {
            return None;
        }
        if self.depth >= MAX_RENDITION_DEPTH {
            self.cut = Some(format!("nested deeper than {MAX_RENDITION_DEPTH} levels"));
            return None;
        }
        if self.nodes >= MAX_RENDITION_NODES {
            self.cut = Some(format!("more than {MAX_RENDITION_NODES} renditions and clips"));
            return None;
        }
        let pushed = if let Object::Reference(r) = o {
            if self.path.contains(r) {
                self.cut = Some(format!("object {} {} refers back to itself", r.id, r.gen));
                return None;
            }
            self.path.push(*r);
            true
        } else {
            false
        };
        self.nodes += 1;
        match (self.resolve)(o).and_then(|d| d.as_dict().cloned()) {
            Some(d) => {
                self.depth += 1;
                Some((d, pushed))
            },
            None => {
                if pushed {
                    self.path.pop();
                }
                None
            },
        }
    }

    fn leave(&mut self, pushed: bool) {
        self.depth = self.depth.saturating_sub(1);
        if pushed {
            self.path.pop();
        }
    }

    /// The rendition `o` names, read with its subtree.
    pub(crate) fn rendition(&mut self, o: &Object) -> Option<Rendition> {
        let (dict, pushed) = self.enter(o)?;
        let r = self.resolve;
        let subtype = name(get(&dict, "S", r)).unwrap_or_default();
        let out = match subtype.as_str() {
            "MR" => Rendition::Media(Box::new(MediaRendition {
                name: text(get(&dict, "N", r)),
                clip: dict.get("C").and_then(|c| self.clip(c)),
                play_parameters: get(&dict, "P", r),
                screen_parameters: get(&dict, "SP", r),
                must_honour: get(&dict, "MH", r),
                best_effort: get(&dict, "BE", r),
            })),
            "SR" => {
                // A single rendition is entered as written, a reference
                // included, so a selector naming itself is seen as a cycle.
                let list = match dict.get("R") {
                    Some(entry) => match r(entry) {
                        Some(Object::Array(a)) => a,
                        Some(_) => vec![entry.clone()],
                        None => Vec::new(),
                    },
                    None => Vec::new(),
                };
                let renditions = list.iter().filter_map(|x| self.rendition(x)).collect();
                Rendition::Selector {
                    name: text(get(&dict, "N", r)),
                    renditions,
                    must_honour: get(&dict, "MH", r),
                    best_effort: get(&dict, "BE", r),
                }
            },
            _ => Rendition::Other {
                subtype,
                dictionary: Some(Object::Dictionary(dict.clone())),
            },
        };
        self.leave(pushed);
        Some(out)
    }

    /// The media clip `o` names, read with the clips its sections cut from.
    pub(crate) fn clip(&mut self, o: &Object) -> Option<MediaClip> {
        let (dict, pushed) = self.enter(o)?;
        let r = self.resolve;
        let subtype = name(get(&dict, "S", r)).unwrap_or_default();
        let out = match subtype.as_str() {
            "MCD" => {
                let temp_file = get(&dict, "P", r)
                    .and_then(|p| p.as_dict().and_then(|p| text(p.get("TF").and_then(r))))
                    .unwrap_or_else(|| "TEMPNEVER".to_string());
                let alternate_text = alternate_text(&dict, r);
                MediaClip::Data(Box::new(MediaClipData {
                    name: text(get(&dict, "N", r)),
                    data: get(&dict, "D", r),
                    content_type: text(get(&dict, "CT", r)),
                    temp_file,
                    alternate_text,
                    players: get(&dict, "PL", r),
                    must_honour: get(&dict, "MH", r),
                    best_effort: get(&dict, "BE", r),
                }))
            },
            "MCS" => MediaClip::Section {
                name: text(get(&dict, "N", r)),
                clip: dict.get("D").and_then(|d| self.clip(d)).map(Box::new),
                alternate_text: alternate_text(&dict, r),
                must_honour: get(&dict, "MH", r),
                best_effort: get(&dict, "BE", r),
            },
            _ => MediaClip::Other {
                subtype,
                dictionary: Some(Object::Dictionary(dict.clone())),
            },
        };
        self.leave(pushed);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dict(entries: &[(&str, Object)]) -> Object {
        Object::Dictionary(
            entries
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        )
    }

    fn name_obj(n: &str) -> Object {
        Object::Name(n.to_string())
    }

    /// A resolver over numbered objects.
    fn table(objects: Vec<(u32, Object)>) -> impl Fn(&Object) -> Option<Object> {
        let map: HashMap<u32, Object> = objects.into_iter().collect();
        move |o| match o {
            Object::Reference(r) => map.get(&r.id).cloned(),
            other => Some(other.clone()),
        }
    }

    #[test]
    fn test_sound_params_take_the_table_defaults() {
        let resolve = table(vec![]);
        let d = dict(&[("R", Object::Integer(44100))]);
        let p = sound_params(d.as_dict().unwrap(), &resolve);
        assert_eq!(
            (p.rate, p.channels, p.bits, p.encoding.as_str(), p.compression),
            (Some(44100.0), 1, 8, "Raw", None)
        );
    }

    #[test]
    fn test_a_movie_activation_false_is_none_and_true_is_the_defaults() {
        let resolve = table(vec![]);
        assert_eq!(movie_activation(Some(Object::Boolean(false)), &resolve), None);
        let a = movie_activation(Some(Object::Boolean(true)), &resolve).unwrap();
        assert_eq!(
            (a.rate, a.volume, a.mode.as_str(), a.floating_window_position),
            (1.0, 1.0, "Once", (0.5, 0.5))
        );
    }

    /// A selector listing itself through a reference is read once; the
    /// self-reference is cut and the reason kept.
    #[test]
    fn test_a_rendition_tree_cuts_a_reference_back_to_its_own_path() {
        let me = Object::Reference(ObjectRef::new(5, 0));
        let resolve = table(vec![(
            5,
            dict(&[
                ("S", name_obj("SR")),
                ("R", Object::Array(vec![me.clone()])),
            ]),
        )]);
        let mut tree = TreeReader::new(&resolve);
        let Some(Rendition::Selector { renditions, .. }) = tree.rendition(&me) else {
            panic!("not a selector");
        };
        assert!(renditions.is_empty());
        assert!(tree.cut.as_deref().unwrap_or("").contains("refers back"), "{:?}", tree.cut);
    }

    /// The same rendition listed twice under one selector is not a cycle: both
    /// are read.
    #[test]
    fn test_a_rendition_listed_twice_beside_itself_is_read_twice() {
        let media = Object::Reference(ObjectRef::new(6, 0));
        let resolve =
            table(vec![(6, dict(&[("S", name_obj("MR")), ("N", Object::String(b"M".to_vec()))]))]);
        let sel = dict(&[
            ("S", name_obj("SR")),
            ("R", Object::Array(vec![media.clone(), media])),
        ]);
        let mut tree = TreeReader::new(&resolve);
        let Some(Rendition::Selector { renditions, .. }) = tree.rendition(&sel) else {
            panic!("not a selector");
        };
        assert_eq!(renditions.len(), 2);
        assert!(tree.cut.is_none());
    }

    /// Inline selectors nested past the bound are cut there: depth counts
    /// every node, not only those reached through a reference.
    #[test]
    fn test_inline_nesting_is_bounded_like_nesting_by_reference() {
        let mut node = dict(&[("S", name_obj("MR"))]);
        for _ in 0..(MAX_RENDITION_DEPTH + 8) {
            node = dict(&[("S", name_obj("SR")), ("R", Object::Array(vec![node]))]);
        }
        let resolve = table(vec![]);
        let mut tree = TreeReader::new(&resolve);
        let mut depth = 0;
        let mut at = tree.rendition(&node);
        while let Some(Rendition::Selector { renditions, .. }) = at {
            depth += 1;
            at = renditions.into_iter().next();
        }
        assert_eq!(depth, MAX_RENDITION_DEPTH);
        assert!(tree.cut.as_deref().unwrap_or("").contains("deeper"), "{:?}", tree.cut);
    }

    /// More nodes than the bound end the read, however shallow the tree.
    #[test]
    fn test_a_rendition_tree_is_bounded_in_nodes() {
        let media = dict(&[("S", name_obj("MR"))]);
        let sel = dict(&[
            ("S", name_obj("SR")),
            ("R", Object::Array(vec![media; MAX_RENDITION_NODES + 10])),
        ]);
        let resolve = table(vec![]);
        let mut tree = TreeReader::new(&resolve);
        let Some(Rendition::Selector { renditions, .. }) = tree.rendition(&sel) else {
            panic!("not a selector");
        };
        assert_eq!(renditions.len(), MAX_RENDITION_NODES - 1, "the selector is one of the nodes");
        assert!(tree.cut.as_deref().unwrap_or("").contains("more than"), "{:?}", tree.cut);
    }
}
