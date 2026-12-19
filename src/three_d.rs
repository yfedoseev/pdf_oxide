//! 3D annotations (ISO 32000-1 §13.6): where the artwork sits on the page,
//! its format, its data, and the views it defines.

/// One 3D annotation's artwork.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct ThreeD {
    /// The annotation's `/Rect`, `[llx lly urx ury]` in default user space.
    pub rect: [f32; 4],
    /// The 3D stream's `/Subtype`: `U3D` or `PRC` (Table 300).
    pub subtype: Option<String>,
    /// The 3D stream's data, decoded.
    #[serde(serialize_with = "crate::read_json::base64_bytes")]
    pub data: Vec<u8>,
    /// Each view's external name (`/XN`, Table 304), in `/VA` order; a view
    /// without one is named by its position (`View 3`).
    pub views: Vec<String>,
    /// The `/VA` views themselves, in order.
    pub view_entries: Vec<ThreeDView>,
    /// The default view's name (§13.6.3): the annotation's `/3DV`, else the
    /// stream's `/DV`, else the first `/VA` view. A view in `/VA` is named
    /// as in [`views`](Self::views); a view dictionary given in place is
    /// named by its `/XN`, else its `/IN`. `None` when nothing selects a
    /// view the document holds; the artwork's own default then applies.
    pub default_view: Option<String>,
    /// The default view's index into `/VA`, when it is one of those views.
    pub default_view_index: Option<usize>,
    /// How keyframe animation is driven (`/AN`, Table 301).
    pub animation: ThreeDAnimation,
}

/// How a reader drives a 3D artwork's keyframe animation (Table 302).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub enum AnimationStyle {
    /// Not driven by the reader (a script may drive it). Also the value of
    /// an absent or unrecognised `/Subtype`.
    #[default]
    None,
    /// Played from the first keyframe to the last, then repeated.
    Linear,
    /// Played forward, then backward, then repeated.
    Oscillating,
}

/// A 3D animation style dictionary (Table 301).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct ThreeDAnimation {
    /// `/Subtype`.
    pub style: AnimationStyle,
    /// `/PC`, the play count: how many times the animation plays; a
    /// negative value plays it without end.
    pub play_count: i64,
    /// `/TM`, the time multiplier applied to the animation's duration.
    pub time_multiplier: f32,
}

impl Default for ThreeDAnimation {
    /// Table 301's defaults: style `None`, play count 0, multiplier 1.
    fn default() -> Self {
        Self {
            style: AnimationStyle::None,
            play_count: 0,
            time_multiplier: 1.0,
        }
    }
}

impl ThreeDAnimation {
    /// The animation style from `/AN`'s entries, each `None` when absent;
    /// absent entries take Table 301's defaults and an unrecognised
    /// subtype is treated as `None` (Table 302).
    pub(crate) fn from_entries(
        subtype: Option<&str>,
        play_count: Option<i64>,
        time_multiplier: Option<f32>,
    ) -> Self {
        let defaults = Self::default();
        Self {
            style: match subtype {
                Some("Linear") => AnimationStyle::Linear,
                Some("Oscillating") => AnimationStyle::Oscillating,
                _ => AnimationStyle::None,
            },
            play_count: play_count.unwrap_or(defaults.play_count),
            time_multiplier: time_multiplier.unwrap_or(defaults.time_multiplier),
        }
    }
}

/// A 3D view dictionary (Table 304).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct ThreeDView {
    /// `/XN`, the name shown to the user.
    pub external_name: Option<String>,
    /// `/IN`, the name a text-string view selector matches.
    pub internal_name: Option<String>,
    /// `/MS`: `M` (the camera comes from `/C2W`) or `U3D` (from the
    /// artwork's own view node).
    pub matrix_source: Option<String>,
    /// `/C2W`, the 12-number camera-to-world matrix.
    pub camera_to_world: Option<[f32; 12]>,
    /// The projection dictionary's `/Subtype`: `O` (orthographic) or `P`
    /// (perspective).
    pub projection: Option<String>,
}

/// How a `/3DV` or `/DV` entry picks a view (Tables 298 and 300).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ViewSelector {
    /// An index into `/VA`.
    Index(i64),
    /// The `/VA` view whose `/IN` equals this string.
    InternalName(String),
    /// The first `/VA` view (`/F`).
    First,
    /// The last `/VA` view (`/L`).
    Last,
    /// The 3D stream's default (`/D`, annotation only).
    StreamDefault,
    /// A view dictionary given in place.
    View(ThreeDView),
}

/// The view chosen as default.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum DefaultView {
    /// The `/VA` view at this index.
    Listed(usize),
    /// A view dictionary that is not one of the `/VA` views.
    Given(ThreeDView),
}

/// The default view under §13.6.3's precedence: the annotation's selector,
/// then the stream's, then the first of `views`. A selector that names no
/// view (an index out of range, an unmatched `/IN`, an unknown name) selects
/// none, and the artwork's own default view applies.
pub(crate) fn select_default_view(
    annotation: Option<ViewSelector>,
    stream: Option<ViewSelector>,
    views: &[ThreeDView],
) -> Option<DefaultView> {
    let resolve = |selector: ViewSelector| match selector {
        ViewSelector::Index(i) => usize::try_from(i)
            .ok()
            .filter(|&i| i < views.len())
            .map(DefaultView::Listed),
        ViewSelector::InternalName(name) => views
            .iter()
            .position(|v| v.internal_name.as_deref() == Some(name.as_str()))
            .map(DefaultView::Listed),
        ViewSelector::First => (!views.is_empty()).then_some(DefaultView::Listed(0)),
        ViewSelector::Last => views.len().checked_sub(1).map(DefaultView::Listed),
        ViewSelector::View(v) => Some(DefaultView::Given(v)),
        ViewSelector::StreamDefault => None,
    };
    match annotation {
        Some(ViewSelector::StreamDefault) | None => {},
        Some(selector) => return resolve(selector),
    }
    match stream {
        // Table 300: `/D` is not a stream value; it selects nothing.
        Some(ViewSelector::StreamDefault) => None,
        Some(selector) => resolve(selector),
        None => (!views.is_empty()).then_some(DefaultView::Listed(0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn views() -> Vec<ThreeDView> {
        ["v0", "v1", "v2"]
            .iter()
            .map(|n| ThreeDView {
                internal_name: Some(n.to_string()),
                ..Default::default()
            })
            .collect()
    }

    #[test]
    fn test_absent_selectors_pick_the_first_view() {
        assert_eq!(select_default_view(None, None, &views()), Some(DefaultView::Listed(0)));
        assert_eq!(select_default_view(None, None, &[]), None);
    }

    #[test]
    fn test_annotation_outranks_stream() {
        let pick =
            select_default_view(Some(ViewSelector::Last), Some(ViewSelector::Index(1)), &views());
        assert_eq!(pick, Some(DefaultView::Listed(2)));
    }

    #[test]
    fn test_stream_default_defers_to_the_stream() {
        let pick = select_default_view(
            Some(ViewSelector::StreamDefault),
            Some(ViewSelector::Index(1)),
            &views(),
        );
        assert_eq!(pick, Some(DefaultView::Listed(1)));
        let pick = select_default_view(Some(ViewSelector::StreamDefault), None, &views());
        assert_eq!(pick, Some(DefaultView::Listed(0)));
    }

    #[test]
    fn test_strings_match_internal_names() {
        let pick =
            select_default_view(None, Some(ViewSelector::InternalName("v2".into())), &views());
        assert_eq!(pick, Some(DefaultView::Listed(2)));
        let pick =
            select_default_view(None, Some(ViewSelector::InternalName("nope".into())), &views());
        assert_eq!(pick, None);
    }

    #[test]
    fn test_out_of_range_index_selects_nothing() {
        assert_eq!(select_default_view(None, Some(ViewSelector::Index(3)), &views()), None);
        assert_eq!(select_default_view(Some(ViewSelector::Index(-1)), None, &views()), None);
    }

    #[test]
    fn test_animation_entries_and_defaults() {
        let a = ThreeDAnimation::from_entries(Some("Oscillating"), Some(-1), Some(2.0));
        assert_eq!(a.style, AnimationStyle::Oscillating);
        assert_eq!((a.play_count, a.time_multiplier), (-1, 2.0));
        assert_eq!(ThreeDAnimation::from_entries(None, None, None), ThreeDAnimation::default());
        let a = ThreeDAnimation::from_entries(Some("Spin"), None, None);
        assert_eq!(a.style, AnimationStyle::None);
    }

    #[test]
    fn test_given_view_dictionary_is_returned() {
        let v = ThreeDView {
            external_name: Some("X".into()),
            ..Default::default()
        };
        let pick = select_default_view(Some(ViewSelector::View(v.clone())), None, &views());
        assert_eq!(pick, Some(DefaultView::Given(v)));
    }
}
