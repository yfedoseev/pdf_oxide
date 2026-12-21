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
    let pick = select_default_view(None, Some(ViewSelector::InternalName("v2".into())), &views());
    assert_eq!(pick, Some(DefaultView::Listed(2)));
    let pick = select_default_view(None, Some(ViewSelector::InternalName("nope".into())), &views());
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
