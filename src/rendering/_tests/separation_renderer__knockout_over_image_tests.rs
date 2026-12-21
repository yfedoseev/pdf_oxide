use super::*;

#[test]
fn test_a_knockout_over_a_plate_inked_only_by_an_image_is_drawn() {
    // A spot plate inked only by an image; a later DeviceGray fill over it
    // with overprint off must erase that ink.
    plate_paint_begins();
    let _scope = PlateWorkScope::begin();
    mark_plate_inked("Spot");
    assert!(
        plate_visit("Spot", 0.0, Some((0.0, 0.0, 10.0, 10.0))),
        "a knockout over the image's ink is drawn"
    );
    assert!(
        !plate_visit("Other", 0.0, Some((0.0, 0.0, 10.0, 10.0))),
        "a knockout over a plate nothing inked is skipped"
    );
}
