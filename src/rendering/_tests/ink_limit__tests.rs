use super::*;

fn plate(ink: &str, data: &[u8]) -> SeparationPlate {
    SeparationPlate {
        ink_name: ink.to_string(),
        data: data.to_vec(),
        width: data.len() as u32,
        height: 1,
    }
}

fn page(c: &[u8], m: &[u8], y: &[u8], k: &[u8]) -> Vec<SeparationPlate> {
    vec![
        plate("Cyan", c),
        plate("Magenta", m),
        plate("Yellow", y),
        plate("Black", k),
    ]
}

#[test]
fn the_coverage_is_the_sum_of_the_process_inks_in_per_cent() {
    let plates = page(&[255, 0], &[255, 0], &[255, 0], &[255, 51]);
    let map = total_area_coverage(&plates, false).unwrap();
    assert!((map.percent[0] - 400.0).abs() < 1e-3);
    assert!((map.percent[1] - 20.0).abs() < 1e-3);
}

#[test]
fn a_spot_ink_counts_only_when_asked() {
    let mut plates = page(&[0], &[0], &[0], &[0]);
    plates.push(plate("Spot Red", &[255]));
    assert_eq!(total_area_coverage(&plates, false).unwrap().percent[0], 0.0);
    assert!((total_area_coverage(&plates, true).unwrap().percent[0] - 100.0).abs() < 1e-3);
}

#[test]
fn the_report_counts_the_pixels_over_the_limit() {
    let plates = page(&[255, 100, 0], &[255, 100, 0], &[0, 0, 0], &[0, 0, 0]);
    let report = tac_report(&plates, 300.0, false).unwrap();
    assert_eq!(report.pixels, 3);
    assert_eq!(report.pixels_over, 0, "200 per cent is under 300");
    let report = tac_report(&page(&[255], &[255], &[255], &[255]), 300.0, false).unwrap();
    assert!(report.exceeds_limit());
    assert!((report.max_percent - 400.0).abs() < 1e-3);
}

#[test]
fn limiting_scales_the_chromatic_inks_and_keeps_the_black() {
    // 100 + 100 + 100 + 100 per cent, limited to 300: the black stays at
    // 100 and the three chromatic inks share the other 200.
    let mut plates = page(&[255], &[255], &[255], &[255]);
    limit_total_area_coverage(&mut plates, 300.0).unwrap();
    assert_eq!(plates[3].data[0], 255, "black is kept");
    let after = total_area_coverage(&plates, false).unwrap().percent[0];
    assert!(after <= 300.0 + 1e-3, "{after}");
    assert!(after > 297.0, "and no further than a step an ink under it: {after}");
    // The chromatic inks keep their proportions.
    assert_eq!(plates[0].data[0], plates[1].data[0]);
    assert_eq!(plates[1].data[0], plates[2].data[0]);
}

#[test]
fn a_pixel_under_the_limit_is_not_touched() {
    let mut plates = page(&[200], &[100], &[50], &[30]);
    let before = plates.clone();
    limit_total_area_coverage(&mut plates, 330.0).unwrap();
    assert_eq!(plates[0].data, before[0].data);
    assert_eq!(plates[3].data, before[3].data);
}

#[test]
fn a_black_over_the_limit_alone_is_reduced_to_it() {
    let mut plates = page(&[255], &[0], &[0], &[255]);
    limit_total_area_coverage(&mut plates, 50.0).unwrap();
    let after = total_area_coverage(&plates, false).unwrap().percent[0];
    assert!(after <= 50.0 + 1e-3 && after > 49.0, "{after}");
    assert_eq!(plates[0].data[0], 0, "the chromatic ink is removed");
}

#[test]
fn plates_of_different_sizes_and_bad_limits_are_refused() {
    let mut plates = vec![plate("Cyan", &[1, 2]), plate("Black", &[1])];
    assert!(total_area_coverage(&plates, false).is_err());
    assert!(limit_total_area_coverage(&mut plates, 300.0).is_err());
    let good = page(&[1], &[1], &[1], &[1]);
    assert!(tac_report(&good, 0.0, false).is_err());
    assert!(tac_report(&good, f32::NAN, false).is_err());
    let mut good = good;
    assert!(limit_total_area_coverage(&mut good, -5.0).is_err());
}

#[test]
fn a_page_without_plates_has_no_coverage() {
    let map = total_area_coverage(&[], false).unwrap();
    assert!(map.percent.is_empty());
    assert_eq!(tac_report(&[], 300.0, false).unwrap().pixels_over, 0);
}
