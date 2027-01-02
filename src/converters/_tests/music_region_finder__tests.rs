use super::*;

#[test]
fn music_font_needles_match_case_insensitive() {
    assert!(is_music_font_name("Maestro"));
    assert!(is_music_font_name("maestro"));
    assert!(is_music_font_name("MAESTRO"));
    assert!(is_music_font_name("XVSURQ+Maestro"));
    assert!(is_music_font_name("ABCDEF+Bravura-Regular"));
    assert!(is_music_font_name("Sonata"));
    assert!(is_music_font_name("Emmentaler-20"));
}

#[test]
fn music_font_needles_reject_general_fonts() {
    assert!(!is_music_font_name("Times New Roman"));
    assert!(!is_music_font_name("Calibri"));
    assert!(!is_music_font_name("Helvetica"));
    assert!(!is_music_font_name("ABCDEF+TeXGyreTermes-Regular"));
    assert!(!is_music_font_name("Arial"));
    assert!(!is_music_font_name(""));
}

/// The search among regions answers as a look at each of them does, edges and points
/// that are no number included.
#[test]
fn test_a_point_is_found_in_the_region_that_holds_it() {
    let regions: Vec<Rect> = (0..50)
        .map(|n| Rect::new((n % 3) as f32 * 10.0, n as f32 * 20.0, 30.0, 10.0))
        .collect();
    for x in [-1.0, 0.0, 15.0, 30.0, 45.0, 51.0, f32::NAN] {
        for y in (-5..1005)
            .map(|y| y as f32)
            .chain([f32::NAN, f32::INFINITY])
        {
            let point = crate::geometry::Point::new(x, y);
            let any = regions.iter().any(|region| region.contains_point(&point));
            assert_eq!(in_music_region(&regions, &point), any, "{x} {y}");
        }
    }
}
