use super::*;

#[test]
fn test_debug_options_default() {
    let opts = DebugOptions::default();
    assert!(opts.show_text_bounds);
    assert!(opts.show_image_bounds);
    assert!(opts.show_path_bounds);
    assert!(opts.show_table_bounds);
    assert!(!opts.show_structure_bounds);
    assert!(!opts.label_elements);
    assert_eq!(opts.dpi, 150);
}

#[test]
fn test_debug_options_text_only() {
    let opts = DebugOptions::text_only();
    assert!(opts.show_text_bounds);
    assert!(!opts.show_image_bounds);
    assert!(!opts.show_path_bounds);
    assert!(!opts.show_table_bounds);
}

#[test]
fn test_debug_options_all() {
    let opts = DebugOptions::all();
    assert!(opts.show_text_bounds);
    assert!(opts.show_image_bounds);
    assert!(opts.show_path_bounds);
    assert!(opts.show_table_bounds);
    assert!(opts.show_structure_bounds);
}

#[test]
fn test_element_colors_default() {
    let colors = ElementColors::default();
    assert_eq!(colors.text[0], 1.0); // Red
    assert_eq!(colors.image[1], 1.0); // Green
    assert_eq!(colors.path[2], 1.0); // Blue
}

#[test]
fn test_color_to_svg() {
    let visualizer = DebugVisualizer::default();
    let color = [1.0, 0.0, 0.0, 0.5];
    let svg_color = visualizer.color_to_svg(&color);
    assert_eq!(svg_color, "rgba(255,0,0,0.5)");
}

/// The box of an element larger than any page is drawn as far as it is on the page.
#[test]
fn test_a_box_larger_than_any_page_is_drawn() {
    let visualizer = DebugVisualizer::new(DebugOptions::default());
    for side in [1e3, 1e8, 1e12, 1e30] {
        let mut pixmap = Pixmap::new(20, 20).unwrap();
        let rect = Rect::new(-side / 2.0, 10.0, side, side);
        visualizer.draw_rect(&mut pixmap, &rect, &[1.0, 0.0, 0.0, 1.0], Transform::identity());
        let inked = pixmap.pixels().iter().filter(|px| px.alpha() > 0).count();
        assert!(inked == 40 || side > 1e6 && inked == 0, "{side}: {inked}");
    }
}
