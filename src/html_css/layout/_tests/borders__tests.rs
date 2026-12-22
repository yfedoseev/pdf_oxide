use super::*;
use crate::html_css::css::{cascade, parse_stylesheet};
use crate::html_css::html::parse_document;

fn sides(css: &'static str) -> [BorderSide; 4] {
    let dom = parse_document("<div class=x id=y></div>");
    let ss = parse_stylesheet(css).unwrap();
    let div = dom.find_by_tag("div").unwrap();
    let styles = cascade(&ss, dom.element(div).unwrap(), None);
    border_sides(&styles, &CalcContext::default())
}

#[test]
fn test_the_border_shorthand_sets_every_side() {
    let s = sides(".x { border: 2px solid #ff0000 }");
    for side in s {
        assert_eq!(side.width, 2.0);
        assert_eq!(side.style, BorderStyle::Solid);
        assert_eq!(side.color, Some([1.0, 0.0, 0.0, 1.0]));
    }
}

#[test]
fn test_a_width_without_a_style_draws_nothing() {
    let s = sides(".x { border-left-width: 10px }");
    assert_eq!(s[3].width, 0.0);
    let s = sides(".x { border: 4px }");
    assert!(s.iter().all(|b| b.width == 0.0));
}

#[test]
fn test_a_style_alone_takes_the_medium_width_and_the_text_colour() {
    let s = sides(".x { border-style: solid }");
    assert!(s.iter().all(|b| b.width == MEDIUM_PX && b.color.is_none()));
}

#[test]
fn test_a_later_longhand_wins_over_an_earlier_shorthand_and_not_the_other_way() {
    let s = sides(".x { border: 2px solid #000 } .x { border-top-color: #0000ff }");
    assert_eq!(s[0].color, Some([0.0, 0.0, 1.0, 1.0]));
    assert_eq!(s[1].color, Some([0.0, 0.0, 0.0, 1.0]));
    let s = sides(".x { border-top-color: #0000ff } .x { border: 2px solid #000 }");
    assert_eq!(s[0].color, Some([0.0, 0.0, 0.0, 1.0]));
    // A more specific shorthand wins over a later, less specific longhand.
    let s = sides("#y { border: 1px solid #000 } .x { border-top-width: 9px }");
    assert_eq!(s[0].width, 1.0);
}

#[test]
fn test_one_to_four_values_give_top_right_bottom_left() {
    let s = sides(".x { border-style: solid; border-width: 1px 2px 3px }");
    let widths: Vec<f32> = s.iter().map(|b| b.width).collect();
    assert_eq!(widths, vec![1.0, 2.0, 3.0, 2.0]);
    let s = sides(".x { border-bottom: thick dashed #00ff00 }");
    assert_eq!((s[2].width, s[2].style), (5.0, BorderStyle::Dashed));
    assert_eq!(s[0].width, 0.0);
}

fn side(width: f32, style: BorderStyle) -> BorderSide {
    BorderSide {
        width,
        style,
        color: None,
    }
}

#[test]
fn test_in_a_collapsed_table_the_wider_then_the_stronger_style_then_the_cell_wins() {
    let thin = side(1.0, BorderStyle::Solid);
    let wide = side(5.0, BorderStyle::Dotted);
    assert_eq!(
        resolve_collapsed(&[(thin, BorderOrigin::Cell), (wide, BorderOrigin::Table)]),
        wide
    );
    let dashed = side(2.0, BorderStyle::Dashed);
    let double = side(2.0, BorderStyle::Double);
    assert_eq!(
        resolve_collapsed(&[(dashed, BorderOrigin::Cell), (double, BorderOrigin::Cell)]),
        double
    );
    let blue = BorderSide {
        color: Some([0.0, 0.0, 1.0, 1.0]),
        ..thin
    };
    assert_eq!(
        resolve_collapsed(&[(blue, BorderOrigin::Table), (thin, BorderOrigin::Cell)]),
        thin
    );
    // A tie of the same origin goes to the first listed (left, top).
    assert_eq!(
        resolve_collapsed(&[(blue, BorderOrigin::Cell), (thin, BorderOrigin::Cell)]),
        blue
    );
}

#[test]
fn test_hidden_suppresses_every_border_where_it_meets_them() {
    let r = resolve_collapsed(&[
        (side(9.0, BorderStyle::Solid), BorderOrigin::Cell),
        (side(0.0, BorderStyle::Hidden), BorderOrigin::Table),
    ]);
    assert_eq!(r.width, 0.0);
}
