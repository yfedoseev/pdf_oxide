use super::*;

#[test]
fn test_border_style_none() {
    let border = BorderStyle::none();
    assert_eq!(border.width, 0.0);
}

#[test]
fn test_border_style_solid() {
    let border = BorderStyle::solid(1.0);
    assert_eq!(border.width, 1.0);
    assert!(border.dash.is_none());
}

#[test]
fn test_border_style_dashed() {
    let border = BorderStyle::dashed(2.0, 3.0, 1.0);
    assert_eq!(border.width, 2.0);
    assert_eq!(border.dash, Some((3.0, 1.0)));
}

#[test]
fn test_highlight_modes() {
    assert_eq!(HighlightMode::None.pdf_name(), "N");
    assert_eq!(HighlightMode::Invert.pdf_name(), "I");
    assert_eq!(HighlightMode::Outline.pdf_name(), "O");
    assert_eq!(HighlightMode::Push.pdf_name(), "P");
}

#[test]
fn test_link_annotation_uri() {
    let link = LinkAnnotation::uri(Rect::new(72.0, 720.0, 100.0, 12.0), "https://example.com");

    assert!(matches!(link.action, LinkAction::Uri(_)));
    assert_eq!(link.rect.x, 72.0);
}

#[test]
fn test_link_annotation_goto() {
    let link = LinkAnnotation::goto_page(Rect::new(72.0, 720.0, 50.0, 12.0), 5);

    assert!(matches!(link.action, LinkAction::GoTo { page: 5, .. }));
}

#[test]
fn test_link_annotation_build_uri() {
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 100.0, 20.0), "https://rust-lang.org");

    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Link".to_string())));
    assert!(dict.contains_key("A")); // Action
}

#[test]
fn test_link_annotation_build_goto() {
    let link = LinkAnnotation::goto_page(Rect::new(0.0, 0.0, 100.0, 20.0), 0);

    let page_refs = vec![ObjectRef::new(10, 0), ObjectRef::new(11, 0)];
    let dict = link.build(&page_refs);

    assert!(dict.contains_key("Dest")); // Destination
}

#[test]
fn test_annotation_builder() {
    let mut builder = AnnotationBuilder::new();
    assert!(builder.is_empty());

    builder.uri(Rect::new(0.0, 0.0, 50.0, 10.0), "https://example.com");
    builder.goto(Rect::new(100.0, 0.0, 50.0, 10.0), 1);

    assert_eq!(builder.len(), 2);
    assert!(!builder.is_empty());
}

#[test]
fn test_link_with_styling() {
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 100.0, 20.0), "https://example.com")
        .with_border(BorderStyle::solid(1.0))
        .with_color(0.0, 0.0, 1.0)
        .with_highlight(HighlightMode::Push);

    assert_eq!(link.border.width, 1.0);
    assert_eq!(link.color, Some((0.0, 0.0, 1.0)));
    assert!(matches!(link.highlight, HighlightMode::Push));
}

// ========== Additional Coverage Tests ==========

#[test]
fn test_border_style_with_radius() {
    let border = BorderStyle::solid(2.0).with_radius(5.0);
    assert_eq!(border.horizontal_radius, 5.0);
    assert_eq!(border.vertical_radius, 5.0);
    assert_eq!(border.width, 2.0);
}

#[test]
fn test_border_style_default() {
    let border = BorderStyle::default();
    assert_eq!(border.horizontal_radius, 0.0);
    assert_eq!(border.vertical_radius, 0.0);
    assert_eq!(border.width, 0.0);
    assert!(border.dash.is_none());
}

#[test]
fn test_border_style_to_border_array_solid() {
    let border = BorderStyle::solid(1.5);
    let obj = border.to_border_array();
    match obj {
        Object::Array(arr) => {
            assert_eq!(arr.len(), 3);
        },
        _ => panic!("Expected array"),
    }
}

#[test]
fn test_border_style_to_border_array_dashed() {
    let border = BorderStyle::dashed(2.0, 3.0, 1.0);
    let obj = border.to_border_array();
    match obj {
        Object::Array(arr) => {
            assert_eq!(arr.len(), 4); // 3 values + dash array
                                      // Last element should be an array
            match &arr[3] {
                Object::Array(dash) => assert_eq!(dash.len(), 2),
                _ => panic!("Expected dash array"),
            }
        },
        _ => panic!("Expected array"),
    }
}

#[test]
fn test_border_style_to_border_array_with_radius() {
    let border = BorderStyle::solid(1.0).with_radius(3.0);
    let obj = border.to_border_array();
    match obj {
        Object::Array(arr) => {
            assert_eq!(arr.len(), 3);
            // First two should be the radius values
            assert_eq!(arr[0], Object::Real(3.0));
            assert_eq!(arr[1], Object::Real(3.0));
        },
        _ => panic!("Expected array"),
    }
}

#[test]
fn test_highlight_mode_default() {
    let mode = HighlightMode::default();
    assert_eq!(mode.pdf_name(), "I"); // Invert is default
}

#[test]
fn test_link_annotation_goto_named() {
    let link = LinkAnnotation::goto_named(Rect::new(0.0, 0.0, 50.0, 10.0), "chapter1");
    assert!(matches!(link.action, LinkAction::GoToNamed(_)));
}

#[test]
fn test_link_annotation_build_goto_named() {
    let link = LinkAnnotation::goto_named(Rect::new(0.0, 0.0, 50.0, 10.0), "chapter1");
    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);
    assert!(dict.contains_key("Dest"));
    match dict.get("Dest") {
        Some(Object::String(s)) => {
            assert_eq!(s, b"chapter1");
        },
        _ => panic!("Expected string Dest"),
    }
}

#[test]
fn test_link_annotation_build_goto_remote() {
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::GoToRemote {
            file: "other.pdf".to_string(),
            page: 3,
        },
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);
    assert!(dict.contains_key("A"));
    match dict.get("A") {
        Some(Object::Dictionary(action)) => {
            assert_eq!(action.get("S"), Some(&Object::Name("GoToR".to_string())));
        },
        _ => panic!("Expected action dict"),
    }
}

#[test]
fn test_link_annotation_build_launch() {
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::Launch("/usr/bin/app".to_string()),
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![];
    let dict = link.build(&page_refs);
    match dict.get("A") {
        Some(Object::Dictionary(action)) => {
            assert_eq!(action.get("S"), Some(&Object::Name("Launch".to_string())));
        },
        _ => panic!("Expected action dict"),
    }
}

#[test]
fn test_link_annotation_build_javascript() {
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::JavaScript("alert('hello')".to_string()),
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![];
    let dict = link.build(&page_refs);
    match dict.get("A") {
        Some(Object::Dictionary(action)) => {
            assert_eq!(action.get("S"), Some(&Object::Name("JavaScript".to_string())));
        },
        _ => panic!("Expected action dict"),
    }
}

#[test]
fn test_link_annotation_build_with_color() {
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 100.0, 20.0), "https://example.com")
        .with_color(1.0, 0.0, 0.0);
    let dict = link.build(&[]);
    assert!(dict.contains_key("C"));
    match dict.get("C") {
        Some(Object::Array(arr)) => {
            assert_eq!(arr.len(), 3);
            assert_eq!(arr[0], Object::Real(1.0));
        },
        _ => panic!("Expected color array"),
    }
}

#[test]
fn test_link_annotation_build_no_color() {
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 100.0, 20.0), "https://example.com");
    let dict = link.build(&[]);
    assert!(!dict.contains_key("C"));
}

#[test]
fn test_link_annotation_with_quad_points() {
    let points = vec![0.0, 0.0, 100.0, 0.0, 100.0, 20.0, 0.0, 20.0];
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 100.0, 20.0), "https://example.com")
        .with_quad_points(points.clone());

    assert!(link.quad_points.is_some());
    let dict = link.build(&[]);
    assert!(dict.contains_key("QuadPoints"));
    match dict.get("QuadPoints") {
        Some(Object::Array(arr)) => assert_eq!(arr.len(), 8),
        _ => panic!("Expected quad points array"),
    }
}

#[test]
fn test_link_annotation_build_goto_out_of_range() {
    // GoTo with a page index that doesn't exist
    let link = LinkAnnotation::goto_page(Rect::new(0.0, 0.0, 100.0, 20.0), 99);
    let page_refs = vec![ObjectRef::new(10, 0)]; // Only 1 page
    let dict = link.build(&page_refs);
    // Should not contain Dest since page 99 doesn't exist
    assert!(!dict.contains_key("Dest"));
}

#[test]
fn test_link_build_goto_with_fit_mode() {
    use super::super::outline_builder::FitMode;
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::GoTo {
            page: 0,
            fit: Some(FitMode::FitH(Some(500.0))),
        },
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);
    assert!(dict.contains_key("Dest"));
}

#[test]
fn test_link_build_goto_with_fit_mode_fit() {
    use super::super::outline_builder::FitMode;
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::GoTo {
            page: 0,
            fit: Some(FitMode::Fit),
        },
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);
    assert!(dict.contains_key("Dest"));
}

#[test]
fn test_link_build_goto_with_fit_mode_fitv() {
    use super::super::outline_builder::FitMode;
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::GoTo {
            page: 0,
            fit: Some(FitMode::FitV(Some(100.0))),
        },
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);
    assert!(dict.contains_key("Dest"));
}

#[test]
fn test_link_build_goto_with_fit_mode_fitr() {
    use super::super::outline_builder::FitMode;
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::GoTo {
            page: 0,
            fit: Some(FitMode::FitR {
                left: 0.0,
                bottom: 0.0,
                right: 612.0,
                top: 792.0,
            }),
        },
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);
    assert!(dict.contains_key("Dest"));
}

#[test]
fn test_link_build_goto_with_fit_mode_fitb() {
    use super::super::outline_builder::FitMode;
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::GoTo {
            page: 0,
            fit: Some(FitMode::FitB),
        },
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);
    assert!(dict.contains_key("Dest"));
}

#[test]
fn test_link_build_goto_with_fit_mode_fitbh() {
    use super::super::outline_builder::FitMode;
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::GoTo {
            page: 0,
            fit: Some(FitMode::FitBH(Some(700.0))),
        },
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);
    assert!(dict.contains_key("Dest"));
}

#[test]
fn test_link_build_goto_with_fit_mode_fitbv() {
    use super::super::outline_builder::FitMode;
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::GoTo {
            page: 0,
            fit: Some(FitMode::FitBV(None)),
        },
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);
    assert!(dict.contains_key("Dest"));
}

#[test]
fn test_link_build_goto_with_xyz() {
    use super::super::outline_builder::FitMode;
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::GoTo {
            page: 0,
            fit: Some(FitMode::XYZ {
                left: Some(72.0),
                top: Some(720.0),
                zoom: Some(1.5),
            }),
        },
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);
    assert!(dict.contains_key("Dest"));
}

#[test]
fn test_link_build_goto_with_fith_none() {
    use super::super::outline_builder::FitMode;
    let link = LinkAnnotation {
        rect: Rect::new(0.0, 0.0, 100.0, 20.0),
        action: LinkAction::GoTo {
            page: 0,
            fit: Some(FitMode::FitH(None)),
        },
        border: BorderStyle::none(),
        highlight: HighlightMode::default(),
        color: None,
        quad_points: None,
    };
    let page_refs = vec![ObjectRef::new(10, 0)];
    let dict = link.build(&page_refs);
    assert!(dict.contains_key("Dest"));
}

#[test]
fn test_annotation_builder_default() {
    let builder = AnnotationBuilder::default();
    assert!(builder.is_empty());
    assert_eq!(builder.len(), 0);
}

#[test]
fn test_annotation_builder_add_annotation() {
    let mut builder = AnnotationBuilder::new();
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 50.0, 10.0), "https://example.com");
    builder.add_annotation(link);
    assert_eq!(builder.len(), 1);
    assert!(!builder.is_empty());
}

#[test]
fn test_annotation_builder_add_link() {
    let mut builder = AnnotationBuilder::new();
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 50.0, 10.0), "https://example.com");
    builder.add_link(link);
    assert_eq!(builder.len(), 1);
    assert_eq!(builder.links().len(), 1);
}

#[test]
fn test_annotation_builder_links_filter() {
    let mut builder = AnnotationBuilder::new();
    builder.uri(Rect::new(0.0, 0.0, 50.0, 10.0), "https://example.com");
    builder.goto(Rect::new(100.0, 0.0, 50.0, 10.0), 1);

    let links = builder.links();
    assert_eq!(links.len(), 2);
}

#[test]
fn test_annotation_builder_text_markups_filter() {
    let builder = AnnotationBuilder::new();
    assert!(builder.text_markups().is_empty());
}

#[test]
fn test_annotation_builder_text_notes_filter() {
    let builder = AnnotationBuilder::new();
    assert!(builder.text_notes().is_empty());
}

#[test]
fn test_annotation_builder_free_texts_filter() {
    let builder = AnnotationBuilder::new();
    assert!(builder.free_texts().is_empty());
}

#[test]
fn test_annotation_builder_lines_filter() {
    let builder = AnnotationBuilder::new();
    assert!(builder.lines().is_empty());
}

#[test]
fn test_annotation_builder_shapes_filter() {
    let builder = AnnotationBuilder::new();
    assert!(builder.shapes().is_empty());
}

#[test]
fn test_annotation_builder_polygons_filter() {
    let builder = AnnotationBuilder::new();
    assert!(builder.polygons().is_empty());
}

#[test]
fn test_annotation_builder_inks_filter() {
    let builder = AnnotationBuilder::new();
    assert!(builder.inks().is_empty());
}

#[test]
fn test_annotation_builder_stamps_filter() {
    let builder = AnnotationBuilder::new();
    assert!(builder.stamps().is_empty());
}

#[test]
fn test_annotation_builder_annotations_accessor() {
    let mut builder = AnnotationBuilder::new();
    builder.uri(Rect::new(0.0, 0.0, 50.0, 10.0), "https://example.com");
    assert_eq!(builder.annotations().len(), 1);
}

#[test]
fn test_annotation_builder_build() {
    let mut builder = AnnotationBuilder::new();
    builder.uri(Rect::new(0.0, 0.0, 100.0, 20.0), "https://example.com");
    builder.goto(Rect::new(0.0, 0.0, 100.0, 20.0), 0);

    let page_refs = vec![ObjectRef::new(10, 0)];
    let dicts = builder.build(&page_refs);
    assert_eq!(dicts.len(), 2);
    for dict in &dicts {
        assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    }
}

#[test]
fn test_annotation_from_link() {
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 50.0, 10.0), "https://example.com");
    let annot: Annotation = link.into();
    assert!(matches!(annot, Annotation::Link(_)));
}

#[test]
fn test_annotation_rect_for_link() {
    let link = LinkAnnotation::uri(Rect::new(10.0, 20.0, 50.0, 10.0), "https://example.com");
    let annot: Annotation = link.into();
    let r = annot.rect();
    assert_eq!(r.x, 10.0);
    assert_eq!(r.y, 20.0);
}

#[test]
fn test_link_build_rect_values() {
    let link = LinkAnnotation::uri(Rect::new(72.0, 720.0, 100.0, 12.0), "https://example.com");
    let dict = link.build(&[]);
    match dict.get("Rect") {
        Some(Object::Array(arr)) => {
            assert_eq!(arr.len(), 4);
            assert_eq!(arr[0], Object::Real(72.0));
            assert_eq!(arr[1], Object::Real(720.0));
            assert_eq!(arr[2], Object::Real(172.0)); // x + width
            assert_eq!(arr[3], Object::Real(732.0)); // y + height
        },
        _ => panic!("Expected Rect array"),
    }
}

#[test]
fn test_link_build_highlight_mode_in_dict() {
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 100.0, 20.0), "https://example.com")
        .with_highlight(HighlightMode::Outline);
    let dict = link.build(&[]);
    assert_eq!(dict.get("H"), Some(&Object::Name("O".to_string())));
}

#[test]
fn test_link_build_highlight_mode_none_in_dict() {
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 100.0, 20.0), "https://example.com")
        .with_highlight(HighlightMode::None);
    let dict = link.build(&[]);
    assert_eq!(dict.get("H"), Some(&Object::Name("N".to_string())));
}

#[test]
fn test_link_build_border_in_dict() {
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 100.0, 20.0), "https://example.com")
        .with_border(BorderStyle::dashed(2.0, 3.0, 1.0));
    let dict = link.build(&[]);
    assert!(dict.contains_key("Border"));
}
