#[test]
fn test_built_3d_annotation_has_an_empty_bordered_appearance() {
    let annot = ThreeDAnnotation::u3d(Rect::new(0.0, 0.0, 50.0, 20.0), vec![1, 2, 3]);
    let dict = annot.build(&[]);
    let Some(Object::Dictionary(ap)) = dict.get("AP") else {
        panic!("no /AP: {dict:?}");
    };
    assert!(matches!(ap.get("N"), Some(Object::Stream { .. })));
}

#[test]
fn test_3d_poster_must_be_an_image() {
    let annot = ThreeDAnnotation::u3d(Rect::new(0.0, 0.0, 50.0, 20.0), vec![1]);
    assert!(annot.with_poster(b"not an image".to_vec()).is_err());
}

use super::*;

#[test]
fn test_build_stream_writes_every_view() {
    let annot = ThreeDAnnotation::u3d(Rect::new(0.0, 0.0, 10.0, 10.0), vec![1, 2])
        .with_view(ThreeDView::front().with_name("F"))
        .add_view(ThreeDView::top().with_name("T"));
    let (dict, data) = annot.build_stream();
    assert_eq!(data, vec![1, 2]);
    let Some(Object::Array(va)) = dict.get("VA") else {
        panic!("no /VA: {dict:?}");
    };
    assert_eq!(va.len(), 2);
    let name = |v: &Object| v.as_dict().and_then(|d| d.get("XN")).cloned();
    assert_eq!(name(&va[0]), Some(Object::text_string("F")));
    assert_eq!(name(&va[1]), Some(Object::text_string("T")));
    assert_eq!(dict.get("DV"), Some(&Object::Integer(0)));
}

#[test]
fn test_threed_format() {
    assert_eq!(ThreeDFormat::U3D.subtype(), "U3D");
    assert_eq!(ThreeDFormat::PRC.subtype(), "PRC");
}

#[test]
fn test_threed_lighting() {
    assert_eq!(ThreeDLighting::White.pdf_name(), "White");
    assert_eq!(ThreeDLighting::CAD.pdf_name(), "CAD");
    assert_eq!(ThreeDLighting::Headlamp.pdf_name(), "Headlamp");
}

#[test]
fn test_threed_render_mode() {
    assert_eq!(ThreeDRenderMode::Solid.pdf_name(), "Solid");
    assert_eq!(ThreeDRenderMode::Wireframe.pdf_name(), "Wireframe");
    assert_eq!(ThreeDRenderMode::Illustration.pdf_name(), "Illustration");
}

#[test]
fn test_threed_projection() {
    assert_eq!(ThreeDProjection::Perspective.pdf_name(), "P");
    assert_eq!(ThreeDProjection::Orthographic.pdf_name(), "O");
}

#[test]
fn test_threed_activation() {
    assert_eq!(ThreeDActivation::PageVisible.pdf_name(), "PV");
    assert_eq!(ThreeDActivation::PageOpen.pdf_name(), "PO");
    assert_eq!(ThreeDActivation::Explicit.pdf_name(), "XA");
}

#[test]
fn test_threed_deactivation() {
    assert_eq!(ThreeDDeactivation::PageNotVisible.pdf_name(), "PI");
    assert_eq!(ThreeDDeactivation::PageClose.pdf_name(), "PC");
    assert_eq!(ThreeDDeactivation::Explicit.pdf_name(), "XD");
}

#[test]
fn test_threed_background() {
    let bg = ThreeDBackground::new(0.5, 0.5, 0.5);
    assert_eq!(bg.color, (0.5, 0.5, 0.5));

    let dict = bg.build();
    assert_eq!(dict.get("Type"), Some(&Object::Name("3DBG".to_string())));
}

#[test]
fn test_threed_camera_default() {
    let camera = ThreeDCamera::default();
    assert_eq!(camera.distance, 100.0);
    assert_eq!(camera.azimuth, 45.0);
    assert_eq!(camera.elevation, 30.0);
}

#[test]
fn test_threed_camera_builder() {
    let camera = ThreeDCamera::new()
        .with_distance(200.0)
        .with_azimuth(90.0)
        .with_elevation(45.0)
        .with_center(10.0, 20.0, 30.0);

    assert_eq!(camera.distance, 200.0);
    assert_eq!(camera.azimuth, 90.0);
    assert_eq!(camera.elevation, 45.0);
    assert_eq!(camera.center, (10.0, 20.0, 30.0));
}

#[test]
fn test_threed_camera_matrix() {
    let camera = ThreeDCamera::default();
    let matrix = camera.calculate_matrix();
    assert_eq!(matrix.len(), 12);
}

#[test]
fn test_threed_view_default() {
    let view = ThreeDView::default_view();
    assert_eq!(view.name, Some("Default".to_string()));
    assert!(matches!(view.projection, ThreeDProjection::Perspective));
    assert!(matches!(view.render_mode, ThreeDRenderMode::Solid));
}

#[test]
fn test_threed_view_presets() {
    let front = ThreeDView::front();
    assert_eq!(front.name, Some("Front".to_string()));
    assert_eq!(front.camera.azimuth, 0.0);

    let top = ThreeDView::top();
    assert_eq!(top.name, Some("Top".to_string()));
    assert_eq!(top.camera.elevation, 90.0);

    let right = ThreeDView::right();
    assert_eq!(right.name, Some("Right".to_string()));
    assert_eq!(right.camera.azimuth, 90.0);
}

#[test]
fn test_threed_view_builder() {
    let view = ThreeDView::new()
        .with_name("Custom View")
        .with_camera_distance(150.0)
        .with_render_mode(ThreeDRenderMode::Wireframe)
        .with_lighting(ThreeDLighting::CAD)
        .with_background(ThreeDBackground::gray(0.8));

    assert_eq!(view.name, Some("Custom View".to_string()));
    assert_eq!(view.camera.distance, 150.0);
    assert!(matches!(view.render_mode, ThreeDRenderMode::Wireframe));
    assert!(matches!(view.lighting, ThreeDLighting::CAD));
    assert!(view.background.is_some());
}

#[test]
fn test_threed_view_build() {
    let view = ThreeDView::default_view();
    let dict = view.build();

    assert_eq!(dict.get("Type"), Some(&Object::Name("3DView".to_string())));
    assert!(dict.contains_key("XN"));
    assert!(dict.contains_key("C2W"));
    assert!(dict.contains_key("P"));
    assert!(dict.contains_key("RM"));
    assert!(dict.contains_key("LS"));
}

/// Tables 304 and 305: a projection's /Subtype is `O` or `P`, a
/// perspective projection carries a positive /N, and the view's /C2W is
/// used only when /MS is /M.
#[test]
fn test_projection_and_view_follow_tables_304_and_305() {
    let mut view = ThreeDView::default_view();
    view.projection = ThreeDProjection::Perspective;
    let dict = view.build();
    assert_eq!(dict.get("MS"), Some(&Object::Name("M".to_string())));
    let Some(Object::Dictionary(p)) = dict.get("P") else {
        panic!("no projection: {dict:?}")
    };
    assert_eq!(p.get("Subtype"), Some(&Object::Name("P".to_string())));
    assert!(matches!(p.get("N"), Some(Object::Real(n)) if *n > 0.0), "{p:?}");
    assert!(p.contains_key("FOV"));

    view.projection = ThreeDProjection::Orthographic;
    let dict = view.build();
    let Some(Object::Dictionary(p)) = dict.get("P") else {
        panic!("no projection: {dict:?}")
    };
    assert_eq!(p.get("Subtype"), Some(&Object::Name("O".to_string())));
}

#[test]
fn test_threed_stream_u3d() {
    let data = vec![0u8; 1000];
    let stream = ThreeDStream::u3d(data.clone());

    assert_eq!(stream.data, data);
    assert!(matches!(stream.format, ThreeDFormat::U3D));
}

#[test]
fn test_threed_stream_prc() {
    let data = vec![0u8; 500];
    let stream = ThreeDStream::prc(data.clone());

    assert_eq!(stream.data, data);
    assert!(matches!(stream.format, ThreeDFormat::PRC));
}

#[test]
fn test_threed_stream_build() {
    let stream = ThreeDStream::u3d(vec![]);
    let dict = stream.build();

    assert_eq!(dict.get("Type"), Some(&Object::Name("3D".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("U3D".to_string())));
}

#[test]
fn test_threed_annotation_new() {
    let rect = Rect::new(72.0, 400.0, 400.0, 300.0);
    let annot = ThreeDAnnotation::u3d(rect, vec![0u8; 100]);

    assert_eq!(annot.rect.x, 72.0);
    assert_eq!(annot.rect.width, 400.0);
    assert!(annot.interactive);
    assert!(annot.toolbar);
}

#[test]
fn test_threed_annotation_builder() {
    let rect = Rect::new(72.0, 400.0, 400.0, 300.0);
    let annot = ThreeDAnnotation::u3d(rect, vec![])
        .with_title("3D Model")
        .with_camera_distance(200.0)
        .with_render_mode(ThreeDRenderMode::SolidWireframe)
        .with_lighting(ThreeDLighting::CAD)
        .with_background(ThreeDBackground::gray(0.9))
        .with_activation(ThreeDActivation::Explicit)
        .with_toolbar(true)
        .with_nav_panel(true);

    assert_eq!(annot.title, Some("3D Model".to_string()));
    assert_eq!(annot.default_view.camera.distance, 200.0);
    assert!(matches!(annot.default_view.render_mode, ThreeDRenderMode::SolidWireframe));
    assert!(matches!(annot.activation, ThreeDActivation::Explicit));
    assert!(annot.toolbar);
    assert!(annot.nav_panel);
}

#[test]
fn test_threed_annotation_add_views() {
    let rect = Rect::new(72.0, 400.0, 400.0, 300.0);
    let annot = ThreeDAnnotation::u3d(rect, vec![])
        .add_view(ThreeDView::front())
        .add_view(ThreeDView::top())
        .add_view(ThreeDView::right());

    assert_eq!(annot.views.len(), 3);
}

#[test]
fn test_threed_annotation_build() {
    let rect = Rect::new(72.0, 400.0, 400.0, 300.0);
    let annot = ThreeDAnnotation::u3d(rect, vec![1, 2, 3])
        .with_title("Test Model")
        .with_contents("A 3D model");

    let dict = annot.build(&[]);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("3D".to_string())));
    assert!(dict.contains_key("Rect"));
    assert!(dict.contains_key("T")); // Title
    assert!(dict.contains_key("3DA")); // Activation
    assert_eq!(dict.get("3DV"), Some(&Object::Integer(0))); // Default view, by index
}
