#[test]
fn test_built_richmedia_annotation_has_an_empty_bordered_appearance() {
    let annot = RichMediaAnnotation::video(Rect::new(0.0, 0.0, 50.0, 20.0), "a.mp4", vec![1]);
    let dict = annot.build(&[]);
    let Some(Object::Dictionary(ap)) = dict.get("AP") else {
        panic!("no /AP: {dict:?}");
    };
    assert!(matches!(ap.get("N"), Some(Object::Stream { .. })));
}

use super::*;

#[test]
fn test_richmedia_activation() {
    assert_eq!(RichMediaActivation::Explicit.pdf_name(), "XA");
    assert_eq!(RichMediaActivation::PageVisible.pdf_name(), "PV");
    assert_eq!(RichMediaActivation::PageOpen.pdf_name(), "PO");
}

#[test]
fn test_richmedia_deactivation() {
    assert_eq!(RichMediaDeactivation::Explicit.pdf_name(), "XD");
    assert_eq!(RichMediaDeactivation::PageNotVisible.pdf_name(), "PI");
    assert_eq!(RichMediaDeactivation::PageClose.pdf_name(), "PC");
}

#[test]
fn test_richmedia_window() {
    assert_eq!(RichMediaWindow::Embedded.pdf_name(), "Embedded");
    assert_eq!(RichMediaWindow::Floating.pdf_name(), "Windowed");
    assert_eq!(RichMediaWindow::FullScreen.pdf_name(), "Fullscreen");
}

#[test]
fn test_richmedia_asset_new() {
    let asset = RichMediaAsset::new("test.mp4", vec![1, 2, 3]);
    assert_eq!(asset.name, "test.mp4");
    assert_eq!(asset.data, vec![1, 2, 3]);
    assert!(asset.mime_type.is_none());
}

#[test]
fn test_richmedia_asset_video() {
    let asset = RichMediaAsset::video("demo.mp4", vec![]);
    assert_eq!(asset.name, "demo.mp4");
    assert_eq!(asset.mime_type, Some("video/mp4".to_string()));
}

#[test]
fn test_richmedia_asset_swf() {
    let asset = RichMediaAsset::swf("player.swf", vec![]);
    assert_eq!(asset.name, "player.swf");
    assert_eq!(asset.mime_type, Some("application/x-shockwave-flash".to_string()));
}

#[test]
fn test_richmedia_content_new() {
    let content = RichMediaContent::new();
    assert!(content.assets.is_empty());
    assert!(content.configuration_name.is_none());
}

#[test]
fn test_richmedia_content_builder() {
    let content = RichMediaContent::new()
        .add_asset(RichMediaAsset::video("video1.mp4", vec![]))
        .add_asset(RichMediaAsset::video("video2.mp4", vec![]))
        .with_configuration("VideoPlayer");

    assert_eq!(content.assets.len(), 2);
    assert_eq!(content.configuration_name, Some("VideoPlayer".to_string()));
}

#[test]
fn test_richmedia_content_build() {
    let content = RichMediaContent::new()
        .add_asset(RichMediaAsset::video("test.mp4", vec![]))
        .with_configuration("Player");

    let dict = content.build();

    assert_eq!(dict.get("Type"), Some(&Object::Name("RichMediaContent".to_string())));
    assert!(dict.contains_key("Assets"));
    assert!(dict.contains_key("Configurations"));
}

#[test]
fn test_richmedia_settings_default() {
    let settings = RichMediaSettings::default();

    assert!(matches!(settings.activation, RichMediaActivation::Explicit));
    assert!(matches!(settings.deactivation, RichMediaDeactivation::PageNotVisible));
    assert!(matches!(settings.window, RichMediaWindow::Embedded));
    assert!(settings.toolbar);
    assert!(!settings.transparent);
}

#[test]
fn test_richmedia_settings_builder() {
    let settings = RichMediaSettings::new()
        .with_activation(RichMediaActivation::PageVisible)
        .with_deactivation(RichMediaDeactivation::PageClose)
        .with_window(RichMediaWindow::Floating)
        .with_toolbar(false)
        .with_transparent(true);

    assert!(matches!(settings.activation, RichMediaActivation::PageVisible));
    assert!(matches!(settings.deactivation, RichMediaDeactivation::PageClose));
    assert!(matches!(settings.window, RichMediaWindow::Floating));
    assert!(!settings.toolbar);
    assert!(settings.transparent);
}

#[test]
fn test_richmedia_settings_build() {
    let settings = RichMediaSettings::new();
    let dict = settings.build();

    assert_eq!(dict.get("Type"), Some(&Object::Name("RichMediaSettings".to_string())));
    assert!(dict.contains_key("Activation"));
    assert!(dict.contains_key("Deactivation"));
}

#[test]
fn test_richmedia_annotation_new() {
    let rect = Rect::new(72.0, 400.0, 320.0, 240.0);
    let content = RichMediaContent::new();
    let annot = RichMediaAnnotation::new(rect, content);

    assert_eq!(annot.rect.x, 72.0);
    assert!(annot.content.assets.is_empty());
}

#[test]
fn test_richmedia_annotation_video() {
    let rect = Rect::new(100.0, 300.0, 400.0, 300.0);
    let annot = RichMediaAnnotation::video(rect, "demo.mp4", vec![0u8; 100]);

    assert_eq!(annot.content.assets.len(), 1);
    assert_eq!(annot.content.assets[0].name, "demo.mp4");
}

#[test]
fn test_richmedia_annotation_builder() {
    let rect = Rect::new(72.0, 400.0, 320.0, 240.0);
    let annot = RichMediaAnnotation::video(rect, "video.mp4", vec![])
        .with_title("Video Player")
        .with_activation(RichMediaActivation::PageVisible)
        .with_window(RichMediaWindow::Embedded)
        .with_toolbar(true)
        .with_contents("A demonstration video");

    assert_eq!(annot.title, Some("Video Player".to_string()));
    assert!(matches!(annot.settings.activation, RichMediaActivation::PageVisible));
    assert!(matches!(annot.settings.window, RichMediaWindow::Embedded));
    assert!(annot.settings.toolbar);
    assert_eq!(annot.contents, Some("A demonstration video".to_string()));
}

#[test]
fn test_richmedia_annotation_add_asset() {
    let rect = Rect::new(72.0, 400.0, 320.0, 240.0);
    let annot = RichMediaAnnotation::new(rect, RichMediaContent::new())
        .add_asset(RichMediaAsset::video("video1.mp4", vec![]))
        .add_asset(RichMediaAsset::video("video2.mp4", vec![]));

    assert_eq!(annot.content.assets.len(), 2);
}

#[test]
fn test_richmedia_annotation_build() {
    let rect = Rect::new(72.0, 400.0, 320.0, 240.0);
    let annot =
        RichMediaAnnotation::video(rect, "test.mp4", vec![1, 2, 3]).with_title("Test Video");

    let dict = annot.build(&[]);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("RichMedia".to_string())));
    assert!(dict.contains_key("Rect"));
    assert!(dict.contains_key("T")); // Title
    assert!(dict.contains_key("RichMediaContent"));
    assert!(dict.contains_key("RichMediaSettings"));
}
