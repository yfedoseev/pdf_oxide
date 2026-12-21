use super::*;

/// Table 275: /TF has four values and defaults to TEMPNEVER, which a
/// clip with default permissions leaves unwritten.
#[test]
fn test_media_permissions_follow_table_275() {
    assert_eq!(MediaPermissions::new().temp_file_access, TempFileAccess::Never);
    assert_eq!(
        MediaPermissions::default().temp_file_access,
        MediaPermissions::new().temp_file_access
    );
    for (access, value) in [
        (TempFileAccess::Never, "TEMPNEVER"),
        (TempFileAccess::Extract, "TEMPEXTRACT"),
        (TempFileAccess::Access, "TEMPACCESS"),
        (TempFileAccess::Always, "TEMPALWAYS"),
    ] {
        let dict = MediaPermissions {
            temp_file_access: access,
        }
        .build();
        assert_eq!(dict.get("TF"), Some(&Object::String(value.as_bytes().to_vec())));
    }
    let clip = MediaClip::new("clip.mp4", vec![0u8; 4]).build(None);
    assert!(!clip.contains_key("P"), "default permissions are written: {clip:?}");
}

#[test]
fn test_media_clip_new() {
    let data = vec![0u8; 1000];
    let clip = MediaClip::new("video.mp4", data.clone());

    assert_eq!(clip.filename, "video.mp4");
    assert_eq!(clip.data, data);
    assert!(clip.content_type.is_none());
}

#[test]
#[allow(deprecated)]
fn test_media_clip_builder() {
    let clip = MediaClip::new("audio.mp3", vec![])
        .with_mime_type("audio/mpeg")
        .with_alt_text("Background music")
        .with_temporal_access(TemporalAccess::Sequential);

    assert_eq!(clip.content_type, Some("audio/mpeg".to_string()));
    assert_eq!(clip.alt_text, Some("Background music".to_string()));
    assert!(matches!(clip.temporal_access, TemporalAccess::Sequential));
}

#[test]
fn test_media_clip_build() {
    let clip = MediaClip::new("test.mp4", vec![1, 2, 3]).with_mime_type("video/mp4");

    let dict = clip.build(None);

    assert_eq!(dict.get("Type"), Some(&Object::Name("MediaClip".to_string())));
    assert_eq!(dict.get("S"), Some(&Object::Name("MCD".to_string())));
    assert!(dict.contains_key("N"));
    assert!(dict.contains_key("CT"));
}

#[test]
fn test_media_play_params_default() {
    let params = MediaPlayParams::default();

    assert_eq!(params.volume, 1.0);
    assert!(params.auto_play);
    assert_eq!(params.repeat_count, 1);
    assert!(params.show_controls);
}

#[test]
fn test_media_play_params_builder() {
    let params = MediaPlayParams::new()
        .with_volume(0.5)
        .with_auto_play(false)
        .with_repeat(3)
        .with_controls(false);

    assert_eq!(params.volume, 0.5);
    assert!(!params.auto_play);
    assert_eq!(params.repeat_count, 3);
    assert!(!params.show_controls);
}

/// ISO 32000-1 Tables 282 and 283: the window type, background colour
/// and opacity are media screen parameters, written in the rendition's
/// `/SP`, and Table 284 gives a floating window its own parameters
/// dictionary under `/F`. None of them belongs in the play parameters.
#[test]
fn test_screen_settings_are_written_as_screen_parameters() {
    let window = FloatingWindow::new(640, 360)
        .relative_to(WindowRelativeTo::Application)
        .at(WindowPosition::UpperRight)
        .when_offscreen(OffscreenBehavior::NonViable)
        .with_user_close(false)
        .with_resize(WindowResize::KeepAspectRatio)
        .with_title("Demo");
    let rendition = MediaRendition::new(MediaClip::new("clip.mp4", vec![0u8; 4]))
        .with_screen_params(
            MediaScreenParams::new()
                .with_floating_window(window)
                .with_background(255, 0, 0)
                .with_opacity(0.5),
        );

    let dict = rendition.build(None).unwrap();

    let Some(Object::Dictionary(play)) = dict.get("P") else {
        panic!("no /P: {dict:?}");
    };
    for key in ["BG", "F", "W", "B", "O"] {
        assert!(!play.contains_key(key), "/{key} in the play parameters: {play:?}");
    }
    let Some(Object::Dictionary(sp)) = dict.get("SP") else {
        panic!("no /SP: {dict:?}");
    };
    assert_eq!(sp.get("Type"), Some(&Object::Name("MediaScreenParams".to_string())));
    let Some(Object::Dictionary(be)) = sp.get("BE") else {
        panic!("no /SP /BE: {sp:?}");
    };
    assert_eq!(be.get("W"), Some(&Object::Integer(0)));
    assert_eq!(
        be.get("B"),
        Some(&Object::Array(vec![Object::Real(1.0), Object::Real(0.0), Object::Real(0.0)]))
    );
    assert_eq!(be.get("O"), Some(&Object::Real(0.5)));
    let Some(Object::Dictionary(fw)) = be.get("F") else {
        panic!("no floating window parameters: {be:?}");
    };
    assert!(!fw.contains_key("W"), "/W in the floating window parameters");
    assert_eq!(
        fw.get("D"),
        Some(&Object::Array(vec![Object::Integer(640), Object::Integer(360)]))
    );
    assert_eq!(fw.get("RT"), Some(&Object::Integer(1)));
    assert_eq!(fw.get("P"), Some(&Object::Integer(2)));
    assert_eq!(fw.get("O"), Some(&Object::Integer(2)));
    assert_eq!(fw.get("UC"), Some(&Object::Boolean(false)));
    assert_eq!(fw.get("R"), Some(&Object::Integer(1)));
    assert!(!fw.contains_key("T"), "the default title bar is written");
    assert_eq!(
        fw.get("TT"),
        Some(&Object::Array(vec![Object::String(Vec::new()), Object::text_string("Demo")]))
    );

    // Default screen parameters write no /SP.
    let plain = MediaRendition::new(MediaClip::new("clip.mp4", vec![0u8; 4]));
    assert!(!plain.build(None).unwrap().contains_key("SP"));
}

/// Table 283 requires `/F` when `/W` is 0: a floating window with no
/// size is refused rather than written incomplete.
#[test]
fn test_floating_window_without_parameters_is_refused() {
    let rendition = MediaRendition::new(MediaClip::new("clip.mp4", vec![0u8; 4]))
        .with_screen_params(MediaScreenParams::new().with_window_type(WindowType::Floating));
    assert!(rendition.build(None).is_err());
}

/// §13.2.6.2 and §13.2.6.3: a play duration (Table 281) and a clip
/// section's begin and end (Table 277) are media duration and media
/// offset dictionaries, whose times are timespan dictionaries.
#[test]
fn test_durations_and_clip_sections_use_offset_and_timespan_dictionaries() {
    let timespan = |seconds: f64| {
        let mut t = HashMap::new();
        t.insert("Type".to_string(), Object::Name("Timespan".to_string()));
        t.insert("S".to_string(), Object::Name("S".to_string()));
        t.insert("V".to_string(), Object::Real(seconds));
        Object::Dictionary(t)
    };

    let play = MediaPlayParams::new()
        .with_duration(MediaDuration::Seconds(12.5))
        .build()
        .unwrap();
    let Some(Object::Dictionary(be)) = play.get("BE") else {
        panic!("no /BE: {play:?}");
    };
    let Some(Object::Dictionary(duration)) = be.get("D") else {
        panic!("no duration: {be:?}");
    };
    assert_eq!(duration.get("S"), Some(&Object::Name("T".to_string())));
    assert_eq!(duration.get("T"), Some(&timespan(12.5)));
    let infinite = MediaDuration::Infinite.build().unwrap();
    assert_eq!(infinite.get("S"), Some(&Object::Name("F".to_string())));
    assert!(!infinite.contains_key("T"));

    let section = MediaClipSection::new(
        Some(MediaOffset::Time(10.0)),
        Some(MediaOffset::Marker("Chapter Two".to_string())),
    )
    .build(ObjectRef::new(7, 0))
    .unwrap();
    assert_eq!(section.get("S"), Some(&Object::Name("MCS".to_string())));
    assert_eq!(section.get("D"), Some(&Object::Reference(ObjectRef::new(7, 0))));
    let Some(Object::Dictionary(be)) = section.get("BE") else {
        panic!("no /BE: {section:?}");
    };
    let Some(Object::Dictionary(begin)) = be.get("B") else {
        panic!("no begin offset: {be:?}");
    };
    assert_eq!(begin.get("S"), Some(&Object::Name("T".to_string())));
    assert_eq!(begin.get("T"), Some(&timespan(10.0)));
    let Some(Object::Dictionary(end)) = be.get("E") else {
        panic!("no end offset: {be:?}");
    };
    assert_eq!(end.get("S"), Some(&Object::Name("M".to_string())));
    assert_eq!(end.get("M"), Some(&Object::text_string("Chapter Two")));
    let frame = MediaOffset::Frame(20).build().unwrap();
    assert_eq!(frame.get("F"), Some(&Object::Integer(20)));

    // Tables 281 and 286: a negative timespan is not allowed.
    assert!(MediaDuration::Seconds(-1.0).build().is_err());
    assert!(MediaOffset::Time(f64::NAN).build().is_err());
}

/// ISO 32000-1 Table 279: a media play parameters dictionary holds
/// only `/Type`, `/PL`, `/MH` and `/BE` at its top level. Volume, auto
/// play and repeat count are entries of the MH/BE dictionaries
/// (Table 280); written at the top level, a conforming reader ignores
/// them.
#[test]
fn test_play_settings_are_written_inside_the_best_effort_dictionary() {
    let params = MediaPlayParams::new()
        .with_volume(0.7)
        .with_auto_play(false)
        .with_repeat(0); // infinite

    let dict = params.build().unwrap();

    for key in ["V", "A", "RC"] {
        assert!(!dict.contains_key(key), "/{key} at the top level");
    }
    let Some(Object::Dictionary(be)) = dict.get("BE") else {
        panic!("no /BE dictionary: {dict:?}");
    };
    assert_eq!(be.get("V"), Some(&Object::Integer(70)));
    assert_eq!(be.get("A"), Some(&Object::Boolean(false)));
    assert_eq!(be.get("RC"), Some(&Object::Real(0.0)));
}

#[test]
fn test_media_rendition_new() {
    let clip = MediaClip::new("video.mp4", vec![]);
    let rendition = MediaRendition::new(clip);

    assert!(rendition.name.is_none());
    assert_eq!(rendition.play_params.volume, 1.0);
}

#[test]
fn test_media_rendition_builder() {
    let clip = MediaClip::new("video.mp4", vec![]);
    let rendition = MediaRendition::new(clip)
        .with_name("Demo Video")
        .with_volume(0.8)
        .with_repeat(2);

    assert_eq!(rendition.name, Some("Demo Video".to_string()));
    assert_eq!(rendition.play_params.volume, 0.8);
    assert_eq!(rendition.play_params.repeat_count, 2);
}

#[test]
fn test_media_rendition_build() {
    let clip = MediaClip::new("test.mp4", vec![]);
    let rendition = MediaRendition::new(clip).with_name("Test");

    let dict = rendition.build(None).unwrap();

    assert_eq!(dict.get("Type"), Some(&Object::Name("Rendition".to_string())));
    assert_eq!(dict.get("S"), Some(&Object::Name("MR".to_string())));
    assert!(dict.contains_key("N"));
}

#[test]
fn test_screen_annotation_new() {
    let rect = Rect::new(72.0, 400.0, 320.0, 240.0);
    let clip = MediaClip::new("video.mp4", vec![]);
    let rendition = MediaRendition::new(clip);
    let screen = ScreenAnnotation::new(rect, rendition);

    assert_eq!(screen.rect.x, 72.0);
    assert_eq!(screen.rect.width, 320.0);
    assert!(screen.title.is_none());
}

#[test]
fn test_screen_annotation_video() {
    let rect = Rect::new(100.0, 300.0, 640.0, 480.0);
    let screen = ScreenAnnotation::video(rect, "demo.mp4", vec![0u8; 100]);

    assert_eq!(screen.rendition.clip.filename, "demo.mp4");
    assert_eq!(screen.rendition.clip.content_type, Some("video/mp4".to_string()));
}

#[test]
fn test_screen_annotation_audio() {
    let rect = Rect::new(100.0, 700.0, 200.0, 50.0);
    let screen = ScreenAnnotation::audio(rect, "music.mp3", vec![]);

    assert_eq!(screen.rendition.clip.content_type, Some("audio/mpeg".to_string()));
}

#[test]
fn test_screen_annotation_builder() {
    let rect = Rect::new(72.0, 400.0, 320.0, 240.0);
    let screen = ScreenAnnotation::video(rect, "video.mp4", vec![])
        .with_title("Video Player")
        .with_rendition_name("Main Video")
        .with_volume(0.5)
        .with_repeat(0)
        .with_auto_play(false)
        .with_controls(true)
        .with_contents("Demo video content");

    assert_eq!(screen.title, Some("Video Player".to_string()));
    assert_eq!(screen.rendition.name, Some("Main Video".to_string()));
    assert_eq!(screen.rendition.play_params.volume, 0.5);
    assert_eq!(screen.rendition.play_params.repeat_count, 0);
    assert!(!screen.rendition.play_params.auto_play);
    assert!(screen.rendition.play_params.show_controls);
    assert_eq!(screen.contents, Some("Demo video content".to_string()));
}

#[test]
fn test_screen_annotation_build() {
    let rect = Rect::new(72.0, 400.0, 320.0, 240.0);
    let screen = ScreenAnnotation::video(rect, "test.mp4", vec![]).with_title("Test Video");

    let dict = screen.build(&[]);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Screen".to_string())));
    assert!(dict.contains_key("Rect"));
    assert!(dict.contains_key("T")); // Title
    assert!(dict.contains_key("A")); // Action
    assert!(dict.contains_key("MK")); // Appearance
}

#[test]
fn test_window_type_values() {
    assert_eq!(WindowType::Floating.pdf_value(), 0);
    assert_eq!(WindowType::FullScreen.pdf_value(), 1);
    assert_eq!(WindowType::Hidden.pdf_value(), 2);
    assert_eq!(WindowType::Annotation.pdf_value(), 3);
}

#[test]
fn test_rendition_operation_values() {
    assert_eq!(RenditionOperation::Play.pdf_value(), 0);
    assert_eq!(RenditionOperation::Stop.pdf_value(), 1);
    assert_eq!(RenditionOperation::Pause.pdf_value(), 2);
    assert_eq!(RenditionOperation::Resume.pdf_value(), 3);
    assert_eq!(RenditionOperation::PlayAssociate.pdf_value(), 4);
}

#[test]
fn test_temporal_access_names() {
    assert_eq!(TemporalAccess::Random.pdf_name(), "Random");
    assert_eq!(TemporalAccess::Sequential.pdf_name(), "Sequential");
}
