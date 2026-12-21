use super::*;

#[test]
fn test_movie_data_new() {
    let data = vec![0u8; 1000];
    let movie = MovieData::new("video.mov", data.clone());

    assert_eq!(movie.filename, "video.mov");
    assert_eq!(movie.data, data);
    assert!(movie.width.is_none());
    assert!(movie.height.is_none());
    assert_eq!(movie.rotation, 0);
}

#[test]
fn test_movie_data_builder() {
    let movie = MovieData::new("test.mp4", vec![])
        .with_aspect(1920, 1080)
        .with_rotation(90);

    assert_eq!(movie.width, Some(1920));
    assert_eq!(movie.height, Some(1080));
    assert_eq!(movie.rotation, 90);
}

#[test]
fn test_movie_activation_default() {
    let activation = MovieActivation::default();

    assert_eq!(activation.rate, 1.0);
    assert_eq!(activation.volume, 1.0);
    assert!(!activation.show_controls);
    assert!(matches!(activation.mode, MoviePlayMode::Once));
    assert!(!activation.synchronous);
}

/// Table 296: a movie time beyond the integer limit is an 8-byte string,
/// and one in another time scale an array `[time scale]`. Only the
/// integer form could be written.
#[test]
fn test_movie_times_take_all_three_forms() {
    let big = 5_000_000_000_i64;
    let dict = MovieActivation::new()
        .with_start(big)
        .with_duration(MovieTime::Scaled {
            time: 90,
            scale: 30,
        })
        .build();
    assert_eq!(dict.get("Start"), Some(&Object::String(big.to_be_bytes().to_vec())));
    assert_eq!(
        dict.get("Duration"),
        Some(&Object::Array(vec![Object::Integer(90), Object::Integer(30)]))
    );
    let small = MovieActivation::new().with_start(600).build();
    assert_eq!(small.get("Start"), Some(&Object::Integer(600)));
}

#[test]
fn test_movie_activation_builder() {
    let activation = MovieActivation::new()
        .with_start(100)
        .with_duration(5000)
        .with_rate(1.5)
        .with_volume(0.7)
        .with_controls(false)
        .with_mode(MoviePlayMode::Repeat);

    assert_eq!(activation.start, Some(MovieTime::Units(100)));
    assert_eq!(activation.duration, Some(MovieTime::Units(5000)));
    assert_eq!(activation.rate, 1.5);
    assert_eq!(activation.volume, 0.7);
    assert!(!activation.show_controls);
    assert!(matches!(activation.mode, MoviePlayMode::Repeat));
}

#[test]
fn test_movie_activation_build() {
    let activation = MovieActivation::new()
        .with_rate(2.0)
        .with_mode(MoviePlayMode::Palindrome);

    let dict = activation.build();

    assert!(dict.contains_key("Rate"));
    assert_eq!(dict.get("Mode"), Some(&Object::Name("Palindrome".to_string())));
}

/// Table 296: /Volume spans -1.0 to 1.0 (negative mutes), /ShowControls
/// defaults to false, and /FWScale is two positive integers
/// `[numerator denominator]`.
#[test]
fn test_activation_fields_follow_table_296() {
    let defaults = MovieActivation::default().build();
    assert!(!defaults.contains_key("ShowControls"), "false is the default: {defaults:?}");

    let shown = MovieActivation::new().with_controls(true).build();
    assert_eq!(shown.get("ShowControls"), Some(&Object::Boolean(true)));

    let muted = MovieActivation::new().with_volume(-0.5).build();
    assert_eq!(muted.get("Volume"), Some(&Object::Real(-0.5)));
    let floor = MovieActivation::new().with_volume(-3.0).build();
    assert_eq!(floor.get("Volume"), Some(&Object::Real(-1.0)));

    let three = std::num::NonZeroU32::new(3).unwrap();
    let two = std::num::NonZeroU32::new(2).unwrap();
    let zoomed = MovieActivation::new().with_fws_scale(three, two).build();
    assert_eq!(
        zoomed.get("FWScale"),
        Some(&Object::Array(vec![Object::Integer(3), Object::Integer(2)]))
    );
}

#[test]
fn test_movie_annotation_new() {
    let rect = Rect::new(72.0, 500.0, 320.0, 240.0);
    let annot = MovieAnnotation::new(rect, "video.mov", vec![0u8; 100]);

    assert_eq!(annot.rect.x, 72.0);
    assert_eq!(annot.rect.width, 320.0);
    assert_eq!(annot.movie.filename, "video.mov");
    assert!(annot.border);
}

#[test]
fn test_movie_annotation_builder() {
    let rect = Rect::new(100.0, 400.0, 640.0, 480.0);
    let annot = MovieAnnotation::new(rect, "demo.avi", vec![])
        .with_title("Demo Video")
        .with_aspect(640, 480)
        .with_volume(0.5)
        .with_mode(MoviePlayMode::Repeat)
        .with_border(false)
        .with_contents("A demonstration video");

    assert_eq!(annot.title, Some("Demo Video".to_string()));
    assert_eq!(annot.movie.width, Some(640));
    assert_eq!(annot.movie.height, Some(480));
    assert_eq!(annot.activation.volume, 0.5);
    assert!(matches!(annot.activation.mode, MoviePlayMode::Repeat));
    assert!(!annot.border);
    assert_eq!(annot.contents, Some("A demonstration video".to_string()));
}

#[test]
fn test_movie_annotation_build() {
    let rect = Rect::new(72.0, 500.0, 320.0, 240.0);
    let annot = MovieAnnotation::new(rect, "video.mov", vec![])
        .with_title("Test Movie")
        .with_border(false);

    let dict = annot.build(&[]);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Movie".to_string())));
    assert!(dict.contains_key("Rect"));
    assert!(dict.contains_key("T")); // Title
    assert!(dict.contains_key("Border")); // Border disabled
}

#[test]
fn test_play_mode_names() {
    assert_eq!(MoviePlayMode::Once.pdf_name(), "Once");
    assert_eq!(MoviePlayMode::Open.pdf_name(), "Open");
    assert_eq!(MoviePlayMode::Repeat.pdf_name(), "Repeat");
    assert_eq!(MoviePlayMode::Palindrome.pdf_name(), "Palindrome");
}
