use super::*;

#[test]
fn test_sound_data_new() {
    let data = vec![0u8; 1000];
    let sound = SoundData::new(data.clone(), 44100);

    assert_eq!(sound.data, data);
    assert_eq!(sound.sample_rate, 44100);
    assert_eq!(sound.channels, 1);
    assert_eq!(sound.bits_per_sample, 8);
    assert!(matches!(sound.encoding, SoundEncoding::Raw));
}

#[test]
fn test_sound_data_stereo() {
    let data = vec![0u8; 2000];
    let sound = SoundData::stereo(data, 48000);

    assert_eq!(sound.sample_rate, 48000);
    assert_eq!(sound.channels, 2);
    assert_eq!(sound.bits_per_sample, 16);
    assert!(matches!(sound.encoding, SoundEncoding::Signed));
}

#[test]
fn test_sound_data_builder() {
    let sound = SoundData::new(vec![], 22050)
        .with_channels(2)
        .with_bits(16)
        .with_encoding(SoundEncoding::MuLaw);

    assert_eq!(sound.channels, 2);
    assert_eq!(sound.bits_per_sample, 16);
    assert!(matches!(sound.encoding, SoundEncoding::MuLaw));
}

#[test]
fn test_sound_data_build_dict() {
    let sound = SoundData::new(vec![], 44100)
        .with_channels(2)
        .with_bits(16)
        .with_encoding(SoundEncoding::Signed);

    let dict = sound.build_sound_dict();

    assert_eq!(dict.get("Type"), Some(&Object::Name("Sound".to_string())));
    assert_eq!(dict.get("R"), Some(&Object::Integer(44100)));
    assert_eq!(dict.get("C"), Some(&Object::Integer(2)));
    assert_eq!(dict.get("B"), Some(&Object::Integer(16)));
    assert_eq!(dict.get("E"), Some(&Object::Name("Signed".to_string())));
}

#[test]
fn test_sound_annotation_new() {
    let rect = Rect::new(72.0, 720.0, 24.0, 24.0);
    let data = vec![0u8; 500];
    let annot = SoundAnnotation::new(rect, data, 44100);

    assert_eq!(annot.rect.x, 72.0);
    assert_eq!(annot.sound.sample_rate, 44100);
    assert!(matches!(annot.icon, SoundIcon::Speaker));
}

#[test]
fn test_sound_annotation_builder() {
    let rect = Rect::new(100.0, 500.0, 32.0, 32.0);
    let annot = SoundAnnotation::new(rect, vec![], 22050)
        .with_channels(2)
        .with_bits(16)
        .with_encoding(SoundEncoding::Signed)
        .with_icon(SoundIcon::Mic)
        .with_contents("Audio recording")
        .with_author("User");

    assert_eq!(annot.sound.channels, 2);
    assert_eq!(annot.sound.bits_per_sample, 16);
    assert!(matches!(annot.icon, SoundIcon::Mic));
    assert_eq!(annot.contents, Some("Audio recording".to_string()));
    assert_eq!(annot.author, Some("User".to_string()));
}

#[test]
fn test_sound_annotation_build() {
    let rect = Rect::new(72.0, 720.0, 24.0, 24.0);
    let annot = SoundAnnotation::new(rect, vec![1, 2, 3], 44100)
        .with_contents("Click to play")
        .with_icon(SoundIcon::Speaker);

    let dict = annot.build(&[]);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Sound".to_string())));
    assert_eq!(dict.get("Name"), Some(&Object::Name("Speaker".to_string())));
    assert!(dict.contains_key("Rect"));
    assert!(dict.contains_key("Contents"));
}

#[test]
fn test_sound_encoding_names() {
    assert_eq!(SoundEncoding::Raw.pdf_name(), "Raw");
    assert_eq!(SoundEncoding::Signed.pdf_name(), "Signed");
    assert_eq!(SoundEncoding::MuLaw.pdf_name(), "muLaw");
    assert_eq!(SoundEncoding::ALaw.pdf_name(), "ALaw");
}

#[test]
fn test_sound_icon_names() {
    assert_eq!(SoundIcon::Speaker.pdf_name(), "Speaker");
    assert_eq!(SoundIcon::Mic.pdf_name(), "Mic");
}
