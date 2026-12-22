use super::*;

#[test]
fn test_running_artifact_modes_read_back_from_their_names() {
    for mode in [
        RunningArtifacts::Off,
        RunningArtifacts::Lazy,
        RunningArtifacts::Document,
    ] {
        assert_eq!(mode.as_str().parse::<RunningArtifacts>().expect("mode"), mode);
        assert_eq!(mode.to_string(), mode.as_str());
    }
    assert!("Document".parse::<RunningArtifacts>().is_err());
    assert!("".parse::<RunningArtifacts>().is_err());
}

#[test]
fn test_clipped_text_policies_read_back_from_their_names_and_omit_by_default() {
    for mode in [ClippedText::Omit, ClippedText::Keep] {
        assert_eq!(mode.as_str().parse::<ClippedText>().expect("mode"), mode);
    }
    assert!("Keep".parse::<ClippedText>().is_err());
    assert_eq!(PageReadOptions::default().clipped_text, ClippedText::Omit);
}

#[test]
fn test_the_default_options_look_for_running_artifacts_document_wide() {
    assert_eq!(PageReadOptions::default().running_artifacts, RunningArtifacts::Document);
}
