use super::*;

#[test]
fn test_profile_creation() {
    assert_eq!(ExtractionProfile::CONSERVATIVE.name, "Conservative (Default)");
    assert_eq!(ExtractionProfile::ACADEMIC.name, "Academic");
    assert_eq!(ExtractionProfile::POLICY.name, "Policy");
}

#[test]
fn test_profiles_by_document_type() {
    assert_eq!(
        ExtractionProfile::for_document_type(DocumentType::Academic),
        ExtractionProfile::ACADEMIC
    );
    assert_eq!(
        ExtractionProfile::for_document_type(DocumentType::Policy),
        ExtractionProfile::POLICY
    );
}

/// Email, citation and document-type detection are not implemented, so
/// a profile that switches one on promises a behaviour that never runs.
#[test]
#[allow(deprecated)] // reads the deprecated switches on purpose
fn test_no_built_in_profile_switches_on_an_unimplemented_detection() {
    for name in ExtractionProfile::all_profiles() {
        let p = ExtractionProfile::by_name(name).unwrap();
        assert!(
            !p.enable_email_detection
                && !p.enable_citation_detection
                && !p.enable_document_type_detection,
            "{name}"
        );
    }
}

#[test]
fn test_profile_by_name() {
    assert!(ExtractionProfile::by_name("Academic").is_some());
    assert!(ExtractionProfile::by_name("InvalidProfile").is_none());
}
