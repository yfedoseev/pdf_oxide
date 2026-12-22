use super::*;

#[test]
fn test_stamp_new() {
    let rect = Rect::new(100.0, 700.0, 150.0, 50.0);
    let stamp = StampAnnotation::new(rect, StampType::Approved);

    assert_eq!(stamp.rect, rect);
    assert_eq!(stamp.stamp_type, StampType::Approved);
}

#[test]
fn test_stamp_approved() {
    let rect = Rect::new(100.0, 700.0, 150.0, 50.0);
    let stamp = StampAnnotation::approved(rect);

    assert_eq!(stamp.stamp_type, StampType::Approved);
}

#[test]
fn test_stamp_draft() {
    let rect = Rect::new(100.0, 700.0, 150.0, 50.0);
    let stamp = StampAnnotation::draft(rect);

    assert_eq!(stamp.stamp_type, StampType::Draft);
}

#[test]
fn test_stamp_confidential() {
    let rect = Rect::new(100.0, 700.0, 150.0, 50.0);
    let stamp = StampAnnotation::confidential(rect);

    assert_eq!(stamp.stamp_type, StampType::Confidential);
}

#[test]
fn test_stamp_custom() {
    let rect = Rect::new(100.0, 700.0, 150.0, 50.0);
    let stamp = StampAnnotation::custom(rect, "ReviewPending");

    assert_eq!(stamp.stamp_type, StampType::Custom("ReviewPending".to_string()));
}

#[test]
fn test_stamp_type_pdf_names() {
    assert_eq!(StampType::Approved.pdf_name(), "Approved");
    assert_eq!(StampType::Draft.pdf_name(), "Draft");
    assert_eq!(StampType::Confidential.pdf_name(), "Confidential");
    assert_eq!(StampType::NotApproved.pdf_name(), "NotApproved");
    assert_eq!(StampType::TopSecret.pdf_name(), "TopSecret");
    assert_eq!(StampType::Custom("MyStamp".to_string()).pdf_name(), "MyStamp");
}

#[test]
fn test_stamp_fluent_builder() {
    let rect = Rect::new(100.0, 700.0, 150.0, 50.0);
    let stamp = StampAnnotation::approved(rect)
        .with_contents("Approved by manager")
        .with_author("John Doe")
        .with_subject("Approval Stamp")
        .with_opacity(0.9);

    assert_eq!(stamp.contents, Some("Approved by manager".to_string()));
    assert_eq!(stamp.author, Some("John Doe".to_string()));
    assert_eq!(stamp.subject, Some("Approval Stamp".to_string()));
    assert_eq!(stamp.opacity, Some(0.9));
}

#[test]
fn test_stamp_build() {
    let rect = Rect::new(100.0, 700.0, 150.0, 50.0);
    let stamp = StampAnnotation::approved(rect).with_contents("Approved");

    let dict = stamp.build(&[]);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Stamp".to_string())));
    assert_eq!(dict.get("Name"), Some(&Object::Name("Approved".to_string())));
    assert!(dict.contains_key("Rect"));
    assert!(dict.contains_key("Contents"));
}

#[test]
fn test_all_standard_stamps() {
    let rect = Rect::new(0.0, 0.0, 100.0, 50.0);

    // Test all standard stamp types can be created
    let stamps = vec![
        StampAnnotation::approved(rect),
        StampAnnotation::draft(rect),
        StampAnnotation::confidential(rect),
        StampAnnotation::final_stamp(rect),
        StampAnnotation::experimental(rect),
        StampAnnotation::not_approved(rect),
        StampAnnotation::as_is(rect),
        StampAnnotation::expired(rect),
        StampAnnotation::not_for_public_release(rect),
        StampAnnotation::for_public_release(rect),
        StampAnnotation::departmental(rect),
        StampAnnotation::for_comment(rect),
        StampAnnotation::top_secret(rect),
        StampAnnotation::sold(rect),
    ];

    assert_eq!(stamps.len(), 14);

    // Verify each builds correctly
    for stamp in stamps {
        let dict = stamp.build(&[]);
        assert!(dict.contains_key("Name"));
    }
}
