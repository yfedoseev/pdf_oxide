use super::*;

fn image(width: i64, height: i64, mask: Option<Object>) -> Object {
    let mut dict = std::collections::HashMap::from([
        ("Width".to_string(), Object::Integer(width)),
        ("Height".to_string(), Object::Integer(height)),
    ]);
    dict.extend(mask.map(|mask| ("SMask".to_string(), mask)));
    Object::Stream {
        dict,
        data: Vec::new().into(),
    }
}

fn no_objects() -> PdfDocument {
    let body = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
                 2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n\
                 trailer\n<< /Root 1 0 R /Size 3 >>\n%%EOF\n";
    PdfDocument::from_bytes(body.to_vec()).expect("opens")
}

/// The first reading of each image is free; the others, and every one of an inline
/// image, are counted until the page's limit, which is reported once.
#[test]
fn test_images_are_read_again_up_to_a_limit() {
    let doc = no_objects();
    crate::extractors::warnings::drain_global_warnings();
    let mut reads = ImageReads::default();
    let (large, other) = (Some(ObjectRef::new(7, 0)), Some(ObjectRef::new(8, 0)));
    // A quarter of the limit.
    let quarter = image(1 << 14, 1 << 14, None);
    assert!(!reads.has_seen(large));
    let taken: Vec<bool> = (0..5).map(|_| reads.take(&quarter, large, &doc)).collect();
    assert_eq!(taken, [true, true, true, true, false]);
    assert!(reads.has_seen(large));
    assert!(reads.take(&quarter, other, &doc));
    assert!(!reads.take(&image(1, 1, None), None, &doc));
    let warnings = crate::extractors::warnings::drain_global_warnings();
    let messages: Vec<String> = warnings.into_iter().map(|w| w.message).collect();
    let expected = "the page draws its images again more often than a page's budget allows; \
                    not all of them are drawn";
    assert_eq!(messages, [expected]);
}

/// Sizes that are none, or larger than any, are counted as something and do not overflow.
#[test]
fn test_the_samples_of_an_image_of_any_size_are_counted() {
    let samples = [(0, 5), (-3, -3), (6, 7), (i64::MAX, i64::MAX)].map(|(w, h)| {
        let image = image(w, h, None);
        samples_of(&image)
    });
    assert_eq!(samples, [1, 1, 42, u64::MAX >> 2]);
    assert_eq!(samples_of(&Object::Null), 1);
}

/// An image is found again for the draw that reads the same, wherever it is placed, and
/// for no other; the oldest goes when there are many.
#[test]
fn test_a_prepared_image_is_found_by_what_it_was_made_from() {
    let spaces = ColorSpaces::default();
    let intent = crate::color::RenderingIntent::default();
    let from = |object: u32, side: f32, place: f32, mask: Option<&Object>| {
        PreparedFrom::of(
            Some(ObjectRef::new(object, 0)),
            Transform::from_row(side, 0.0, 0.0, side, place, 0.0),
            (100, 100),
            intent,
            &spaces,
            [mask, None],
        )
        .expect("is kept")
    };
    let prepared = |side: u32| {
        Arc::new(PreparedImage {
            pixels: Pixmap::new(side, side).expect("a pixmap"),
            is_to_size: true,
        })
    };
    let mask = Object::Reference(ObjectRef::new(99, 0));
    let mut images = PreparedImages::default();
    let first = prepared(3);
    assert_eq!(images.keep(from(1, 3.0, 0.0, None), &first), 36);
    let found = images.find(&from(1, 3.0, 50.0, None)).expect("is found");
    assert!(Arc::ptr_eq(&found, &first));
    for other in [
        from(2, 3.0, 0.0, None),
        from(1, 4.0, 0.0, None),
        from(1, 3.0, 0.0, Some(&mask)),
    ] {
        assert!(images.find(&other).is_none());
    }
    let added: isize = (2..=MAX_PREPARED_IMAGES as u32 + 1)
        .map(|object| images.keep(from(object, 1.0, 0.0, None), &prepared(1)))
        .sum();
    assert_eq!(added, 4 * MAX_PREPARED_IMAGES as isize - 36);
    assert!(images.find(&from(1, 3.0, 0.0, None)).is_none());
    let long = Object::Array(vec![Object::Integer(0); MAX_KEPT_MASK_ENTRIES + 1]);
    let in_place = image(1, 1, None);
    for mask in [&long, &in_place] {
        let place = Transform::identity();
        let object = Some(ObjectRef::new(1, 0));
        let masks = [None, Some(mask)];
        assert!(PreparedFrom::of(object, place, (1, 1), intent, &spaces, masks).is_none());
    }
}
