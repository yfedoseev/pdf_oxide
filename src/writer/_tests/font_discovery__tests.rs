use super::*;

/// On any reasonable host the generic `sans-serif` family must
/// resolve to *some* font. CI hosts typically have at minimum
/// DejaVu / Liberation / Noto.
#[test]
fn resolves_generic_sans_serif() {
    let db = SystemFontDb::new();
    let resolved = db.resolve(&["sans-serif"], 400, FontStyle::Normal);
    // Some minimal CI hosts might not ship sans-serif; tolerate
    // NoMatch but only when fontdb literally found nothing.
    match resolved {
        Ok(r) => {
            assert!(!r.bytes.is_empty(), "resolved font had empty bytes");
            assert!(r.path.exists(), "resolved path must exist");
        },
        Err(FontResolveError::NoMatch { .. }) => {
            eprintln!("no system sans-serif on this host; skipping (CI sandbox?)");
        },
        Err(other) => panic!("unexpected resolve error: {other:?}"),
    }
}

#[test]
fn resolves_specific_family_with_fallback() {
    // Try a wildly improbable family first, then sans-serif.
    let db = SystemFontDb::new();
    let resolved =
        db.resolve(&["NonExistentFontFromTheVoid", "sans-serif"], 400, FontStyle::Normal);
    if let Ok(r) = resolved {
        assert!(!r.bytes.is_empty());
        assert_ne!(r.matched_family, "NonExistentFontFromTheVoid");
    }
    // NoMatch is also acceptable on a host without sans-serif.
}

#[test]
fn empty_family_list_errors() {
    let db = SystemFontDb::new();
    let err = db
        .resolve(&[], 400, FontStyle::Normal)
        .expect_err("empty family list must not match");
    assert!(matches!(err, FontResolveError::NoMatch { .. }));
}
