//! A signing call that returns `Ok` has done what the options asked. Options
//! the signer cannot honour (a visible appearance, an embedded timestamp) make
//! the call fail instead of yielding an invisible, untimestamped signature.

#![cfg(feature = "signatures")]

mod common;

use common::one_page;
use pdf_oxide::error::Error;
use pdf_oxide::geometry::Rect;
use pdf_oxide::signatures::{
    sign_pdf_bytes, sign_pdf_bytes_pades, PadesLevel, PdfSigner, RevocationMaterial, SignOptions,
    SignatureAppearance, SigningCredentials,
};

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

fn page() -> Vec<u8> {
    one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET")
}

fn visible() -> SignatureAppearance {
    SignatureAppearance {
        page: 0,
        rect: Rect::new(50.0, 50.0, 200.0, 60.0),
        show_name: true,
        show_date: true,
        show_reason: false,
        show_location: false,
        background_image: None,
        font_size: 10.0,
    }
}

#[test]
fn test_signing_with_an_embedded_timestamp_request_is_refused() {
    let opts = SignOptions::default().with_timestamp("http://tsa.invalid");
    let result = sign_pdf_bytes(&page(), &credentials(), opts);
    assert!(matches!(result, Err(Error::Unsupported(_))), "{result:?}");
}

#[test]
fn test_signing_with_a_timestamp_url_alone_is_refused() {
    let opts = SignOptions {
        timestamp_url: Some("http://tsa.invalid".into()),
        ..Default::default()
    };
    let result = sign_pdf_bytes(&page(), &credentials(), opts);
    assert!(matches!(result, Err(Error::Unsupported(_))), "{result:?}");
}

#[test]
fn test_signing_with_a_visible_appearance_request_is_refused() {
    let opts = SignOptions::default().with_appearance(visible());
    let result = sign_pdf_bytes(&page(), &credentials(), opts);
    assert!(matches!(result, Err(Error::Unsupported(_))), "{result:?}");
}

#[test]
fn test_the_pdf_signer_refuses_options_it_would_drop() {
    let signer =
        PdfSigner::new(credentials(), SignOptions::default().with_timestamp("http://tsa.invalid"));
    assert!(matches!(signer.sign(b"content"), Err(Error::Unsupported(_))));
    let signer = PdfSigner::new(credentials(), SignOptions::default().with_appearance(visible()));
    assert!(matches!(signer.sign(b"content"), Err(Error::Unsupported(_))));
}

#[test]
fn test_the_pades_entry_point_refuses_options_it_would_drop() {
    let opts = SignOptions::default().with_appearance(visible());
    let result = sign_pdf_bytes_pades(
        &page(),
        &credentials(),
        opts,
        PadesLevel::BB,
        None,
        &RevocationMaterial::default(),
    );
    assert!(matches!(result, Err(Error::Unsupported(_))), "{result:?}");
}

/// Guard: a timestamped level without a timestamper is an error, not a panic.
#[test]
fn test_a_timestamped_pades_level_without_a_timestamper_is_an_error() {
    for level in [PadesLevel::BT, PadesLevel::BLt, PadesLevel::BLta] {
        let result = sign_pdf_bytes_pades(
            &page(),
            &credentials(),
            SignOptions::default(),
            level,
            None,
            &RevocationMaterial::default(),
        );
        assert!(matches!(result, Err(Error::Unsupported(_))), "{level:?}: {result:?}");
    }
}

/// Guard: default options still sign.
#[test]
fn test_default_options_still_sign() {
    let signed = sign_pdf_bytes(&page(), &credentials(), SignOptions::default()).expect("sign");
    assert!(signed.len() > page().len());
}
