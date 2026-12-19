//! A value a known CSS property cannot take is dropped and reported, as a
//! dropped declaration or selector already is.

use pdf_oxide::api::Pdf;
use pdf_oxide::extractors::warnings::drain_global_warnings;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

#[test]
fn test_an_invalid_value_of_a_known_property_is_reported() {
    let _ = drain_global_warnings();
    Pdf::from_html_css_with_fonts(
        "<p>Text</p>",
        "p { color: notacolour; width: 12 bananas; }",
        vec![("DejaVu Sans".to_string(), DEJAVU.to_vec())],
    )
    .expect("convert");
    let messages: Vec<String> = drain_global_warnings()
        .into_iter()
        .map(|w| w.message)
        .collect();
    for property in ["color", "width"] {
        assert!(
            messages
                .iter()
                .any(|m| m.contains("invalid value") && m.contains(property)),
            "{property}: {messages:?}"
        );
    }
}
