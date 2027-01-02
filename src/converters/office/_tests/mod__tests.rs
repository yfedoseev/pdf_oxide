/// A nested scope restores the outer fonts, and a panic in a scope
/// leaves no fonts installed for the next conversion.
#[test]
fn test_font_scopes_restore_what_was_there() {
    let installed = || REGISTERED_FONTS.with(|c| c.borrow().clone());
    let outer: std::collections::HashSet<String> = ["Outer".to_string()].into();
    let inner: std::collections::HashSet<String> = ["Inner".to_string()].into();
    with_registered_fonts_full(outer.clone(), None, None, || {
        with_registered_fonts_full(inner.clone(), None, None, || {
            assert_eq!(installed(), Some(inner.clone()));
        });
        assert_eq!(installed(), Some(outer.clone()));
    });
    assert_eq!(installed(), None);
    let caught = std::panic::catch_unwind(|| {
        with_registered_fonts_full(inner.clone(), Some("Uni".into()), None, || {
            panic!("a conversion panics")
        })
    });
    assert!(caught.is_err());
    assert_eq!(installed(), None);
    assert_eq!(UNICODE_FALLBACK_FONT.with(|c| c.borrow().clone()), None);
}

use super::*;

#[test]
fn test_margins_default() {
    let m = Margins::default();
    assert_eq!(m.top, 72.0);
    assert_eq!(m.bottom, 72.0);
    assert_eq!(m.left, 72.0);
    assert_eq!(m.right, 72.0);
}

#[test]
fn test_margins_uniform() {
    let m = Margins::uniform(36.0);
    assert_eq!(m.top, 36.0);
    assert_eq!(m.bottom, 36.0);
}

#[test]
fn test_config_default() {
    let c = OfficeConfig::default();
    assert_eq!(c.default_font, "Helvetica");
    assert_eq!(c.default_font_size, 11.0);
}

#[test]
fn test_converter_new() {
    let c = OfficeConverter::new();
    assert_eq!(c.config().default_font, "Helvetica");
}

#[test]
fn test_ir_to_pdf_empty() {
    let ir = DocumentIR::default();
    let config = OfficeConfig::default();
    let bytes = ir_to_pdf_bytes(&ir, &config, &[], usize::MAX).expect("ir_to_pdf_bytes");
    assert!(bytes.starts_with(b"%PDF-"), "output must be a PDF");
}

#[test]
fn test_map_to_base14_latex_serif() {
    // TeX Gyre Termes (Times-compatible) bare body → Times-Roman.
    assert_eq!(map_to_base14("TeXGyreTermesX-Regular"), Some("Times-Roman"));
    assert_eq!(map_to_base14("TeXGyreTermesX-Bold"), Some("Times-Bold"));
    assert_eq!(map_to_base14("TeXGyreTermesX-Italic"), Some("Times-Italic"));
    // Latin Modern Roman.
    assert_eq!(map_to_base14("LMRoman10-Regular"), Some("Times-Roman"));
    // STIX math.
    assert_eq!(map_to_base14("STIXMath-Regular"), Some("Times-Roman"));
}

#[test]
fn test_map_to_base14_latex_sans() {
    assert_eq!(map_to_base14("TeXGyreHeros-Bold"), Some("Helvetica-Bold"));
    assert_eq!(map_to_base14("LMSans10-Regular"), Some("Helvetica"));
}

#[test]
fn test_map_to_base14_newtx_math_italic() {
    // newtx math italic (used for inline math in LaTeX papers)
    // is a Times-Italic-shaped face. Pre-fix it fell back to
    // Helvetica because no family heuristic recognised the name.
    assert_eq!(map_to_base14("NewTXMI"), Some("Times-Italic"));
    assert_eq!(map_to_base14("NewTXMI5"), Some("Times-Italic"));
    assert_eq!(map_to_base14("NewTXMI7"), Some("Times-Italic"));
    // Bold math italic.
    assert_eq!(map_to_base14("NewTXBMI"), Some("Times-BoldItalic"));
    // newtx math italic alphabet extension.
    assert_eq!(map_to_base14("txmiaX"), Some("Times-Italic"));
}

#[test]
fn test_map_to_base14_math_symbols() {
    // txsy / txex are math symbol / extension fonts — route to
    // PDF's Symbol so glyphs like ≤, ≥, ∫, ∑ at least pick the
    // right shape instead of Helvetica's missing-glyph squares.
    assert_eq!(map_to_base14("txsys"), Some("Symbol"));
    assert_eq!(map_to_base14("txexs"), Some("Symbol"));
    assert_eq!(map_to_base14("cmsy10"), Some("Symbol"));
    assert_eq!(map_to_base14("cmex10"), Some("Symbol"));
}

#[test]
fn test_map_to_base14_monospace() {
    assert_eq!(map_to_base14("LMMono10-Regular"), Some("Courier"));
    assert_eq!(map_to_base14("LMMono10-Bold"), Some("Courier-Bold"));
}
