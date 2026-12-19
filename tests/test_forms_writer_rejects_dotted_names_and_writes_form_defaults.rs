//! Forms writer gaps (ISO 32000-1 §12.7.3.2, Tables 218, 226, 228, 234):
//! a partial field name with a period is refused, the AcroForm dictionary
//! carries `/Q` and `/XFA` from both builders, a seed value writes its
//! certificate constraint, and the missing field-flag builders exist.

use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::signature_fields::{CertificateSeedValue, SeedValue};
use pdf_oxide::writer::{
    AcroFormBuilder, FormFieldWidget, PdfWriter, RadioButtonGroup, TextAlignment, TextFieldWidget,
};

fn rect() -> Rect {
    Rect::new(10.0, 10.0, 80.0, 20.0)
}

#[test]
fn test_a_field_name_with_a_period_is_refused_at_finish() {
    let mut writer = PdfWriter::new();
    writer
        .add_page(200.0, 200.0)
        .add_text_field(TextFieldWidget::new("a.b", rect()));
    let err = writer
        .finish()
        .expect_err("a dotted partial name must fail");
    assert!(err.to_string().contains("a.b"), "the error names the field: {err}");
}

/// The control: a name without a period still builds.
#[test]
fn test_a_field_name_without_a_period_still_builds() {
    let mut writer = PdfWriter::new();
    writer
        .add_page(200.0, 200.0)
        .add_text_field(TextFieldWidget::new("ab", rect()));
    writer.finish().expect("builds");
}

#[test]
fn test_both_acroform_builders_write_the_default_quadding_and_xfa() {
    let builder = AcroFormBuilder::new()
        .with_quadding(TextAlignment::Center)
        .with_xfa(Object::Array(vec![Object::String(b"template".to_vec())]));
    for (which, dict) in [
        ("build", builder.build(None)),
        ("build_with_resources", builder.build_with_resources()),
    ] {
        assert_eq!(dict.get("Q"), Some(&Object::Integer(1)), "{which} /Q");
        assert!(dict.contains_key("XFA"), "{which} /XFA");
    }
}

#[test]
fn test_a_seed_value_certificate_constraint_is_written() {
    let seed = SeedValue::new()
        .with_certificate(CertificateSeedValue::new().with_subjects(vec![vec![0x30, 0x00]], true));
    match seed.to_dict().get("Cert") {
        Some(Object::Dictionary(cert)) => {
            assert!(cert.contains_key("Subject"));
            assert_eq!(cert.get("Ff"), Some(&Object::Integer(1)));
        },
        other => panic!("/Cert: {other:?}"),
    }
}

#[test]
fn test_file_select_rich_text_and_radios_in_unison_set_their_bits() {
    let text = TextFieldWidget::new("t", rect()).file_select().rich_text();
    assert_eq!(text.field_flags(), (1 << 20) | (1 << 25));
    let group = RadioButtonGroup::new("g").radios_in_unison();
    let (parent, _) = group.build_entries(pdf_oxide::object::ObjectRef::new(0, 0));
    match parent.get("Ff") {
        Some(Object::Integer(f)) => assert!(f & (1 << 25) != 0),
        other => panic!("/Ff: {other:?}"),
    }
}
