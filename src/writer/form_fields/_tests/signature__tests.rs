use super::*;
use crate::signature_fields::{constraints_of, FieldLock, SeedValue};

/// ISO 32000-1 Tables 233 and 234: a signature field can lock fields
/// and constrain its signature. The widget wrote neither, so a form
/// could not ask for them; what it writes now reads back the same.
#[test]
fn test_lock_and_seed_values_round_trip() {
    let widget = SignatureWidget::new("Approver", Rect::new(0.0, 0.0, 50.0, 20.0))
        .with_lock(FieldLock::include(["Amount", "Date"]))
        .with_seed_value(
            SeedValue::new()
                .with_filter("Adobe.PPKLite", true)
                .with_sub_filters(["ETSI.CAdES.detached"], true)
                .with_digest_methods(["SHA256"], false)
                .with_reasons(["I approve"], false)
                .with_mdp(2)
                .with_timestamp("https://tsa.example.com", true)
                .with_add_rev_info(true),
        );
    let dict = widget.build_field_dict();
    let read = constraints_of("Approver".to_string(), &dict, &|o: &Object| o.clone());

    let lock = read.lock.expect("/Lock was not written");
    assert_eq!(lock.action, "Include");
    assert_eq!(lock.fields, vec!["Amount", "Date"]);
    let sv = read.seed.expect("/SV was not written");
    // Bits 1 (Filter), 2 (SubFilter) and 6 (AddRevInfo) are required.
    assert_eq!(sv.flags, 0b10_0011);
    assert_eq!(sv.filter.as_deref(), Some("Adobe.PPKLite"));
    assert_eq!(sv.sub_filters, vec!["ETSI.CAdES.detached"]);
    assert_eq!(sv.digest_methods, vec!["SHA256"]);
    assert_eq!(sv.reasons, vec!["I approve"]);
    assert_eq!(sv.mdp, Some(2));
    assert_eq!(sv.timestamp_url.as_deref(), Some("https://tsa.example.com"));
    assert!(sv.timestamp_required);
    assert!(sv.add_rev_info);

    // **The control.** A plain field writes neither.
    let plain = SignatureWidget::new("Plain", Rect::new(0.0, 0.0, 1.0, 1.0)).build_field_dict();
    assert!(!plain.contains_key("Lock") && !plain.contains_key("SV"));
}

/// The seed value's `/Cert` constraint is written and reads back.
#[test]
fn test_seed_value_certificate_constraint_round_trips() {
    use crate::signature_fields::CertificateSeedValue;
    let cert = CertificateSeedValue::new()
        .with_subjects(vec![vec![1, 2, 3]], true)
        .with_issuers(vec![vec![4, 5]], false)
        .with_oids(vec![b"1.2.3".to_vec()], true)
        .with_key_usage(["1 0 X"], false)
        .with_subject_dns(vec![vec![("CN".to_string(), "Signer".to_string())]], true)
        .with_url("https://ca.example.com", "ASSP", false);
    let widget = SignatureWidget::new("Approver", Rect::new(0.0, 0.0, 50.0, 20.0))
        .with_seed_value(SeedValue::new().with_certificate(cert.clone()));
    let dict = widget.build_field_dict();
    let read = constraints_of("Approver".to_string(), &dict, &|o: &Object| o.clone());
    let got = read
        .seed
        .expect("/SV")
        .certificate
        .expect("/Cert was not written");
    assert_eq!(got, cert);
}
