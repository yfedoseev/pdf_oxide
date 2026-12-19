//! Signature field widget placeholder for PDF forms.
//!
//! Implements an unsigned `/FT /Sig` field per ISO 32000-1:2008 §12.8.
//! The field acts as a reserved slot that a signing application can fill
//! in later; no cryptographic signature is embedded at creation time.

use super::{FormFieldEntry, FormFieldWidget};
use crate::geometry::Rect;
use crate::object::{Object, ObjectRef};
use std::collections::HashMap;

/// An unsigned signature field placeholder.
///
/// Places a visible signature box on the page. The `/V` value is `null`
/// (unsigned). A signing tool can fill it in via incremental update.
#[derive(Debug, Clone)]
pub struct SignatureWidget {
    /// Partial field name
    name: String,
    /// Bounding rectangle
    rect: Rect,
    /// Optional tooltip
    tooltip: Option<String>,
    /// Read-only flag
    read_only: bool,
    /// Fields locked when this one is signed (`/Lock`)
    lock: Option<crate::signature_fields::FieldLock>,
    /// Seed values the signature must follow (`/SV`)
    seed: Option<crate::signature_fields::SeedValue>,
}

impl SignatureWidget {
    /// Create a new unsigned signature placeholder.
    pub fn new(name: impl Into<String>, rect: Rect) -> Self {
        Self {
            name: name.into(),
            rect,
            tooltip: None,
            read_only: false,
            lock: None,
            seed: None,
        }
    }

    /// Set tooltip text.
    pub fn with_tooltip(mut self, tip: impl Into<String>) -> Self {
        self.tooltip = Some(tip.into());
        self
    }

    /// Mark the field as read-only (viewer shows it but won't let it be signed).
    pub fn read_only(mut self) -> Self {
        self.read_only = true;
        self
    }

    /// Lock fields when this one is signed (`/Lock`, ISO 32000-1 Table 233).
    pub fn with_lock(mut self, lock: crate::signature_fields::FieldLock) -> Self {
        self.lock = Some(lock);
        self
    }

    /// Constrain the signature applied to this field (`/SV`, Table 234).
    pub fn with_seed_value(mut self, seed: crate::signature_fields::SeedValue) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Build to a `FormFieldEntry`.
    pub fn build_entry(&self, page_ref: ObjectRef) -> FormFieldEntry {
        FormFieldEntry {
            widget_dict: self.build_widget_dict(page_ref),
            field_dict: self.build_field_dict(),
            name: self.name.clone(),
            rect: self.rect,
            field_type: "Sig".to_string(),
        }
    }
}

impl FormFieldWidget for SignatureWidget {
    fn field_name(&self) -> &str {
        &self.name
    }

    fn rect(&self) -> Rect {
        self.rect
    }

    fn field_type(&self) -> &'static str {
        "Sig"
    }

    fn field_flags(&self) -> u32 {
        if self.read_only {
            1
        } else {
            0
        }
    }

    fn build_field_dict(&self) -> HashMap<String, Object> {
        let mut dict = HashMap::new();
        dict.insert("FT".to_string(), Object::Name("Sig".to_string()));
        dict.insert("T".to_string(), Object::text_string(&self.name));
        // /V = null means the field is unsigned
        dict.insert("V".to_string(), Object::Null);
        if self.read_only {
            dict.insert("Ff".to_string(), Object::Integer(1));
        }
        if let Some(ref tip) = self.tooltip {
            dict.insert("TU".to_string(), Object::text_string(tip));
        }
        if let Some(ref lock) = self.lock {
            dict.insert("Lock".to_string(), Object::Dictionary(lock.to_dict()));
        }
        if let Some(ref seed) = self.seed {
            dict.insert("SV".to_string(), Object::Dictionary(seed.to_dict()));
        }
        dict
    }

    fn build_widget_dict(&self, page_ref: ObjectRef) -> HashMap<String, Object> {
        let mut dict = HashMap::new();
        dict.insert("Type".to_string(), Object::Name("Annot".to_string()));
        dict.insert("Subtype".to_string(), Object::Name("Widget".to_string()));
        dict.insert(
            "Rect".to_string(),
            Object::Array(vec![
                Object::Real(self.rect.x as f64),
                Object::Real(self.rect.y as f64),
                Object::Real((self.rect.x + self.rect.width) as f64),
                Object::Real((self.rect.y + self.rect.height) as f64),
            ]),
        );
        dict.insert("P".to_string(), Object::Reference(page_ref));
        // /H /N — no highlight effect for signature widgets
        dict.insert("H".to_string(), Object::Name("N".to_string()));
        dict
    }
}

#[cfg(test)]
mod tests {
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
}
