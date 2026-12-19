//! Signing constraints a signature field places on its signer (ISO 32000-1
//! §12.7.4.5): the fields locked when it is signed (`/Lock`, Table 233) and
//! the seed values a signature must follow (`/SV`, Tables 234 and 235).
//!
//! Read-only, and independent of the `signatures` feature: these are form
//! data, readable whether or not the field is signed.

use crate::object::Object;
use std::collections::HashMap;

/// One signature field's constraints.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct SignatureFieldConstraints {
    /// The field's fully qualified name.
    pub field: String,
    /// `/Lock`: the fields locked when this one is signed.
    pub lock: Option<FieldLock>,
    /// `/SV`: the seed values a signature in this field must follow.
    pub seed: Option<SeedValue>,
}

/// A signature field lock dictionary (Table 233).
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct FieldLock {
    /// `/Action`: `All`, `Include` or `Exclude`.
    pub action: String,
    /// `/Fields`: the field names `Include` and `Exclude` apply to.
    pub fields: Vec<String>,
    /// `/P` (PDF 2.0): the DocMDP permission set when the field is signed.
    pub permissions: Option<i64>,
}

/// A seed value dictionary (Table 234).
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct SeedValue {
    /// `/Ff`: which entries are required constraints (bit 1 Filter, 2
    /// SubFilter, 3 V, 4 Reasons, 5 LegalAttestation, 6 AddRevInfo, 7
    /// DigestMethod).
    pub flags: u32,
    /// `/Filter`: the signature handler to sign with.
    pub filter: Option<String>,
    /// `/SubFilter`: acceptable encodings, preferred first.
    pub sub_filters: Vec<String>,
    /// `/DigestMethod`: acceptable digest algorithms.
    pub digest_methods: Vec<String>,
    /// `/V`: the seed value parser capability required.
    pub version: Option<f64>,
    /// `/Cert`: what the signing certificate must satisfy.
    pub certificate: Option<CertificateSeedValue>,
    /// `/Reasons`: the reasons a signer may give.
    pub reasons: Vec<String>,
    /// `/MDP /P`: the DocMDP permission of the signature (0 an author
    /// signature, 1-3 a certification signature).
    pub mdp: Option<i64>,
    /// `/TimeStamp /URL`: the time-stamping server.
    pub timestamp_url: Option<String>,
    /// `/TimeStamp /Ff` 1: a time stamp is required.
    pub timestamp_required: bool,
    /// `/LegalAttestation`: the attestations a signer may make.
    pub legal_attestations: Vec<String>,
    /// `/AddRevInfo`: revocation information is to be embedded.
    pub add_rev_info: bool,
}

/// A certificate seed value dictionary (Table 235).
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct CertificateSeedValue {
    /// `/Ff`: which entries are required constraints (bit 1 Subject, 2
    /// Issuer, 3 OID, 4 SubjectDN, 6 KeyUsage, 7 URL).
    pub flags: u32,
    /// `/Subject`: acceptable signing certificates, DER.
    #[serde(serialize_with = "crate::read_json::base64_list")]
    pub subjects: Vec<Vec<u8>>,
    /// `/SubjectDN`: distinguished names, each its attribute pairs in name
    /// order, one of which the certificate must match.
    pub subject_dns: Vec<Vec<(String, String)>>,
    /// `/KeyUsage`: acceptable key-usage strings.
    pub key_usage: Vec<String>,
    /// `/Issuer`: acceptable issuer certificates, DER.
    #[serde(serialize_with = "crate::read_json::base64_list")]
    pub issuers: Vec<Vec<u8>>,
    /// `/OID`: certificate policy OIDs the certificate must carry.
    #[serde(serialize_with = "crate::read_json::base64_list")]
    pub oids: Vec<Vec<u8>>,
    /// `/URL`: a URL, its use given by `url_type`.
    pub url: Option<String>,
    /// `/URLType`: `Browser` (the default) or `ASSP`.
    pub url_type: String,
}

type Dict = HashMap<String, Object>;

impl FieldLock {
    /// Lock every field in the document when the signature is applied.
    pub fn all() -> Self {
        Self {
            action: "All".to_string(),
            ..Self::default()
        }
    }

    /// Lock the named fields.
    pub fn include<S: Into<String>>(fields: impl IntoIterator<Item = S>) -> Self {
        Self {
            action: "Include".to_string(),
            fields: fields.into_iter().map(Into::into).collect(),
            ..Self::default()
        }
    }

    /// Lock every field except the named ones.
    pub fn exclude<S: Into<String>>(fields: impl IntoIterator<Item = S>) -> Self {
        Self {
            action: "Exclude".to_string(),
            fields: fields.into_iter().map(Into::into).collect(),
            ..Self::default()
        }
    }

    /// The signature field lock dictionary (Table 233).
    pub fn to_dict(&self) -> Dict {
        let mut dict = Dict::new();
        dict.insert("Type".to_string(), Object::Name("SigFieldLock".to_string()));
        dict.insert("Action".to_string(), Object::Name(self.action.clone()));
        if !self.fields.is_empty() {
            dict.insert(
                "Fields".to_string(),
                Object::Array(self.fields.iter().map(Object::text_string).collect()),
            );
        }
        if let Some(p) = self.permissions {
            dict.insert("P".to_string(), Object::Integer(p));
        }
        dict
    }
}

impl CertificateSeedValue {
    /// An empty certificate seed value dictionary; set its entries with
    /// the `with_` methods.
    pub fn new() -> Self {
        Self::default()
    }

    /// Acceptable signing certificates, DER (`/Subject`, flag bit 1).
    pub fn with_subjects(mut self, subjects: Vec<Vec<u8>>, required: bool) -> Self {
        self.subjects = subjects;
        self.set_flag(1, required);
        self
    }

    /// Acceptable issuer certificates, DER (`/Issuer`, flag bit 2).
    pub fn with_issuers(mut self, issuers: Vec<Vec<u8>>, required: bool) -> Self {
        self.issuers = issuers;
        self.set_flag(2, required);
        self
    }

    /// Certificate policy OIDs the certificate must carry (`/OID`, flag
    /// bit 3).
    pub fn with_oids(mut self, oids: Vec<Vec<u8>>, required: bool) -> Self {
        self.oids = oids;
        self.set_flag(3, required);
        self
    }

    /// Distinguished names, each its attribute pairs, one of which the
    /// certificate must match (`/SubjectDN`, flag bit 4).
    pub fn with_subject_dns(mut self, dns: Vec<Vec<(String, String)>>, required: bool) -> Self {
        self.subject_dns = dns;
        self.set_flag(4, required);
        self
    }

    /// Acceptable key-usage strings (`/KeyUsage`, flag bit 6).
    pub fn with_key_usage<S: Into<String>>(
        mut self,
        usage: impl IntoIterator<Item = S>,
        required: bool,
    ) -> Self {
        self.key_usage = usage.into_iter().map(Into::into).collect();
        self.set_flag(6, required);
        self
    }

    /// A URL and what it is for (`/URL`, `/URLType`: `Browser` or `ASSP`;
    /// flag bit 7).
    pub fn with_url(
        mut self,
        url: impl Into<String>,
        url_type: impl Into<String>,
        required: bool,
    ) -> Self {
        self.url = Some(url.into());
        self.url_type = url_type.into();
        self.set_flag(7, required);
        self
    }

    fn set_flag(&mut self, bit: u32, on: bool) {
        let mask = 1 << (bit - 1);
        if on {
            self.flags |= mask;
        } else {
            self.flags &= !mask;
        }
    }

    /// The certificate seed value dictionary (Table 235).
    pub fn to_dict(&self) -> Dict {
        let strings =
            |v: &[Vec<u8>]| Object::Array(v.iter().map(|b| Object::String(b.clone())).collect());
        let mut dict = Dict::new();
        dict.insert("Type".to_string(), Object::Name("SVCert".to_string()));
        if self.flags != 0 {
            dict.insert("Ff".to_string(), Object::Integer(i64::from(self.flags)));
        }
        if !self.subjects.is_empty() {
            dict.insert("Subject".to_string(), strings(&self.subjects));
        }
        if !self.subject_dns.is_empty() {
            let dns = self
                .subject_dns
                .iter()
                .map(|pairs| {
                    Object::Dictionary(
                        pairs
                            .iter()
                            .map(|(k, v)| (k.clone(), Object::text_string(v)))
                            .collect(),
                    )
                })
                .collect();
            dict.insert("SubjectDN".to_string(), Object::Array(dns));
        }
        if !self.key_usage.is_empty() {
            dict.insert(
                "KeyUsage".to_string(),
                Object::Array(
                    self.key_usage
                        .iter()
                        .map(|k| Object::String(k.as_bytes().to_vec()))
                        .collect(),
                ),
            );
        }
        if !self.issuers.is_empty() {
            dict.insert("Issuer".to_string(), strings(&self.issuers));
        }
        if !self.oids.is_empty() {
            dict.insert("OID".to_string(), strings(&self.oids));
        }
        if let Some(ref url) = self.url {
            dict.insert("URL".to_string(), Object::String(url.as_bytes().to_vec()));
            if !self.url_type.is_empty() {
                dict.insert("URLType".to_string(), Object::Name(self.url_type.clone()));
            }
        }
        dict
    }
}

impl SeedValue {
    /// An empty seed value dictionary; set its entries with the `with_`
    /// methods.
    pub fn new() -> Self {
        Self::default()
    }

    /// Require (`required`) or suggest the signature handler (`/Filter`,
    /// flag bit 1).
    pub fn with_filter(mut self, filter: impl Into<String>, required: bool) -> Self {
        self.filter = Some(filter.into());
        self.set_flag(1, required);
        self
    }

    /// Acceptable encodings, preferred first (`/SubFilter`, flag bit 2).
    pub fn with_sub_filters<S: Into<String>>(
        mut self,
        sub_filters: impl IntoIterator<Item = S>,
        required: bool,
    ) -> Self {
        self.sub_filters = sub_filters.into_iter().map(Into::into).collect();
        self.set_flag(2, required);
        self
    }

    /// Acceptable digest algorithms (`/DigestMethod`, flag bit 7).
    pub fn with_digest_methods<S: Into<String>>(
        mut self,
        methods: impl IntoIterator<Item = S>,
        required: bool,
    ) -> Self {
        self.digest_methods = methods.into_iter().map(Into::into).collect();
        self.set_flag(7, required);
        self
    }

    /// What the signing certificate must satisfy (`/Cert`, Table 235).
    pub fn with_certificate(mut self, certificate: CertificateSeedValue) -> Self {
        self.certificate = Some(certificate);
        self
    }

    /// The reasons a signer may give (`/Reasons`, flag bit 4).
    pub fn with_reasons<S: Into<String>>(
        mut self,
        reasons: impl IntoIterator<Item = S>,
        required: bool,
    ) -> Self {
        self.reasons = reasons.into_iter().map(Into::into).collect();
        self.set_flag(4, required);
        self
    }

    /// The DocMDP permission of the signature (`/MDP /P`, 0 to 3).
    pub fn with_mdp(mut self, permission: i64) -> Self {
        self.mdp = Some(permission);
        self
    }

    /// The time-stamping server (`/TimeStamp`), and whether a time stamp is
    /// required.
    pub fn with_timestamp(mut self, url: impl Into<String>, required: bool) -> Self {
        self.timestamp_url = Some(url.into());
        self.timestamp_required = required;
        self
    }

    /// Require revocation information to be embedded (`/AddRevInfo`, flag
    /// bit 6).
    pub fn with_add_rev_info(mut self, required: bool) -> Self {
        self.add_rev_info = true;
        self.set_flag(6, required);
        self
    }

    fn set_flag(&mut self, bit: u32, on: bool) {
        let mask = 1 << (bit - 1);
        if on {
            self.flags |= mask;
        } else {
            self.flags &= !mask;
        }
    }

    /// The seed value dictionary (Table 234).
    pub fn to_dict(&self) -> Dict {
        let names =
            |v: &[String]| Object::Array(v.iter().map(|n| Object::Name(n.clone())).collect());
        let texts = |v: &[String]| Object::Array(v.iter().map(Object::text_string).collect());
        let mut dict = Dict::new();
        dict.insert("Type".to_string(), Object::Name("SV".to_string()));
        if self.flags != 0 {
            dict.insert("Ff".to_string(), Object::Integer(i64::from(self.flags)));
        }
        if let Some(ref filter) = self.filter {
            dict.insert("Filter".to_string(), Object::Name(filter.clone()));
        }
        if !self.sub_filters.is_empty() {
            dict.insert("SubFilter".to_string(), names(&self.sub_filters));
        }
        if !self.digest_methods.is_empty() {
            dict.insert("DigestMethod".to_string(), names(&self.digest_methods));
        }
        if let Some(v) = self.version {
            dict.insert("V".to_string(), Object::Real(v));
        }
        if let Some(ref cert) = self.certificate {
            dict.insert("Cert".to_string(), Object::Dictionary(cert.to_dict()));
        }
        if !self.reasons.is_empty() {
            dict.insert("Reasons".to_string(), texts(&self.reasons));
        }
        if let Some(p) = self.mdp {
            let mut mdp = Dict::new();
            mdp.insert("P".to_string(), Object::Integer(p));
            dict.insert("MDP".to_string(), Object::Dictionary(mdp));
        }
        if let Some(ref url) = self.timestamp_url {
            let mut ts = Dict::new();
            ts.insert("URL".to_string(), Object::String(url.as_bytes().to_vec()));
            ts.insert("Ff".to_string(), Object::Integer(i64::from(self.timestamp_required)));
            dict.insert("TimeStamp".to_string(), Object::Dictionary(ts));
        }
        if !self.legal_attestations.is_empty() {
            dict.insert("LegalAttestation".to_string(), texts(&self.legal_attestations));
        }
        if self.add_rev_info {
            dict.insert("AddRevInfo".to_string(), Object::Boolean(true));
        }
        dict
    }
}

/// Read a field's `/Lock` and `/SV`; `resolve` loads an indirect value.
pub(crate) fn constraints_of(
    field: String,
    dict: &Dict,
    resolve: &impl Fn(&Object) -> Object,
) -> SignatureFieldConstraints {
    let get = |d: &Dict, k: &str| d.get(k).map(resolve);
    let text = |o: &Object| match o {
        Object::String(s) => Some(crate::text_string::decode_text_string(s)),
        _ => None,
    };
    let name = |o: Option<Object>| o.and_then(|n| n.as_name().map(str::to_string));
    let flags = |d: &Dict| {
        get(d, "Ff")
            .and_then(|f| f.as_integer())
            .and_then(|f| u32::try_from(f).ok())
            .unwrap_or(0)
    };
    let array = |o: Option<Object>| match o {
        Some(Object::Array(a)) => a.iter().map(resolve).collect(),
        _ => Vec::new(),
    };
    let texts = |o: Option<Object>| array(o).iter().filter_map(text).collect::<Vec<_>>();
    let names = |o: Option<Object>| {
        array(o)
            .iter()
            .filter_map(|n| n.as_name().map(str::to_string))
            .collect::<Vec<_>>()
    };
    let bytes = |o: Option<Object>| {
        array(o)
            .iter()
            .filter_map(|b| b.as_string().map(<[u8]>::to_vec))
            .collect::<Vec<_>>()
    };

    let lock = match get(dict, "Lock") {
        Some(Object::Dictionary(lock)) => Some(FieldLock {
            action: name(get(&lock, "Action")).unwrap_or_default(),
            fields: texts(get(&lock, "Fields")),
            permissions: get(&lock, "P").and_then(|p| p.as_integer()),
        }),
        _ => None,
    };

    let seed = match get(dict, "SV") {
        Some(Object::Dictionary(sv)) => {
            let certificate = match get(&sv, "Cert") {
                Some(Object::Dictionary(cert)) => Some(CertificateSeedValue {
                    flags: flags(&cert),
                    subjects: bytes(get(&cert, "Subject")),
                    subject_dns: array(get(&cert, "SubjectDN"))
                        .iter()
                        .filter_map(|dn| {
                            let dn = dn.as_dict()?;
                            let mut pairs: Vec<(String, String)> = dn
                                .iter()
                                .filter_map(|(k, v)| Some((k.clone(), text(&resolve(v))?)))
                                .collect();
                            pairs.sort();
                            Some(pairs)
                        })
                        .collect(),
                    key_usage: array(get(&cert, "KeyUsage"))
                        .iter()
                        .filter_map(|k| {
                            k.as_string()
                                .map(|s| String::from_utf8_lossy(s).into_owned())
                        })
                        .collect(),
                    issuers: bytes(get(&cert, "Issuer")),
                    oids: bytes(get(&cert, "OID")),
                    url: get(&cert, "URL").and_then(|u| {
                        u.as_string()
                            .map(|s| String::from_utf8_lossy(s).into_owned())
                    }),
                    url_type: name(get(&cert, "URLType")).unwrap_or_else(|| "Browser".to_string()),
                }),
                _ => None,
            };
            let (timestamp_url, timestamp_required) = match get(&sv, "TimeStamp") {
                Some(Object::Dictionary(ts)) => (
                    get(&ts, "URL").and_then(|u| {
                        u.as_string()
                            .map(|s| String::from_utf8_lossy(s).into_owned())
                    }),
                    flags(&ts) & 1 == 1,
                ),
                _ => (None, false),
            };
            Some(SeedValue {
                flags: flags(&sv),
                filter: name(get(&sv, "Filter")),
                sub_filters: names(get(&sv, "SubFilter")),
                digest_methods: names(get(&sv, "DigestMethod")),
                version: match get(&sv, "V") {
                    Some(Object::Integer(i)) => Some(i as f64),
                    Some(Object::Real(r)) => Some(r),
                    _ => None,
                },
                certificate,
                reasons: texts(get(&sv, "Reasons")),
                mdp: match get(&sv, "MDP") {
                    Some(Object::Dictionary(mdp)) => get(&mdp, "P").and_then(|p| p.as_integer()),
                    _ => None,
                },
                timestamp_url,
                timestamp_required,
                legal_attestations: texts(get(&sv, "LegalAttestation")),
                add_rev_info: matches!(get(&sv, "AddRevInfo"), Some(Object::Boolean(true))),
            })
        },
        _ => None,
    };

    SignatureFieldConstraints { field, lock, seed }
}
