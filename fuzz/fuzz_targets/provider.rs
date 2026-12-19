//! The cryptographic provider a target runs under.
//!
//! Built with the `fips` feature, the library still starts on its default
//! provider until the application installs another, so a target that did
//! not install it would fuzz the default provider under a FIPS build's
//! name. Each target that reaches cryptography calls this from its `init`.

#[cfg(feature = "fips")]
pub fn install() {
    pdf_oxide::crypto::set_provider(std::sync::Arc::new(pdf_oxide::crypto::AwsLcProvider::new()))
        .expect("the FIPS provider installs before any cryptography runs");
}

#[cfg(not(feature = "fips"))]
pub fn install() {}
