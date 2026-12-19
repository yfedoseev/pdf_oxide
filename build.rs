fn main() {
    // Glibc 2.34 compatibility is handled via global_asm! in src/lib.rs (#416).
    // The previous --defsym=__memcmpeq=memcmp linker flag worked with GNU ld but
    // broke lld (now the default on ubuntu-24.04 CI runners) because lld cannot
    // create --defsym aliases to PLT-resolved shared-library symbols.

    // `legacy_crypto`: the legacy algorithms (MD5, RC4) are compiled in. They
    // are when the `legacy-crypto` feature is on and `fips` is off. Features
    // are additive, so a graph that enables both still builds; FIPS 140-3
    // forbids MD5 and RC4, so `fips` wins and every legacy path takes its
    // refusal branch.
    println!("cargo:rustc-check-cfg=cfg(legacy_crypto)");
    println!("cargo:rerun-if-changed=build.rs");
    let on = |feature: &str| std::env::var_os(format!("CARGO_FEATURE_{feature}")).is_some();
    if on("LEGACY_CRYPTO") && !on("FIPS") {
        println!("cargo:rustc-cfg=legacy_crypto");
    }
}
