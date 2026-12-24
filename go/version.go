package pdfoxide

// bindingVersion is the release this package is. A native library loaded at
// run time (the purego backend) must report the same version; the release
// tooling (scripts/sync_version.py) keeps it equal to Cargo.toml's.
const bindingVersion = "0.3.82"
