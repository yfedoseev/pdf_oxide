//! `XmpWriter` has a path to a produced file.
//!
//! `XmpWriter` was public, documented, and re-exported **twice** — from
//! `writer` and again from `api`, the surface a user reads first — while
//! `git grep` found nothing but those re-exports. It could not affect a file.
//!
//! **No ISO 32000-1 clause requires a library to expose an XMP writer**, and
//! the analysis is right to refuse to attach one: the spec does not govern a
//! crate's public API. §14.3.2 matters only in this narrow sense — it
//! constrains a file that *has* XMP to keep it consistent with `/Info`, so
//! without any way to write XMP a file this library produced could not satisfy
//! that clause even in principle. That is the reason this one was wired ahead
//! of `LayerBuilder` and `LinearGradientBuilder`, which are feature gaps rather
//! than conformance blockers.
//!
//! **Still unwired, deliberately, and named so the gap stays visible:**
//! `LayerBuilder`, `LayerMembership`, `LinearGradientBuilder`. And `Linearizer`
//! is referenced in the issue but **does not exist** — `git grep Linearizer
//! src/` returns nothing — so there is nothing to wire.

use pdf_oxide::writer::{PdfWriter, XmpWriter};

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

fn document_with_xmp(title: &str) -> Vec<u8> {
    let mut w = PdfWriter::new();
    w.set_xmp_metadata(XmpWriter::default_metadata().title(title));
    w.add_page(612.0, 792.0)
        .add_text("body", 72.0, 700.0, "Helvetica", 12.0);
    w.finish().expect("write")
}

#[test]
fn test_supplied_xmp_packet_reaches_the_file() {
    let pdf = document_with_xmp("A Specific Title");
    assert!(
        contains(&pdf, "A Specific Title"),
        "the packet the caller built must appear in the output"
    );
}

#[test]
fn test_packet_is_a_metadata_stream_on_the_catalog() {
    // §14.3.2's shape: /Type /Metadata /Subtype /XML, referenced from the
    // catalog. A packet written as a loose object nothing points at would
    // satisfy the test above without being metadata.
    let pdf = document_with_xmp("Shape Check");
    assert!(contains(&pdf, "/Type /Metadata") || contains(&pdf, "/Type/Metadata"));
    assert!(contains(&pdf, "/Subtype /XML") || contains(&pdf, "/Subtype/XML"));
    assert!(contains(&pdf, "/Metadata "), "the catalog must reference it");
}

#[test]
fn test_document_without_xmp_is_unchanged() {
    // The control: wiring the path must not start emitting metadata for callers
    // who never asked. This is the case that was correct before and must stay
    // correct.
    let mut w = PdfWriter::new();
    w.add_page(612.0, 792.0)
        .add_text("body", 72.0, 700.0, "Helvetica", 12.0);
    let pdf = w.finish().expect("write");
    assert!(
        !contains(&pdf, "/Type /Metadata") && !contains(&pdf, "/Type/Metadata"),
        "an untagged document with no supplied packet carries no /Metadata"
    );
}

#[test]
fn test_builder_fields_survive_into_the_packet() {
    // More than the title: a packet that only ever carried one field would pass
    // the first test. These are the fields XmpWriter's own builder exposes.
    //
    // The values are deliberately distinctive. A first version used "T", "C",
    // "D", "K" and stayed green under the revert gate — single letters occur
    // all over a PDF's bytes, so the assertion proved nothing.
    let mut w = PdfWriter::new();
    w.set_xmp_metadata(
        XmpWriter::default_metadata()
            .title("XmpTitleMarker")
            .creator("XmpCreatorMarker")
            .description("XmpDescriptionMarker")
            .keywords("XmpKeywordsMarker"),
    );
    w.add_page(612.0, 792.0);
    let pdf = w.finish().expect("write");
    for field in [
        "XmpTitleMarker",
        "XmpCreatorMarker",
        "XmpDescriptionMarker",
        "XmpKeywordsMarker",
    ] {
        assert!(contains(&pdf, field), "field {field:?} missing from packet");
    }
}
