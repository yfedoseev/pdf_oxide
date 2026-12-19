//! A named destination is written, and a link to an unregistered one is an
//! error.
//!
//! §12.3.2.3: a named destination is looked up in the catalog's /Dests or the
//! /Names /Dests name tree. The writer emitted links to names
//! (`LinkAnnotation::goto_named`) but no name tree, so every such link
//! dangled. Names are now registered on the writer and written as a name tree;
//! a link to a name that is not registered fails `finish` instead of writing a
//! dead link.

use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::{FitMode, LinkAnnotation, PdfWriter};
use pdf_oxide::PdfDocument;

#[test]
fn test_a_named_destination_is_written_and_resolves() {
    let mut writer = PdfWriter::new();
    writer.add_letter_page();
    writer
        .add_letter_page()
        .add_link(LinkAnnotation::goto_named(Rect::new(72.0, 72.0, 100.0, 20.0), "chapter-2"));
    writer.add_named_destination("chapter-2", 1, FitMode::Fit);
    writer.add_named_destination("appendix", 0, FitMode::FitH(Some(700.0)));
    let pdf = writer.finish().expect("finish");

    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let catalog = doc.catalog().unwrap();
    let names = doc
        .resolve_references(catalog.as_dict().unwrap().get("Names").expect("/Names"), 2)
        .unwrap();
    let dests = names
        .as_dict()
        .unwrap()
        .get("Dests")
        .expect("/Names /Dests");
    let dests = doc.resolve_references(dests, 2).unwrap();
    let pairs = dests
        .as_dict()
        .unwrap()
        .get("Names")
        .unwrap()
        .as_array()
        .unwrap()
        .clone();
    // A name tree's keys are in order (§7.9.6).
    let keys: Vec<String> = pairs
        .iter()
        .step_by(2)
        .map(|k| String::from_utf8_lossy(k.as_string().unwrap()).into_owned())
        .collect();
    assert_eq!(keys, ["appendix", "chapter-2"]);
    let dest = pairs[3].as_array().expect("chapter-2's destination array");
    assert!(dest[0].as_reference().is_some(), "a destination names its page by reference");
    assert_eq!(dest[1].as_name(), Some("Fit"));
}

#[test]
fn test_a_link_to_an_unregistered_name_fails_finish() {
    let mut writer = PdfWriter::new();
    writer
        .add_letter_page()
        .add_link(LinkAnnotation::goto_named(Rect::new(72.0, 72.0, 100.0, 20.0), "missing"));
    let err = writer
        .finish()
        .expect_err("a dangling named link is not written");
    assert!(err.to_string().contains("missing"), "{err}");
}

#[test]
fn test_a_named_destination_past_the_last_page_fails_finish() {
    let mut writer = PdfWriter::new();
    writer.add_letter_page();
    writer.add_named_destination("nowhere", 5, FitMode::Fit);
    assert!(writer.finish().is_err());
}

#[test]
fn test_the_document_builder_registers_named_destinations() {
    use pdf_oxide::writer::DocumentBuilder;
    let build = |register: bool| {
        let mut b = DocumentBuilder::new();
        b.letter_page()
            .at(72.0, 700.0)
            .text("see the end")
            .link_named("end")
            .done();
        b.letter_page().at(72.0, 700.0).text("the end").done();
        let b = if register {
            b.named_destination("end", 1)
        } else {
            b
        };
        b.build()
    };
    let pdf = build(true).expect("a registered name builds");
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let catalog = doc.catalog().unwrap();
    assert!(catalog.as_dict().unwrap().contains_key("Names"));
    assert!(build(false).is_err(), "an unregistered name does not build");
}
