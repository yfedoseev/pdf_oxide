//! Every public path the bindings and callers use for the text model and the
//! shared types still names it after the model moved below the layers: the
//! move is a re-layering, not an API change.

#[allow(unused_imports)]
use pdf_oxide::extractors::text::{ArtifactType, PaginationSubtype};
#[allow(unused_imports)]
use pdf_oxide::fonts::provenance::MappingProvenance as ProvenancePath;
#[allow(unused_imports)]
use pdf_oxide::fonts::MappingProvenance;
#[allow(unused_imports)]
use pdf_oxide::layout::text_block::{
    Color as BlockColor, FontWeight as BlockWeight, TextChar as BlockChar,
};
#[allow(unused_imports)]
use pdf_oxide::layout::text_block::{FontCaps as BlockCaps, TextSpan as BlockSpan};
#[allow(unused_imports)]
use pdf_oxide::layout::FontCaps;
#[allow(unused_imports)]
use pdf_oxide::layout::{Color, FontWeight, TextBlock, TextChar, TextLine, TextSpan, Word};
#[allow(unused_imports)]
use pdf_oxide::pipeline::logging;
#[allow(unused_imports)]
use pdf_oxide::structure::McidScope;

#[test]
fn test_the_moved_types_keep_their_public_paths() {
    // The old paths and the new name one type each.
    let span = TextSpan::default();
    let _: &pdf_oxide::model::TextSpan = &span;
    let _: Option<pdf_oxide::model::McidScope> = None::<McidScope>;
    let _: Option<pdf_oxide::model::ArtifactType> = None::<ArtifactType>;
    let _: Option<pdf_oxide::model::MappingProvenance> = None::<MappingProvenance>;
    let _: Option<pdf_oxide::model::MappingProvenance> = None::<ProvenancePath>;
    let _: Option<pdf_oxide::model::PaginationSubtype> = None::<PaginationSubtype>;
    let _: Option<pdf_oxide::model::FontCaps> = None::<FontCaps>;
    let _: Option<BlockCaps> = None::<FontCaps>;
    let _: &BlockSpan = &span;
    let _: Option<BlockChar> = None::<TextChar>;
    let _: Option<BlockColor> = None::<Color>;
    let _: Option<BlockWeight> = None::<FontWeight>;
}

#[test]
fn test_the_document_metadata_types_keep_their_public_paths() {
    let range = pdf_oxide::extractors::page_labels::PageLabelRange::new(0);
    let _: &pdf_oxide::model::PageLabelRange = &range;
    let _: &pdf_oxide::api::PageLabelRange = &range;
    let _: Option<pdf_oxide::model::PageLabelStyle> =
        None::<pdf_oxide::extractors::page_labels::PageLabelStyle>;
    let xmp = pdf_oxide::extractors::xmp::XmpMetadata::new();
    let _: &pdf_oxide::model::XmpMetadata = &xmp;
    let _: &pdf_oxide::api::XmpMetadata = &xmp;
}
