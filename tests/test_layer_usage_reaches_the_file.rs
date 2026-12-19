//! A layer's print, view and export settings reach the file.
//!
//! §8.11.4.4: an optional content group's `/Usage` dictionary says whether it
//! prints, shows on screen or exports, and the configuration's `/AS` array
//! (Table 101) is what makes a viewer apply it on each event. The layer
//! builder had `visible_on_print`, `visible_on_screen` and `exportable`, and a
//! function that built `/Usage`, but nothing called it: the settings had no
//! effect on the output.

use pdf_oxide::object::Object;
use pdf_oxide::writer::{DocumentBuilder, LayerBuilder, PageSize};
use pdf_oxide::PdfDocument;

fn resolved(doc: &PdfDocument, o: &Object) -> std::collections::HashMap<String, Object> {
    doc.resolve_object(o).unwrap().as_dict().unwrap().clone()
}

#[test]
fn test_a_screen_only_layer_says_so_and_the_viewer_is_told_to_apply_it() {
    let mut layers = LayerBuilder::new();
    layers.add_layer("Screen only").visible_on_print(false);
    let mut builder = DocumentBuilder::new().layers(layers);
    builder
        .page(PageSize::Letter)
        .layer_begin("Screen only")
        .at(72.0, 700.0)
        .text("Not printed")
        .layer_end()
        .done();
    let doc = PdfDocument::from_bytes(builder.build().unwrap()).unwrap();
    let catalog = doc.catalog().unwrap();
    let props = resolved(&doc, catalog.as_dict().unwrap().get("OCProperties").unwrap());
    let ocg_ref = props.get("OCGs").unwrap().as_array().unwrap()[0].clone();
    let ocg = resolved(&doc, &ocg_ref);

    let usage = ocg
        .get("Usage")
        .and_then(|u| u.as_dict())
        .expect("no /Usage on the layer");
    let print = usage
        .get("Print")
        .and_then(|p| p.as_dict())
        .expect("no /Print usage");
    assert_eq!(print.get("PrintState"), Some(&Object::Name("OFF".into())));

    let d = props.get("D").and_then(|d| d.as_dict()).unwrap();
    let auto = d
        .get("AS")
        .and_then(|a| a.as_array())
        .expect("no /AS in the configuration");
    let print_event = auto
        .iter()
        .filter_map(|e| e.as_dict())
        .find(|e| e.get("Event") == Some(&Object::Name("Print".into())))
        .expect("no Print auto-state entry");
    let listed = print_event.get("OCGs").and_then(|o| o.as_array()).unwrap();
    assert!(listed.contains(&ocg_ref), "the layer is not in the Print auto-state");
}
