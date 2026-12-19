//! A written parent tree is indexed by MCID.
//!
//! §14.7.4.4: for a page whose `/StructParents` is k, the parent tree's entry k
//! is an array whose element at index n is the structure element owning the
//! marked content with `/MCID` n. The writer gives every structure element —
//! nested ones included — its own MCID, and built each page's array from the
//! top-level elements only: with nesting, index and MCID parted company, and
//! the nested elements could not be reached from their content at all.

use pdf_oxide::elements::{ContentElement, StructureElement};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::{PdfWriter, PdfWriterConfig};
use pdf_oxide::PdfDocument;

fn structure(tag: &str, children: Vec<ContentElement>) -> ContentElement {
    ContentElement::Structure(StructureElement {
        structure_type: tag.to_string(),
        bbox: Rect::new(72.0, 700.0, 200.0, 20.0),
        children,
        reading_order: None,
        alt_text: None,
        language: None,
    })
}

fn mcid_of(doc: &PdfDocument, elem: &Object) -> Option<i64> {
    let r = elem.as_reference()?;
    let obj = doc.load_object(r).ok()?;
    match obj.as_dict()?.get("K")? {
        Object::Integer(n) => Some(*n),
        Object::Array(a) => a.iter().find_map(|k| k.as_integer()),
        _ => None,
    }
}

#[test]
fn test_each_index_names_the_element_owning_that_mcid() {
    let mut writer = PdfWriter::with_config(
        PdfWriterConfig::default()
            .tagged_pdf_ua1()
            .with_language("en"),
    );
    {
        let mut page = writer.add_page(612.0, 792.0);
        page.add_element(&structure(
            "P",
            vec![structure("Span", vec![]), structure("Span", vec![])],
        ));
        page.add_element(&structure("P", vec![]));
        page.finish();
    }
    let doc = PdfDocument::from_bytes(writer.finish().expect("write")).expect("parse");
    let catalog = doc.catalog().expect("catalog");
    let root = catalog
        .as_dict()
        .and_then(|c| c.get("StructTreeRoot"))
        .and_then(|r| r.as_reference())
        .and_then(|r| doc.load_object(r).ok())
        .expect("a structure tree");
    let parent_tree = root
        .as_dict()
        .and_then(|d| d.get("ParentTree"))
        .cloned()
        .and_then(|p| match p {
            Object::Reference(r) => doc.load_object(r).ok(),
            other => Some(other),
        })
        .expect("a parent tree");
    let nums = parent_tree
        .as_dict()
        .and_then(|d| d.get("Nums"))
        .and_then(|n| n.as_array())
        .cloned()
        .expect("/Nums");
    let array = nums
        .get(1)
        .and_then(|a| a.as_array())
        .cloned()
        .expect("the page's entry is an array");
    assert_eq!(array.len(), 4, "four elements, four MCIDs: {array:?}");
    for (index, elem) in array.iter().enumerate() {
        assert_eq!(
            mcid_of(&doc, elem),
            Some(index as i64),
            "entry {index} does not name the element owning MCID {index}"
        );
    }
}
