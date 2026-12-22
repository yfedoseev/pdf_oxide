use super::*;
use crate::structure::StructType;

#[test]
fn test_collect_mcids_recursive() {
    // Basic test for MCID collection
    let elem = StructElem {
        struct_type: StructType::Formula,
        children: vec![
            StructChild::MarkedContentRef {
                mcid: 10,
                page: 0,
                scope: crate::structure::McidScope::Page(0),
            },
            StructChild::MarkedContentRef {
                mcid: 11,
                page: 0,
                scope: crate::structure::McidScope::Page(0),
            },
        ],
        page: Some(0),
        lang: None,
        attributes: HashMap::new(),
        alt_text: None,
        expansion: None,
        actual_text: None,
        source_role: None,
        id: None,
        title: None,
        revision: 0,
    };

    let mut mcids = Vec::new();
    collect_mcids_recursive(&elem, &mut mcids);
    assert_eq!(mcids, vec![10, 11]);
}
