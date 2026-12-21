use super::*;

/// The search index keeps a bounded amount of text: searching a long
/// document does not retain every page's text for the document's life.
#[test]
fn test_the_search_index_keeps_a_bounded_amount_of_text() {
    let mut cache = search_index_cache();
    let page_text = "word ".repeat(200_000); // about 1 MB per page
    let span = crate::layout::TextSpan {
        text: page_text,
        ..Default::default()
    };
    for page in 0..400usize {
        let index = crate::search::SearchPageIndex::from_spans(std::slice::from_ref(&span));
        cache.insert(page, std::sync::Arc::new(index));
    }
    let held: usize = (0..400usize)
        .filter_map(|p| cache.get(&p).map(|i| i.heap_bytes()))
        .sum();
    assert!(held <= SEARCH_INDEX_MAX_BYTES, "the index holds {held} bytes");
    assert!(cache.get(&399).is_some(), "the latest page's index is kept");
}
