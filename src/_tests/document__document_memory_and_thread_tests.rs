use super::*;

fn build_pdf(bodies: &[String]) -> Vec<u8> {
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", bodies.len() + 1).as_bytes(),
    );
    for off in &offsets {
        buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            bodies.len() + 1
        )
        .as_bytes(),
    );
    buf
}

fn stream(content: &str) -> String {
    format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
}

/// A document of `pages` pages, each with a running head, a numbered foot
/// and a few lines of body text, one font for all of them.
fn book(pages: usize) -> Vec<u8> {
    let font_obj = 3 + 2 * pages;
    let kids: String = (0..pages).map(|i| format!("{} 0 R ", 3 + 2 * i)).collect();
    let mut bodies = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>"),
    ];
    for i in 0..pages {
        bodies.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
                 /Resources << /Font << /F1 {font_obj} 0 R >> >> >>",
            4 + 2 * i
        ));
        let content = format!(
            "BT /F1 9 Tf 72 760 Td (A Running Head Of The Volume) Tj ET \
                 BT /F1 11 Tf 14 TL 72 700 Td (Body line one of page {n} reads on) Tj \
                 (and the second line of the page continues it) ' \
                 (while a third line closes the paragraph here.) ' ET \
                 BT /F1 9 Tf 300 40 Td ({n}) Tj ET",
            n = i + 1
        );
        bodies.push(stream(&content));
    }
    bodies.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    );
    build_pdf(&bodies)
}

/// The bytes the per-page caches report holding, cache by cache.
fn member_bytes(doc: &PdfDocument) -> usize {
    doc.page_content_cache.lock_or_recover().bytes()
        + doc.page_spans_cache.lock_or_recover().bytes()
        + doc.page_chars_cache.lock_or_recover().bytes()
        + doc.page_paths_cache.lock_or_recover().bytes()
        + doc.page_rule_paths_cache.lock_or_recover().bytes()
        + doc.page_ordering_rules.lock_or_recover().bytes()
        + doc.image_placements_cache.lock_or_recover().bytes()
        + doc.table_word_spans_cache.lock_or_recover().bytes()
        + doc.form_xobject_images_cache.lock_or_recover().bytes()
}

/// The most entries any of the per-page caches holds.
fn most_entries(doc: &PdfDocument) -> usize {
    [
        doc.page_content_cache.lock_or_recover().len(),
        doc.page_spans_cache.lock_or_recover().len(),
        doc.page_chars_cache.lock_or_recover().len(),
        doc.page_paths_cache.lock_or_recover().len(),
        doc.page_rule_paths_cache.lock_or_recover().len(),
        doc.page_ordering_rules.lock_or_recover().len(),
        doc.image_placements_cache.lock_or_recover().len(),
        doc.table_word_spans_cache.lock_or_recover().len(),
        doc.form_xobject_images_cache.lock_or_recover().len(),
    ]
    .into_iter()
    .max()
    .unwrap_or(0)
}

#[test]
fn test_the_span_cache_counts_each_spans_widths_and_origins() {
    let doc = PdfDocument::from_bytes(book(1)).expect("parse");
    doc.extract_spans(0).expect("spans");
    let cached = doc
        .page_spans_cache
        .lock_or_recover()
        .get(&0)
        .map(std::sync::Arc::clone)
        .expect("the page's spans are kept");
    // By hand: every span's struct, and four bytes for each glyph width
    // and each glyph origin it carries.
    let per_glyph: usize = cached
        .iter()
        .map(|s| 4 * (s.char_widths.len() + s.char_x_offsets.len()))
        .sum();
    assert!(per_glyph > 0, "the spans carry widths and origins: {cached:?}");
    let floor = cached.len() * std::mem::size_of::<crate::layout::TextSpan>() + per_glyph;
    let counted = doc.page_spans_cache.lock_or_recover().bytes();
    assert!(counted >= floor, "the cache counts {counted} bytes of at least {floor}");
}

#[test]
fn test_a_page_served_from_the_pass_keeps_no_characters_once_its_spans_are_kept() {
    let doc = PdfDocument::from_bytes(book(6)).expect("parse");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Body line one of page 1"), "{text}");
    assert!(
        doc.page_spans_cache.lock_or_recover().get(&0).is_some(),
        "the page's spans are kept"
    );
    assert_eq!(
        doc.page_chars_cache.lock_or_recover().len(),
        0,
        "the characters read to stamp the page's spans were kept as well"
    );
    // A caller that asks for the characters still gets them, and keeps them.
    assert!(!doc.extract_chars(0).expect("chars").is_empty());
    assert_eq!(doc.page_chars_cache.lock_or_recover().len(), 1);
}

#[test]
fn test_the_per_page_caches_of_a_document_stay_within_one_budget() {
    let doc = PdfDocument::from_bytes(book(30)).expect("parse");
    let budget = 24 * 1024;
    doc.cache_budget.set_max(budget);
    for page in 0..30 {
        doc.extract_text(page).expect("text");
        doc.extract_paths(page).expect("paths");
        let held = doc.cache_budget.used();
        let retained: usize = doc
            .running_artifact_pass_spans
            .lock_or_recover()
            .values()
            .map(crate::layout::compact_spans::CompactSpans::bytes)
            .sum::<usize>();
        assert_eq!(
            held,
            member_bytes(&doc) + retained,
            "the budget counts what the caches and the pass hold"
        );
        // Each cache keeps its newest entry, the page just read, whatever
        // the budget; past it, nothing older stays.
        assert!(
            held - retained <= budget || most_entries(&doc) <= 1,
            "after page {page} the caches hold {} bytes against a budget of {budget}",
            held - retained
        );
    }
    assert!(
        doc.running_artifact_pass_spans.lock_or_recover().is_empty(),
        "every page the pass kept was handed out"
    );
    assert!(doc.cache_budget.used() <= budget || most_entries(&doc) <= 1);
    assert!(doc.page_spans_cache.lock_or_recover().len() < 30, "older pages were evicted");
}

/// A page kept for later holds one run's fixed fields and its share of a
/// few flat lists: a long document's peak is these pages, thousands of
/// small allocations on worker threads' heaps are what made it large.
#[test]
fn test_a_page_the_pass_keeps_holds_little_more_than_its_data() {
    let doc = PdfDocument::from_bytes(book(8)).expect("parse");
    doc.extract_text(0).expect("text");
    let retained = doc.running_artifact_pass_spans.lock_or_recover();
    let kept: usize = retained.values().map(|p| p.bytes()).sum();
    let data: usize = retained.values().map(|p| p.data_bytes()).sum();
    let runs: usize = retained.values().map(|p| p.runs()).sum();
    assert!(runs > 0);
    let per_run = (kept - data) / runs;
    assert!(
        per_run + 40 < std::mem::size_of::<crate::layout::TextSpan>(),
        "{per_run} bytes kept per run beyond its text and widths, against a span's {}",
        std::mem::size_of::<crate::layout::TextSpan>()
    );
}

#[test]
fn test_the_spans_the_pass_keeps_count_against_the_budget() {
    let doc = PdfDocument::from_bytes(book(8)).expect("parse");
    doc.extract_text(0).expect("text");
    let retained: usize = doc
        .running_artifact_pass_spans
        .lock_or_recover()
        .values()
        .map(crate::layout::compact_spans::CompactSpans::bytes)
        .sum::<usize>();
    assert!(retained > 0, "the pass kept the pages it read for later");
    assert_eq!(doc.cache_budget.used(), member_bytes(&doc) + retained);
}

fn read_with(running_artifacts: crate::page_read_options::RunningArtifacts) -> PdfDocument {
    PdfDocument::from_bytes(book(8))
        .expect("parse")
        .with_page_read_options(
            crate::page_read_options::PageReadOptions::default()
                .with_running_artifacts(running_artifacts),
        )
}

/// Whether page `page`'s running head is marked as an artifact.
fn head_marked(doc: &PdfDocument, page: usize) -> bool {
    doc.extract_spans(page)
        .expect("spans")
        .iter()
        .any(|s| s.text.contains("A Running Head") && s.artifact_type.is_some())
}

/// The running head at the place it holds on the other pages is chrome
/// on the first page too: no first appearance at that place is kept.
#[test]
fn test_a_running_head_at_its_place_is_chrome_on_the_first_page_too() {
    let doc = PdfDocument::from_bytes(book(8)).expect("parse");
    assert!(head_marked(&doc, 0));
    assert!(head_marked(&doc, 5));
}

/// A band line belongs to a section's running head on the pages of a
/// run of consecutive pages at one place, and on no other.
#[test]
fn test_section_runs_are_consecutive_pages_at_one_place() {
    let at = |p: usize, x: f32, y: f32| (p, crate::geometry::Rect::new(x, y, 80.0, 12.0));
    // Pages 2-4 at one place; 7 and 8 a run too short; 10-12 moving.
    let occurrences = [
        at(2, 250.0, 760.0),
        at(3, 251.0, 760.0),
        at(4, 250.0, 759.0),
        at(7, 250.0, 760.0),
        at(8, 250.0, 760.0),
        at(10, 60.0, 760.0),
        at(11, 250.0, 700.0),
        at(12, 420.0, 40.0),
    ];
    let runs = PdfDocument::section_runs(&occurrences);
    assert_eq!(runs.iter().map(|r| r.0).collect::<Vec<_>>(), [2, 3, 4]);
    // A gap breaks the run.
    let gapped = [
        at(2, 250.0, 760.0),
        at(3, 250.0, 760.0),
        at(5, 250.0, 760.0),
    ];
    assert!(PdfDocument::section_runs(&gapped).is_empty());
    // Facing pages: the head alternates between the outer margins.
    let facing = [
        at(4, 60.0, 760.0),
        at(5, 450.0, 760.0),
        at(6, 60.0, 760.0),
        at(7, 450.0, 760.0),
    ];
    assert_eq!(PdfDocument::section_runs(&facing).len(), 4);
    // A third place on a side breaks it.
    let third = [at(4, 60.0, 760.0), at(5, 450.0, 760.0), at(6, 250.0, 760.0)];
    assert!(PdfDocument::section_runs(&third).is_empty());
    let mut repeated = RepeatedHeadFoot::default();
    repeated.sections.insert("section".to_string(), runs);
    let r = crate::geometry::Rect::new(250.0, 760.0, 80.0, 12.0);
    assert!(repeated.holds("section", 3, &r));
    assert!(!repeated.holds("section", 7, &r), "not a page of the run");
    let elsewhere = crate::geometry::Rect::new(250.0, 400.0, 80.0, 12.0);
    assert!(!repeated.holds("section", 3, &elsewhere), "not the run's place");
    assert!(!repeated.is_empty());
    assert!(RepeatedHeadFoot::default().is_empty());
}

/// A line that enters the head or foot band is in it: a head set in
/// large type reaches below the band it stands in.
#[test]
fn test_a_line_entering_the_head_or_foot_band_is_in_it() {
    let page = crate::geometry::Rect::new(0.0, 0.0, 612.0, 792.0);
    // The top band starts at 673.2, the bottom one ends at 118.8.
    assert!(PdfDocument::in_head_foot_band(650.0, 40.0, &page));
    assert!(PdfDocument::in_head_foot_band(100.0, 40.0, &page));
    assert!(!PdfDocument::in_head_foot_band(400.0, 40.0, &page));
    assert!(!PdfDocument::in_head_foot_band(620.0, 40.0, &page));
    // Wholly inside: the line that only enters the band is not.
    assert!(PdfDocument::wholly_in_head_foot_band(700.0, 12.0, &page));
    assert!(!PdfDocument::wholly_in_head_foot_band(650.0, 40.0, &page));
    assert!(PdfDocument::wholly_in_head_foot_band(30.0, 12.0, &page));
}

/// With the running artifacts off, a page read interprets that page
/// alone, and the running head it repeats with the other pages stays in
/// its text.
#[test]
fn test_with_running_artifacts_off_a_page_read_interprets_that_page_alone() {
    let doc = read_with(crate::page_read_options::RunningArtifacts::Off);
    let text = doc.extract_text(3).expect("text");
    assert!(text.contains("Body line one of page 4"), "{text}");
    assert!(!head_marked(&doc, 3));
    assert_eq!(doc.content_interpretations(), 1);
    doc.extract_text(5).expect("text");
    assert_eq!(doc.content_interpretations(), 2, "the second page read is that page alone");
    let options = crate::converters::ConversionOptions {
        strip_running_headers_footers: true,
        ..Default::default()
    };
    assert!(doc.repeated_running_head_foot(0.5).is_empty());
    let markdown = doc.to_markdown(3, &options).expect("markdown");
    assert!(markdown.contains("A Running Head"), "{markdown}");
    assert!(doc.running_artifact_signatures.lock_or_recover().is_none());
}

/// Lazily, the first page read is read alone and the document is looked
/// at once a second page is read: that page's running head is found.
#[test]
fn test_lazy_running_artifacts_read_the_first_page_alone_and_look_on_the_second() {
    let doc = read_with(crate::page_read_options::RunningArtifacts::Lazy);
    let first = doc.extract_text(2).expect("text");
    assert!(!head_marked(&doc, 2));
    assert_eq!(doc.content_interpretations(), 1);
    let second = doc.extract_text(5).expect("text");
    assert!(second.contains("Body line one of page 6"), "{second}");
    assert!(head_marked(&doc, 5));
    assert!(doc.content_interpretations() > 2, "the document was looked at");
    // The first page keeps the result it was read with.
    assert_eq!(doc.extract_text(2).expect("text"), first);
}

/// By default the document is looked at on the first page read, as it
/// always was: that page's running head is found.
#[test]
fn test_running_artifacts_are_looked_for_document_wide_by_default() {
    let doc = PdfDocument::from_bytes(book(8)).expect("parse");
    assert_eq!(
        doc.page_read_options().running_artifacts,
        crate::page_read_options::RunningArtifacts::Document
    );
    assert!(head_marked(&doc, 3));
    assert_eq!(doc.content_interpretations(), 8, "the pass reads every page once");
}

/// Setting the options on an open document forgets the pages read under
/// the previous ones.
#[test]
fn test_page_read_options_set_on_an_open_document_apply_to_pages_read_before() {
    let mut doc = PdfDocument::from_bytes(book(8)).expect("parse");
    assert!(head_marked(&doc, 3));
    doc.set_page_read_options(
        crate::page_read_options::PageReadOptions::default()
            .with_running_artifacts(crate::page_read_options::RunningArtifacts::Off),
    );
    assert!(!head_marked(&doc, 3));
}

/// Pages enough for the running-artifact pass to read on two threads.
const PAGES_READ_ON_THREADS: usize = 2 * RUNNING_ARTIFACT_PASS_PAGES_PER_WORKER + 6;

/// The pass's threads are chosen as on a machine of `cores` cores, on
/// this thread, until the guard is dropped.
fn cores_for_the_pass(cores: usize) -> impl Drop {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            PASS_CORES_FOR_TESTS.with(|c| c.set(None));
        }
    }
    PASS_CORES_FOR_TESTS.with(|c| c.set(Some(cores)));
    Restore
}

/// With the running artifacts off, a long document read page after page
/// interprets each page asked for and no page ahead of it.
#[test]
fn test_with_running_artifacts_off_a_page_after_page_read_reads_nothing_ahead() {
    let _cores = cores_for_the_pass(4);
    let doc = PdfDocument::from_bytes(book(PAGES_READ_ON_THREADS))
        .expect("parse")
        .with_page_read_options(
            crate::page_read_options::PageReadOptions::default()
                .with_running_artifacts(crate::page_read_options::RunningArtifacts::Off),
        );
    doc.extract_text(0).expect("text");
    doc.extract_text(1).expect("text");
    assert_eq!(doc.content_interpretations(), 2);
    assert!(doc.running_artifact_pass_spans.lock_or_recover().is_empty());
}

/// A page read ahead whose read panics is left out of the read ahead: it
/// is read when it is asked for, on its own call, and the pages before
/// it read as they do alone.
#[test]
fn test_a_page_whose_read_ahead_panics_is_read_when_it_is_asked_for() {
    let _cores = cores_for_the_pass(4);
    let pages = PAGES_READ_ON_THREADS;
    let bytes = book(pages);
    let alone = PdfDocument::from_bytes(bytes.clone()).expect("parse");
    let mut expected = vec![String::new(); pages];
    for p in (0..pages).rev() {
        expected[p] = alone.extract_text(p).expect("text");
    }
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    doc.extract_text(0).expect("text");
    doc.read_ahead_panics_on
        .store(7, std::sync::atomic::Ordering::Relaxed);
    let read: Vec<String> = (1..pages)
        .map(|p| doc.extract_text(p).expect("text"))
        .collect();
    assert_eq!(read, expected[1..]);
}

/// Once two callers have read one document at the same time, nothing is
/// read ahead of either: read ahead follows one caller's pages, and with
/// several callers it read pages another was reading or had read. A
/// document read by one caller alone is read ahead as before.
#[test]
fn test_a_document_two_callers_have_read_at_once_is_not_read_ahead_of() {
    // The pass keeps nothing past the page asked for, so there are pages
    // to read ahead; the cap and the cores are set on every reading thread
    // (both are per thread).
    struct Cap;
    impl Drop for Cap {
        fn drop(&mut self) {
            PASS_RETAIN_BYTES_FOR_TESTS.with(|c| c.set(None));
        }
    }
    let reading = || {
        PASS_RETAIN_BYTES_FOR_TESTS.with(|c| c.set(Some(1)));
        (cores_for_the_pass(4), Cap)
    };
    let _here = reading();
    let bytes = book(PAGES_READ_ON_THREADS);
    let relaxed = std::sync::atomic::Ordering::Relaxed;
    // One caller alone, reading in order: read ahead.
    let alone = PdfDocument::from_bytes(bytes.clone()).expect("parse");
    for p in 0..12 {
        alone.extract_text(p).expect("text");
    }
    assert!(
        alone.read_aheads.load(relaxed) > 0,
        "a lone caller reading in order is read ahead of"
    );
    // Two callers inside the document at once, then one reading in order.
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
    let (go_tx, go_rx) = std::sync::mpsc::sync_channel(1);
    *doc.page_spans_pause.lock_or_recover() = Some((0, started_tx, go_rx));
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            let _r = reading();
            doc.extract_text(0).expect("text")
        });
        started_rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("the first caller is inside the document");
        let second = scope.spawn(|| {
            let _r = reading();
            doc.extract_text(PAGES_READ_ON_THREADS - 1).expect("text")
        });
        let _ = second.join();
        go_tx.send(()).expect("release the first caller");
        let _ = first.join();
    });
    let before = doc.read_aheads.load(relaxed);
    for p in 1..12 {
        doc.extract_text(p).expect("text");
    }
    assert_eq!(
        doc.read_aheads.load(relaxed) - before,
        0,
        "read ahead after two callers read the document at once"
    );
}

/// A caller reading a range of pages on threads of its own is not read
/// ahead of.
#[test]
fn test_a_page_range_read_on_threads_reads_nothing_ahead() {
    let _cores = cores_for_the_pass(4);
    let doc = PdfDocument::from_bytes(book(PAGES_READ_ON_THREADS)).expect("parse");
    doc.extract_text_pages(0..PAGES_READ_ON_THREADS, 4)
        .expect("pages");
    assert_eq!(doc.read_aheads.load(std::sync::atomic::Ordering::Relaxed), 0);
}

/// A lazy first page converted with its running heads stripped reads
/// that page alone: its bare page numbers are not checked against the
/// pages beside it, which would look at the document.
#[test]
fn test_a_lazy_first_page_stripped_of_running_heads_reads_that_page_alone() {
    let options = crate::converters::ConversionOptions {
        strip_running_headers_footers: true,
        ..Default::default()
    };
    let doc = PdfDocument::from_bytes(book(8))
        .expect("parse")
        .with_page_read_options(
            crate::page_read_options::PageReadOptions::default()
                .with_running_artifacts(crate::page_read_options::RunningArtifacts::Lazy),
        );
    doc.to_markdown(2, &options).expect("markdown");
    assert!(doc.running_artifact_signatures.lock_or_recover().is_none());
    // A page the conversion looked at is read again once the document
    // has been looked at, with what the look found.
    doc.extract_text(3).expect("text");
    assert!(head_marked(&doc, 3));
    assert!(head_marked(&doc, 1));
    assert!(!head_marked(&doc, 2));
}

/// Read document-wide, the default, the hyphenated vocabulary asked for
/// page after page does not walk the page tree on each ask: the pass may
/// always run, so there is no page count to check.
#[test]
fn test_the_vocabulary_asked_for_each_page_reads_no_page_count_document_wide() {
    let doc = PdfDocument::from_bytes(book(8)).expect("parse");
    doc.hyphenated_vocabulary(Some(0));
    let before = PAGE_COUNT_READS.with(|n| n.get());
    for page in 0..8 {
        for _ in 0..50 {
            doc.hyphenated_vocabulary(Some(page));
        }
    }
    let reads = PAGE_COUNT_READS.with(|n| n.get()) - before;
    assert_eq!(reads, 0, "the page count was read {reads} times");
}

/// Lazily, a page a lookup read before any page was asked for is the
/// first page when the caller asks for it first, and keeps its result.
#[test]
fn test_a_lazy_first_page_a_lookup_read_before_keeps_its_result() {
    let doc = PdfDocument::from_bytes(book(8))
        .expect("parse")
        .with_page_read_options(
            crate::page_read_options::PageReadOptions::default()
                .with_running_artifacts(crate::page_read_options::RunningArtifacts::Lazy),
        );
    doc.document_body_font_size();
    let first = doc.extract_text(0).expect("text");
    assert_eq!(*doc.lazy_first_page.lock_or_recover(), Some(0));
    doc.extract_text(5).expect("text");
    assert!(head_marked(&doc, 5));
    assert_eq!(doc.extract_text(0).expect("text"), first);
    assert!(!head_marked(&doc, 0));
}

/// A range read on threads right after the page before it starts no
/// read ahead either, its first page included.
#[test]
fn test_a_page_range_read_after_the_page_before_it_reads_nothing_ahead() {
    let _cores = cores_for_the_pass(4);
    let doc = PdfDocument::from_bytes(book(PAGES_READ_ON_THREADS)).expect("parse");
    doc.extract_text(9).expect("text");
    doc.extract_text_pages(10..PAGES_READ_ON_THREADS, 4)
        .expect("pages");
    assert_eq!(doc.read_aheads.load(std::sync::atomic::Ordering::Relaxed), 0);
}

/// The running-artifact signatures and the hyphenated vocabulary are
/// read again under the new options when the mode changes.
#[test]
fn test_a_new_running_artifact_mode_forgets_the_signatures_and_the_vocabulary() {
    let mut doc = PdfDocument::from_bytes(book(8)).expect("parse");
    doc.extract_text(3).expect("text");
    assert!(doc.running_artifact_signatures.lock_or_recover().is_some());
    doc.set_page_read_options(
        crate::page_read_options::PageReadOptions::default()
            .with_running_artifacts(crate::page_read_options::RunningArtifacts::Off),
    );
    assert!(doc.running_artifact_signatures.lock_or_recover().is_none());
    assert!(doc.hyphenated_vocabulary.lock_or_recover().is_none());
}

/// Pages whose first line ends `co-` before `operate`, the word the
/// other pages draw whole as `co-operate` mid-line: the document's own
/// spelling decides how the line-end hyphen joins.
fn cooperating_book(pages: usize) -> Vec<u8> {
    let font_obj = 3 + 2 * pages;
    let kids: String = (0..pages).map(|i| format!("{} 0 R ", 3 + 2 * i)).collect();
    let mut bodies = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>"),
    ];
    for i in 0..pages {
        bodies.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
                 /Resources << /Font << /F1 {font_obj} 0 R >> >> >>",
            4 + 2 * i
        ));
        let content = format!(
            "BT /F1 9 Tf 72 760 Td (A Running Head Of The Volume) Tj ET \
                 BT /F1 11 Tf 14 TL 72 700 Td (Page {n} asks the teams to co-) Tj \
                 (operate on the plan, and they co-operate well on it.) ' \
                 (A closing line of the paragraph on the page.) ' ET \
                 BT /F1 9 Tf 300 40 Td ({n}) Tj ET",
            n = i + 1
        );
        bodies.push(stream(&content));
    }
    bodies.push(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    );
    build_pdf(&bodies)
}

/// Lazily, the first page read keeps the result it was read with once a
/// second page has looked at the document: its text and its Markdown,
/// running heads stripped, read again are what they were.
#[test]
fn test_a_lazy_first_page_reads_again_as_it_was_read_first() {
    let options = crate::converters::ConversionOptions {
        strip_running_headers_footers: true,
        ..Default::default()
    };
    let lazy = PdfDocument::from_bytes(cooperating_book(8))
        .expect("parse")
        .with_page_read_options(
            crate::page_read_options::PageReadOptions::default()
                .with_running_artifacts(crate::page_read_options::RunningArtifacts::Lazy),
        );
    let text = lazy.extract_text(2).expect("text");
    let markdown = lazy.to_markdown(2, &options).expect("markdown");
    lazy.extract_text(5).expect("text");
    lazy.to_markdown(5, &options).expect("markdown");
    assert!(lazy.running_artifact_signatures.lock_or_recover().is_some());
    assert_eq!(lazy.extract_text(2).expect("text"), text);
    assert_eq!(lazy.to_markdown(2, &options).expect("markdown"), markdown);
    // The premise: the document-wide look changes the page.
    let whole = PdfDocument::from_bytes(cooperating_book(8)).expect("parse");
    assert_ne!(whole.to_markdown(2, &options).expect("markdown"), markdown);
}

fn span_walks(doc: &PdfDocument) -> usize {
    doc.raw_span_extractions
        .load(std::sync::atomic::Ordering::Relaxed)
}

/// The first page read of a document the pass reads on threads keeps the
/// pages the pass read, glyphs included, within its cap: the page asked
/// for is served from what the pass read, and so is each page asked for
/// after it, none walked a second time. It kept the page asked for alone,
/// and a page-after-page read walked every other page twice.
#[test]
fn test_the_first_page_read_of_a_long_document_keeps_the_pages_the_pass_read() {
    let pages = PAGES_READ_ON_THREADS;
    let _cores = cores_for_the_pass(4);
    let doc = PdfDocument::from_bytes(book(pages)).expect("parse");
    let text = doc.extract_text(5).expect("text");
    assert!(text.contains("Body line one of page 6"), "{text}");
    assert!(
        doc.extract_spans(5)
            .expect("spans")
            .iter()
            .any(|s| s.text.contains("Running Head") && s.artifact_type.is_some()),
        "the running head is found"
    );
    {
        let kept = doc.running_artifact_pass_spans.lock_or_recover();
        assert!(!kept.contains_key(&5), "the page asked for was handed over");
        assert_eq!(kept.len(), pages - 1, "the pass kept the pages it read");
    }
    assert_eq!(span_walks(&doc), pages, "the pass walks each page once, page 5 not again");
    for p in 0..pages {
        doc.extract_text(p).expect("text");
    }
    assert_eq!(span_walks(&doc), pages, "no page is walked again when it is read");
    assert_eq!(
        doc.stamp_char_walks
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
}

/// A long document read page after page walks each page once: the pass
/// keeps the pages it reads, and each read is served from them, so there
/// is nothing left to read ahead. It kept the first page alone and read
/// the rest ahead again on threads, two walks of every page but the
/// first. The pages read as they do when asked for last to first.
#[test]
fn test_a_long_document_read_page_after_page_walks_each_page_once() {
    let pages = PAGES_READ_ON_THREADS;
    let _cores = cores_for_the_pass(4);
    let bytes = book(pages);
    let doc = PdfDocument::from_bytes(bytes.clone()).expect("parse");
    let mut forward: Vec<String> = (0..2).map(|p| doc.extract_text(p).expect("text")).collect();
    assert!(
        doc.running_artifact_pass_spans
            .lock_or_recover()
            .contains_key(&2),
        "the page after the second one read is kept"
    );
    forward.extend((2..pages).map(|p| doc.extract_text(p).expect("text")));
    assert_eq!(span_walks(&doc), pages, "each page is walked once");
    assert_eq!(doc.read_aheads.load(std::sync::atomic::Ordering::Relaxed), 0);
    assert_eq!(
        doc.stamp_char_walks
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    let alone = PdfDocument::from_bytes(bytes).expect("parse");
    let mut backward: Vec<String> = (0..pages)
        .rev()
        .map(|p| alone.extract_text(p).expect("text"))
        .collect();
    backward.reverse();
    assert_eq!(forward, backward);
}

/// What the pass keeps stays within its cap: it keeps the pages it reads
/// in page order until the cap, and lets the rest go, so the pages kept
/// are the ones a page-after-page read asks for next. Pages past the cap
/// are read again when asked for; the text is the same as read last to
/// first.
#[test]
fn test_what_the_pass_keeps_stays_within_its_cap_and_holds_the_pages_next_in_line() {
    struct Cap;
    impl Drop for Cap {
        fn drop(&mut self) {
            PASS_RETAIN_BYTES_FOR_TESTS.with(|c| c.set(None));
        }
    }
    let pages = PAGES_READ_ON_THREADS;
    let _cores = cores_for_the_pass(4);
    let bytes = book(pages);
    // About four pages' worth, measured on the document kept whole.
    let whole = PdfDocument::from_bytes(bytes.clone()).expect("parse");
    whole.extract_text(0).expect("text");
    let per_page = whole.running_artifact_pass_bytes() / (pages - 1).max(1);
    assert!(per_page > 0, "the pass keeps the pages it reads");
    let cap = 4 * per_page + per_page / 2;
    PASS_RETAIN_BYTES_FOR_TESTS.with(|c| c.set(Some(cap)));
    let _cap = Cap;
    let doc = PdfDocument::from_bytes(bytes.clone()).expect("parse");
    let mut forward = Vec::new();
    for p in 0..pages {
        forward.push(doc.extract_text(p).expect("text"));
        assert!(
            doc.running_artifact_pass_bytes() <= cap,
            "after page {p} the pass holds {} bytes against a cap of {cap}",
            doc.running_artifact_pass_bytes()
        );
        if p == 0 {
            let kept = doc.running_artifact_pass_spans.lock_or_recover();
            assert!(
                (1..=3).all(|next| kept.contains_key(&next)),
                "the pages next in line are kept"
            );
            assert!(!kept.contains_key(&(pages - 1)), "the last page is past the cap");
        }
    }
    let alone = PdfDocument::from_bytes(bytes).expect("parse");
    let mut backward: Vec<String> = (0..pages)
        .rev()
        .map(|p| alone.extract_text(p).expect("text"))
        .collect();
    backward.reverse();
    assert_eq!(forward, backward);
}

/// A whole-document read asks for every page: the pages the pass reads,
/// glyphs included, are the pages the read is served, within the bound,
/// and no page is walked twice. The text is the text of the pages read
/// last to first, which reads nothing ahead.
#[test]
fn test_a_whole_document_read_walks_each_page_once() {
    let pages = PAGES_READ_ON_THREADS;
    let bytes = book(pages);
    let _cores = cores_for_the_pass(4);
    let doc = PdfDocument::from_bytes(bytes.clone()).expect("parse");
    let whole = doc.extract_all_text().expect("text");
    assert_eq!(span_walks(&doc), pages, "each page is walked once");
    assert_eq!(
        doc.stamp_char_walks
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    let doc = PdfDocument::from_bytes(bytes.clone()).expect("parse");
    let markdown = doc
        .to_markdown_all_parallel(&crate::converters::ConversionOptions::default(), 4)
        .expect("markdown");
    assert!(markdown.contains("Body line one of page 7"), "{markdown}");
    assert_eq!(span_walks(&doc), pages, "each page is walked once on threads too");
    let alone = PdfDocument::from_bytes(bytes).expect("parse");
    let mut backward: Vec<String> = (0..pages)
        .rev()
        .map(|p| alone.extract_text(p).expect("text"))
        .collect();
    backward.reverse();
    assert_eq!(whole.split('\x0c').collect::<Vec<_>>(), backward);
}

/// The running heads a whole-document read finds are the ones a read of
/// one page finds: keeping the pages the pass reads changes what is
/// kept, not what the pass reads or decides.
#[test]
fn test_a_whole_document_read_finds_the_running_heads_one_page_finds() {
    let pages = PAGES_READ_ON_THREADS;
    let _cores = cores_for_the_pass(4);
    let table = |doc: &PdfDocument| {
        let map = doc
            .ensure_running_artifact_signatures()
            .expect("signatures");
        let mut rows: Vec<(String, Vec<(usize, [u32; 4])>, bool, bool)> = map
            .iter()
            .map(|(k, v)| {
                let occ = v
                    .occurrences
                    .iter()
                    .map(|(p, r)| {
                        (
                            *p,
                            [
                                r.x.to_bits(),
                                r.y.to_bits(),
                                r.width.to_bits(),
                                r.height.to_bits(),
                            ],
                        )
                    })
                    .collect();
                (k.clone(), occ, v.overlay, v.inferred)
            })
            .collect();
        rows.sort();
        rows
    };
    let whole = PdfDocument::from_bytes(book(pages)).expect("parse");
    whole.extract_all_text().expect("text");
    let one = PdfDocument::from_bytes(book(pages)).expect("parse");
    one.extract_text(5).expect("text");
    let found = table(&whole);
    assert!(!found.is_empty(), "the running head is found");
    assert_eq!(found, table(&one));
}

/// A caller reading pages on threads of its own is not read ahead of:
/// each thread reads the pages it asks for, and they read as a serial
/// loop reads them.
#[test]
fn test_pages_read_on_threads_of_the_caller_read_as_a_serial_loop_reads_them() {
    let pages = PAGES_READ_ON_THREADS;
    let bytes = book(pages);
    let serial = PdfDocument::from_bytes(bytes.clone()).expect("parse");
    let one_by_one: Vec<String> = (0..pages)
        .map(|p| serial.extract_text(p).expect("text"))
        .collect();
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    assert_eq!(doc.extract_text_pages(0..pages, 4).expect("pages"), one_by_one);
}

/// A page that draws one line on the page and then, from below its foot,
/// thousands of lines that run further down (`T*` with a positive leading
/// moves down): only the first line is the page's text.
fn page_running_off_its_foot(lines: usize) -> Vec<u8> {
    let mut content = String::from("BT /F1 9 Tf 9 TL 20 180 Td (The visible line) Tj 0 -400 Td ");
    for _ in 0..lines {
        content.push_str("(a line drawn below the page) ' ");
    }
    content.push_str("ET");
    build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        stream(&content),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ])
}

#[test]
fn test_glyphs_drawn_far_below_the_page_are_not_held_through_the_walk() {
    let lines = 2000;
    let doc = PdfDocument::from_bytes(page_running_off_its_foot(lines)).expect("parse");
    let spans = doc.extract_spans(0).expect("spans");
    let text: String = spans.iter().map(|s| s.text.as_str()).collect();
    assert!(text.contains("The visible line"), "{text}");
    assert!(!text.contains("below the page"), "{text}");
    // The visible line's glyph origins are stamped from the walk.
    let visible = spans
        .iter()
        .find(|s| s.text.contains("visible"))
        .expect("visible span");
    assert_eq!(visible.char_x_offsets.len(), visible.text.chars().count(), "{visible:?}");
    assert_eq!(visible.char_x_offsets[0], 20.0, "the line starts where `Td` put it");
}

#[test]
fn test_a_content_stream_larger_than_the_document_budget_is_decoded_once() {
    let mut content = String::from("BT /F1 12 Tf 20 100 Td (Text) Tj ET\n");
    let filler = "% a comment line that pads the stream past the cache budget\n";
    while content.len() <= DOCUMENT_CACHE_MAX_BYTES {
        content.push_str(filler);
    }
    let pdf = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        stream(&content),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    let first = doc.cached_page_content(0).expect("content");
    let second = doc.cached_page_content(0).expect("content");
    assert!(std::sync::Arc::ptr_eq(&first, &second), "the page's stream was decoded again");
}

#[test]
fn test_threads_sharing_a_cold_document_read_its_pages_for_the_pass_once() {
    let pages = 24;
    let serial = PdfDocument::from_bytes(book(pages)).expect("parse");
    serial.extract_text(0).expect("text");
    let one_run = serial
        .statistics_pages_read
        .load(std::sync::atomic::Ordering::Relaxed);
    assert!(one_run >= pages, "the pass read {one_run} pages");

    let doc = PdfDocument::from_bytes(book(pages)).expect("parse");
    let threads = 8;
    let start = std::sync::Barrier::new(threads);
    let texts: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (doc, start) = (&doc, &start);
                scope.spawn(move || {
                    start.wait();
                    doc.extract_text(t).expect("text")
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("thread"))
            .collect()
    });
    assert_eq!(
        doc.statistics_pages_read
            .load(std::sync::atomic::Ordering::Relaxed),
        one_run,
        "each thread ran the document-wide pass itself"
    );
    for (t, text) in texts.iter().enumerate() {
        assert_eq!(text, &serial.extract_text(t).expect("text"), "page {t}");
    }
}

#[test]
fn test_whole_document_reads_on_threads_equal_the_serial_reads() {
    let pdf = book(12);
    let serial = PdfDocument::from_bytes(pdf.clone()).expect("parse");
    let options = crate::converters::ConversionOptions::default();
    let text = serial.extract_all_text().expect("text");
    let markdown = serial.to_markdown_all(&options).expect("markdown");
    let plain = serial.to_plain_text_all(&options).expect("plain");
    let html = serial.to_html_all(&options).expect("html");
    assert!(text.contains("Body line one of page 12"), "{text}");
    for threads in [0, 2, 4] {
        let doc = PdfDocument::from_bytes(pdf.clone()).expect("parse");
        assert_eq!(doc.extract_all_text_parallel(threads).expect("text"), text);
        let doc = PdfDocument::from_bytes(pdf.clone()).expect("parse");
        assert_eq!(doc.to_markdown_all_parallel(&options, threads).expect("md"), markdown);
        let doc = PdfDocument::from_bytes(pdf.clone()).expect("parse");
        assert_eq!(
            doc.to_plain_text_all_parallel(&options, threads)
                .expect("plain"),
            plain
        );
        let doc = PdfDocument::from_bytes(pdf.clone()).expect("parse");
        assert_eq!(doc.to_html_all_parallel(&options, threads).expect("html"), html);
    }
}

/// [`book`] with a hyphen on every page, so a whole-document read checks
/// every page break for a hyphenated word.
fn hyphenated_book(pages: usize) -> Vec<u8> {
    let pdf = String::from_utf8(book(pages)).expect("ascii");
    let pdf = pdf.replace("(and the second line", "(and the well-kept second line");
    rebuild_streams(&pdf)
}

/// A file written by [`build_pdf`] whose stream contents were edited in
/// place, with its lengths and offsets made right again.
fn rebuild_streams(pdf: &str) -> Vec<u8> {
    let mut bodies = Vec::new();
    let mut rest = pdf;
    while let Some(start) = rest.find(" 0 obj\n") {
        let body_start = start + " 0 obj\n".len();
        let end = rest[body_start..].find("\nendobj\n").expect("endobj") + body_start;
        let body = &rest[body_start..end];
        bodies.push(match body.find("\nstream\n") {
            Some(at) => {
                let content = &body[at + "\nstream\n".len()..body.len() - "\nendstream".len()];
                stream(content)
            },
            None => body.to_string(),
        });
        rest = &rest[end..];
    }
    build_pdf(&bodies)
}

#[test]
fn test_a_whole_document_read_closes_its_hyphens_without_reading_pages_again() {
    let pages = 12;
    let read = |pdf: Vec<u8>| {
        let doc = PdfDocument::from_bytes(pdf).expect("parse");
        // A budget that keeps only the page in hand: what the end of the
        // read needs of earlier pages is not in the caches any more.
        doc.cache_budget.set_max(1);
        let markdown = doc
            .to_markdown_all(&crate::converters::ConversionOptions::default())
            .expect("markdown");
        (markdown, doc.content_interpretations())
    };
    let (plain, plain_reads) = read(book(pages));
    let (markdown, reads) = read(hyphenated_book(pages));
    assert!(!plain.contains("well-kept") && markdown.contains("well-kept"), "{markdown}");
    assert_eq!(
        reads, plain_reads,
        "checking the page breaks for hyphenated words read pages again"
    );
}

#[test]
fn test_a_whole_document_read_on_threads_reports_the_warnings_of_a_serial_read() {
    // Every page names a font its resources do not hold.
    let pages = 10;
    let pdf = String::from_utf8(book(pages))
        .expect("ascii")
        .replace("BT /F1 11 Tf", "BT /F9 11 Tf");
    let pdf = rebuild_streams(&pdf);
    let warnings = |threads: usize| {
        let doc = PdfDocument::from_bytes(pdf.clone()).expect("parse");
        doc.extract_all_text_parallel(threads).expect("text");
        let mut seen: Vec<(String, Option<usize>, String)> = doc
            .structured_warnings()
            .into_iter()
            .map(|w| (w.category.as_str().to_string(), w.page, w.message))
            .collect();
        seen.sort();
        seen
    };
    let serial = warnings(1);
    assert!(!serial.is_empty(), "the missing font is reported");
    assert_eq!(warnings(4), serial);
}

#[test]
fn test_a_whole_document_read_on_threads_interprets_each_page_at_most_twice() {
    let pages = 12;
    let doc = PdfDocument::from_bytes(book(pages)).expect("parse");
    let serial = PdfDocument::from_bytes(book(pages)).expect("parse");
    assert_eq!(
        doc.extract_all_text_parallel(4).expect("text"),
        serial.extract_all_text().expect("text")
    );
    assert!(
        doc.content_interpretations() <= 2 * pages,
        "{} interpretations of {pages} pages",
        doc.content_interpretations()
    );
}

/// Each page has the resources its ancestor states as its own (§7.7.3.4): of pages that share
/// large ones only as many are kept as fit, and the others are read again, the same.
#[test]
fn test_the_pages_kept_take_a_bounded_size_however_much_they_inherit() {
    let pages = 200;
    let kids: String = (0..pages).map(|i| format!("{} 0 R ", 3 + i)).collect();
    let shared: String = (0..1000).map(|i| format!("/Name{i} {i} ")).collect();
    let mut bodies = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!(
            "<< /Type /Pages /Kids [{kids}] /Count {pages} /MediaBox [0 0 9 9] \
             /Resources << /Properties << {shared} >> >> >>"
        ),
    ];
    bodies.extend((0..pages).map(|i| format!("<< /Type /Page /Parent 2 0 R /UserUnit {i} >>")));
    let pdf = build_pdf(&bodies);
    let doc = PdfDocument::from_bytes(pdf.clone()).expect("opens");
    let resources = doc.load_object(ObjectRef::new(2, 0)).expect("the node");
    let resources = resources.as_dict().and_then(|d| d.get("Resources"));
    for _ in 0..2 {
        for i in 0..pages {
            let page = doc.page_object(i).expect("the page");
            let dict = page.as_dict().expect("a dictionary");
            assert_eq!(dict.get("UserUnit"), Some(&Object::Integer(i as i64)));
            assert_eq!(dict.get("Resources"), resources);
            assert_eq!(dict.len(), 5);
        }
    }
    let kept = doc.page_cache.lock_or_recover();
    assert!(kept.len() > 1 && kept.len() < pages, "{} pages", kept.len());
    assert!(kept.bytes() <= MAX_PAGE_CACHE_BYTES, "{} bytes", kept.bytes());
}

/// A page asks for its own beads (§12.4.3), not for all of the document.
#[test]
fn test_the_beads_of_a_page_are_found_by_the_page() {
    let bead = |next: u32, page: u32, x: u32| {
        format!("<< /Type /Bead /N {next} 0 R /P {page} 0 R /R [{x} 10 {} 20] >>", x + 5)
    };
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 99 99] >>".to_string();
    let doc = PdfDocument::from_bytes(build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R /Threads [6 0 R] >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_string(),
        page.clone(),
        page.clone(),
        page,
        "<< /Type /Thread /F 7 0 R >>".to_string(),
        bead(8, 3, 40),
        bead(9, 5, 60),
        bead(7, 3, 20),
    ]))
    .unwrap();
    let area = |x: f32| crate::geometry::Rect::new(x, 10.0, 5.0, 10.0);
    let expected = HashMap::from([(0, vec![area(40.0), area(20.0)]), (2, vec![area(60.0)])]);
    assert_eq!(*doc.article_beads_by_page(), expected);
}

/// A string that is not closed would take in the objects after it, up to a stray
/// parenthesis: each of many such objects ends before the header of the next one.
#[test]
fn test_objects_with_unclosed_strings_do_not_read_one_another() {
    let count = 2_000u32;
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [] /Count 0 >>".to_string(),
    ];
    objects.extend((0..count).map(|_| "<< /A (b( >>".to_string()));
    objects.push(format!("<< >> {}", ")".repeat(4_096)));
    let doc = PdfDocument::from_bytes(build_pdf(&objects)).unwrap();
    for id in 3..3 + count {
        let object = doc.load_object(ObjectRef::new(id, 0)).unwrap();
        assert!(object.as_dict().is_some(), "object {id}");
    }
    assert_eq!(doc.bytes_past_values.lock_or_recover().bytes, 0);
}

/// What one reading raises within another of the same document is told once, in its place.
#[test]
fn test_a_reading_within_another_keeps_the_order_of_the_warnings() {
    use crate::extractors::warnings::{push_global_warning_once, report_content_skipped, Warning};
    let once = || {
        push_global_warning_once(0x6f6e_6365, || Warning {
            category: crate::extractors::warnings::WarningCategory::ContentSkipped,
            page: None,
            message: "once".to_string(),
            spec_section: None,
        });
    };
    let messages = |doc: &PdfDocument| -> Vec<String> {
        let warnings = doc.structured_warnings().into_iter();
        warnings.map(|warning| warning.message).collect()
    };
    let document = || {
        let catalog = "<< /Type /Catalog /Pages 2 0 R >>".to_string();
        let pages = "<< /Type /Pages /Kids [] /Count 0 >>".to_string();
        PdfDocument::from_bytes(build_pdf(&[catalog, pages])).expect("document")
    };
    let (read, other) = (document(), document());
    {
        let _outer = read.sink_scope();
        report_content_skipped("first".to_string());
        once();
        {
            let _inner = read.sink_scope();
            report_content_skipped("second".to_string());
            once();
        }
        {
            let _of_another = other.sink_scope();
            report_content_skipped("of another".to_string());
            let _again = read.sink_scope();
            report_content_skipped("within another".to_string());
        }
        report_content_skipped("third".to_string());
    }
    assert_eq!(messages(&read), ["within another", "first", "once", "second", "third"]);
    assert_eq!(messages(&other), ["of another"]);
}
