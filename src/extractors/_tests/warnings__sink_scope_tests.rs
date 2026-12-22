use super::*;

#[test]
fn test_a_cap_warning_raised_after_the_mark_takes_the_page() {
    let _ = drain_global_warnings();
    let cap = |page: Option<usize>| Warning {
        category: WarningCategory::OperatorCapExceeded,
        page,
        message: format!("cap {page:?}"),
        spec_section: None,
    };
    push_global_warning(cap(None));
    let start = global_warning_len();
    push_global_warning(cap(Some(9)));
    push_global_warning(Warning {
        category: WarningCategory::SpecViolation,
        page: None,
        message: "other".into(),
        spec_section: None,
    });
    push_global_warning(Warning {
        message: "later cap".into(),
        ..cap(None)
    });
    attribute_operator_cap_since(start, 3);
    let pages: Vec<Option<usize>> = drain_global_warnings().iter().map(|w| w.page).collect();
    // Before the mark: untouched. A cap that named a page keeps it; a
    // warning of another kind keeps none; the later cap gains page 3.
    assert_eq!(pages, vec![None, Some(9), None, Some(3)]);
}

fn w(msg: &str) -> Warning {
    Warning {
        category: WarningCategory::SpecViolation,
        page: None,
        message: msg.to_string(),
        spec_section: None,
    }
}

/// Two readers running at once must not collect each other's warnings.
///
/// The sink was process-wide and the drain is first-caller-wins, so
/// whichever document asked first took the other's tail and reported it
/// against the wrong file.
#[test]
fn one_thread_does_not_drain_anothers_warnings() {
    let _ = drain_global_warnings();
    push_global_warning(w("belongs to the main thread"));

    let other = std::thread::spawn(|| {
        push_global_warning(w("belongs to the spawned thread"));
        drain_global_warnings()
    })
    .join()
    .expect("thread");

    assert_eq!(other.len(), 1, "the other thread saw {other:?}");
    assert_eq!(other[0].message, "belongs to the spawned thread");

    let mine = drain_global_warnings();
    assert_eq!(mine.len(), 1, "this thread saw {mine:?}");
    assert_eq!(mine[0].message, "belongs to the main thread");
}

/// A repeated warning is recorded once, not once per occurrence.
#[test]
fn test_identical_warning_is_not_recorded_repeatedly() {
    let _ = drain_global_warnings();
    for _ in 0..50 {
        push_global_warning(w("one malformed font, warned per glyph"));
    }
    assert_eq!(drain_global_warnings().len(), 1);
}

/// A reader that never drains does not grow without bound, and is told
/// how many were dropped rather than silently losing them.
#[test]
fn test_push_once_keeps_one_copy_however_far_back_and_is_bounded() {
    let sink = WarningSink::new();
    sink.push_once(w("first"));
    for i in 0..100 {
        sink.push_once(w(&format!("between {i}")));
    }
    sink.push_once(w("first"));
    let held = sink.snapshot();
    assert_eq!(held.iter().filter(|x| x.message == "first").count(), 1);

    let start = crate::test_clock::thread_cpu();
    for i in 0..MAX_SINK_ENTRIES * 20 {
        sink.push_once(w(&format!("distinct {i}")));
    }
    let held = sink.snapshot();
    assert_eq!(held.len(), MAX_SINK_ENTRIES + 1, "capped, plus one entry saying so");
    assert!(held.last().unwrap().message.contains("were dropped"));
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(start) < std::time::Duration::from_secs(5),
        "{:?}",
        crate::test_clock::thread_cpu().saturating_sub(start)
    );
}

#[test]
fn test_push_once_reports_again_after_the_warnings_were_taken() {
    let sink = WarningSink::new();
    sink.push_once(w("same"));
    assert_eq!(sink.take().len(), 1);
    sink.push_once(w("same"));
    assert_eq!(sink.snapshot().len(), 1);
    sink.clear();
    sink.push_once(w("same"));
    assert_eq!(sink.snapshot().len(), 1);
}

#[test]
fn test_sink_is_bounded_and_reports_what_it_dropped() {
    let _ = drain_global_warnings();
    for i in 0..MAX_SINK_ENTRIES + 25 {
        push_global_warning(w(&format!("distinct {i}")));
    }
    let out = drain_global_warnings();
    assert_eq!(out.len(), MAX_SINK_ENTRIES + 1, "capped, plus one sentinel");
    assert!(
        out.last()
            .expect("sentinel")
            .message
            .contains("were dropped"),
        "the drop must be reported, not silent: {:?}",
        out.last()
    );
}
