/// However its warnings arrive, a document keeps the cap and one entry that
/// says the rest were dropped.
#[test]
fn test_a_document_keeps_a_bounded_number_of_warnings() {
    let numbered = |k: usize| Warning {
        category: WarningCategory::Font,
        page: Some(k),
        message: format!("warning {k}"),
        spec_section: None,
    };
    let last = format!("further diagnostics were dropped after the {MAX_SINK_ENTRIES}-entry cap");
    let ways: [fn(&WarningSink, Warning); 3] = [
        WarningSink::push,
        WarningSink::push_once,
        |sink, warning| sink.extend([warning]),
    ];
    for add in ways {
        let sink = WarningSink::new();
        (0..MAX_SINK_ENTRIES + 20).for_each(|k| add(&sink, numbered(k)));
        let kept = sink.snapshot();
        assert_eq!(kept.len(), MAX_SINK_ENTRIES + 1);
        assert_eq!(kept[MAX_SINK_ENTRIES - 1].message, numbered(MAX_SINK_ENTRIES - 1).message);
        assert_eq!(kept[MAX_SINK_ENTRIES].message, last);
    }
}

/// A recording is bounded as a sink is: a computation that raises far
/// more distinct warnings than a sink keeps records the cap and one entry
/// saying the rest were dropped.
#[test]
fn test_a_recording_keeps_no_more_warnings_than_a_sink_keeps() {
    let sink = WarningSink::new();
    let ((), kept) = recording_warnings(|| {
        for k in 0..3 * MAX_SINK_ENTRIES {
            sink.push(Warning {
                category: WarningCategory::ContentSkipped,
                page: Some(k),
                message: format!("warning {k}"),
                spec_section: None,
            });
        }
    });
    assert_eq!(kept.len(), MAX_SINK_ENTRIES + 1);
    assert!(kept[MAX_SINK_ENTRIES].1.message.contains("dropped"), "{:?}", kept.last());
    assert_eq!(
        kept[MAX_SINK_ENTRIES - 1].1.message,
        format!("warning {}", MAX_SINK_ENTRIES - 1)
    );
}

/// A recording holds every warning a sink kept under it, the thread's and
/// a document's, a repeat the sink left out not again, and nothing raised
/// after it.
#[test]
fn test_a_recording_holds_each_warning_raised_while_it_runs() {
    let w = |m: &str| Warning {
        category: WarningCategory::ContentSkipped,
        page: Some(1),
        message: m.to_string(),
        spec_section: None,
    };
    let sink = WarningSink::new();
    let _ = drain_global_warnings();
    let ((), kept) = recording_warnings(|| {
        push_global_warning(w("thread"));
        push_global_warning(w("thread"));
        sink.push(w("document"));
        sink.push(w("document"));
        let ((), inner) = recording_warnings(|| sink.push_once(w("once")));
        assert_eq!(inner.len(), 1);
    });
    sink.push(w("after"));
    let raised: Vec<(RaisedTo, String)> = kept.into_iter().map(|(t, w)| (t, w.message)).collect();
    assert_eq!(
        raised,
        vec![
            (RaisedTo::Thread, "thread".to_string()),
            (RaisedTo::Document, "document".to_string()),
            (RaisedTo::DocumentOnce, "once".to_string()),
        ]
    );
    let _ = drain_global_warnings();
}

/// The message of a once-per-key warning is built on the first call only,
/// and again after the sink is drained (the next document).
#[test]
fn test_a_once_per_key_warning_is_built_once_until_drained() {
    let _ = super::drain_global_warnings();
    let mut built = 0;
    let report = |built: &mut u32| {
        super::push_global_warning_once(7, || {
            *built += 1;
            super::Warning {
                category: super::WarningCategory::SpecViolation,
                page: None,
                message: "bad".into(),
                spec_section: None,
            }
        });
    };
    for _ in 0..50 {
        report(&mut built);
    }
    assert_eq!(built, 1);
    let _ = super::drain_global_warnings();
    report(&mut built);
    assert_eq!(built, 2);
    let _ = super::drain_global_warnings();
}

/// A panic inside the scope leaves the thread's setting as it was.
#[test]
fn test_a_panic_in_the_thread_sink_scope_restores_the_setting() {
    assert!(!super::document_warnings_go_to_thread_sink());
    let caught = std::panic::catch_unwind(|| {
        super::with_document_warnings_on_thread_sink(|| panic!("a page panics"))
    });
    assert!(caught.is_err());
    assert!(!super::document_warnings_go_to_thread_sink());
}

use super::*;

#[test]
fn sink_starts_empty() {
    let sink = WarningSink::new();
    assert!(sink.is_empty());
    assert_eq!(sink.len(), 0);
    assert_eq!(sink.snapshot().len(), 0);
}

#[test]
fn push_and_snapshot() {
    let sink = WarningSink::new();
    sink.push(Warning {
        category: WarningCategory::ToUnicodeMissing,
        page: Some(0),
        message: "Type0 font 'X' has no ToUnicode entry!".into(),
        spec_section: Some("9.10.2"),
    });
    assert_eq!(sink.len(), 1);
    let snap = sink.snapshot();
    assert_eq!(snap[0].category, WarningCategory::ToUnicodeMissing);
    assert_eq!(snap[0].page, Some(0));
    assert!(snap[0].message.contains("ToUnicode"));
}

#[test]
fn category_as_str_stable() {
    assert_eq!(WarningCategory::SpecViolation.as_str(), "spec_violation");
    assert_eq!(WarningCategory::ToUnicodeMissing.as_str(), "to_unicode_missing");
    assert_eq!(WarningCategory::OperatorCapExceeded.as_str(), "operator_cap_exceeded");
}

#[test]
fn clear_resets() {
    let sink = WarningSink::new();
    sink.push(Warning {
        category: WarningCategory::SpecViolation,
        page: None,
        message: "x".into(),
        spec_section: None,
    });
    assert_eq!(sink.len(), 1);
    sink.clear();
    assert!(sink.is_empty());
}

#[test]
fn warning_serializes_to_json() {
    let w = Warning {
        category: WarningCategory::SpecViolation,
        page: Some(0),
        message: "No newline after stream keyword".into(),
        spec_section: Some("7.3.8.1"),
    };
    let json = serde_json::to_string(&w).unwrap();
    assert!(json.contains("\"category\":\"spec_violation\""));
    assert!(json.contains("\"page\":0"));
    assert!(json.contains("\"spec_section\":\"7.3.8.1\""));
}

#[test]
fn sink_thread_safe() {
    use std::sync::Arc;
    use std::thread;

    let sink = Arc::new(WarningSink::new());
    let mut handles = Vec::new();
    for i in 0..10 {
        let s = sink.clone();
        handles.push(thread::spawn(move || {
            s.push(Warning {
                category: WarningCategory::Font,
                page: Some(i),
                message: format!("font warning {}", i),
                spec_section: None,
            });
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(sink.len(), 10);
}

/// What is raised while the document's list is full is recorded, so a result
/// that is kept and served after the list was emptied reports it.
#[test]
fn test_a_recording_holds_what_a_full_document_does_not_keep() {
    let numbered = |k: usize| Warning {
        category: WarningCategory::Font,
        page: Some(k),
        message: format!("warning {k}"),
        spec_section: None,
    };
    let sink = WarningSink::new();
    (0..MAX_SINK_ENTRIES).for_each(|k| sink.push(numbered(k)));
    let ((), kept) = recording_warnings(|| {
        sink.push(numbered(5000));
        sink.push_once(numbered(5001));
    });
    let kept: Vec<_> = kept.into_iter().map(|(to, w)| (to, w.message)).collect();
    assert_eq!(
        kept,
        [
            (RaisedTo::Document, "warning 5000".to_string()),
            (RaisedTo::DocumentOnce, "warning 5001".to_string()),
        ]
    );
}
