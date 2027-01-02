//! Structured warning surface.
//!
//! `PdfDocument::flatten_warnings()` returns the warnings raised since
//! the document was opened, as a list of structured `Warning` records.
//! Callers who want diagnostics as data (rather than stderr text from
//! `log::warn!`) opt in to this surface. The existing `log::warn!`
//! calls continue to fire so the `setup_logging(level="WARNING")`
//! shape keeps working.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use std::sync::Mutex;

/// A single structured warning raised during PDF processing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Warning {
    /// The category — used by callers to filter.
    pub category: WarningCategory,
    /// The page index the warning was raised on, if any. `None` means
    /// the warning is document-scoped (xref recovery, trailer parse,
    /// etc.).
    pub page: Option<usize>,
    /// Free-form message. Matches the `log::warn!` strings to
    /// preserve grep-ability for users transitioning off the stderr
    /// noise.
    pub message: String,
    /// PDF spec section the warning references, when applicable.
    /// E.g. "7.3.8.1" for the stream-keyword newline violation.
    pub spec_section: Option<&'static str>,
}

/// Coarse-grained category for filtering. Each maps to a target in
/// `log::warn!` calls — `pdf_oxide::parser`, `pdf_oxide::fonts`,
/// `pdf_oxide::content`, etc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum WarningCategory {
    /// PDF spec violations during xref / stream / content-stream parsing.
    /// E.g. "SPEC VIOLATION: No newline after stream keyword".
    SpecViolation,
    /// Font has no `ToUnicode` entry; falling back to AGL / CID-as-
    /// Unicode chain.
    ToUnicodeMissing,
    /// Xref table corrupt; reconstructing from `obj`/`endobj` scan.
    XrefRecovery,
    /// Content stream exceeded `MAX_OPERATORS` cap; truncating.
    OperatorCapExceeded,
    /// Type 3 font detected — may require special glyph name mapping.
    Type3Font,
    /// Unexpected EOF while reading an object header / body.
    EofPremature,
    /// Encryption / decryption related warning.
    Encryption,
    /// Other font warnings (DescendantFonts inline-dict fallback, etc.).
    Font,
    /// Layout / reading-order warnings.
    Layout,
    /// Content was changed to meet a limit or a policy (for instance ink
    /// reduced to fit a total area coverage), not left out.
    ContentChanged,
    /// A glyph produced no rendered output while the cursor still advanced,
    /// so the page renders with an invisible gap.
    GlyphDropped,
    /// A page carries no extractable text layer and looks like a scan, so
    /// extraction returns nothing for it and OCR is what would recover it.
    ///
    /// Raised instead of writing that sentence into the extracted content:
    /// the caller decides whether to surface it, where, and in what language.
    NoTextLayer,
    /// An image was not embedded in the converted output because its encoded
    /// size exceeds the inline-image cap.
    ///
    /// Raised instead of writing an HTML comment into the markdown: the
    /// content is what the page draws, and a note about why the library
    /// declined to inline something is a diagnostic about the library.
    ImageSuppressed,
    /// An image was rejected before decoding because its filter parameters
    /// contradict the image's own dimensions.
    ///
    /// ISO 32000-1:2008 Table 11 (`docs/spec/pdf.md:2692`) calls CCITT
    /// `/Columns` "the width of the image in pixels" and `/Rows` "the height of
    /// the image in scan lines" — the same quantities as the XObject's `/Width`
    /// and `/Height` — so a disagreement is a malformed file rather than a
    /// legal variation. An earlier report measured an **800-byte** PDF driving a 1,493 MB
    /// allocation through exactly that disagreement.
    ///
    /// Raised rather than left silent because the alternative is an image that
    /// is simply absent from the extracted output, which the caller cannot tell
    /// apart from a page that never had one.
    ImageRejected,
    /// Content the file holds was left out of the output — a page-tree
    /// branch or a form XObject extraction had to skip — or left out of the
    /// rendered output, or drawn with a substitute: an image that could not be decoded, a malformed
    /// form XObject, a form, pattern or soft mask cut off at the nesting limit
    /// a self-referential file forces, or a colour function or colour space
    /// the file names but the specification does not define. The rest of the
    /// page renders; the message names what is missing or replaced.
    ContentSkipped,
    /// OCR was asked for a language whose models are not on disk, so the
    /// page was recognised with another language's models or not at all.
    /// Raised rather than switching models in silence: text recognised by
    /// the wrong script's model is plausible and wrong.
    OcrModelMissing,
    /// A form XObject's `/Resources` entry is present but does not resolve
    /// to a dictionary (a reference to an undefined object, which ISO
    /// 32000-1 §7.3.10 makes the null object, or a value of another type).
    ///
    /// The form is extracted with the resources of the page or form that
    /// draws it, the way a form with no `/Resources` entry is (§7.8.3), so
    /// fonts and nested XObjects the broken entry would have named are
    /// looked up in the enclosing scope instead.
    ResourcesUnresolved,
    /// A font a resource dictionary names could not be built, so text shown
    /// with it has no widths or encoding of its own.
    FontLoadFailed,
}

impl WarningCategory {
    /// Stable kebab-case string for cross-binding consumption.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SpecViolation => "spec_violation",
            Self::ToUnicodeMissing => "to_unicode_missing",
            Self::XrefRecovery => "xref_recovery",
            Self::OperatorCapExceeded => "operator_cap_exceeded",
            Self::Type3Font => "type3_font",
            Self::EofPremature => "eof_premature",
            Self::Encryption => "encryption",
            Self::Font => "font",
            Self::Layout => "layout",
            Self::GlyphDropped => "glyph_dropped",
            Self::NoTextLayer => "no_text_layer",
            Self::ImageSuppressed => "image_suppressed",
            Self::ResourcesUnresolved => "resources_unresolved",
            Self::FontLoadFailed => "font_load_failed",
            Self::ImageRejected => "image_rejected",
            Self::ContentSkipped => "content_skipped",
            Self::ContentChanged => "content_changed",
            Self::OcrModelMissing => "ocr_model_missing",
        }
    }
}

/// Thread-safe sink for warnings raised during a single `PdfDocument`
/// lifetime. Backed by a `Mutex<Vec<Warning>>` so multi-threaded usage
/// (e.g. parallel-page extraction) doesn't lose warnings to a data race.
///
/// One sink per document. The document holds it in an `Arc` so worker
/// threads can clone it.
#[derive(Debug, Default)]
pub struct WarningSink {
    warnings: Mutex<Vec<Warning>>,
    /// What [`Self::push_once`] has kept, so asking whether a warning was
    /// already raised costs one lookup, not a scan. Bounded with the sink.
    once: Mutex<std::collections::HashSet<(String, Option<usize>, String)>>,
}

/// global process-wide structured-warning sink for
/// the seven highest-frequency `log::warn!` sites that live in free
/// functions (where `&PdfDocument` is not available to push to a
/// per-document sink). Sites currently routed through this global
/// sink:
///
/// - `src/parser.rs::read_stream_data` (SPEC VIOLATION / Stream
///   /Length mismatch)
/// - `src/content/parser.rs::*` (operator-cap exceeded)
/// - `src/fonts/font_dict.rs::*` (Type0 ToUnicode missing, Type 3
///   font detected)
///
/// Callers retrieve via [`drain_global_warnings`] OR through
/// `PdfDocument::flatten_warnings()` which merges global +
/// per-document warnings.
///
/// The sink is **thread-local**, not process-wide.
///
/// It was process-wide, and the drain is first-caller-wins, so two documents
/// being read at the same time stole each other's warnings: whichever called
/// `structured_warnings()` first collected the other's tail and reported it
/// against the wrong file. libxml2 reached the same conclusion about its
/// global handlers and deprecated them for per-context ones.
///
/// Thread-local scope fixes the case that actually occurs — a pool reading
/// documents in parallel, one per thread. It does not fix two documents read
/// sequentially on one thread where the first never drains; that needs the
/// sink threaded into the producers, which are free functions with no
/// document in scope. The producers are listed above so that work has a
/// starting point.
///
/// Bounded, because a long-lived reader that never drains would otherwise grow
/// without limit: at the cap a single `diagnostics_truncated` entry records
/// how many were dropped rather than the vector continuing to grow.
const MAX_SINK_ENTRIES: usize = 1000;

thread_local! {
    static WARNING_SINK: std::cell::RefCell<Vec<Warning>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static DROPPED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Keys of the warnings already pushed through [`push_global_warning_once`]
    /// since the sink was last drained.
    static REPORTED_ONCE: std::cell::RefCell<std::collections::HashSet<u64>> =
        std::cell::RefCell::new(std::collections::HashSet::new());
}

thread_local! {
    static DOCUMENT_WARNINGS_TO_THREAD_SINK: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Run `f` with warnings a document raises about itself sent to this thread's
/// sink rather than straight onto the document.
///
/// A read that fans pages out to worker threads drains each worker's sink and
/// replays it on the calling thread in page order. A warning written straight
/// onto the shared document would land in whatever order the workers finished,
/// so the same file could report its diagnostics in a different order on each
/// run.
///
/// The previous setting is restored when `f` returns and while a panic in
/// it unwinds: set back by hand, a caught panic left every later document
/// on the thread sending its warnings to the sink.
pub(crate) fn with_document_warnings_on_thread_sink<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DOCUMENT_WARNINGS_TO_THREAD_SINK.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(DOCUMENT_WARNINGS_TO_THREAD_SINK.with(|c| c.replace(true)));
    f()
}

/// Whether [`with_document_warnings_on_thread_sink`] is in force here.
pub(crate) fn document_warnings_go_to_thread_sink() -> bool {
    DOCUMENT_WARNINGS_TO_THREAD_SINK.with(|c| c.get())
}

/// Report a warning once per `key` until the sink is drained (once per
/// operation: each operation that drains the sink starts over), for a defect met on a per-pixel or per-glyph path. The message
/// is built, formatted and logged only the first time, so a repeat costs one
/// hash-set lookup.
pub(crate) fn push_global_warning_once(key: u64, build: impl FnOnce() -> Warning) {
    if !REPORTED_ONCE.with(|seen| seen.borrow_mut().insert(key)) {
        return;
    }
    push_global_warning(build());
}

thread_local! {
    /// Warnings raised on this thread, counted before a repeat or a full sink
    /// drops them.
    static RAISED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// See [`content_left_unread`].
    static LEFT_UNREAD: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// See [`streams_cut`].
    static STREAMS_CUT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn count_one(counter: &'static std::thread::LocalKey<std::cell::Cell<u64>>) {
    counter.with(|n| n.set(n.get().wrapping_add(1)));
}

/// Notes that instructions of a page were not read: a stream of them is
/// damaged, or a limit was reached.
pub(crate) fn note_content_left_unread() {
    count_one(&LEFT_UNREAD);
}

/// How many times this thread left instructions of a page unread: a mark for
/// telling whether some work read them all.
pub(crate) fn content_left_unread() -> u64 {
    LEFT_UNREAD.with(std::cell::Cell::get)
}

/// Notes that a filter gave only the part of a stream before its damage.
pub(crate) fn note_stream_cut() {
    count_one(&STREAMS_CUT);
}

/// How many streams this thread has decoded only in part: a mark for telling
/// whether one was decoded whole.
pub(crate) fn streams_cut() -> u64 {
    STREAMS_CUT.with(std::cell::Cell::get)
}

/// How many warnings this thread has raised, to a document's sink or its own:
/// a mark for telling whether some work raised one.
pub(crate) fn warnings_raised() -> u64 {
    RAISED.with(std::cell::Cell::get)
}

/// Where a recorded warning was raised: this thread's sink, a document's
/// sink, or a document's sink through [`WarningSink::push_once`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RaisedTo {
    Thread,
    Document,
    DocumentOnce,
}

thread_local! {
    /// The warnings raised under each [`recording_warnings`] in force on this
    /// thread, the innermost last.
    static RECORDERS: std::cell::RefCell<Vec<Vec<(RaisedTo, Warning)>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Note `warning`, kept by a sink of kind `to`, in every recording in force
/// on this thread. A recording is bounded as a sink is: past
/// `MAX_SINK_ENTRIES` entries one final entry says that further diagnostics
/// were dropped, and nothing more is kept.
fn record(to: RaisedTo, warning: &Warning) {
    RECORDERS.with(|r| {
        let mut r = r.borrow_mut();
        for kept in r.iter_mut() {
            match kept.len().cmp(&MAX_SINK_ENTRIES) {
                std::cmp::Ordering::Less => kept.push((to, warning.clone())),
                std::cmp::Ordering::Equal => kept.push((
                    RaisedTo::Document,
                    Warning {
                        category: WarningCategory::SpecViolation,
                        page: None,
                        message: format!(
                            "further diagnostics were dropped after the {MAX_SINK_ENTRIES}-entry cap"
                        ),
                        spec_section: None,
                    },
                )),
                std::cmp::Ordering::Greater => {},
            }
        }
    });
}

/// Run `f`, and return with its result every warning a sink kept on this
/// thread while it ran, each with the kind of sink it went to, in order.
/// What a sink left out as a repeat is not recorded; what a document's sink
/// left out because it was full is, for the sink may be empty again by then.
/// A result kept and served again (a page's layout) raises these again, as
/// computing it did. Bounded like a sink (`record`).
pub(crate) fn recording_warnings<R>(f: impl FnOnce() -> R) -> (R, Vec<(RaisedTo, Warning)>) {
    /// Ends the recording, unwinding included.
    struct Ended;
    impl Drop for Ended {
        fn drop(&mut self) {
            RECORDERS.with(|r| {
                r.borrow_mut().pop();
            });
        }
    }
    RECORDERS.with(|r| r.borrow_mut().push(Vec::new()));
    let ended = Ended;
    let out = f();
    let kept = RECORDERS.with(|r| {
        r.borrow_mut()
            .last_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    });
    drop(ended);
    (out, kept)
}

/// Push a structured warning into this thread's sink. Called by
/// free-function log sites that can't access a `&PdfDocument`.
pub fn push_global_warning(warning: Warning) {
    count_one(&RAISED);
    WARNING_SINK.with(|sink| {
        let mut v = sink.borrow_mut();
        if v.len() >= MAX_SINK_ENTRIES {
            DROPPED.with(|d| d.set(d.get() + 1));
            return;
        }
        // Repeats are common — one malformed font warns once per glyph — and a
        // consumer wants to know it happened, not to read it a thousand times.
        if let Some(last) = v.iter_mut().rev().take(16).find(|w| {
            w.category == warning.category && w.page == warning.page && w.message == warning.message
        }) {
            let _ = last;
            return;
        }
        record(RaisedTo::Thread, &warning);
        v.push(warning);
    });
}

/// How many warnings this thread's sink holds: a mark for
/// [`discard_global_warnings_since`].
#[cfg_attr(not(feature = "rendering"), allow(dead_code))]
pub(crate) fn global_warning_mark() -> usize {
    WARNING_SINK.with(|sink| sink.borrow().len())
}

/// Drop the warnings pushed since `mark`. For a second pass over content that
/// was already rendered and reported — the alone pass of a transparency group
/// — whose warnings would only repeat the first pass's.
#[cfg_attr(not(feature = "rendering"), allow(dead_code))]
pub(crate) fn discard_global_warnings_since(mark: usize) {
    WARNING_SINK.with(|sink| sink.borrow_mut().truncate(mark));
}

/// Log and report content that was left out of the output — a page-tree
/// branch, a form XObject or an image skipped so the rest of the document
/// still reads or renders — as a [`WarningCategory::ContentSkipped`] warning.
/// `log::warn!` alone reaches nobody unless the host installed a logger
///the structured warning reaches the document the operation ran on.
pub(crate) fn report_content_skipped(message: String) {
    log::warn!("{message}");
    push_global_warning(Warning {
        category: WarningCategory::ContentSkipped,
        page: None,
        message,
        spec_section: None,
    });
}

/// Drain the process-wide structured-warning sink, returning a snapshot
/// and clearing the underlying storage. Used by
/// `PdfDocument::flatten_warnings` to surface free-function warnings
/// alongside per-document ones.
pub fn drain_global_warnings() -> Vec<Warning> {
    let mut out = WARNING_SINK.with(|sink| std::mem::take(&mut *sink.borrow_mut()));
    REPORTED_ONCE.with(|seen| seen.borrow_mut().clear());
    let dropped = DROPPED.with(|d| d.replace(0));
    if dropped > 0 {
        out.push(Warning {
            category: WarningCategory::SpecViolation,
            page: None,
            message: format!(
                "{dropped} further diagnostics were dropped after the {MAX_SINK_ENTRIES}-entry cap"
            ),
            spec_section: None,
        });
    }
    out
}

/// Snapshot this thread's sink without draining (for tests / observability).
pub fn snapshot_global_warnings() -> Vec<Warning> {
    WARNING_SINK.with(|sink| sink.borrow().clone())
}

/// How many warnings this thread's sink holds.
pub(crate) fn global_warning_len() -> usize {
    WARNING_SINK.with(|sink| sink.borrow().len())
}

/// Give `page` to the operator-cap truncations this thread's sink gained
/// since it held `start` warnings and that name no page. The content-stream
/// parser that raises them knows no page; the caller reading one does.
pub(crate) fn attribute_operator_cap_since(start: usize, page: usize) {
    WARNING_SINK.with(|sink| {
        let mut v = sink.borrow_mut();
        let start = start.min(v.len());
        for w in &mut v[start..] {
            if w.page.is_none() && w.category == WarningCategory::OperatorCapExceeded {
                w.page = Some(page);
            }
        }
    });
}

thread_local! {
    /// The document that this thread's sink is lent to, by its address; 0 for none.
    static LENT_TO: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Lends this thread's sink to the document at address `document`, or to none (0), and gives
/// the one it was lent to before.
pub(crate) fn lend_sink_to(document: usize) -> usize {
    LENT_TO.replace(document)
}

/// Whether this thread's sink is lent to the document at address `document`.
pub(crate) fn sink_is_lent_to(document: usize) -> bool {
    LENT_TO.get() == document
}

/// Put warnings back at the front of this thread's sink.
///
/// Used to restore diagnostics belonging to a document that is mid-flight when
/// another document borrows the thread. Order is preserved so a later drain
/// sees them as they were raised.
pub(crate) fn restore_global_warnings(mut warnings: Vec<Warning>) {
    if warnings.is_empty() {
        return;
    }
    WARNING_SINK.with(|sink| {
        let mut v = sink.borrow_mut();
        warnings.append(&mut v);
        *v = warnings;
    });
}

/// Whether a document's sink takes another entry. The first one refused leaves
/// an entry in its place that says so.
fn has_room(kept: &mut Vec<Warning>) -> bool {
    if kept.len() < MAX_SINK_ENTRIES {
        return true;
    }
    if kept.len() == MAX_SINK_ENTRIES {
        let marker = Warning {
            category: WarningCategory::SpecViolation,
            page: None,
            message: format!(
                "further diagnostics were dropped after the {MAX_SINK_ENTRIES}-entry cap"
            ),
            spec_section: None,
        };
        kept.push(marker);
    }
    false
}

impl WarningSink {
    /// Create an empty sink.
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a new warning. Inexpensive — no `log` macro fired here; the
    /// existing `log::warn!` sites continue to fire on their own. Use
    /// `push_with_log` from the migrated call sites to emit both.
    ///
    /// Bounded like the thread sink: past `MAX_SINK_ENTRIES` entries one
    /// final entry says that further diagnostics were dropped, and nothing
    /// more is kept, so a document read again and again cannot grow the sink
    /// without limit.
    pub fn push(&self, warning: Warning) {
        count_one(&RAISED);
        if let Ok(mut v) = self.warnings.lock() {
            // The same repeat rule as the thread sink: a page's text is
            // extracted by more than one extractor pass, and a font that
            // warns once per pass says the same thing twice. A
            // consumer wants to know it happened, not to read it again.
            let repeat = v.iter().rev().take(16).any(|w| {
                w.category == warning.category
                    && w.page == warning.page
                    && w.message == warning.message
            });
            if !repeat {
                record(RaisedTo::Document, &warning);
                if has_room(&mut v) {
                    v.push(warning);
                }
            }
        }
        // If the mutex was poisoned, silently drop — better than panic.
    }

    /// Add `warning` unless this sink has already kept one of the same
    /// category, page and message through this method, however long ago. For
    /// a condition that is the same each time an API is called again on the
    /// same document, which the repeat rule of [`Self::push`] (the last
    /// sixteen only) would report again and again.
    ///
    /// Bounded as [`Self::push`] is.
    pub fn push_once(&self, warning: Warning) {
        let key = (warning.category.as_str().to_string(), warning.page, warning.message.clone());
        let (Ok(mut v), Ok(mut once)) = (self.warnings.lock(), self.once.lock()) else {
            return;
        };
        if once.contains(&key) {
            return;
        }
        record(RaisedTo::DocumentOnce, &warning);
        if has_room(&mut v) {
            once.insert(key);
            v.push(warning);
        }
    }

    /// Snapshot of all warnings raised so far. Returns owned clones so
    /// the caller can keep them past the document's lifetime.
    pub fn snapshot(&self) -> Vec<Warning> {
        self.warnings.lock().map(|v| v.clone()).unwrap_or_default()
    }

    /// Total warning count.
    pub fn len(&self) -> usize {
        self.warnings.lock().map(|v| v.len()).unwrap_or(0)
    }

    /// True if no warnings have been raised.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clear all warnings. Used by `PdfDocument::reset_warnings()` for
    /// callers who want to track per-operation warnings.
    pub fn clear(&self) {
        if let Ok(mut v) = self.warnings.lock() {
            v.clear();
            if let Ok(mut once) = self.once.lock() {
                once.clear();
            }
        }
    }

    /// Push multiple warnings at once. Used by callers that merge a
    /// drained external sink (e.g. the process-wide global sink) into
    /// the per-document sink under a single lock acquisition. Bounded as
    /// [`Self::push`] is.
    pub fn extend(&self, warnings: impl IntoIterator<Item = Warning>) {
        if let Ok(mut v) = self.warnings.lock() {
            for warning in warnings {
                if !has_room(&mut v) {
                    break;
                }
                v.push(warning);
            }
        }
    }

    /// Drain and return all accumulated warnings.
    pub fn take(&self) -> Vec<Warning> {
        if let Ok(mut v) = self.warnings.lock() {
            // What was kept leaves with the warnings: a condition that
            // arises again after they were taken is a new report.
            if let Ok(mut once) = self.once.lock() {
                once.clear();
            }
            std::mem::take(&mut *v)
        } else {
            Vec::new()
        }
    }
}

#[cfg(test)]
#[path = "_tests/warnings__tests.rs"]
mod tests;

#[cfg(test)]
#[path = "_tests/warnings__sink_scope_tests.rs"]
mod sink_scope_tests;
