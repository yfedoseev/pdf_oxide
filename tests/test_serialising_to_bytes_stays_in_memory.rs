//! Serialising an opened document to bytes writes no file.
//!
//! `Pdf::to_bytes` and `into_bytes` went through one file in the temporary
//! directory, named after the process alone: two threads serialising two
//! documents wrote, read and deleted the same file, so one could be handed the
//! other's document, and the plain document sat where other users read it.

mod common;

use common::one_page;
use pdf_oxide::api::Pdf;
use pdf_oxide::PdfDocument;
use std::sync::Mutex;

fn page_with(text: &str) -> Vec<u8> {
    one_page(&format!("BT /F1 12 Tf 72 720 Td ({text}) Tj ET"))
}

/// A directory where the shared file was written: nothing can be written or
/// renamed there, so a serialisation that needs the file fails.
struct Blocked(std::path::PathBuf);

impl Blocked {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("pdf_oxide_temp_{}.pdf", std::process::id()));
        std::fs::create_dir_all(&path).expect("block the shared path");
        Self(path)
    }
}

impl Drop for Blocked {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir(&self.0);
    }
}

/// The one shared path of the process: a test that blocks it, and the ones
/// that would write it, take turns.
static SHARED_PATH: Mutex<()> = Mutex::new(());

#[test]
fn test_to_bytes_and_into_bytes_need_no_temporary_file() {
    let _turn = SHARED_PATH.lock().unwrap_or_else(|p| p.into_inner());
    let _blocked = Blocked::new();
    let mut pdf = Pdf::from_bytes(page_with("in memory")).expect("open");
    let bytes = pdf.to_bytes().expect("serialise without a file");
    assert!(bytes.starts_with(b"%PDF-"));
    assert_eq!(pdf.into_bytes(), bytes);
}

#[test]
fn test_to_bytes_returns_what_save_writes() {
    let _turn = SHARED_PATH.lock().unwrap_or_else(|p| p.into_inner());
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("saved.pdf");
    let mut pdf = Pdf::from_bytes(page_with("same bytes")).expect("open");
    pdf.save(&path).expect("save");
    assert_eq!(pdf.to_bytes().expect("to_bytes"), std::fs::read(&path).expect("read"));
}

#[test]
fn test_threads_serialising_at_once_each_get_their_own_document() {
    let _turn = SHARED_PATH.lock().unwrap_or_else(|p| p.into_inner());
    std::thread::scope(|scope| {
        for name in ["alpha", "bravo"] {
            scope.spawn(move || {
                let mut pdf = Pdf::from_bytes(page_with(name)).expect("open");
                for _ in 0..50 {
                    let bytes = pdf.to_bytes().expect("serialise");
                    let doc = PdfDocument::from_bytes(bytes).expect("reopen");
                    let text = doc.extract_text(0).expect("text");
                    assert!(text.contains(name), "{name} was handed another document: {text:?}");
                }
            });
        }
    });
}

static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Recorder;

impl log::Log for Recorder {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() == log::Level::Error
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            LOGGED
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

#[test]
fn test_a_document_into_bytes_cannot_serialise_is_logged() {
    static RECORDER: Recorder = Recorder;
    log::set_logger(&RECORDER).expect("the only logger of this binary");
    log::set_max_level(log::LevelFilter::Error);

    let _turn = SHARED_PATH.lock().unwrap_or_else(|p| p.into_inner());
    // A stray byte after `obj` keeps the page tree root from loading as a
    // dictionary: the document opens, and a save of it is refused.
    let mut damaged = page_with("unsaveable");
    let at = damaged
        .windows(8)
        .position(|w| w == b"2 0 obj\n")
        .expect("page tree root");
    damaged[at + 7] = 0xfa;

    let refusal = Pdf::from_bytes(damaged.clone())
        .expect("open")
        .to_bytes()
        .expect_err("the save is refused")
        .to_string();
    assert!(Pdf::from_bytes(damaged)
        .expect("open")
        .into_bytes()
        .is_empty());
    let logged = LOGGED.lock().unwrap_or_else(|p| p.into_inner());
    assert!(
        logged.iter().any(|line| line.contains(&refusal)),
        "the failure `{refusal}` was not logged: {logged:?}"
    );
}
