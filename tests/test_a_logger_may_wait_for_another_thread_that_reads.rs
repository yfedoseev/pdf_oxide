//! A logger may wait for a thread that reads a document, as one that needs
//! the lock of an interpreter does: no lock of the process is held when the
//! logger is called.

use pdf_oxide::document::PdfDocument;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::Duration;

mod common;
use common::raw_pdf::{one_page, stream_body};

/// Reads two documents while the thread that logs waits for it, at every
/// message: one with the font of the document being read, one with another.
struct WaitingLogger;

static BUSY: AtomicBool = AtomicBool::new(false);
static STUCK: Mutex<Vec<String>> = Mutex::new(Vec::new());
static WAITED: AtomicUsize = AtomicUsize::new(0);

impl log::Log for WaitingLogger {
    fn enabled(&self, _: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        if BUSY.swap(true, Ordering::SeqCst) {
            return;
        }
        let (done, wait) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = done.send((text("Times-Roman"), text("Courier")));
        });
        WAITED.fetch_add(1, Ordering::SeqCst);
        if wait.recv_timeout(Duration::from_secs(10)).is_err() {
            STUCK.lock().unwrap().push(record.args().to_string());
        }
        BUSY.store(false, Ordering::SeqCst);
    }

    fn flush(&self) {}
}

/// The text of a page set in `base_font` with a `/ToUnicode`, the same in every
/// file. The fonts differ, so each asks for the map.
fn text(base_font: &str) -> String {
    let map = stream_body(
        "",
        b"begincmap 1 begincodespacerange <00> <FF> endcodespacerange \
          1 beginbfrange <61> <79> <0062> endbfrange endcmap",
    );
    let pdf = one_page(
        "/Resources << /Font << /F1 5 0 R >> >>",
        "BT /F1 12 Tf 72 700 Td (words) Tj ET",
        &format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} /ToUnicode 6 0 R >>"),
        vec![map],
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    doc.extract_text(0).unwrap().trim_end().to_string()
}

#[test]
fn test_no_lock_of_the_process_is_held_while_a_message_is_logged() {
    log::set_logger(&WaitingLogger).unwrap();
    log::set_max_level(log::LevelFilter::Debug);
    for font in ["Helvetica", "Times-Roman", "Times-Roman"] {
        assert_eq!(text(font), "xpset");
    }
    assert_ne!(WAITED.load(Ordering::SeqCst), 0, "nothing was logged");
    let none: [String; 0] = [];
    assert_eq!(*STUCK.lock().unwrap(), none, "no other thread could read at these messages");
}
