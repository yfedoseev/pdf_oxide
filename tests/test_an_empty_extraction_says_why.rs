//! A document that yields no text says why.
//!
//! A report named seven public test-suite documents where `page_count() → 1`,
//! `extract_chars(0) → 0`, `extract_text(0) → ""`, **no error and no warning**,
//! at margin 1.000 against a unanimous six-engine panel.
//!
//! ## The symptom does not reproduce, on any of the seven
//!
//! Measured on each file:
//!
//! ```text
//! file                        pages chars text warnings
//! FRC_3.5_P__3900_Password_1     1     0     0     3     <- warns, and says why
//! FRC_3.5_CF_Strf_stmf_StdCF     1     0     0     3     <- warns, and says why
//! isartor-6-6-1-t04-fail-c       1     0     5     0     "Movie"
//! two further suite files       -     6     6     0     short text
//! PDFBOX-3148-2-fuzzed           1     0     7     1     "1\n2\n3\n4"
//! transformation                 1   226   233     2     233 bytes of text
//! ```
//!
//! Five of the seven return text. The two that return nothing are **not
//! silent**: both raise three structured warnings, and one of them names the
//! cause outright — *"page 1's content stream could not be decoded (Stream
//! decoding error: FlateDecode decompress…)"*. Both are encrypted fixtures
//! (`FRC_3.5` password and crypt-filter cases), which is a separate subject.
//!
//! ## And the panel is not unanimous
//!
//! Two panel members were run directly on the two files that also yield
//! nothing here:
//!
//! ```text
//!                             MuPDF   pdfium
//! isartor-6-6-1-t04-fail-c      0        0
//! PDFBOX-3148-2-fuzzed          0        0
//! transformation              234      236
//! ```
//!
//! So for those two, returning nothing is what the panel returns as well.
//!
//! ## What this file therefore asserts
//!
//! Not a fix — there is nothing here to fix. The **property** the issue asks
//! for, which held nowhere in the test suite until now: a page that yields no
//! glyphs and no text must carry a structured warning saying why. Silence is
//! the defect, not emptiness; §14.8.2.5 and Annex C make no promise that a
//! given file contains extractable text, and plenty of them do not.
//!
//! ## Why `extract_chars` and `extract_text` are *not* required to agree
//!
//! The issue's second proposed test asks them to agree about emptiness. They
//! must not be made to: `extract_chars` returns the glyphs the page draws and
//! `extract_text` includes annotation content, which is text the document
//! contains and not ink on the page. Measured on both files where they differ:
//! `isartor-6-6-1-t04-fail-c` has one `/Movie` annotation whose `/Contents` is
//! the string `Movie`, and `PDFBOX-3148-2-fuzzed` has one `/Widget`. MuPDF and
//! pdfium return nothing for both because they do not include annotation
//! contents. The divergence is a deliberate difference in scope between two
//! APIs, and it is asserted below as such so that it is not later "fixed".

use pdf_oxide::PdfDocument;

#[path = "common/corpus.rs"]
mod corpus;

/// The reported documents from public test suites — pdfium's `FRC_3.5_*` and
/// `transformation`, veraPDF's Isartor file, PDFBox's fuzzed file — by the
/// file name each is found under in the corpus (`PDF_OXIDE_CORPUS`).
const REPORTED: &[(&str, &str)] = &[
    ("FRC_3.5_P__3900_Password_1", "FRC_3.5_P__3900_Password_1.pdf"),
    ("FRC_3.5_CF_Strf_stmf_StdCF", "FRC_3.5_CF_Strf_stmf_StdCF.pdf"),
    ("isartor-6-6-1-t04-fail-c", "isartor-6-6-1-t04-fail-c.pdf"),
    ("PDFBOX-3148-2-fuzzed", "PDFBOX-3148-2-fuzzed.pdf"),
    ("transformation", "transformation.pdf"),
];

fn open(file_name: &str) -> PdfDocument {
    // Never a silent skip: a missing corpus file is a fact about the
    // machine, and a test that passes without its input measures nothing —
    // `corpus::document` panics when the file is not under the root.
    let path = corpus::document(file_name);
    match std::fs::read(&path) {
        Ok(bytes) => {
            PdfDocument::from_bytes(bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        },
        Err(e) => panic!("corpus file unreadable ({e}): {}", path.display()),
    }
}

/// **The gate the issue asks for.** Emptiness is allowed; silence is not.
#[test]
#[cfg_attr(not(feature = "corpus-tests"), ignore)]
fn test_a_document_that_yields_nothing_raises_a_warning() {
    let mut silent = Vec::new();
    for (name, file) in REPORTED {
        let doc = open(file);
        let chars = doc.extract_chars(0).map(|c| c.len()).unwrap_or(0);
        let text = doc.extract_text(0).unwrap_or_default();
        if chars == 0 && text.trim().is_empty() && doc.structured_warnings().is_empty() {
            silent.push(*name);
        }
    }
    assert!(
        silent.is_empty(),
        "these documents returned no glyphs and no text and said nothing about \
         it: {silent:?}. A caller cannot tell a page that has no text from one \
         whose text was lost, which is what the report is about — the emptiness is \
         permitted, the silence is not."
    );
}

/// The documents that do return text must keep returning it.
///
/// Byte counts are floors, not equalities: a change that improves decoding
/// should not have to edit this list, and one that loses text cannot avoid it.
#[test]
#[cfg_attr(not(feature = "corpus-tests"), ignore)]
fn test_the_documents_that_extract_still_extract() {
    // (file, the minimum extracted bytes measured at HEAD)
    const FLOORS: &[(&str, usize)] = &[
        ("isartor-6-6-1-t04-fail-c", 5),
        ("PDFBOX-3148-2-fuzzed", 7),
        ("transformation", 200),
    ];
    for (name, floor) in FLOORS {
        let file = REPORTED
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, f)| *f)
            .expect("the name is in REPORTED");
        let text = open(file).extract_text(0).unwrap_or_default();
        assert!(
            text.len() >= *floor,
            "{name} extracted {} bytes, below the {floor} measured at HEAD; \
             the report lists these as returning nothing and they do \
             not:\n{text:?}",
            text.len()
        );
    }
}

/// `transformation.pdf` is the substantial one: 233 bytes here against
/// pdfium's 236 and MuPDF's 234.
#[test]
#[cfg_attr(not(feature = "corpus-tests"), ignore)]
fn test_the_largest_reported_document_agrees_with_the_panel() {
    let text = open("transformation.pdf").extract_text(0).expect("extract");
    assert!(
        text.contains("Black figures denote orignal coord"),
        "the sentence both MuPDF and pdfium extract must be present:\n{text:?}"
    );
}

/// The two APIs differ in scope, deliberately, and that must not be "fixed".
///
/// `extract_chars` is the glyphs the page draws; `extract_text` includes
/// annotation content. On `isartor-6-6-1-t04-fail-c` the page draws nothing
/// and a single `/Movie` annotation carries the string `Movie`, so the two
/// disagree about emptiness — correctly. The report proposes a test that they
/// agree; this one records why that would be wrong.
#[test]
#[cfg_attr(not(feature = "corpus-tests"), ignore)]
fn test_annotation_text_is_reached_where_the_page_draws_no_glyphs() {
    let doc = open("isartor-6-6-1-t04-fail-c.pdf");
    assert_eq!(
        doc.extract_chars(0).expect("chars").len(),
        0,
        "the page draws no glyphs, which is why MuPDF and pdfium return nothing"
    );
    let annots = doc.get_annotations(0).expect("annotations");
    assert_eq!(annots.len(), 1, "one annotation: {annots:?}");
    assert_eq!(annots[0].subtype.as_deref(), Some("Movie"));
    assert!(
        doc.extract_text(0).expect("extract").contains("Movie"),
        "annotation content is text the document contains, and reaching it is \
         the documented difference between the two APIs — not a disagreement \
         to be resolved"
    );
}
