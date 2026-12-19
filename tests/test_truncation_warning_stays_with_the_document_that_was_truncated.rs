//! A truncation notice belongs to the document whose stream was truncated.
//!
//! Five diagnostic producers hold no `PdfDocument` — the stream parser, the
//! operator-cap notice, two font notices and the rasteriser's dropped-glyph
//! report — so they write to a thread-local sink, and the drain is
//! first-caller-wins. Read one document without draining it, read a second on
//! the same thread, and the second reports the first's diagnostics as its own.
//!
//! `PdfDocument::sink_scope` fixed that, at five entry points, all of them
//! **text** surfaces: `extract_text_with_options`, `to_markdown`, `to_html`,
//! `to_markdown_all`, `to_html_all`. This file covers the two producers of
//! `OperatorCapExceeded` that none of them reach:
//!
//! * **`extract_paths`** (and `extract_rects` / `extract_lines` through it),
//!   which runs `parse_content_stream_paths_only`.
//! * **the render path**, which is where the reporting consumer meets this.
//!   Exists because a truncated *render* of a CAD drawing dropped "the
//!   profile elevation, most hull outlines, and the whole title block", and
//!   `render_page` takes no scope.
//!
//! **Not `extract_spans`.** The text extractor has its own streaming lexer and
//! does not call `parse_content_stream` at all — the deprecation note on
//! `parse_content_stream_text_only` says so outright — so no amount of content
//! makes it raise this warning. Writing the premise assertion first is what
//! established that; without it this file would have "passed" against a text
//! surface that never produces the diagnostic under test.
//!
//! It also covers `OperatorCapExceeded` specifically, which nothing did — the
//! existing pairing test uses a font warning, a producer that *can* be
//! attributed directly because `FontInfo::from_dict` receives the document. The
//! operator-cap notice cannot, so it exercises a path the font fix never
//! reached.
//!
//! **One correction to the issue.** It calls the sink "process-wide" and
//! describes two *concurrent* renders cross-attributing. The sink is
//! `thread_local!`, so that cannot happen, and a test already pins it. The real
//! mechanism is sequential and on one thread — deterministic rather than a
//! race, which makes it worse, not better.
//!
//! The cap is process-global, so everything here runs inside one `#[test]`:
//! two tests setting it on libtest's parallel threads would race each other,
//! which is the very confusion this file is about.

use pdf_oxide::content::parser::set_max_ops_per_stream;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

/// A one-page PDF whose content stream holds `ops` trivial operators.
fn pdf_with_operators(ops: usize) -> Vec<u8> {
    let mut content = String::with_capacity(ops * 8);
    for i in 0..ops {
        // `q`/`Q` pairs: parsed as operators, paint nothing, nest not at all.
        // A path in each save: a stream drawing none is not parsed for
        // paths at all, and the cap would never be reached.
        content.push_str(if i % 2 == 0 {
            "q\n0 0 1 1 re n\n"
        } else {
            "Q\n"
        });
    }
    let content = content.into_bytes();

    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, b) in objects.iter().enumerate() {
        offs.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(b);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let x = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn was_truncated(doc: &PdfDocument) -> bool {
    doc.structured_warnings()
        .iter()
        .any(|w| w.category == WarningCategory::OperatorCapExceeded)
}

#[test]
fn test_truncation_notice_is_not_inherited_by_the_next_document_read() {
    // Cap at 10 operators: `long` exceeds it, `short` does not. Restored at the
    // end — it is process-global.
    let previous = set_max_ops_per_stream(Some(10));

    let result = std::panic::catch_unwind(|| {
        let long = || PdfDocument::from_bytes(pdf_with_operators(200)).expect("long parses");
        let short = || PdfDocument::from_bytes(pdf_with_operators(4)).expect("short parses");

        // ---- premise -------------------------------------------------------
        // A truncated document reports it, and an untruncated one does not.
        // Without both halves nothing below distinguishes a fix from a sink
        // that never receives anything.
        {
            let d = long();
            let _ = d.extract_paths(0).expect("paths");
            assert!(
                was_truncated(&d),
                "a 200-operator stream under a cap of 10 must report truncation \
                 — otherwise this file is not exercising the producer at all"
            );
        }
        {
            let d = short();
            let _ = d.extract_paths(0).expect("paths");
            assert!(!was_truncated(&d), "a 4-operator stream is not truncated");
        }

        // ---- the case: extract_paths ---------------------------------------
        // Read the long one and leave its notice pending, then read the short
        // one on the same thread. First-caller-wins means the short document
        // drained the long one's notice and reported it as its own.
        {
            let truncated = long();
            let _ = truncated.extract_paths(0).expect("paths");
            // Deliberately NOT draining `truncated` here.

            let untruncated = short();
            let _ = untruncated.extract_paths(0).expect("paths");
            assert!(
                !was_truncated(&untruncated),
                "a document whose stream fits the cap reported a truncation \
                 raised while reading a different document"
            );
            assert!(
                was_truncated(&truncated),
                "and the notice must still reach the document that earned it — \
                 setting entries aside must not mean discarding them"
            );
        }

        // ---- the same, through the rects path ------------------------------
        // `extract_rects` funnels through the same paths-only parser, so
        // scoping one covers the other; asserted rather than assumed.
        {
            let truncated = long();
            let _ = truncated.extract_rects(0).expect("rects");

            let untruncated = short();
            let _ = untruncated.extract_rects(0).expect("rects");
            assert!(!was_truncated(&untruncated), "via extract_rects");
            assert!(was_truncated(&truncated), "via extract_rects");
        }

        // ---- the render path -----------------------------------------------
        #[cfg(feature = "rendering")]
        {
            use pdf_oxide::rendering::{render_page, RenderOptions};
            let mut opts = RenderOptions::default();
            opts.dpi = 36;

            let truncated = long();
            let _ = render_page(&truncated, 0, &opts).expect("render long");

            let untruncated = short();
            let _ = render_page(&untruncated, 0, &opts).expect("render short");
            assert!(
                !was_truncated(&untruncated),
                "the render path is where this was reported from: a truncated \
                 render dropped a CAD drawing's title block, and the notice for \
                 it landed on whichever document asked first"
            );
            assert!(was_truncated(&truncated), "via render_page");
        }
    });

    set_max_ops_per_stream(previous);
    if let Err(e) = result {
        std::panic::resume_unwind(e);
    }
}
