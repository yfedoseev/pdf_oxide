//! Every emitted content stream closes the text objects it opens.
//!
//! `ContentStreamBuilder::begin_text` / `end_text` maintain `in_text_object`
//! correctly and are each idempotent. The defect was that **serialisation never
//! consulted the flag** — `build_with_remappers` walked `self.operations` and
//! stopped — so the only thing that ever appended the closing `ET` was
//! `FluentPageBuilder::finish`. A caller who did not invoke `finish()` got a
//! stream with `BT` and no `ET`: the invariant lived at the convenience layer
//! rather than at the layer that owns the bytes.
//!
//! **Why an unterminated text object is harmful rather than untidy.** §9.4
//! (`pdf.md:17209`) defines the pair, and Table 107 (`pdf.md:17220`) adds:
//!
//! > **BT** — Begin a text object … **Text objects shall not be nested; a
//! > second BT shall not appear before an ET.**
//!
//! So the next `BT` a consumer meets — from an appended stream, or from the
//! next member of the page's `/Contents` array — is a *nested* `BT`, which the
//! spec forbids outright. §14.7 (`pdf.md:35354`) says the same of every matched
//! pair: they "shall be properly (separately) nested".

use pdf_oxide::writer::PdfWriter;

/// Count top-level occurrences of an operator token in a content stream.
///
/// Naive substring counting would find `BT` inside a string literal or a
/// resource name, so match the operator as a whitespace-delimited token.
fn count_op(stream: &str, op: &str) -> usize {
    stream
        .split(|c: char| c.is_ascii_whitespace())
        .filter(|t| *t == op)
        .count()
}

/// Every content stream in a saved PDF, uncompressed.
///
/// The writer emits streams uncompressed unless asked otherwise, so the bytes
/// can be read directly — which is the point: an assertion about `BT`/`ET`
/// balance is only evidence if it reads what a consumer would read.
fn content_streams(pdf: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(pdf);
    let mut out = Vec::new();
    let mut rest: &str = &text;
    while let Some(start) = rest.find("stream") {
        let after = &rest[start + "stream".len()..];
        let body_start = after.find('\n').map(|i| i + 1).unwrap_or(0);
        let Some(end) = after.find("endstream") else {
            break;
        };
        if end > body_start {
            out.push(after[body_start..end].to_string());
        }
        rest = &after[end + "endstream".len()..];
    }
    out
}

fn assert_balanced(pdf: &[u8], label: &str) {
    let streams = content_streams(pdf);
    assert!(
        !streams.is_empty(),
        "premise: {label} must contain at least one content stream, or this \
         assertion is vacuous"
    );
    let mut saw_text = false;
    for (i, s) in streams.iter().enumerate() {
        let bt = count_op(s, "BT");
        let et = count_op(s, "ET");
        saw_text |= bt > 0;
        assert_eq!(
            bt, et,
            "{label}: content stream {i} has {bt} BT and {et} ET. A text object \
             left open makes the next BT a consumer meets a nested one, which \
             Table 107 forbids outright.\nStream: {s:?}"
        );
    }
    assert!(
        saw_text,
        "premise: {label} must actually draw text, or a balanced count proves \
         nothing"
    );
}

#[test]
fn test_page_built_without_finish_closes_its_text_object() {
    let mut w = PdfWriter::new();
    w.add_page(612.0, 792.0)
        .add_text("hello", 72.0, 700.0, "Helvetica", 12.0);
    // Deliberately no `finish()` on the page builder — that is the defect.
    let pdf = w.finish().expect("write");
    assert_balanced(&pdf, "page built without finish()");
}

#[test]
fn test_two_add_text_calls_without_finish_emit_one_bt_and_one_et() {
    let mut w = PdfWriter::new();
    {
        let mut page = w.add_page(612.0, 792.0);
        page.add_text("first", 72.0, 700.0, "Helvetica", 12.0);
        page.add_text("second", 72.0, 680.0, "Helvetica", 12.0);
    }
    let pdf = w.finish().expect("write");
    assert_balanced(&pdf, "two runs without finish()");

    // `begin_text` is idempotent, so two runs share one text object: exactly
    // one pair, not two.
    let streams = content_streams(&pdf);
    let with_text: Vec<&String> = streams.iter().filter(|s| count_op(s, "BT") > 0).collect();
    assert_eq!(with_text.len(), 1, "expected one text-bearing stream");
    assert_eq!(count_op(with_text[0], "BT"), 1);
    assert_eq!(count_op(with_text[0], "ET"), 1);
}

#[test]
fn test_explicit_finish_still_emits_exactly_one_et() {
    // The regression the fix could introduce: `finish()` closing the object a
    // second time. It cannot, because `end_text()` no-ops when the flag is
    // already clear — but that is a claim about a code path, so pin it.
    let mut w = PdfWriter::new();
    {
        // `finish()` consumes the PageBuilder while `add_text` returns
        // `&mut Self`, so the two cannot chain — which is itself part of why
        // callers skip it.
        let mut page = w.add_page(612.0, 792.0);
        page.add_text("hello", 72.0, 700.0, "Helvetica", 12.0);
        page.finish();
    }
    let pdf = w.finish().expect("write");
    assert_balanced(&pdf, "page with an explicit finish()");

    let streams = content_streams(&pdf);
    let with_text: Vec<&String> = streams.iter().filter(|s| count_op(s, "BT") > 0).collect();
    assert_eq!(with_text.len(), 1, "expected one text-bearing stream");
    assert_eq!(
        count_op(with_text[0], "ET"),
        1,
        "finish() after the automatic close must not double-emit ET"
    );
}

#[test]
fn test_every_written_document_balances_bt_and_et() {
    // The class gate. Several shapes through the writer, each asserted on the
    // bytes a consumer would read — with and without finish(), one page and
    // several, text at different positions.
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("single page, no finish", {
            let mut w = PdfWriter::new();
            w.add_page(612.0, 792.0)
                .add_text("a", 72.0, 700.0, "Helvetica", 12.0);
            w.finish().expect("write")
        }),
        ("single page, finish", {
            let mut w = PdfWriter::new();
            {
                let mut page = w.add_page(612.0, 792.0);
                page.add_text("a", 72.0, 700.0, "Helvetica", 12.0);
                page.finish();
            }
            w.finish().expect("write")
        }),
        ("three pages, none finished", {
            let mut w = PdfWriter::new();
            for i in 0..3 {
                w.add_page(612.0, 792.0).add_text(
                    "page",
                    72.0,
                    700.0 - (i as f32 * 10.0),
                    "Helvetica",
                    12.0,
                );
            }
            w.finish().expect("write")
        }),
        ("mixed: one finished, one not", {
            let mut w = PdfWriter::new();
            {
                let mut page = w.add_page(612.0, 792.0);
                page.add_text("closed", 72.0, 700.0, "Helvetica", 12.0);
                page.finish();
            }
            w.add_page(612.0, 792.0)
                .add_text("open", 72.0, 700.0, "Helvetica", 12.0);
            w.finish().expect("write")
        }),
        ("letter and a4 helpers", {
            let mut w = PdfWriter::new();
            w.add_letter_page()
                .add_text("letter", 72.0, 700.0, "Helvetica", 12.0);
            w.add_a4_page()
                .add_text("a4", 72.0, 700.0, "Helvetica", 12.0);
            w.finish().expect("write")
        }),
    ];

    for (label, pdf) in cases {
        assert_balanced(&pdf, label);
    }
}
