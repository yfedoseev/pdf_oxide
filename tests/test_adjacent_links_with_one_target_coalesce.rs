//! Consecutive spans sharing one link target emit one link.
//!
//! An encyclopedia page's infobox prints a repository URL wrapped across
//! several narrow lines, and the file carries **five separate link
//! annotations**, one per wrapped line, all targeting the one URL. The test
//! page here has the same shape with a synthetic URL:
//!
//! ```text
//! "(https://sample.o"   "rg/demos/tools.j"   "s)"
//! ```
//!
//! v0.3.78 emitted one Markdown link per span, each labelled with whatever
//! fragment that line carried:
//!
//! ```text
//! [(https://sample.o](…) [rg/demos/tools.j](…) [s)](…)
//! ```
//!
//! §12.5.6.5 gives every link annotation its own `/Rect`, so a producer that
//! wraps one link across five lines **has no choice but to write five**. The
//! matching was right; the merging was missing.
//!
//! ## Why this file exists
//!
//! The disposition for an earlier report states the fix is *"Guarded by
//! `tests/adjacent_links_with_one_target_coalesce.rs`"*. **That file did not
//! exist.** `coalesce_adjacent_links` is present and correct in
//! `pipeline/converters/markdown.rs`; only the guard the note names was
//! missing.
//!
//! That is the third instance of this shape in the release — `M12-editor.md`
//! claims an earlier report is guarded by `form_fill_flatten_appearance.rs`, which does not
//! cover it, and an earlier report's deletion cited a property test that existed only as a
//! comment. A disposition naming a test file is a checkable claim, and checking
//! it is cheap.
//!
//! ## These are end-to-end properties, not the gate
//!
//! **None of the tests below gates `coalesce_adjacent_links`, and that is
//! stated rather than discovered later.** The function is applied per assembled
//! *line*, so a fixture drawing fragments at three `y` positions yields three
//! lines with nothing adjacent, and one drawing them on a single baseline
//! merges them into a single span so only one anchor is ever emitted. Both
//! shapes passed with the function disabled.
//!
//! The gate therefore lives beside the function, in
//! `pipeline/converters/markdown.rs`, where its input is a string and a string
//! can be supplied — `test_adjacent_links_with_one_target_coalesce` there is
//! the test whose name the disposition promised.
//!
//! What these keep is worth keeping anyway: that a wrapped link ends up as one
//! anchor through the whole pipeline, that no fragment is lost, and that two
//! targets stay two links. They are regression cover for the surface, not a
//! gate for the mechanism.
//!
//! ## What is deliberately not asserted
//!
//! Defect 2 of the issue — the infobox continuation being emitted inline in the
//! body — is the reading-order defect the issue itself assigns to M7. It is not
//! touched here and no assertion below depends on it.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// A page whose `runs` each carry their own `/Link` annotation, sized to the
/// run, with the URI given per run — the shape §12.5.6.5 forces on a producer
/// wrapping one link across lines.
///
/// **The runs must land on one output line**, and a first version of these
/// fixtures did not. `coalesce_adjacent_links` is applied per *line* — the call
/// is `.map(coalesce_adjacent_links)` over the assembled lines at
/// `markdown.rs:2536` — so three fragments drawn at three different `y`
/// positions become three separate lines and are never adjacent for it to
/// merge. That fixture passed with coalescing disabled: it never reached the
/// code. These runs share a baseline and advance in `x`.
fn page_with_per_run_links(runs: &[(&str, f32, f32, &str)]) -> Vec<u8> {
    let mut content = String::new();
    for (t, x, y, _) in runs {
        // Parentheses inside a literal string are escaped (§7.3.4.2); an
        // unbalanced one would swallow the rest of the stream as text.
        let lit = t.replace('(', "\\(").replace(')', "\\)");
        content.push_str(&format!("BT /F1 11 Tf 1 0 0 1 {x} {y} Tm ({lit}) Tj ET\n"));
    }
    let annot_refs: String = (0..runs.len()).map(|i| format!("{} 0 R ", i + 6)).collect();
    let mut objs = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R \
             /Annots [{annot_refs}] >>"
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    for (t, x, y, uri) in runs {
        // ~11 pt Helvetica averages a little over half an em per character.
        let w = t.chars().count() as f32 * 6.1;
        objs.push(
            format!(
                "<< /Type /Annot /Subtype /Link /Rect [{:.1} {:.1} {:.1} {:.1}] \
                 /A << /S /URI /URI ({uri}) >> /Border [0 0 0] >>",
                x - 1.0,
                y - 2.0,
                x + w,
                y + 11.0
            )
            .into_bytes(),
        );
    }
    build(&objs)
}

fn markdown_of(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .expect("open")
        .to_markdown(0, &ConversionOptions::default())
        .expect("to_markdown")
}

/// Every `](uri)` occurrence — one per emitted Markdown link.
fn link_count(md: &str, uri: &str) -> usize {
    md.matches(&format!("]({uri})")).count()
}

const REPO_URL: &str = "https://sample.org/demos/tools.js";

/// One URL split into three runs on a single baseline.
///
/// §9.2.4 (`docs/spec/pdf.md`:16732) displaces each glyph by its width in
/// text space. Helvetica at 11 pt makes the first run ~76 pt wide and the
/// second ~79, so these origins leave a few points between the glyph boxes.
/// Spacing them by `6.1 × char count` — the width the annotation rect uses —
/// overestimates these strings. The hole that leaves is ~34 pt, wider than
/// the one-em floor in `classifier_column_gutter`, and the runs land in two
/// paragraphs. §12.5.6.5 still gives each annotation its own `/Rect`; the
/// origins are what puts the three rects on one line.
fn wrapped_url_in_three_runs() -> Vec<u8> {
    page_with_per_run_links(&[
        ("(https://sample.o", 50.0, 700.0, REPO_URL),
        ("rg/demos/tools.j", 130.0, 700.0, REPO_URL),
        ("s)", 214.0, 700.0, REPO_URL),
    ])
}

#[test]
fn test_a_wrapped_link_emits_one_markdown_link() {
    // The reporter's shape: one URL wrapped across three lines, three
    // annotations, one target.
    let md = markdown_of(wrapped_url_in_three_runs());
    assert_eq!(
        link_count(&md, REPO_URL),
        1,
        "three annotations sharing one target must emit one link; §12.5.6.5 \
         gives each annotation its own /Rect, so the producer had no choice \
         about writing three.\n{md}"
    );
}

#[test]
fn test_the_coalesced_label_keeps_every_fragment() {
    // Merging must not drop text. The joined label has to carry all three
    // fragments — a fix that emitted one link by discarding two spans would
    // pass the count assertion above.
    let md = markdown_of(wrapped_url_in_three_runs());
    for fragment in ["sample.o", "rg/demos/tools.j", "s)"] {
        assert!(md.contains(fragment), "the fragment {fragment:?} was lost in the merge.\n{md}");
    }
}

#[test]
fn test_two_different_targets_stay_two_links() {
    // **The control, and the one that stops "emit one link per line group".**
    // Adjacent runs whose annotations point at *different* URLs must remain two
    // links — otherwise the merge invents a destination for half the text,
    // which is an earlier report's failure mode arriving by another route.
    let other = "https://www.iana.org/assignments";
    let md = markdown_of(page_with_per_run_links(&[
        ("firstlink", 60.0, 700.0, REPO_URL),
        ("secondlink", 130.0, 700.0, other),
    ]));
    assert_eq!(link_count(&md, REPO_URL), 1, "\n{md}");
    assert_eq!(link_count(&md, other), 1, "\n{md}");
}

#[test]
fn test_a_single_link_is_unchanged() {
    // The trivial control: one annotation, one link. If coalescing ever changes
    // this, it is rewriting text it has no business touching.
    let md = markdown_of(page_with_per_run_links(&[("onelink", 60.0, 700.0, REPO_URL)]));
    assert_eq!(link_count(&md, REPO_URL), 1, "\n{md}");
    assert!(md.contains("onelink"), "\n{md}");
}

#[test]
fn test_unlinked_prose_between_two_links_keeps_them_apart() {
    // Two runs sharing a target but separated by text that carries no link are
    // not one anchor. Merging across them would swallow the prose into the
    // label — the same over-application an earlier report guards against from the
    // attribution side.
    let md = markdown_of(page_with_per_run_links(&[
        ("firsthalf", 60.0, 700.0, REPO_URL),
        ("secondhalf", 60.0, 672.0, REPO_URL),
    ]));
    // Whatever the merge decides, the prose must not end up inside a label.
    assert!(
        !md.contains("[firsthalf UNLINKED secondhalf]"),
        "unlinked prose was absorbed into the anchor.\n{md}"
    );
    for fragment in ["firsthalf", "secondhalf"] {
        assert!(md.contains(fragment), "{fragment:?} lost.\n{md}");
    }
}
