//! State with two spellings for one meaning, and state that survives a save.
//!
//! `erase_regions(page, &[])` — an **empty slice** — produced a saved PDF whose
//! page `/Contents` array referenced an object that was never written. The two
//! sites disagreed about what an empty list means: `generate_erase_overlay`
//! returns `None` for an empty region vec, so no overlay stream is emitted,
//! while the save path gates on `erase_regions.contains_key(page)`, which is
//! **true for an empty `Vec`**, so it allocated an object id and spliced it into
//! `/Contents`.
//!
//! ISO 32000-1:2008 §7.3.10 makes an indirect reference to a non-existent object
//! equivalent to null, so a lenient reader skips it — but §7.5.4 requires the
//! cross-reference table to describe the objects the file contains, and a strict
//! reader may reject the page. Either way the file is not what it claims.
//!
//! `Some(vec![])` and `None` meaning the same thing to one function and
//! different things to another is the defect; the fix is to make the empty state
//! unrepresentable rather than to add a second `is_empty()` check at the call
//! site, which would only move the agreement problem.
//!
//! Two more of the same class are covered here: a cosmetic overlay silently
//! discarded on a destructively-redacted page (its stream still serialised, just
//! unreferenced), and `flatten_warnings` never being cleared, so saving twice
//! doubles the warnings and an empty vec cannot distinguish "clean save" from
//! "never saved".

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use std::collections::HashSet;

fn stream_obj(dict: &str, body: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes(),
        body.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

fn assemble(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn one_page_pdf() -> Vec<u8> {
    let content = b"BT /F1 12 Tf 30 700 Td (Body) Tj ET\n".to_vec();
    assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", &content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn uncompressed() -> SaveOptions {
    SaveOptions {
        compress: false,
        ..SaveOptions::full_rewrite()
    }
}

/// Every object id the file actually defines, from its `N 0 obj` headers.
fn defined_ids(pdf: &[u8]) -> HashSet<u32> {
    let text = String::from_utf8_lossy(pdf);
    let mut ids = HashSet::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        if let (Some(a), Some(b), Some(c)) = (it.next(), it.next(), it.next()) {
            if c == "obj" && b == "0" {
                if let Ok(id) = a.parse::<u32>() {
                    ids.insert(id);
                }
            }
        }
    }
    ids
}

/// Every object id referenced by a page's `/Contents`, direct or array.
fn contents_refs(pdf: &[u8]) -> Vec<u32> {
    let text = String::from_utf8_lossy(pdf);
    let mut out = Vec::new();
    let mut rest = text.as_ref();
    while let Some(i) = rest.find("/Contents") {
        rest = &rest[i + "/Contents".len()..];
        // Either `N 0 R` or `[N 0 R M 0 R]`.
        let end = rest.find(['/', '>']).unwrap_or(rest.len());
        let span = &rest[..end];
        let toks: Vec<&str> = span
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty())
            .collect();
        let mut k = 0;
        while k + 2 < toks.len() + 1 {
            if k + 2 < toks.len() && toks[k + 2] == "R" {
                if let Ok(id) = toks[k].parse::<u32>() {
                    out.push(id);
                }
                k += 3;
            } else {
                k += 1;
            }
        }
    }
    out
}

#[test]
fn test_empty_erase_region_list_writes_no_dangling_reference() {
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    ed.erase_regions(0, &[]).expect("an empty list is accepted");
    let saved = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save succeeds");

    let defined = defined_ids(&saved);
    let referenced = contents_refs(&saved);
    assert!(
        !referenced.is_empty(),
        "the page must still reference its content: {referenced:?}"
    );
    for id in &referenced {
        assert!(
            defined.contains(id),
            "/Contents references object {id}, which the file never writes. \
             An empty erase-region list produced an overlay reference with no \
             overlay stream: referenced {referenced:?}, defined {:?}",
            {
                let mut v: Vec<_> = defined.iter().copied().collect();
                v.sort_unstable();
                v
            }
        );
    }
}

#[test]
fn test_empty_erase_region_list_leaves_the_page_as_it_was() {
    // Stronger than "no dangling reference": asking to erase nothing should
    // change nothing about the page's content.
    let mut plain = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    let untouched = plain
        .save_to_bytes_with_options(uncompressed())
        .expect("save succeeds");

    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    ed.erase_regions(0, &[]).expect("an empty list is accepted");
    let erased = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save succeeds");

    assert_eq!(
        contents_refs(&untouched).len(),
        contents_refs(&erased).len(),
        "erasing nothing must not add a content stream to the page"
    );
}

#[test]
fn test_real_erase_region_still_works() {
    // The control that must stay green: pruning the empty case must not prune
    // the useful one.
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    ed.erase_regions(0, &[[30.0, 695.0, 200.0, 715.0]])
        .expect("a real region is accepted");
    let saved = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save succeeds");

    let defined = defined_ids(&saved);
    let referenced = contents_refs(&saved);
    assert!(
        referenced.len() >= 2,
        "a real erase region must add an overlay stream to /Contents: {referenced:?}"
    );
    for id in &referenced {
        assert!(defined.contains(id), "/Contents references undefined object {id}");
    }
}

#[test]
fn test_clearing_the_only_region_leaves_no_dangling_reference() {
    // The same empty state reached the other way: add a region, then clear it.
    // If `clear_erase_regions` left an empty Vec behind rather than removing
    // the key, this would dangle exactly as the empty-slice case did.
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    ed.erase_region(0, [30.0, 695.0, 200.0, 715.0])
        .expect("region added");
    ed.clear_erase_regions(0);
    let saved = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save succeeds");

    let defined = defined_ids(&saved);
    for id in contents_refs(&saved) {
        assert!(
            defined.contains(&id),
            "/Contents references object {id}, which the file never writes"
        );
    }
}

/// A one-page form whose widget has **no** `/AP`, which is what makes
/// flattening emit a warning — "flattening produces blank rectangle". Without a
/// fixture that actually warns, the accumulation test below compares 0 with 0
/// and proves nothing.
fn form_pdf_that_warns_on_flatten() -> Vec<u8> {
    assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << >> /Annots [5 0 R] >>"
            .to_vec(),
        stream_obj("", b""),
        // A signature widget: no /AP, and no generator for this field type, so
        // flattening records "produces blank rectangle".
        b"<< /Type /Annot /Subtype /Widget /FT /Sig /T (nope) /F 4 \
           /Rect [72 700 300 720] >>"
            .to_vec(),
    ])
}

#[test]
fn test_flatten_fixture_actually_warns() {
    // The control. If flattening this produces no warning, the accumulation
    // assertion below is vacuous.
    let mut ed =
        DocumentEditor::from_bytes(form_pdf_that_warns_on_flatten()).expect("editor opens");
    ed.flatten_forms().expect("flatten runs");
    let _ = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save succeeds");
    assert!(
        !ed.flatten_warnings().is_empty(),
        "the fixture must produce at least one flatten warning, or the \
         accumulation test proves nothing"
    );
}

#[test]
fn test_flatten_warnings_do_not_accumulate_across_saves() {
    // `flatten_warnings` was never cleared, so saving twice doubled it — and an
    // empty vec could not distinguish "clean save" from "never saved". The
    // count after two saves must equal the count after one.
    let mut ed =
        DocumentEditor::from_bytes(form_pdf_that_warns_on_flatten()).expect("editor opens");
    ed.flatten_forms().expect("flatten runs");
    let _ = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("first save");
    let after_one = ed.flatten_warnings().len();
    assert!(after_one > 0, "the first save must record a warning");

    let _ = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("second save");
    let after_two = ed.flatten_warnings().len();
    assert_eq!(
        after_one, after_two,
        "saving twice must not double the flatten warnings: {after_one} then {after_two}"
    );
}

/// Object ids whose body contains `needle`, from `N 0 obj … endobj` spans.
fn objects_containing(pdf: &[u8], needle: &[u8]) -> Vec<u32> {
    let text = String::from_utf8_lossy(pdf);
    let mut out = Vec::new();
    for span in text.split("endobj") {
        let Some(hdr) = span.find(" 0 obj") else {
            continue;
        };
        let id_start = span[..hdr].rfind(['\n', ' ']).map_or(0, |i| i + 1);
        let Ok(id) = span[id_start..hdr].trim().parse::<u32>() else {
            continue;
        };
        let body = &span[hdr + " 0 obj".len()..];
        if body.as_bytes().windows(needle.len()).any(|w| w == needle) {
            out.push(id);
        }
    }
    out
}

/// The erase overlay is the only white fill the editor emits: the destructive
/// redaction's own overlay is black by default.
const ERASE_OVERLAY: &[u8] = b"q\n1 1 1 rg\n";

/// The premise for the test below: on a page that is *not* redacted, the erase
/// overlay is written and referenced. Without this the next test could pass
/// because the overlay was never emitted at all.
#[test]
fn test_an_erase_overlay_is_referenced_on_an_unredacted_page() {
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    ed.erase_region(0, [30.0, 100.0, 200.0, 120.0])
        .expect("region added");
    let saved = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save succeeds");
    let overlays = objects_containing(&saved, ERASE_OVERLAY);
    assert_eq!(overlays.len(), 1, "exactly one erase overlay stream: {overlays:?}");
    assert!(
        contents_refs(&saved).contains(&overlays[0]),
        "the erase overlay {} is not referenced from /Contents",
        overlays[0]
    );
}

/// A cosmetic erase overlay on a page that also took the destructive-redaction
/// path used to vanish: the erase step appended its reference to `/Contents`,
/// then the destructive step replaced `/Contents` wholesale with the rewritten
/// stream (plus any `save_page` additions), dropping the erase reference — while
/// the overlay stream was still serialised, as an object nothing points to.
///
/// The caller asked for two things and silently got one. Both must be in the
/// output: the secret gone, and the white-out drawn.
#[test]
fn test_an_erase_overlay_survives_destructive_redaction_of_the_same_page() {
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    ed.erase_region(0, [30.0, 100.0, 200.0, 120.0])
        .expect("region added");
    ed.add_redaction(0, [25.0, 695.0, 300.0, 715.0], None)
        .expect("redaction queued");
    ed.apply_redactions_destructive(Default::default())
        .expect("redaction applies");
    let saved = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save succeeds");

    // The redaction did its half: the text under the rectangle is gone.
    assert!(
        !saved.windows(4).any(|w| w == b"Body"),
        "the redacted text is still in the file; the destructive path did not run"
    );

    // And the erase overlay did its half: emitted exactly once, and reachable
    // from the page rather than left as an orphan.
    let overlays = objects_containing(&saved, ERASE_OVERLAY);
    assert_eq!(overlays.len(), 1, "exactly one erase overlay stream: {overlays:?}");
    let referenced = contents_refs(&saved);
    assert!(
        referenced.contains(&overlays[0]),
        "the erase overlay is object {}, but the destructively-redacted page's \
         /Contents references only {referenced:?}: the white-out the caller \
         asked for was written and then dropped from the page",
        overlays[0]
    );

    // Nothing the page references may dangle.
    let defined = defined_ids(&saved);
    for id in &referenced {
        assert!(defined.contains(id), "/Contents references undefined object {id}");
    }
}
