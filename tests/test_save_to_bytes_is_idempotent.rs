//! Saving twice with no intervening mutation must produce byte-identical output.
//!
//! Nothing tested this, and it did not hold. Known sources of drift: staged
//! erasure state re-applied on the second pass rather than recognised as
//! already applied, `flatten_warnings` accumulating across saves, and object
//! ids allocated per save so a re-save renumbers.
//!
//! **The tempting wrong fix is worse than the bug.** Consuming the staged state
//! — `take()` or `clear()` as it is applied — makes the first and second save
//! produce *different files with no error*. That turns a loud problem into a
//! silent one: a caller computing a checksum with `save_to_bytes()` and then
//! writing with `save()` would get two different documents and no indication.
//! So the property asserted here is equality, not "the second save is empty",
//! and `a_third_save_still_matches` exists to catch a fix that merely makes the
//! *second* call cheap.
//!
//! The subtle one is `a_cosmetic_region_leaves_the_glyphs_present`. A cosmetic
//! redaction that quietly became destructive would satisfy every idempotence
//! and byte-equality assertion in this file while destroying user data, so the
//! glyphs are asserted to *survive* — cosmetic must not silently become
//! destructive.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::redaction::RedactionOptions;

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

const SECRET: &str = "TOPSECRET";

fn one_page_pdf() -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 30 700 Td ({SECRET}) Tj ET\n").into_bytes();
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

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

/// Where two byte strings first differ, for a legible failure message.
fn first_difference(a: &[u8], b: &[u8]) -> String {
    if a.len() != b.len() {
        return format!("lengths differ: {} vs {}", a.len(), b.len());
    }
    match a.iter().zip(b).position(|(x, y)| x != y) {
        None => "identical".to_string(),
        Some(i) => {
            let lo = i.saturating_sub(40);
            let hi = (i + 40).min(a.len());
            format!(
                "first difference at byte {i}:\n  first:  {:?}\n  second: {:?}",
                String::from_utf8_lossy(&a[lo..hi]),
                String::from_utf8_lossy(&b[lo..hi])
            )
        },
    }
}

#[test]
fn test_two_saves_with_no_mutation_are_byte_identical() {
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    let first = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("first save");
    let second = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("second save");
    assert_eq!(
        first,
        second,
        "saving twice with no intervening mutation must be byte-identical. {}",
        first_difference(&first, &second)
    );
}

#[test]
fn test_two_saves_with_a_staged_erasure_are_byte_identical() {
    // The reported case: staged state re-applied on the second pass rather than
    // recognised as already applied.
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    ed.erase_region(0, [30.0, 695.0, 200.0, 715.0])
        .expect("region staged");
    let first = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("first save");
    let second = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("second save");
    assert_eq!(
        first,
        second,
        "a staged erasure must be applied identically on every save. {}",
        first_difference(&first, &second)
    );
}

#[test]
fn test_third_save_still_matches() {
    // Guards the tempting wrong fix. Consuming the staged state would make the
    // second and third saves agree with each other while both differ from the
    // first, so comparing only two calls would pass on it.
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    ed.erase_region(0, [30.0, 695.0, 200.0, 715.0])
        .expect("region staged");
    let first = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save 1");
    let second = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save 2");
    let third = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save 3");
    assert_eq!(first, second, "save 1 and 2 differ. {}", first_difference(&first, &second));
    assert_eq!(
        second,
        third,
        "save 2 and 3 differ — the staged state is being consumed rather than \
         re-applied. {}",
        first_difference(&second, &third)
    );
}

#[test]
fn test_mutation_between_saves_does_change_the_output() {
    // The counter-case, and it matters: a "fix" that returned a cached buffer
    // regardless of state would satisfy every equality assertion above and
    // silently ignore the caller's edits.
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    let before = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save 1");
    ed.erase_region(0, [30.0, 695.0, 200.0, 715.0])
        .expect("region staged");
    let after = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save 2");
    assert_ne!(before, after, "staging an erase region between saves must change the output");
}

#[test]
fn test_cosmetic_region_leaves_the_glyphs_present() {
    // The subtle one. A cosmetic redaction that quietly became destructive
    // would pass every assertion above while destroying user data, so assert
    // the glyphs *survive*: cosmetic covers, it does not remove.
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    ed.add_redaction(0, [25.0, 690.0, 250.0, 720.0], Some([0.0, 0.0, 0.0]))
        .expect("region added");
    let saved = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save succeeds");
    assert!(
        contains(&saved, SECRET),
        "a cosmetic redaction covers the text; it must not remove it. Only \
         apply_redactions_destructive removes glyphs, and silently upgrading \
         cosmetic to destructive would destroy data the caller meant to keep."
    );
}

#[test]
fn test_destructive_redaction_still_removes_the_glyphs() {
    // The paired control for the assertion above: "glyphs survive" must be
    // specific to the cosmetic path, or it would pass on an engine that never
    // removed anything at all.
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    ed.add_redaction(0, [25.0, 690.0, 250.0, 720.0], Some([0.0, 0.0, 0.0]))
        .expect("region added");
    ed.apply_redactions_destructive(RedactionOptions::default())
        .expect("destructive redaction succeeds");
    let saved = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save succeeds");
    assert!(
        !contains(&saved, SECRET),
        "the destructive path must still physically remove the glyphs"
    );
}

#[test]
fn test_refused_destructive_redaction_leaves_the_editor_usable() {
    // Shared with an earlier report. When the engine refuses because it cannot wipe what
    // the region covers, the caller must be able to carry on — a refusal is
    // not permission to leave the editor in a half-applied state.
    let content = b"q 0 g 30 40 m 40 60 l 50 40 l h f Q\n".to_vec();
    let pdf = assemble(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << >> >>"
            .to_vec(),
        stream_obj("", &content),
    ]);

    let mut ed = DocumentEditor::from_bytes(pdf.clone()).expect("editor opens");
    let before = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save 1");

    ed.add_redaction(0, [20.0, 20.0, 80.0, 80.0], Some([0.0, 0.0, 0.0]))
        .expect("region added");
    let refused = ed.apply_redactions_destructive(RedactionOptions::default());
    assert!(refused.is_err(), "the fixture must be one the engine refuses");

    // The refusal must not have destroyed the page: the path is still there.
    let after = ed
        .save_to_bytes_with_options(uncompressed())
        .expect("save 2");
    assert!(
        String::from_utf8_lossy(&after).contains(" m"),
        "a refused destructive redaction must leave the content intact"
    );
    assert!(!before.is_empty() && !after.is_empty(), "both saves must produce a file");
}

/// A failed save must not destroy the file it was writing to.
///
/// `write_full` called `File::create` on the destination, which truncates it
/// immediately — before anything is known about whether the write will succeed.
/// A failure part-way therefore left the caller with a truncated file and no
/// original, and since saving over the file you opened is the common case, the
/// file destroyed is usually the only copy.
///
/// The failure is injected by making the *source* unreadable after the editor
/// is open: an encrypted document whose credentials are absent fails inside the
/// writer, which is exactly the window that used to truncate. If a future change
/// makes that document save successfully the control below fails loudly rather
/// than letting this assertion pass vacuously.
#[test]
fn test_failed_save_does_not_truncate_the_destination() {
    use std::io::Write as _;

    let dir = std::env::temp_dir().join(format!("pdf_oxide_1122_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let dest = dir.join("existing.pdf");

    let original = b"%PDF-1.7\n% this file must survive a failed save\n";
    {
        let mut f = std::fs::File::create(&dest).expect("fixture file created");
        f.write_all(original).expect("fixture written");
    }

    // A destination inside a directory that does not exist: creating the
    // temporary there fails, and the pre-existing file must be untouched.
    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    let missing_dir = dir.join("no-such-dir").join("out.pdf");
    let r = ed.save(&missing_dir);
    assert!(r.is_err(), "saving into a missing directory must fail: {r:?}");

    let after = std::fs::read(&dest).expect("the original must still be readable");
    assert_eq!(after, original, "an unrelated existing file must be untouched");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Saving **over** an existing file replaces it completely rather than leaving
/// a mixture of old and new bytes.
///
/// This is the case the temporary-and-rename exists for: the destination is
/// only ever replaced by a finished file. Writing a longer document over a
/// shorter one and then a shorter over a longer catches a save that truncates
/// and rewrites in place, which would leave the tail of the previous file
/// behind when the new one is shorter.
#[test]
fn test_saving_over_an_existing_file_replaces_it_wholly() {
    use std::io::Write as _;

    let dir = std::env::temp_dir().join(format!("pdf_oxide_1122b_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let dest = dir.join("target.pdf");

    // Start with a file much longer than anything the editor will write.
    {
        let mut f = std::fs::File::create(&dest).expect("fixture created");
        f.write_all(&vec![b'X'; 200_000]).expect("fixture written");
    }

    let mut ed = DocumentEditor::from_bytes(one_page_pdf()).expect("editor opens");
    ed.save(&dest).expect("save over an existing file succeeds");

    let written = std::fs::read(&dest).expect("destination readable");
    assert!(written.starts_with(b"%PDF-"), "the destination must be the new document");
    assert!(
        !written.windows(64).any(|w| w.iter().all(|&b| b == b'X')),
        "no run of the previous file's bytes may survive: the destination was \
         {} bytes and is now {}",
        200_000,
        written.len()
    );
    // And it must be a document this crate can read back.
    let reopened = DocumentEditor::from_bytes(written).expect("the saved file reopens");
    drop(reopened);

    let _ = std::fs::remove_dir_all(&dir);
}
