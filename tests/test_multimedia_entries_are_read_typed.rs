//! A multimedia annotation's entries and a multimedia action are read with
//! their meaning, not only as raw objects.
//!
//! ISO 32000-1:2008: a sound stream's parameters (§13.3, Table 294), a movie
//! dictionary and its activation (§13.4, Tables 295 and 296), a screen
//! annotation's `/MK` (Table 187), the sound and movie actions (§12.6.4.8–9,
//! Tables 208 and 209) and the rendition tree a rendition action plays
//! (§13.2.3, Tables 271–278). A tree that nests too deep or refers back to
//! itself is cut there, with a warning, and the read ends.
//!
//! The assertions go through the JSON every binding reads, so each one is
//! also a check of what the bindings see.

use pdf_oxide::action_json::action_value;
use pdf_oxide::PdfDocument;
use serde_json::Value;

/// A one-page document whose page carries the annotations `annots` (object
/// numbers from 4), followed by the further `objects`, numbered after them.
fn pdf(annots: &[&str], objects: &[&str]) -> Vec<u8> {
    let first = 4;
    let refs: Vec<String> = (0..annots.len())
        .map(|i| format!("{} 0 R", first + i))
        .collect();
    let mut all = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [{}] >>",
            refs.join(" ")
        ),
    ];
    all.extend(annots.iter().map(|s| s.to_string()));
    all.extend(objects.iter().map(|s| s.to_string()));
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in all.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref = out.len();
    out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", all.len() + 1).bytes());
    for o in offsets {
        out.extend(format!("{o:010} 00000 n \n").bytes());
    }
    out.extend(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", all.len() + 1)
            .bytes(),
    );
    out
}

/// The page's annotations' subtype entries and actions, as JSON.
fn read(bytes: Vec<u8>) -> (PdfDocument, Vec<Value>, Vec<Value>) {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let annots = doc.get_annotations(0).expect("annotations");
    let entries = annots
        .iter()
        .map(|a| serde_json::to_value(&a.subtype_entries).expect("entries"))
        .collect();
    let actions = annots
        .iter()
        .map(|a| a.action.as_ref().map(action_value).unwrap_or(Value::Null))
        .collect();
    (doc, entries, actions)
}

/// The value of the only variant `v` holds (serde writes an enum variant
/// with fields as `{"Variant": {...}}`).
fn inner<'a>(v: &'a Value, variant: &str) -> &'a Value {
    v.get(variant)
        .unwrap_or_else(|| panic!("not {variant}: {v}"))
}

#[test]
fn test_a_sound_streams_parameters_are_read_with_their_defaults() {
    let (_, entries, _) = read(pdf(
        &[
            "<< /Type /Annot /Subtype /Sound /Rect [0 0 10 10] /Sound 6 0 R >>",
            "<< /Type /Annot /Subtype /Sound /Rect [0 0 10 10] /Sound 7 0 R >>",
        ],
        &[
            "<< /Type /Sound /R 22050 /C 2 /B 16 /E /Signed /Length 0 >>\nstream\n\nendstream",
            "<< /Type /Sound /R 8000.5 /Length 0 >>\nstream\n\nendstream",
        ],
    ));
    let p = &inner(&entries[0], "Sound")["params"];
    assert_eq!(p["rate"], 22050.0, "{p}");
    assert_eq!(
        (&p["channels"], &p["bits"], &p["encoding"]),
        (&Value::from(2), &Value::from(16), &Value::from("Signed"))
    );
    // Table 294's defaults: one channel, 8 bits, raw encoding.
    let p = &inner(&entries[1], "Sound")["params"];
    assert_eq!(p["rate"], 8000.5, "{p}");
    assert_eq!(
        (&p["channels"], &p["bits"], &p["encoding"]),
        (&Value::from(1), &Value::from(8), &Value::from("Raw"))
    );
}

#[test]
fn test_a_movie_and_its_activation_are_read_with_their_defaults() {
    let (_, entries, _) = read(pdf(
        &[
            "<< /Type /Annot /Subtype /Movie /Rect [0 0 10 10] /T (Intro) \
             /Movie << /F (clip.mov) /Aspect [320 240] /Rotate 90 /Poster true >> \
             /A << /Rate 2 /Volume 0.5 /ShowControls true /Mode /Repeat /FWScale [1 2] >> >>",
            "<< /Type /Annot /Subtype /Movie /Rect [0 0 10 10] /Movie << /F (b.mov) >> >>",
            "<< /Type /Annot /Subtype /Movie /Rect [0 0 10 10] /Movie << /F (c.mov) >> /A false >>",
        ],
        &[],
    ));
    let m = inner(&entries[0], "Movie");
    let info = &m["movie_info"];
    assert_eq!(info["file"], "clip.mov", "{m}");
    assert_eq!(info["aspect"], serde_json::json!([320, 240]));
    assert_eq!(info["rotate"], 90);
    assert_eq!(info["poster"], "FromMovie");
    let a = &m["activation_info"];
    assert_eq!(
        (&a["rate"], &a["volume"], &a["show_controls"]),
        (&Value::from(2.0), &Value::from(0.5), &Value::from(true)),
        "{a}"
    );
    assert_eq!(
        (&a["mode"], &a["floating_window_scale"]),
        (&Value::from("Repeat"), &serde_json::json!([1, 2]))
    );
    // No /A is the defaults of Table 296 (true); /A false is no activation.
    let a = &inner(&entries[1], "Movie")["activation_info"];
    assert_eq!(
        (&a["rate"], &a["volume"], &a["mode"], &a["synchronous"]),
        (&Value::from(1.0), &Value::from(1.0), &Value::from("Once"), &Value::from(false)),
        "{a}"
    );
    assert_eq!(inner(&entries[1], "Movie")["movie_info"]["poster"], "None");
    assert_eq!(inner(&entries[2], "Movie")["activation_info"], Value::Null);
}

#[test]
fn test_a_rendition_action_reads_its_rendition_tree() {
    let (_, entries, _) = read(pdf(
        &[
            "<< /Type /Annot /Subtype /Screen /Rect [0 0 10 10] /MK << /R 90 >> \
           /A << /S /Rendition /OP 0 /AN 4 0 R /R 5 0 R >> >>",
        ],
        &[
            // 5: a selector rendition offering a media rendition and a section.
            "<< /S /SR /N (Choices) /R [6 0 R << /S /MR /C 8 0 R >>] >>",
            // 6: a media rendition with its clip and play parameters.
            "<< /S /MR /N (Main) /C 7 0 R /P << /BE << /V 50 >> >> >>",
            // 7: media clip data.
            "<< /S /MCD /N (Clip) /CT (video/mp4) /D (movie.mp4) /P << /TF (TEMPACCESS) >> \
             /Alt [(en) (A short clip) (fr) (Un extrait)] >>",
            // 8: a section of clip 7.
            "<< /S /MCS /N (Part) /D 7 0 R /MH << /B << /S /T /T << /S /S /V 5 >> >> >> >>",
        ],
    ));
    assert_eq!(
        inner(&entries[0], "Screen")["appearance_characteristics"]["dict"]["R"],
        90,
        "{}",
        entries[0]
    );
    let r = &inner(&entries[0], "Screen")["action"]["rendition"];
    let sel = inner(r, "Selector");
    assert_eq!(sel["name"], "Choices", "{r}");
    let list = sel["renditions"].as_array().expect("renditions");
    assert_eq!(list.len(), 2, "{r}");
    let media = inner(&list[0], "Media");
    assert_eq!(media["name"], "Main");
    assert!(media["play_parameters"].is_object(), "the play parameters are kept: {media}");
    let clip = inner(&media["clip"], "Data");
    assert_eq!(
        (&clip["name"], &clip["content_type"], &clip["temp_file"]),
        (&Value::from("Clip"), &Value::from("video/mp4"), &Value::from("TEMPACCESS"))
    );
    assert_eq!(
        clip["alternate_text"],
        serde_json::json!([["en", "A short clip"], ["fr", "Un extrait"]])
    );
    let section = inner(&inner(&list[1], "Media")["clip"], "Section");
    assert_eq!(section["name"], "Part");
    assert_eq!(inner(&section["clip"], "Data")["name"], "Clip");
}

#[test]
fn test_sound_and_movie_actions_are_read_with_their_entries() {
    let (_, _, actions) = read(pdf(
        &[
            "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] \
             /A << /S /Sound /Sound 6 0 R /Volume 0.25 /Repeat true >> >>",
            "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] \
             /A << /S /Movie /T (Intro) /Operation /Pause >> >>",
        ],
        &["<< /Type /Sound /R 11025 /Length 0 >>\nstream\n\nendstream"],
    ));
    let s = &actions[0];
    assert_eq!(s["type"], "Sound", "{s}");
    assert_eq!(
        (&s["volume"], &s["repeat"], &s["mix"]),
        (&Value::from(0.25), &Value::from(true), &Value::from(false))
    );
    assert_eq!(s["params"]["rate"], 11025.0);
    let m = &actions[1];
    assert_eq!(
        (&m["type"], &m["title"], &m["operation"]),
        (&Value::from("Movie"), &Value::from("Intro"), &Value::from("Pause")),
        "{m}"
    );
}

/// A selector rendition that lists itself, and a chain of selectors deeper
/// than the bound: each read ends, keeps what came before the cut, and says
/// so.
#[test]
fn test_a_rendition_tree_that_loops_or_nests_too_deep_is_cut_with_a_warning() {
    let (doc, entries, _) = read(pdf(
        &["<< /Type /Annot /Subtype /Screen /Rect [0 0 10 10] /A << /S /Rendition /OP 0 /R 5 0 R >> >>"],
        &["<< /S /SR /N (Loop) /R [5 0 R] >>"],
    ));
    let sel = inner(&inner(&entries[0], "Screen")["action"]["rendition"], "Selector");
    assert_eq!(sel["name"], "Loop");
    assert_eq!(sel["renditions"], serde_json::json!([]), "the loop is not followed");
    let warned = |doc: &PdfDocument| {
        doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("rendition tree was read only in part"))
    };
    assert!(warned(&doc), "the cut is reported");

    // 40 selectors, each listing the next, the last a media rendition.
    let mut chain: Vec<String> = (0..40)
        .map(|i| format!("<< /S /SR /R [{} 0 R] >>", 6 + i))
        .collect();
    chain.push("<< /S /MR /N (Deep) >>".to_string());
    let chain: Vec<&str> = chain.iter().map(String::as_str).collect();
    let (doc, entries, _) = read(pdf(
        &["<< /Type /Annot /Subtype /Screen /Rect [0 0 10 10] /A << /S /Rendition /OP 0 /R 5 0 R >> >>"],
        &chain,
    ));
    let mut depth = 0;
    let mut node = &inner(&entries[0], "Screen")["action"]["rendition"];
    while let Some(sel) = node.get("Selector") {
        depth += 1;
        match sel["renditions"].as_array().and_then(|l| l.first()) {
            Some(next) => node = next,
            None => break,
        }
    }
    // The bound is 32 levels (`multimedia::MAX_RENDITION_DEPTH`).
    assert_eq!(depth, 32, "the tree is read to the bound");
    assert!(warned(&doc), "the cut is reported");
}

/// Every entry of a media clip reaches the output: clip data keeps its
/// must-honour and best-effort dictionaries (Table 276), a section its
/// alternate text (Table 277); a movie action carries the activation entries
/// Table 209 gives it.
#[test]
fn test_clip_and_movie_action_entries_are_not_dropped() {
    let (_, entries, actions) = read(pdf(
        &[
            "<< /Type /Annot /Subtype /Screen /Rect [0 0 10 10] /A << /S /Rendition /OP 0 /R 6 0 R >> >>",
            "<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] \
             /A << /S /Movie /T (Intro) /Rate 2 /Mode /Repeat /FWScale [1 2] >> >>",
        ],
        &[
            "<< /S /MR /C << /S /MCS /Alt [(en) (A part)] /D << /S /MCD /D (m.mp4) \
             /MH << /BU (base/) >> /BE << /BU (other/) >> >> >> >>",
        ],
    ));
    let media = inner(&inner(&entries[0], "Screen")["action"]["rendition"], "Media");
    let section = inner(&media["clip"], "Section");
    assert_eq!(section["alternate_text"], serde_json::json!([["en", "A part"]]), "{media}");
    let data = inner(&section["clip"], "Data");
    assert!(data["must_honour"].is_object() && data["best_effort"].is_object(), "{data}");
    let a = &actions[1]["activation"];
    assert_eq!(
        (&a["rate"], &a["mode"], &a["floating_window_scale"]),
        (&Value::from(2.0), &Value::from("Repeat"), &serde_json::json!([1, 2])),
        "{}",
        actions[1]
    );
}

/// A selector whose `/R` is one reference to itself is a cycle, cut at once
/// and reported as one.
#[test]
fn test_a_selector_naming_itself_as_its_one_rendition_is_cut() {
    let (doc, entries, _) = read(pdf(
        &["<< /Type /Annot /Subtype /Screen /Rect [0 0 10 10] /A << /S /Rendition /OP 0 /R 5 0 R >> >>"],
        &["<< /S /SR /N (Self) /R 5 0 R >>"],
    ));
    let sel = inner(&inner(&entries[0], "Screen")["action"]["rendition"], "Selector");
    assert_eq!(sel["renditions"], serde_json::json!([]), "{sel}");
    assert!(doc
        .structured_warnings()
        .iter()
        .any(|w| w.message.contains("refers back")));
}
