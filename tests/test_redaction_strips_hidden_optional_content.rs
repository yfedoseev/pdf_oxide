//! A destructive redaction strips the page's hidden layers, as its options say.
//!
//! `RedactionOptions::optional_content` defaults to `OcgPolicy::StripHidden`,
//! documented as removing "OFF-by-default groups and their `BDC … EMC` spans
//! so a hidden layer cannot be toggled back on" — the classic redaction leak,
//! where content the viewer does not show is still in the file for anyone who
//! turns the layer on (ISO 32000-1:2008 §8.11). Nothing read the option. A
//! redacted page kept its hidden layer's text in the content stream, whatever
//! the policy said.

mod common;

use common::{obj, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::{OcgPolicy, RedactionOptions};
use pdf_oxide::PdfDocument;

/// A page with visible text and a hidden-by-default layer holding `HIDDEN`.
const WITH_A_HIDDEN_LAYER: &[u8] = b"BT /F1 12 Tf 72 700 Td (Visible text) Tj ET\n\
    /OC /L1 BDC BT /F1 12 Tf 72 650 Td (HIDDEN) Tj ET EMC\n";

/// A page with this content, on which the layer `/L1` is hidden by default.
fn page_with(content: &[u8]) -> Vec<u8> {
    let mut buf = b"%PDF-1.5\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R \
         /OCProperties << /OCGs [6 0 R] /D << /OFF [6 0 R] >> >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /Properties << /L1 6 0 R >> >> >>",
    );
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 6, "<< /Type /OCG /Name (Draft notes) >>");
    write_xref(&mut buf, &off);
    buf
}

fn redacted_content(options: RedactionOptions) -> String {
    redacted_page(WITH_A_HIDDEN_LAYER, options)
}

fn redacted_page(content: &[u8], options: RedactionOptions) -> String {
    let mut editor = DocumentEditor::from_bytes(page_with(content)).expect("open");
    // A region nowhere near either line: the policy, not the region, decides.
    editor
        .add_redaction(0, [300.0, 100.0, 400.0, 150.0], None)
        .expect("queue");
    editor
        .apply_redactions_destructive(options)
        .expect("redact");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    String::from_utf8_lossy(&doc.get_page_content_data(0).expect("content")).into_owned()
}

#[test]
fn test_default_policy_strips_the_hidden_layer() {
    let content = redacted_content(RedactionOptions::default());
    assert!(!content.contains("HIDDEN"), "{content}");
    assert!(content.contains("Visible text"), "{content}");
}

#[test]
fn test_keep_policy_keeps_the_hidden_layer() {
    let mut options = RedactionOptions::default();
    options.optional_content = OcgPolicy::Keep;
    assert!(redacted_content(options).contains("HIDDEN"));
}

/// `Flatten` keeps the default-visible content and discards the layer
/// configuration itself, so no reader can offer the layers again.
#[test]
fn test_flatten_policy_discards_the_layer_configuration() {
    let mut options = RedactionOptions::default();
    options.optional_content = OcgPolicy::Flatten;
    let mut editor = DocumentEditor::from_bytes(page_with(WITH_A_HIDDEN_LAYER)).expect("open");
    editor
        .add_redaction(0, [300.0, 100.0, 400.0, 150.0], None)
        .expect("queue");
    editor
        .apply_redactions_destructive(options)
        .expect("redact");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let catalog = doc.catalog().expect("catalog");
    let catalog = catalog.as_dict().expect("dict");
    assert!(!catalog.contains_key("OCProperties"), "{catalog:?}");
    let content =
        String::from_utf8_lossy(&doc.get_page_content_data(0).expect("content")).into_owned();
    assert!(!content.contains("HIDDEN"));
}

/// What is left of the page's own content, which stands between each `q` that it lacks and `Q`
/// before the covers.
fn own_part_of(left: &str) -> &str {
    let enclosed = left.trim_start_matches("q\n");
    enclosed.split_once("\n\nQ\n").expect("enclosed").0
}

/// What a hidden layer does to the graphics state is done all the same (§8.11.3.2): each content
/// with the one a redaction elsewhere on the page leaves.
#[test]
fn test_the_state_a_hidden_layer_sets_stays() {
    for (layer, after, expected) in [
        (
            "BT /F1 12 Tf 72 650 Td (HIDDEN) Tj",
            "0 -20 Td (after) Tj ET",
            "BT\n/F1 12 Tf\n72 650 Td\n0 -20 Td\n(after) Tj\nET",
        ),
        // The text position moves by the hidden text: 0.222, 0.278 and 0.222 of 12 points, and 1
        // of letter spacing for each.
        (
            "BT /F1 12 Tf 1 Tc 72 650 Td (i i) Tj",
            "(after) Tj ET",
            "BT\n/F1 12 Tf\n1 Tc\n72 650 Td\n1 0 0 1 83.664 650 Tm\n(after) Tj\nET",
        ),
        (
            "BT /F1 12 Tf 14 TL 72 650 Td 0 1 (i) \"",
            "T* (after) Tj ET",
            "BT\n/F1 12 Tf\n14 TL\n72 650 Td\n0 Tw\n1 Tc\n1 0 0 1 72 622 Tm\n(after) Tj\nET",
        ),
        // A clip that lasts is kept, and what was drawn in it is not.
        (
            "10 20 300 400 re W S 1 0 0 rg 7 7 m 8 8 l S",
            "50 60 7 8 re f",
            "10 20 300 400 re\nW\nn\n1 0 0 rg\n50 60 7 8 re\nf",
        ),
        // A path that a hidden layer builds stays only where it is painted after it.
        ("7 7 m 8 8 l", "S", "7 7 m\n8 8 l\nS"),
        ("7 7 m 8 8 l", "n", "n"),
        ("7 7 m 8 8 l", "0 g", "0 g"),
        ("q 7 7 m 8 8 l Q", "S", "S"),
        ("7 7 m 8 8 l q W n Q", "50 60 7 8 re f", "50 60 7 8 re\nf"),
        ("7 7 m 0.5 g 8 8 l", "S", "7 7 m\n0.5 g\n8 8 l\nS"),
        // `Q` ends what was saved before the layer.
        ("Q", "0 g", "Q\n0 g"),
        // One that is not closed goes on to the end.
        ("/P BMC 0.5 g", "1 1 2 2 re f", "0.5 g"),
        ("q 2 0 0 2 0 0 cm 10 20 30 40 re W n BT /F1 9 Tf (HIDDEN) Tj ET Q", "0 g", "0 g"),
        (
            "/P << /ActualText (HIDDEN) >> BDC 0.5 g EMC",
            "1 1 2 2 re f",
            "0.5 g\n1 1 2 2 re\nf",
        ),
    ] {
        let content = format!("/OC /L1 BDC {layer} EMC {after}");
        let left = redacted_page(content.as_bytes(), RedactionOptions::default());
        let shown = own_part_of(&left)
            .replace(".000000", "")
            .replace("0.500000", "0.5")
            .replace("83.664001", "83.664");
        assert_eq!(shown, expected, "{content}\n{left}");
    }
}

/// A path begun before a hidden layer is ended where the layer ends it, and only there.
#[test]
fn test_a_path_begun_before_a_hidden_layer_is_painted_once() {
    for (layer, after, expected) in [
        ("q W n Q", "50 60 7 8 re f", "50 60 7 8 re\nf"),
        ("q Q", "f", "10 10 5 5 re\nf"),
        ("q 7 7 3 3 re Q", "f", "10 10 5 5 re\nf"),
    ] {
        let content = format!("10 10 5 5 re /OC /L1 BDC {layer} EMC {after}");
        let left = redacted_page(content.as_bytes(), RedactionOptions::default());
        let shown = own_part_of(&left);
        assert_eq!(shown.replace(".000000", ""), expected, "{content}\n{left}");
    }
}

/// The work on a path does not grow with each `q` of a hidden layer in it.
#[test]
fn test_many_saves_of_a_hidden_layer_in_a_long_path_take_no_time() {
    let content =
        format!("10 10 m {}/OC /L1 BDC {}EMC S", "1 1 l ".repeat(60_000), "q Q ".repeat(60_000));
    let start = std::time::Instant::now();
    let left = redacted_page(content.as_bytes(), RedactionOptions::default());
    assert_eq!(left.matches(" l\n").count(), 60_000);
    let taken = start.elapsed();
    assert!(taken.as_secs() < 20, "{taken:?}");
}

/// Text after hidden text of a font whose widths are not known has no known place, so it cannot be
/// told whether it is to be removed.
#[test]
fn test_text_placed_by_hidden_text_of_unknown_width_is_refused() {
    let hidden = "BT 72 650 Td /OC /L1 BDC /Unknown 12 Tf (HIDDEN) Tj /F1 12 Tf (x) Tj EMC";
    assert_eq!(redaction_of(&format!("{hidden} 0 -20 Td (after) Tj ET")), Ok(()));
    assert_eq!(
        redaction_of(&format!("{hidden} (after) Tj ET")),
        Err(
            "Unsupported feature: text follows text of a hidden layer whose widths are not known, \
             so where it stands cannot be told; redaction is refused rather than risk leaving text"
                .to_string()
        )
    );
}

/// How the redaction of [300 100 400 150] ends on a page with this content.
fn redaction_of(content: &str) -> Result<(), String> {
    let mut editor = DocumentEditor::from_bytes(page_with(content.as_bytes())).expect("open");
    editor
        .add_redaction(0, [300.0, 100.0, 400.0, 150.0], None)
        .expect("queue");
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .map(|_| ())
        .map_err(|error| error.to_string())
}

/// A clip that a hidden layer leaves in force can have the outline of hidden letters. It cannot be
/// taken out, since it bounds what is painted after it.
#[test]
fn test_a_clip_of_a_hidden_layer_with_a_shape_is_refused_in_a_region() {
    let clip = |x: u32, end: &str| format!("/OC /L1 BDC {x} 110 m 360 140 l 390 110 l h W {end}");
    let refused =
        Err("Unsupported feature: destructive redaction cannot remove 1 clipping path of \
                       a hidden layer inside the redaction region; refusing rather than reporting \
                       success with the content still in the file"
            .to_string());
    for end in ["n EMC", "f EMC", "EMC n"] {
        assert_eq!(redaction_of(&clip(330, end)), refused, "{end}");
    }
    let elsewhere = "/OC /L1 BDC 10 10 m 60 40 l 90 10 l h W n EMC";
    assert_eq!(redaction_of(elsewhere), Ok(()));
    assert_eq!(redaction_of("/OC /L1 BDC W n EMC"), Ok(()));
    let a_box = "/OC /L1 BDC 310 110 20 20 re W n EMC";
    assert_eq!(redaction_of(a_box), Ok(()));
}

/// The text that stands in for a sequence stands in for the hidden layer in it (§8.11.3.2, note 1).
#[test]
fn test_replacement_text_of_hidden_content_is_removed() {
    let content = b"/Span << /ActualText (HIDDEN) /MCID 1 >> BDC /OC /L1 BDC BT /F1 12 Tf \
                    72 650 Td (HIDDEN) Tj ET EMC EMC /Span << /ActualText (shown) >> BDC 0 g EMC \
                    /Span << /Alt (shown) >> BDC /OC /L1 BDC 1 g EMC EMC \
                    /Span << /Alt (HIDDEN) >> BDC /OC /L1 BDC 1 1 2 2 re W n EMC EMC \
                    /Span << /Alt (HIDDEN) >> BDC /OC /L1 BDC 3 3 2 2 re W EMC n EMC";
    let left = redacted_page(content, RedactionOptions::default());
    let shown = own_part_of(&left);
    assert_eq!(
        shown.replace(".000000", ""),
        "/Span <</MCID 1>> BDC\nBT\n/F1 12 Tf\n72 650 Td\nET\nEMC\n\
         /Span <</ActualText (shown)>> BDC\n0 g\nEMC\n\
         /Span <</Alt (shown)>> BDC\n1 g\nEMC\n\
         /Span <<>> BDC\n1 1 2 2 re\nW\nn\nEMC\n\
         /Span <<>> BDC\n3 3 2 2 re\nW\nn\nEMC"
    );
}
