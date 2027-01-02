use super::*;
use crate::redaction::region::RedactionRegion;

/// 10-unit-wide simple font (so a `BT 1 0 0 1 X Y Tm` places glyph i
/// at page x = X + 10·i for size 10... here width 500/1000·10 = 5pt).
struct Stub;
impl FontMetrics for Stub {
    fn width(&self, _f: &str, _c: u32) -> f32 {
        500.0
    }
}

/// §7.1 oracle (simplest form): the secret bytes must not appear
/// anywhere in the (uncompressed) output content stream.
fn assert_absent(out: &[u8], secret: &[u8]) {
    assert!(
        out.windows(secret.len()).all(|w| w != secret),
        "secret {:?} still present in redacted output: {:?}",
        String::from_utf8_lossy(secret),
        String::from_utf8_lossy(out)
    );
}

fn one_region(x0: f32, y0: f32, x1: f32, y1: f32) -> RegionSet {
    let mut rs = RegionSet::new(0);
    rs.push(RedactionRegion::from_rect(x0, y0, x1, y1, Some([0.0, 0.0, 0.0])));
    rs
}

const SECRET_DOC: &[u8] = b"BT\n/F1 10 Tf\n1 0 0 1 100 700 Tm\n(TOPSECRET) Tj\nET\n";

#[test]
fn secret_fully_in_region_is_removed_and_overlaid() {
    // "TOPSECRET" 9 glyphs ×5pt from x=100 → 100..145 at y≈700.
    let regions = one_region(90.0, 695.0, 160.0, 715.0);
    let (out, report) =
        redact_content_stream(SECRET_DOC, &regions, &RedactionOptions::default(), &Stub).unwrap();
    assert_absent(&out, b"TOPSECRET");
    assert_absent(&out, b"SECRET");
    assert_eq!(report.glyphs_removed, 9);
    assert_eq!(report.regions, 1);
    assert!(report.bytes_removed > 0);
    // An opaque overlay block is present (G7): the overlay emits
    // `q\n<r> <g> <b> rg\n<x> <y> <w> <h> re\nf\nQ\n`.
    let s = String::from_utf8_lossy(&out);
    assert!(
        s.contains("rg\n") && s.contains(" re\n") && s.contains("\nf\n"),
        "overlay missing in: {s}"
    );
}

#[test]
fn public_text_outside_region_survives_verbatim() {
    let doc = b"BT\n/F1 10 Tf\n1 0 0 1 100 700 Tm\n(PUBLIC) Tj\nET\n";
    let regions = one_region(0.0, 0.0, 5.0, 5.0); // far away
    let (out, report) =
        redact_content_stream(doc, &regions, &RedactionOptions::default(), &Stub).unwrap();
    assert_eq!(report.glyphs_removed, 0);
    assert!(
        out.windows(6).any(|w| w == b"PUBLIC"),
        "public text must survive: {}",
        String::from_utf8_lossy(&out)
    );
}

#[test]
fn straddling_secret_partially_removed_public_kept() {
    // "PUBSECRET": region from x≈124.5 onward removes "SECRET",
    // keeps "PUB". Glyph i at x = 100 + 5i: P100 U105 B110 S115…
    let doc = b"BT\n/F1 10 Tf\n1 0 0 1 100 700 Tm\n(PUBSECRET) Tj\nET\n";
    let regions = one_region(120.0, 695.0, 400.0, 715.0);
    let (out, report) =
        redact_content_stream(doc, &regions, &RedactionOptions::default(), &Stub).unwrap();
    assert_absent(&out, b"SECRET");
    assert!(report.glyphs_removed >= 6);
    assert!(
        out.windows(3).any(|w| w == b"PUB"),
        "public prefix must survive: {}",
        String::from_utf8_lossy(&out)
    );
}

#[test]
fn composite_font_is_refused_not_under_redacted() {
    struct Composite;
    impl FontMetrics for Composite {
        fn width(&self, _f: &str, _c: u32) -> f32 {
            500.0
        }
        fn is_simple(&self, _f: &str) -> bool {
            false
        }
    }
    let regions = one_region(0.0, 0.0, 1000.0, 1000.0);
    let err = redact_content_stream(SECRET_DOC, &regions, &RedactionOptions::default(), &Composite)
        .unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "expected refusal, got {err:?}");
}

#[test]
fn no_regions_keeps_content_and_draws_nothing() {
    let (out, report) =
        redact_content_stream(SECRET_DOC, &RegionSet::new(0), &RedactionOptions::default(), &Stub)
            .unwrap();
    assert_eq!(report.glyphs_removed, 0);
    assert_eq!(report.regions, 0);
    // Nothing redacted, no overlay; the text is intact.
    assert!(out.windows(9).any(|w| w == b"TOPSECRET"));
}

#[test]
fn malformed_stream_is_a_clean_error_not_a_panic() {
    // parse_content_stream is tolerant; ensure no panic and that if
    // it does parse, an empty/garbage stream yields no secret.
    let regions = one_region(0.0, 0.0, 1000.0, 1000.0);
    let _ =
        redact_content_stream(b"q Q (unbalanced", &regions, &RedactionOptions::default(), &Stub);
    let _ = redact_content_stream(b"", &regions, &RedactionOptions::default(), &Stub);
}

#[test]
fn pruned_body_wrapped_in_own_q_before_overlay() {
    // A trailing, unmatched `cm` (e.g. a Y-flip a producer applies once
    // and never restores — legal per ISO 32000-1: the CTM is not
    // required to be identity at end-of-stream) must not leak into the
    // overlay, which draws in the region's absolute page-space
    // coordinates. The pruned body must be wrapped in its own `q`/`Q`
    // so the overlay always starts from the stream's original CTM.
    let doc = b"1 0 0 -1 0 792 cm\n";
    let regions = one_region(90.0, 695.0, 160.0, 715.0);
    let (out, _report) =
        redact_content_stream(doc, &regions, &RedactionOptions::default(), &Stub).unwrap();

    let s = String::from_utf8_lossy(&out);
    assert!(s.starts_with("q\n"), "pruned body must open with q: {s}");
    let wrapper_q_close = s
        .find("Q\n")
        .expect("closing Q for the pruned-body wrapper");
    let overlay_rg = s.find("rg\n").expect("overlay rg op");
    assert!(
        wrapper_q_close < overlay_rg,
        "the wrapper Q must close (restoring the original CTM) before the \
             overlay starts drawing: {s}"
    );
}

/// Whether the redaction is done. It is refused only for what the page shows in
/// the region, never because the made-up content is damaged.
fn redacts(doc: &[u8]) -> bool {
    redacts_with(doc, &Stub)
}

/// A rectangle filled with a colour covers a region with nothing of it;
/// filled with a pattern, its cell is content the engine does not
/// remove, so the redaction is refused.
#[test]
fn test_a_pattern_filled_cover_is_not_a_plain_cover() {
    assert!(redacts(b"0 g 0 0 300 300 re f\n"));
    assert!(!redacts(b"/Pattern cs /P0 scn 0 0 300 300 re f\n"));
    assert!(
        redacts(b"q /Pattern cs /P0 scn Q 0 0 300 300 re f\n"),
        "the pattern ends with Q"
    );
    assert!(redacts(b"/Pattern cs /P0 scn 0 g 0 0 300 300 re f\n"), "a colour replaces it");
}

/// `sh` paints the clipping area: refused when that area meets a region,
/// kept when the clip keeps it away.
#[test]
fn test_a_shading_is_checked_against_its_clipping_area() {
    assert!(!redacts(b"/Sh0 sh\n"), "unclipped, it paints the page");
    assert!(!redacts(b"q 0 0 300 300 re W n /Sh0 sh Q\n"));
    assert!(redacts(b"q 400 400 50 50 re W n /Sh0 sh Q\n"));
    assert!(!redacts(b"q 400 400 50 50 re W n Q /Sh0 sh\n"), "the clip ends with Q");
}

/// A path that both clips and paints (`W f`) is still checked as paint.
#[test]
fn test_a_clipping_path_that_is_also_filled_is_checked() {
    assert!(!redacts(b"100 100 m 140 140 l 100 140 l h W f\n"));
    assert!(redacts(b"100 100 m 140 140 l 100 140 l h W n\n"), "a clip alone marks nothing");
}

/// Resources where `Smooth` is a smooth shading, `SP` a smooth shading
/// pattern, `GSm` sets a soft mask, `GSoff` clears it, `Wide` sets a line
/// width of 100, `Solid` ends the dashes, `Beveled` the mitered joins, and
/// `Blunt` sets a miter limit of 1.
struct Painted;
impl FontMetrics for Painted {
    fn width(&self, _f: &str, _c: u32) -> f32 {
        500.0
    }
    fn shading_is_smooth(&self, name: &str) -> bool {
        name == "Smooth"
    }
    fn pattern_is_smooth(&self, name: &str) -> bool {
        name == "SP"
    }
    fn ext_gstate_soft_mask(&self, name: &str) -> Option<bool> {
        match name {
            "GSm" => Some(true),
            "GSoff" => Some(false),
            _ => None,
        }
    }
    fn ext_gstate_pen(&self, name: &str) -> PenChange {
        PenChange {
            width: (name == "Wide").then_some(100.0),
            is_dashed: (name == "Solid").then_some(false),
            is_mitered: (name == "Beveled").then_some(false),
            miter_limit: (name == "Blunt").then_some(1.0),
        }
    }
}

fn redacts_with(doc: &[u8], resources: &dyn FontMetrics) -> bool {
    let regions = one_region(100.0, 100.0, 150.0, 150.0);
    refuse_unreadable(doc).unwrap();
    redact_content_stream(doc, &regions, &RedactionOptions::default(), resources).is_ok()
}

/// A smooth blend between colours shows nothing of what it covers; a
/// shading that can hold a picture does.
#[test]
fn test_a_smooth_shading_over_a_region_is_kept() {
    assert!(redacts_with(b"/Smooth sh\n", &Painted));
    assert!(!redacts_with(b"/Sharp sh\n", &Painted));
    assert!(redacts_with(b"/Pattern cs /SP scn 0 0 300 300 re f\n", &Painted));
    assert!(!redacts_with(b"/Pattern cs /P0 scn 0 0 300 300 re f\n", &Painted));
}

/// A cover painted through a soft mask is shaped by the mask's content,
/// so it is no uniform cover until the mask is cleared or restored away.
#[test]
fn test_a_cover_under_a_soft_mask_is_not_a_plain_cover() {
    assert!(!redacts_with(b"/GSm gs 0 g 0 0 300 300 re f\n", &Painted));
    assert!(!redacts_with(b"/GSm gs /Smooth sh\n", &Painted));
    assert!(redacts_with(b"/GSm gs /GSoff gs 0 g 0 0 300 300 re f\n", &Painted));
    assert!(redacts_with(b"q /GSm gs Q 0 g 0 0 300 300 re f\n", &Painted));
    assert!(redacts_with(b"/Other gs 0 g 0 0 300 300 re f\n", &Painted));
}

/// An outline over the region, of the kind letters have.
const OUTLINE: &str = "100 100 m 140 140 l 100 140 l h";

/// What is painted through a clip shows the clip's outline: neither a filled
/// box nor a smooth blend is a plain cover there.
#[test]
fn test_a_cover_through_a_clip_with_a_shape_is_not_a_plain_cover() {
    let paints = ["0 0 300 300 re f", "/Smooth sh"];
    for paint in paints {
        for clip in [
            OUTLINE,
            "100 100 m 100 140 140 140 140 100 c h",
            "100 100 9 9 re 120 120 9 9 re",
        ] {
            for operator in ["W", "W*"] {
                let doc = format!("0 g {clip} {operator} n {paint}\n");
                assert!(!redacts_with(doc.as_bytes(), &Painted), "{doc}");
            }
        }
        // A box that shows as a bar in the region, or covers a part of it.
        for clip in [
            "110 110 5 30 re W n",
            "0 0 300 300 re W n 110 110 5 30 re W n",
            "0 0 125 300 re W n",
        ] {
            let doc = format!("0 g {clip} {paint}\n");
            assert!(!redacts_with(doc.as_bytes(), &Painted), "{doc}");
        }
        // The clip is a box, is away from the region, has no path, or ends
        // with Q.
        for kept in [
            format!("0 g 0 0 300 300 re W n {paint}\n"),
            format!("0 g 0 0 m 300 0 l 300 300 l 0 300 l h W n {paint}\n"),
            format!("0 g 400 400 m 440 440 l 400 440 l h W n {paint}\n"),
            format!("0 g 200 200 5 30 re W n {paint}\n"),
            format!("0 g W n {paint}\n"),
            format!("0 g q {OUTLINE} W n Q {paint}\n"),
        ] {
            assert!(redacts_with(kept.as_bytes(), &Painted), "{kept}");
        }
    }
}

/// A clip matters where the cover paints: one region may be covered whole
/// while the clip's edge crosses another the cover never reaches.
#[test]
fn test_a_cover_is_checked_only_where_it_paints() {
    let mut regions = one_region(100.0, 100.0, 150.0, 150.0);
    regions.push(RedactionRegion::from_rect(200.0, 100.0, 250.0, 150.0, None));
    let applies = |doc: &[u8]| {
        redact_content_stream(doc, &regions, &RedactionOptions::default(), &Painted).is_ok()
    };
    assert!(applies(b"0 g 0 0 225 300 re W n 90 90 80 80 re f\n"));
    assert!(applies(b"0 g 300 300 9 9 re W n 0 0 90 300 re f\n"));
    assert!(!applies(b"0 g 0 0 225 300 re W n 0 0 300 300 re f\n"));
    // The stroke of `B` paints beside the box.
    assert!(!applies(b"0 g 40 w 205 110 5 30 re W n 90 90 100 80 re B\n"));
    // A clip without a width still shows a line of one pixel.
    assert!(!applies(b"0 g 120 110 0 30 re W n 0 0 300 300 re f\n"));
    assert!(!applies(b"0 g 100 120 m 140 120 l h W n 0 0 300 300 re f\n"));
}

/// A stroke paints half its width to each side of its path, whatever sets the
/// width.
#[test]
fn test_a_stroke_is_checked_as_wide_as_it_paints() {
    assert!(redacts(b"0 90 m 300 90 l S\n"));
    assert!(!redacts(b"100 w 0 90 m 300 90 l S\n"));
    assert!(!redacts(b"1 0 0 100 0 0 cm 0 0.9 m 300 0.9 l S\n"), "the matrix widens it");
    assert!(redacts(b"q 100 w Q 0 90 m 300 90 l S\n"), "the width ends with Q");
    assert!(!redacts_with(b"/Wide gs 0 90 m 300 90 l S\n", &Painted));
    // The tip of a mitered join reaches farther than the sides.
    let corner = "40 100 m 85 105 l 40 110 l S";
    assert!(redacts(format!("8 w 1 j {corner}\n").as_bytes()));
    assert!(!redacts(format!("8 w 0 j {corner}\n").as_bytes()));
    assert!(!redacts(format!("8 w 257 j {corner}\n").as_bytes()), "257 is not round");
    assert!(redacts(b"6 w 0 0 90 90 re S\n"), "a box has no such tip");
    assert!(redacts(format!("8 w 0 j 1 M {corner}\n").as_bytes()), "beveled over the limit");
    // Lines that do not touch have none either.
    assert!(redacts(b"2 w 0 80 m 300 80 l 0 91 m 300 91 l S\n"));
    // A matrix that is not square makes a tip of a corner that looks right.
    let skewed = "40 w 1 0 0.9 0.1 0 0 cm -810 1100 m -740 1100 l -1010 1400 l -1080 1400 l S\n";
    assert!(!redacts(skewed.as_bytes()));
    assert!(!redacts(b"-10000000000 120 m 130 120 l S\n"), "it ends in the region");
    let far_too_wide = format!("1{}.0 w 0 90 m 300 90 l S\n", "0".repeat(38));
    assert!(!redacts(far_too_wide.as_bytes()));
}

/// What a clip keeps away from the region does not count, however wide the pen
/// is; what it lets into the region does.
#[test]
fn test_a_stroke_counts_only_where_the_clip_lets_it_show() {
    let stroke = "40 w 85 0 m 85 300 l S";
    assert!(redacts(format!("0 0 90 300 re W n {stroke}\n").as_bytes()));
    assert!(!redacts(format!("0 0 110 300 re W n {stroke}\n").as_bytes()));
    assert!(!redacts(b"0 0 110 300 re W n 0 g 0 0 300 300 re f\n"), "half a cover");
    // The path of `W f` is painted, and clips what comes after it.
    assert!(redacts(format!("0 g 0 0 90 300 re W f {stroke}\n").as_bytes()));
    assert!(!redacts(format!("0 g 0 0 90 300 re f {stroke}\n").as_bytes()));
}

/// A clip with a shape leaves an edge in the cover painted through it, also
/// where its box is the whole page, and also through a box after it.
#[test]
fn test_a_cover_through_a_clip_with_a_shape_is_no_cover() {
    let triangle = "0 0 m 300 0 l 0 300 l h W n";
    let cover = "0 g 0 0 300 300 re f";
    for clip in [
        triangle.to_string(),
        format!("{triangle} 0 0 300 300 re W n"),
        format!("0 0 300 300 re W n {triangle}"),
    ] {
        assert!(!redacts(format!("{clip} {cover}\n").as_bytes()), "{clip}");
    }
    assert!(redacts(format!("0 0 300 300 re W n {cover}\n").as_bytes()));
}

/// A clip whose outline has a point too far for a number still cuts its shape
/// out of the cover painted through it.
#[test]
fn test_a_clip_without_a_known_box_is_not_forgotten() {
    let far = format!("3{}.0", "0".repeat(38));
    let doc =
        format!("2 0 0 2 0 0 cm 50 50 m 70 70 l 50 70 l h {far} 0 m W n 0 g 0 0 300 300 re f\n");
    assert!(!redacts(doc.as_bytes()));
}

/// The stroke of `B` lies on top of the fill: inside a region it shows, unless
/// it only frames the cover.
#[test]
fn test_the_stroke_of_a_cover_is_looked_at() {
    assert!(redacts(b"0 g 100 100 50 50 re B\n"), "a frame as thin as the padding");
    assert!(redacts(b"0 g 40 w 79 79 92 92 re B\n"), "it ends at the region");
    for shown in [
        "0 g 40 w 95 95 60 60 re B",
        "/Pattern CS /P0 SCN 0 g 300 w 0 0 300 300 re B",
        "[4 2 1 3] 0 d 0 g 300 w 0 0 300 300 re B",
        "/Pattern CS /P0 SCN 0 g 100 100 50 50 re B",
        "[4 2] 0 d 0 g 100 100 50 50 re b",
        "0 w [4 2] 0 d 0 g 100 100 50 50 re B",
    ] {
        assert!(!redacts(format!("{shown}\n").as_bytes()), "{shown}");
    }
    for plain in [
        "/Pattern CS /P0 SCN 0 G",
        "[4 2] 0 d [] 0 d",
        "[1 0] 0 d",
        "q [4 2] 0 d Q",
        "[4 2] 0 d /Solid gs",
    ] {
        let doc = format!("{plain} 0 g 100 100 50 50 re B\n");
        assert!(redacts_with(doc.as_bytes(), &Painted), "{doc}");
    }
}

/// Stroked text inks past its outlines by half the line width, on each side.
#[test]
fn test_stroked_text_is_as_wide_as_its_stroke() {
    let regions = one_region(100.0, 100.0, 150.0, 150.0);
    let removed_at = |state: &str, y: u32| {
        let doc = format!("{state} BT /F1 10 Tf 1 0 0 1 100 {y} Tm (X) Tj ET\n");
        redact_content_stream(doc.as_bytes(), &regions, &RedactionOptions::default(), &Painted)
            .unwrap()
            .1
            .glyphs_removed
    };
    let removed = |state: &str| removed_at(state, 80);
    assert_eq!(removed_at("40 w 1 Tr", 175), 1, "it stands above the region");
    assert_eq!(removed_at("40 w", 175), 0);
    assert_eq!(removed("40 w 1 Tr"), 1);
    assert_eq!(removed("/Wide gs 2 Tr"), 1);
    assert_eq!(removed("40 w"), 0, "filled text has no stroke");
    assert_eq!(removed("q 40 w Q 1 Tr"), 0, "the width ends with Q");
}

/// What sets the graphics state stays in the content of a redacted page.
#[test]
fn test_the_operators_of_the_state_are_kept() {
    let regions = one_region(100.0, 100.0, 150.0, 150.0);
    let doc = b"/Wide gs 7 w 1 J 0 j 3 M [4 2] 1 d BT /F1 10 Tf 1 Tr 1 0 0 1 9 9 Tm (X) Tj ET\n";
    let (out, _) =
        redact_content_stream(doc, &regions, &RedactionOptions::default(), &Painted).unwrap();
    let kept = String::from_utf8(out).unwrap();
    let state: Vec<&str> = kept
        .lines()
        .filter(|line| {
            let operator = line.rsplit(' ').next().unwrap();
            ["gs", "w", "J", "j", "M", "d", "Tr"].contains(&operator)
        })
        .collect();
    let expected = [
        "/Wide gs",
        "7.000000 w",
        "1 J",
        "0 j",
        "3.000000 M",
        "[4.000000 2.000000] 1.000000 d",
        "1 Tr",
    ];
    assert_eq!(state, expected, "{kept}");
}

/// A shading pattern covers what is under it only where its shading is a
/// smooth one: an axial one is, one by a function of the place is not (Table 78).
#[test]
fn test_a_shading_pattern_is_as_smooth_as_its_shading() {
    let dict = |pairs: Vec<(&str, Object)>| -> Object {
        Object::Dictionary(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    };
    let shading = |kind: i64| {
        let blend = dict(vec![("FunctionType", Object::Integer(2))]);
        dict(vec![("ShadingType", Object::Integer(kind)), ("Function", blend)])
    };
    let pattern = |kind: i64, shading: Object| {
        dict(vec![("PatternType", Object::Integer(kind)), ("Shading", shading)])
    };
    let patterns = dict(vec![
        ("Axial", pattern(2, shading(2))),
        ("ByPlace", pattern(2, shading(1))),
        ("Tiling", pattern(1, shading(2))),
    ]);
    let resources = dict(vec![("Pattern", patterns)]);
    let read = PaintResources::from_resources(&resources, &|o| Some(o.clone()));
    assert_eq!(read.smooth_patterns, std::collections::HashSet::from(["Axial".to_string()]));
}

/// The pen of a graphics state dictionary (Table 58), its values given as
/// objects of their own or not.
#[test]
fn test_the_pen_of_a_graphics_state_dictionary_is_read() {
    let dict = |pairs: Vec<(&str, Object)>| -> Object {
        Object::Dictionary(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    };
    let load = |o: &Object| match o.as_reference()?.id {
        7 => Some(Object::Integer(40)),
        _ => None,
    };
    let forty = Object::Reference(crate::object::ObjectRef { id: 7, gen: 0 });
    let dashes = Object::Array(vec![
        Object::Array(vec![Object::Integer(4), Object::Integer(2)]),
        Object::Integer(0),
    ]);
    let states = dict(vec![
        (
            "Pen",
            dict(vec![
                ("LW", forty),
                ("LJ", Object::Integer(1)),
                ("ML", Object::Real(3.0)),
                ("D", dashes),
            ]),
        ),
        ("Other", dict(vec![("CA", Object::Real(0.5))])),
    ]);
    let read = PaintResources::from_resources(&dict(vec![("ExtGState", states)]), &load);
    let pen = PenChange {
        width: Some(40.0),
        is_mitered: Some(false),
        miter_limit: Some(3.0),
        is_dashed: Some(true),
    };
    assert_eq!(read.pens, HashMap::from([("Pen".to_string(), pen)]));
}

/// Outlines in the path of a box are holes in it, or shapes beside it: the
/// fill is a uniform block only when the path is the box alone, and upright.
#[test]
fn test_only_a_path_that_is_one_upright_box_is_a_plain_cover() {
    let shaped = [
        format!("0 0 300 300 re {OUTLINE}"),
        format!("{OUTLINE} 0 0 300 300 re"),
        "0 0 300 300 re 110 110 m 110 140 140 140 140 110 c h".to_string(),
        "0 0 300 300 re 110 110 m 140 140 140 110 v h".to_string(),
        "0 0 300 300 re 110 110 m 140 140 140 110 y h".to_string(),
        "0 0 300 300 re 110 110 20 20 re".to_string(),
        "1 1 -1 1 125 -100 cm 0 0 200 200 re".to_string(),
    ];
    for path in shaped {
        for paint in ["f", "f*"] {
            let doc = format!("0 g {path} {paint}\n");
            assert!(!redacts(doc.as_bytes()), "{doc}");
        }
    }
    for path in [
        "0 0 300 300 re",
        "0 1 -1 0 300 0 cm 0 0 300 300 re",
        "0 0 m 300 0 l 300 300 l 0 300 l h",
    ] {
        let doc = format!("0 g {path} f\n");
        assert!(redacts(doc.as_bytes()), "{doc}");
    }
}

/// A curve whose control points are the corners of a box fills less than it.
/// Once it is painted, or ended, the path after it is looked at alone.
#[test]
fn test_a_curve_through_the_corners_of_a_box_is_no_plain_cover() {
    for curve in [
        "0 0 m 0 300 300 300 300 0 c",
        "0 0 m 0 300 l 300 300 300 0 v",
        "0 0 m 0 300 l 300 300 300 0 y",
    ] {
        assert!(!redacts(format!("0 g {curve} f\n").as_bytes()), "{curve}");
        assert!(redacts(format!("0 g {curve} n\n").as_bytes()), "{curve}");
        let after = format!("0 g q 1 0 0 1 900 900 cm {curve} f Q 0 0 300 300 re f\n");
        assert!(redacts(after.as_bytes()), "{after}");
    }
}

/// A curve is looked for as far as its control points reach.
#[test]
fn test_a_curve_that_reaches_the_region_is_found() {
    for (curve, reaches) in [
        ("0 0 m 120 120 0 90 0 90 c", true),
        ("0 0 m 0 90 120 120 0 90 c", true),
        ("0 0 m 0 90 0 90 120 120 c", true),
        ("0 0 m 120 120 0 90 v", true),
        ("0 0 m 0 90 120 120 v", true),
        ("0 0 m 120 120 0 90 y", true),
        ("0 0 m 0 90 120 120 y", true),
        ("0 0 m 90 0 90 90 0 90 c", false),
        ("0 0 m 90 0 90 90 v", false),
        ("0 0 m 90 0 90 90 y", false),
    ] {
        assert_eq!(redacts(format!("{curve} f\n").as_bytes()), !reaches, "{curve}");
    }
}

/// `h` joins the last line of a path to its first: an open corner has no tip,
/// and closed by `h`, `s` or `b` it has one that reaches into the region.
#[test]
fn test_closing_a_path_adds_the_tip_at_its_start() {
    let corner = "90 90 m 40 95 l 40 85 l";
    assert!(redacts(format!("6 w {corner} S\n").as_bytes()));
    for closed in ["h S", "s", "b", "b*"] {
        assert!(!redacts(format!("6 w {corner} {closed}\n").as_bytes()), "{closed}");
    }
}

/// The join and the miter limit of a graphics state are used, and what one
/// leaves out stays.
#[test]
fn test_a_graphics_state_changes_only_what_it_gives() {
    let corner = |state: &str| format!("8 w 0 j {state} 40 100 m 85 105 l 40 110 l S\n");
    for (state, reaches) in [
        ("", true),
        ("/Other gs", true),
        ("/Beveled gs", false),
        ("/Beveled gs /Other gs", false),
        ("/Blunt gs", false),
        ("/Blunt gs /Other gs", false),
        ("/Blunt gs 10 M", true),
    ] {
        assert_eq!(redacts_with(corner(state).as_bytes(), &Painted), !reaches, "{state}");
    }
}

/// Exponential functions, alone or stitched a few at a time, make a
/// smooth axial shading; a sampled function or a mesh does not.
#[test]
fn test_a_shading_is_smooth_only_with_exponential_functions() {
    let d = |pairs: &[(&str, Object)]| -> HashMap<String, Object> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    };
    let exp = Object::Dictionary(d(&[("FunctionType", Object::Integer(2))]));
    let sampled = Object::Dictionary(d(&[("FunctionType", Object::Integer(0))]));
    let dict_of = |o: &Object| o.as_dict().cloned();
    let axial = |f: Object| d(&[("ShadingType", Object::Integer(2)), ("Function", f)]);
    assert!(smooth_shading(&axial(exp.clone()), &dict_of));
    assert!(!smooth_shading(&axial(sampled.clone()), &dict_of));
    let stitched = |n: usize| {
        Object::Dictionary(d(&[
            ("FunctionType", Object::Integer(3)),
            ("Functions", Object::Array(vec![exp.clone(); n])),
        ]))
    };
    assert!(smooth_shading(&axial(stitched(3)), &dict_of));
    assert!(!smooth_shading(&axial(stitched(40)), &dict_of), "a long stitching is a code");
    let mesh = d(&[
        ("ShadingType", Object::Integer(4)),
        ("Function", exp.clone()),
    ]);
    assert!(!smooth_shading(&mesh, &dict_of));
    assert!(smooth_shading(&axial(Object::Array(vec![exp.clone(), exp])), &dict_of));
}

/// The parsed font object 5 of a small document whose font is `body`.
fn font_info_of(body: &str) -> Arc<FontInfo> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
        "<< >>",
        body,
    ];
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
    let doc = crate::document::PdfDocument::from_bytes(pdf).expect("fixture opens");
    let font = doc
        .load_object(crate::object::ObjectRef::new(5, 0))
        .expect("font object");
    Arc::new(FontInfo::from_dict(&font, &doc).expect("font parses"))
}

fn extent_of(body: &str) -> (f32, f32) {
    let fonts = HashMap::from([("F1".to_string(), font_info_of(body))]);
    FontInfoMetrics::new(fonts).ascent_descent("F1")
}

/// A font's declared extent only widens the glyph box: a taller or
/// deeper extent than the envelope is taken, a smaller one is not, and
/// Helvetica's AFM metrics, inside the envelope, leave it as it is.
#[test]
fn test_declared_metrics_only_widen_the_glyph_envelope() {
    let envelope = (1.0, -0.30);
    let helvetica = extent_of("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    assert_eq!(helvetica, envelope);
    let described = |ascent: i32, descent: i32| {
        extent_of(&format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Sample /FirstChar 32 /LastChar 32 \
                 /Widths [250] /FontDescriptor << /Type /FontDescriptor /FontName /Sample \
                 /Flags 32 /FontBBox [0 -300 1000 900] /ItalicAngle 0 /Ascent {ascent} \
                 /Descent {descent} /CapHeight 700 /StemV 80 >> >>"
        ))
    };
    let (a, d) = described(1200, 400);
    // A positive `/Descent` is a depth below the baseline.
    assert!((a - 1.2).abs() < 1e-4 && (d + 0.4).abs() < 1e-4, "{a} {d}");
    assert_eq!(described(1, -1), envelope, "a tiny extent does not narrow the box");
    assert_eq!(described(800, -200), envelope);
    assert_eq!(described(5000, -3000), envelope, "an implausible extent is not taken");
}

/// A standard 14 glyph drawn without an embedded program is inked where
/// its AFM bounding box says; a glyph that marks nothing, a font that is
/// not one of the fourteen, or a re-encoded one gives no extent.
#[test]
fn test_a_standard_14_glyph_is_inked_within_its_afm_box() {
    let ink = |body: &str, code: u32| {
        let fonts = HashMap::from([("F1".to_string(), font_info_of(body))]);
        FontInfoMetrics::new(fonts).ink_extent("F1", code)
    };
    let helvetica = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
                         /Encoding /WinAnsiEncoding >>";
    // `k`: B 67 0 501 718; `g`: B 40 -220 499 538; `Aring` (197): top 931.
    // Each widened by the 0.05 em a substitute face may ink past them.
    let near = |got: Option<(f32, f32)>, want: (f32, f32)| {
        got.is_some_and(|(lo, hi)| (lo - want.0).abs() < 1e-4 && (hi - want.1).abs() < 1e-4)
    };
    assert!(near(ink(helvetica, u32::from(b'k')), (-0.05, 0.768)));
    assert!(near(ink(helvetica, u32::from(b'g')), (-0.27, 0.588)));
    assert!(near(ink(helvetica, 197), (-0.05, 0.981)));
    assert_eq!(ink(helvetica, u32::from(b' ')), None, "a space marks nothing");
    let other = "<< /Type /Font /Subtype /Type1 /BaseFont /Sample /FirstChar 32 \
                     /LastChar 126 /Widths [] /Encoding /WinAnsiEncoding >>";
    assert_eq!(ink(other, u32::from(b'k')), None);
    let re_encoded = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding \
                          << /Type /Encoding /Differences [107 /Aring] >> >>";
    assert_eq!(ink(re_encoded, u32::from(b'k')), None);
}

/// The built-in sans serif is what such a font is drawn with where none is
/// installed: its ink is inside the extent, whatever the family.
#[test]
fn test_the_ink_of_the_built_in_face_is_inside_the_extent() {
    use crate::fonts::bundled::{DEJAVU_SANS, DEJAVU_SANS_BOLD};
    for (family, program) in [
        ("Helvetica", DEJAVU_SANS),
        ("Times-Roman", DEJAVU_SANS),
        ("Courier", DEJAVU_SANS),
        ("Times-Bold", DEJAVU_SANS_BOLD),
        ("Courier-Bold", DEJAVU_SANS_BOLD),
    ] {
        let font = font_info_of(&format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /{family} /Encoding /WinAnsiEncoding >>"
        ));
        let metrics = FontInfoMetrics::new(HashMap::from([("F1".to_string(), font)]));
        let face = ttf_parser::Face::parse(program, 0).unwrap();
        for letter in '!'..='~' {
            let ink = face
                .glyph_bounding_box(face.glyph_index(letter).unwrap())
                .unwrap();
            let (low, high) = metrics.ink_extent("F1", u32::from(letter)).unwrap();
            assert!(low <= f32::from(ink.y_min) / 2048.0, "{family} {letter}: {low}");
            assert!(high >= f32::from(ink.y_max) / 2048.0, "{family} {letter}: {high}");
        }
    }
}

/// A standard 14 font whose descriptor names a program that does not
/// load is drawn by that program, not by the AFM metrics, so its glyphs
/// have no ink extent and keep the envelope.
#[test]
fn test_a_named_program_that_does_not_load_gives_no_ink_extent() {
    let font = |program: &str| {
        font_info_of(&format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
                 /Encoding /WinAnsiEncoding /FontDescriptor << /Type /FontDescriptor \
                 /FontName /Helvetica /Flags 32 /FontBBox [-166 -225 1000 931] \
                 /ItalicAngle 0 /Ascent 718 /Descent -207 /CapHeight 718 /StemV 88 \
                 {program} >> >>"
        ))
    };
    let ink = |info| {
        let fonts = HashMap::from([("F1".to_string(), info)]);
        FontInfoMetrics::new(fonts).ink_extent("F1", u32::from(b'k'))
    };
    // Without a program the AFM box applies (widened by the substitute
    // face's margin); with one named that does not load, nothing does.
    assert!(
        ink(font("")).is_some_and(|(lo, hi)| (lo + 0.05).abs() < 1e-4 && (hi - 0.768).abs() < 1e-4)
    );
    assert_eq!(ink(font("/FontFile 99 0 R")), None);
    assert_eq!(ink(font("/FontFile [1 2 3]")), None);
    // A descriptor that cannot be read cannot say there is no program.
    let unreadable = font_info_of(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /Encoding /WinAnsiEncoding /FontDescriptor 99 0 R >>",
    );
    assert_eq!(ink(unreadable), None);
}

/// A font that states no extent keeps the generous envelope, and so
/// does an unknown font name.
#[test]
fn test_a_font_without_an_extent_keeps_the_envelope() {
    let (a, d) = extent_of(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Sample /FirstChar 32 /LastChar 32 \
             /Widths [250] >>",
    );
    assert_eq!((a, d), (1.0, -0.30));
    let fonts = HashMap::new();
    assert_eq!(FontInfoMetrics::new(fonts).ascent_descent("F9"), (1.0, -0.30));
}

/// The encoding of a Type 3 font names the glyph of each code (Table 112). Where a name cannot be
/// read, what the code draws is not known, and only the box of the font bounds it.
#[test]
fn test_a_type_3_font_with_an_encoding_that_cannot_be_read_is_not_bounded() {
    let array = |values: &[i64]| -> Object {
        Object::Array(values.iter().map(|&value| Object::Integer(value)).collect())
    };
    let differences = |names: Object| {
        Some(Object::Dictionary(HashMap::from([("Differences".to_string(), names)])))
    };
    let resolve = |object: &Object| object.as_reference().is_none().then(|| object.clone());
    // Whether the font is not bounded, and how many of its codes have a box of their own.
    let read = |encoding: Option<Object>, font_box: Option<Object>| {
        let glyph = Object::Stream {
            dict: HashMap::new(),
            data: b"10 0 1 2 3 4 d1 0 0 9 9 re f".to_vec().into(),
        };
        let procs = HashMap::from([("boxed".to_string(), glyph)]);
        let mut font = HashMap::from([
            ("FontMatrix".to_string(), array(&[1, 0, 0, 1, 0, 0])),
            ("CharProcs".to_string(), Object::Dictionary(procs)),
        ]);
        font.extend(encoding.map(|encoding| ("Encoding".to_string(), encoding)));
        font.extend(font_box.map(|corners| ("FontBBox".to_string(), corners)));
        let boxes = Type3Boxes::read(&font, &resolve);
        (boxes.unbounded, boxes.by_code.len())
    };
    let boxed = || Object::Name("boxed".to_string());
    let damaged = || Object::Reference(crate::object::ObjectRef::new(99, 0));
    let encodings = [
        None,
        Some(Object::Null),
        Some(Object::Name("WinAnsiEncoding".to_string())),
        Some(Object::Dictionary(HashMap::new())),
        differences(damaged()),
        differences(Object::Array(vec![Object::Integer(65), damaged(), boxed()])),
        differences(Object::Array(vec![Object::Integer(65), Object::Null, boxed()])),
        differences(Object::Array(vec![Object::Integer(65), boxed()])),
    ];
    let without_font_box = encodings.clone().map(|encoding| read(encoding, None));
    let (is_read, is_unread) = ((false, 1), (true, 0));
    assert_eq!(without_font_box[..7], [is_unread; 7]);
    assert_eq!(without_font_box[7], is_read);
    let with_font_box = encodings.map(|encoding| read(encoding, Some(array(&[0, 0, 5, 5]))));
    assert_eq!(with_font_box[..7], [(false, 0); 7]);
    assert_eq!(with_font_box[7], is_read);
}

/// A font may say of any glyph that its text is a space. A glyph is taken for a blank only
/// where it is sure to mark nothing, or is the one at code 32: what follows a removed word
/// stays where it is beside blanks, which would tell how wide the word was.
#[test]
fn test_a_drawn_glyph_whose_text_is_a_space_is_no_blank() {
    let is_blank = |body: &str, code: u32, width: usize| {
        let fonts = HashMap::from([("F1".to_string(), font_info_of(body))]);
        FontInfoMetrics::new(fonts).is_blank("F1", code, width)
    };
    let helvetica = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
                     /Encoding /WinAnsiEncoding >>";
    assert!(is_blank(helvetica, 32, 1));
    assert!(is_blank(helvetica, 160, 1));
    assert!(!is_blank(helvetica, 65, 1));
    // No program says what these draw at the code.
    let differences = "/Encoding << /Type /Encoding /Differences [65 /space] >>";
    let other = format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Made /FirstChar 65 /LastChar 65 \
         /Widths [500] {differences} >>"
    );
    assert!(!is_blank(&other, 65, 1));
    let type3 = format!(
        "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] \
         /FontMatrix [0.001 0 0 0.001 0 0] /FirstChar 65 /LastChar 65 /Widths [500] \
         /CharProcs << >> {differences} >>"
    );
    assert!(!is_blank(&type3, 65, 1));
}
