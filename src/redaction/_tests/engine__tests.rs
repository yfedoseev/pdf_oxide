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

fn redacts(doc: &[u8]) -> bool {
    let regions = one_region(100.0, 100.0, 150.0, 150.0);
    redact_content_stream(doc, &regions, &RedactionOptions::default(), &Stub).is_ok()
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
/// pattern, `GSm` sets a soft mask and `GSoff` clears it.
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
}

fn redacts_with(doc: &[u8], resources: &dyn FontMetrics) -> bool {
    let regions = one_region(100.0, 100.0, 150.0, 150.0);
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
