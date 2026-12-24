use super::*;

fn direct(_: &Object) -> Option<Object> {
    None
}

fn dict(entries: &[(&str, Object)]) -> HashMap<String, Object> {
    entries
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect()
}

fn reals(v: &[f32]) -> Object {
    Object::Array(v.iter().map(|&x| Object::Real(x as f64)).collect())
}

fn content(d: &HashMap<String, Object>) -> String {
    String::from_utf8(synthesise(d, &direct).expect("synthesised").content).unwrap()
}

/// Table 164: a link border is stroked inside /Rect in /C at its width;
/// with no colour there is no border.
#[test]
fn test_link_border_is_stroked_inside_its_rect_in_its_colour() {
    let link = |c: Option<Object>| {
        let mut d = dict(&[
            ("Subtype", Object::Name("Link".into())),
            ("Rect", reals(&[100.0, 400.0, 220.0, 420.0])),
            ("Border", reals(&[0.0, 0.0, 2.0])),
        ]);
        if let Some(c) = c {
            d.insert("C".to_string(), c);
        }
        d
    };
    let c = content(&link(Some(reals(&[1.0, 0.0, 0.0]))));
    assert!(c.contains("1 0 0 RG\n") && c.contains("2 w\n"), "{c}");
    assert!(c.contains("101 401 118 18 re S"), "{c}");
    assert!(synthesise(&link(None), &direct).is_none());
}

/// A link border at least as wide as the rectangle's smaller side
/// outlines nothing: stroked inside the rectangle it would spill over
/// the page around it.
#[test]
fn test_a_link_border_wider_than_its_rect_draws_nothing() {
    let link = dict(&[
        ("Subtype", Object::Name("Link".into())),
        ("Rect", reals(&[5.0, 25.0, 155.0, 45.0])),
        ("Border", reals(&[0.0, 0.0, 112.0])),
        ("C", reals(&[0.0, 0.0, 1.0])),
    ]);
    assert!(synthesise(&link, &direct).is_none());
}

/// §12.5.6.4: a note's icon keeps its size at the top-left of a large
/// /Rect instead of filling it.
#[test]
fn test_a_note_icon_keeps_its_size_in_a_large_rect() {
    let note = dict(&[
        ("Subtype", Object::Name("Text".into())),
        ("Rect", reals(&[0.0, 0.0, 612.0, 792.0])),
    ]);
    let c = content(&note);
    assert!(c.contains("q 20 0 0 20 0 772 cm"), "{c}");
}

/// Tables 172 and 181: a note draws its icon; a named stamp prints its
/// label through a font resource.
#[test]
fn test_note_and_stamp_draw_their_standard_appearance() {
    let note = dict(&[
        ("Subtype", Object::Name("Text".into())),
        ("Rect", reals(&[0.0, 0.0, 20.0, 20.0])),
    ]);
    assert!(content(&note).contains(" cm\n0.04 w"), "{}", content(&note));
    let stamp = dict(&[
        ("Subtype", Object::Name("Stamp".into())),
        ("Name", Object::Name("NotApproved".into())),
        ("Rect", reals(&[0.0, 0.0, 200.0, 60.0])),
    ]);
    let appearance = synthesise(&stamp, &direct).unwrap();
    let c = String::from_utf8(appearance.content).unwrap();
    assert!(c.contains("(NOT APPROVED) Tj"), "{c}");
    let resources = appearance
        .form_dict
        .get("Resources")
        .unwrap()
        .as_dict()
        .unwrap();
    assert!(resources
        .get("Font")
        .and_then(|f| f.as_dict())
        .is_some_and(|f| f.contains_key("F0")));
}

/// Table 185: a sound shows Speaker by default; Table 295: a movie
/// without a poster image draws nothing.
#[test]
fn test_sound_icon_and_movie_without_poster() {
    let sound = dict(&[
        ("Subtype", Object::Name("Sound".into())),
        ("Rect", reals(&[0.0, 0.0, 20.0, 20.0])),
    ]);
    assert!(content(&sound).contains("0.55 0.85 l"), "{}", content(&sound));
    let movie = dict(&[
        ("Subtype", Object::Name("Movie".into())),
        ("Rect", reals(&[0.0, 0.0, 20.0, 20.0])),
        (
            "Movie",
            Object::Dictionary(HashMap::from([("Poster".to_string(), Object::Boolean(true))])),
        ),
    ]);
    assert!(synthesise(&movie, &direct).is_none());
}

/// /DA gives the font size and the colour operator; black and no size
/// when it names none.
#[test]
fn test_parse_da_reads_size_and_colour() {
    assert_eq!(
        crate::annotations::parse_da("/Helv 18 Tf 1 0 0 rg"),
        (18.0, "1 0 0 rg".to_string())
    );
    assert_eq!(crate::annotations::parse_da("0.5 g /F1 9 Tf"), (9.0, "0.5 g".to_string()));
    assert_eq!(crate::annotations::parse_da(""), (0.0, "0 g".to_string()));
}

/// Words wrap at the width, measured in Helvetica.
#[test]
fn test_wrap_helvetica_breaks_between_words() {
    // "Hello" is 2.278 em; at 10 pt two words do not fit in 30 pt.
    let lines = wrap_helvetica("Hello Hello", 10.0, 30.0, 10);
    assert_eq!(lines.len(), 2);
    assert!((lines[0].1 - 22.78).abs() < 0.01, "{lines:?}");
    assert_eq!(wrap_helvetica("Hello Hello", 10.0, 100.0, 10).len(), 1);
    // Laid out only as far as asked.
    assert_eq!(wrap_helvetica(&"a ".repeat(1000), 10.0, 5.0, 3).len(), 3);
}

/// A closed arrow ends at the tip and is filled when asked; None draws
/// nothing.
#[test]
fn test_line_ending_shapes() {
    let arrow = line_ending("ClosedArrow", [100.0, 0.0], [0.0, 0.0], 1.0, true);
    assert!(arrow.contains(" 100 0 l ") && arrow.trim_end().ends_with('b'), "{arrow}");
    assert!(line_ending("None", [100.0, 0.0], [0.0, 0.0], 1.0, true).is_empty());
    assert!(line_ending("OpenArrow", [1.0, 1.0], [1.0, 1.0], 1.0, false).is_empty());
}

#[test]
fn test_square_is_filled_and_stroked_inside_its_rect() {
    let d = dict(&[
        ("Subtype", Object::Name("Square".into())),
        ("Rect", reals(&[50.0, 50.0, 150.0, 150.0])),
        ("C", reals(&[1.0, 0.0, 0.0])),
        ("IC", reals(&[1.0, 1.0, 0.0])),
        ("Border", reals(&[0.0, 0.0, 4.0])),
    ]);
    let c = content(&d);
    assert!(c.contains("1 1 0 rg\n"), "{c}");
    assert!(c.contains("1 0 0 RG\n"), "{c}");
    assert!(c.contains("4 w\n"), "{c}");
    assert!(c.contains("52 52 96 96 re b\n"), "{c}");
}

#[test]
fn test_circle_is_four_arcs_inside_its_rect() {
    let d = dict(&[
        ("Subtype", Object::Name("Circle".into())),
        ("Rect", reals(&[0.0, 0.0, 100.0, 50.0])),
        ("IC", reals(&[0.0, 0.0, 1.0])),
        ("Border", reals(&[0.0, 0.0, 2.0])),
    ]);
    let c = content(&d);
    // Deflated by 1: centre (50, 25), radii 49 and 24; four `c` then `b`.
    assert!(c.contains("99 25 m 99 "), "{c}");
    assert_eq!(c.matches(" c").count(), 4, "{c}");
    assert!(c.ends_with(" c b\n"), "{c}");
}

#[test]
fn test_no_border_width_means_fill_only() {
    let d = dict(&[
        ("Subtype", Object::Name("Square".into())),
        ("Rect", reals(&[0.0, 0.0, 10.0, 10.0])),
        ("IC", reals(&[1.0, 0.0, 0.0])),
        ("Border", reals(&[0.0, 0.0, -1.0])),
    ]);
    let c = content(&d);
    assert!(c.contains("0 0 10 10 re f\n"), "{c}");
}

#[test]
fn test_nothing_to_paint_is_no_appearance() {
    // Transparent stroke (empty /C) and no interior.
    let d = dict(&[
        ("Subtype", Object::Name("Circle".into())),
        ("Rect", reals(&[0.0, 0.0, 10.0, 10.0])),
        ("C", reals(&[])),
    ]);
    assert!(synthesise(&d, &direct).is_none());
    // An unknown subtype.
    let d = dict(&[
        ("Subtype", Object::Name("Popup".into())),
        ("Rect", reals(&[0.0, 0.0, 10.0, 10.0])),
    ]);
    assert!(synthesise(&d, &direct).is_none());
}

#[test]
fn test_border_width_prefers_bs_then_border_then_one() {
    let mut bs = HashMap::new();
    bs.insert("W".to_string(), Object::Integer(3));
    let d = dict(&[
        ("BS", Object::Dictionary(bs)),
        ("Border", reals(&[0.0, 0.0, 7.0])),
    ]);
    assert_eq!(border_width(&d, &direct), 3.0);
    let d = dict(&[("Border", reals(&[0.0, 0.0, 7.0]))]);
    assert_eq!(border_width(&d, &direct), 7.0);
    assert_eq!(border_width(&dict(&[]), &direct), 1.0);
}

#[test]
fn test_dash_comes_from_bs_d_or_border_fourth_element() {
    let mut bs = HashMap::new();
    bs.insert("S".to_string(), Object::Name("D".into()));
    bs.insert("D".to_string(), reals(&[3.0, 2.0]));
    assert_eq!(dash_operator(&dict(&[("BS", Object::Dictionary(bs))]), &direct), "[3 2] 0 d\n");
    let border = Object::Array(vec![
        Object::Integer(0),
        Object::Integer(0),
        Object::Integer(5),
        reals(&[3.0]),
    ]);
    assert_eq!(dash_operator(&dict(&[("Border", border)]), &direct), "[3] 0 d\n");
    assert_eq!(dash_operator(&dict(&[("Border", reals(&[0.0, 0.0, 5.0]))]), &direct), "");
}

#[test]
fn test_underline_strikeout_and_squiggly_marks_sit_at_fixed_offsets_in_the_quad() {
    let quad = reals(&[40.0, 120.0, 160.0, 120.0, 40.0, 100.0, 160.0, 100.0]);
    let base = |sub: &str| {
        dict(&[
            ("Subtype", Object::Name(sub.into())),
            ("Rect", reals(&[40.0, 100.0, 160.0, 120.0])),
            ("QuadPoints", quad.clone()),
            ("C", reals(&[0.0])),
        ])
    };
    assert!(content(&base("Underline")).contains("40 101 120 1 re f\n"));
    assert!(content(&base("StrikeOut")).contains("40 110 m 160 110 l S\n"));
    let squiggly = content(&base("Squiggly"));
    assert!(squiggly.starts_with("/GS gs\n"), "{squiggly}");
    assert!(squiggly.contains("40 102 m 42 100 l 44 102 l"), "{squiggly}");
}

/// A rotated quadrilateral is marked along its own baseline edge, not as
/// a level bar across its bounding box.
#[test]
fn test_an_underline_of_a_rotated_quad_follows_the_quad_baseline() {
    // 45 degrees: the first edge runs from (100, 100) to (170.7, 170.7).
    let quad = reals(&[100.0, 100.0, 170.7, 170.7, 92.9, 107.1, 163.6, 177.8]);
    let d = dict(&[
        ("Subtype", Object::Name("Underline".into())),
        ("Rect", reals(&[90.0, 100.0, 175.0, 180.0])),
        ("QuadPoints", quad),
        ("C", reals(&[0.0])),
    ]);
    let c = content(&d);
    assert!(c.contains("0.7071 0.7071 -0.7071 0.7071"), "{c}");
    assert!(c.contains(" 1 re f"), "{c}");
    assert!(c.contains("Q\n"), "{c}");
}

/// Table 175: with /LL the line proper is drawn LLO + |LL| away from the
/// /L points, the leaders run from LLO out to LLE past it, and the line
/// endings sit on the line proper, not at /L.
#[test]
fn test_a_line_with_leader_lines_is_drawn_away_from_its_l_points() {
    let d = dict(&[
        ("Subtype", Object::Name("Line".into())),
        ("Rect", reals(&[90.0, 90.0, 210.0, 140.0])),
        ("L", reals(&[100.0, 100.0, 200.0, 100.0])),
        ("LL", Object::Integer(20)),
        ("LLE", Object::Integer(5)),
        ("LLO", Object::Integer(2)),
        (
            "LE",
            Object::Array(vec![Object::Name("Butt".into()), Object::Name("None".into())]),
        ),
        ("C", reals(&[1.0, 0.0, 0.0])),
    ]);
    let c = content(&d);
    assert!(c.contains("100 122 m 200 122 l S\n"), "the line proper: {c}");
    assert!(!c.contains("100 100 m 200 100 l"), "no line between the /L points: {c}");
    assert!(
        c.contains("100 102 m 100 127 l 200 102 m 200 127 l S\n"),
        "the leader lines: {c}"
    );
    // The butt ending is across the line proper's start.
    assert!(c.contains("100 117.5 m 100 126.5 l S\n"), "the ending: {c}");

    // A negative /LL puts everything on the other side.
    let mut below = d.clone();
    below.insert("LL".to_string(), Object::Integer(-20));
    assert!(content(&below).contains("100 78 m 200 78 l S\n"), "{}", content(&below));

    // Without /LL the line is drawn between the /L points.
    let mut plain = d.clone();
    plain.remove("LL");
    assert!(content(&plain).contains("100 100 m 200 100 l S\n"), "{}", content(&plain));
}

#[test]
fn test_ink_strokes_each_polyline() {
    let d = dict(&[
        ("Subtype", Object::Name("Ink".into())),
        ("Rect", reals(&[0.0, 0.0, 100.0, 100.0])),
        ("C", reals(&[0.0, 0.0, 1.0])),
        ("Border", reals(&[0.0, 0.0, 6.0])),
        (
            "InkList",
            Object::Array(vec![reals(&[10.0, 10.0, 90.0, 10.0]), reals(&[50.0, 50.0])]),
        ),
    ]);
    let c = content(&d);
    assert!(c.contains("6 w 1 J 1 j\n"), "{c}");
    assert!(c.contains("10 10 m 90 10 l S\n"), "{c}");
    assert!(c.contains("50 50 m 50 50 l S\n"), "a lone point is a dot: {c}");
}

#[test]
fn test_opacity_lands_in_the_ext_g_state() {
    let d = dict(&[
        ("Subtype", Object::Name("Square".into())),
        ("Rect", reals(&[0.0, 0.0, 10.0, 10.0])),
        ("IC", reals(&[1.0])),
        ("CA", Object::Real(0.3)),
    ]);
    let ap = synthesise(&d, &direct).unwrap();
    let gs = ap.form_dict["Resources"].as_dict().unwrap()["ExtGState"]
        .as_dict()
        .unwrap()["GS"]
        .as_dict()
        .unwrap()
        .clone();
    assert!((gs["CA"].as_real().unwrap() - 0.3).abs() < 1e-6);
    assert!((gs["ca"].as_real().unwrap() - 0.3).abs() < 1e-6);
}

fn free_text(contents: Object) -> HashMap<String, Object> {
    dict(&[
        ("Subtype", Object::Name("FreeText".into())),
        ("Rect", reals(&[0.0, 0.0, 100.0, 40.0])),
        ("Contents", contents),
        ("DA", Object::String(b"/Helv 10 Tf 0 g".to_vec())),
    ])
}

fn utf16(s: &str) -> Object {
    let mut b = vec![0xFE, 0xFF];
    for u in s.encode_utf16() {
        b.extend_from_slice(&u.to_be_bytes());
    }
    Object::String(b)
}

/// A show string holds character codes of the font's encoding, not UTF-8
/// bytes: an accented letter is one code written as an octal escape.
#[test]
fn test_free_text_shows_a_latin_one_letter_as_its_single_winansi_code() {
    let c = content(&free_text(utf16("caf\u{e9}")));
    assert!(c.contains("(caf\\351) Tj"), "{c}");
}

/// Text the Helvetica stand-in cannot show is not stored as an empty
/// string.
#[test]
fn test_free_text_with_no_showable_character_has_no_appearance() {
    assert!(synthesise(&free_text(utf16("\u{3a9}\u{5b57}")), &direct).is_none());
}

/// A note whose text cannot be shown still draws its border (Table 174
/// /BS), and only the text is left out.
#[test]
fn test_free_text_with_no_showable_character_keeps_its_border() {
    let mut d = free_text(utf16("\u{3a9}\u{5b57}"));
    d.insert(
        "BS".to_string(),
        Object::Dictionary(HashMap::from([("W".to_string(), Object::Integer(2))])),
    );
    let c = content(&d);
    assert!(c.contains(" re S"), "{c}");
    assert!(!c.contains("Tj"), "{c}");
}

/// The font object a test's default-resources lookup returns for `name`.
fn standard_font(base: &str) -> Object {
    Object::Dictionary(HashMap::from([
        ("Type".to_string(), Object::Name("Font".into())),
        ("Subtype".to_string(), Object::Name("Type1".into())),
        ("BaseFont".to_string(), Object::Name(base.into())),
    ]))
}

fn font_of_resource(
    name: &'static str,
    base: &'static str,
) -> impl Fn(&str) -> Option<(Object, Option<crate::fonts::FontInfo>)> {
    move |n: &str| (n == name).then(|| (standard_font(base), None))
}

fn base_font_of(ap: &SynthesisedAppearance) -> String {
    ap.form_dict["Resources"].as_dict().unwrap()["Font"]
        .as_dict()
        .unwrap()["F0"]
        .as_dict()
        .unwrap()["BaseFont"]
        .as_name()
        .unwrap()
        .to_string()
}

/// Table 174: the text is set in /DA's font. A /DA font that names a
/// standard font in the form's default resources is the font the
/// appearance uses, and its widths are what the lines are measured with.
#[test]
fn test_free_text_is_set_in_a_standard_da_font_from_the_default_resources() {
    let mut d = free_text(utf16("Mmm"));
    d.insert("DA".to_string(), Object::String(b"/Tx1 10 Tf 0 g".to_vec()));
    d.insert("Q".to_string(), Object::Integer(2));
    let times =
        synthesise_with_fonts(&d, &direct, &font_of_resource("Tx1", "Times-Roman")).unwrap();
    let helv = synthesise_with_fonts(&d, &direct, &font_of_resource("Tx1", "Helvetica")).unwrap();
    assert_eq!(base_font_of(&times), "Times-Roman");
    assert_eq!(base_font_of(&helv), "Helvetica");
    // Right-aligned at the right margin (2 + the 1 pt default border = 3 pt
    // in from x = 100): the text starts at 97 minus its width. From the AFM
    // widths: "Mmm" is 889 + 778 + 778 = 2445 units in Times-Roman (24.45 pt at
    // 10 pt) and 3 x 833 = 2499 in Helvetica (24.99 pt).
    let x_of = |ap: &SynthesisedAppearance| -> f32 {
        let c = String::from_utf8(ap.content.clone()).unwrap();
        let tm = c.lines().find(|l| l.contains(" Tm ")).unwrap().to_string();
        tm.split_whitespace().nth(4).unwrap().parse().unwrap()
    };
    assert!((x_of(&times) - 72.55).abs() < 0.02, "Times-Roman starts at {}", x_of(&times));
    assert!((x_of(&helv) - 72.01).abs() < 0.02, "Helvetica starts at {}", x_of(&helv));
}

/// A one-page document to parse font dictionaries against.
fn blank_doc() -> crate::document::PdfDocument {
    let objects: [&[u8]; 3] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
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
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );
    crate::document::PdfDocument::from_bytes(pdf).unwrap()
}

/// A TrueType font of the default resources, WinAnsi-encoded, whose only
/// glyphs are 'M' (code 77) and 'm' (code 109), each a full em wide.
fn truetype_font() -> (Object, Option<crate::fonts::FontInfo>) {
    let dict = Object::Dictionary(HashMap::from([
        ("Type".to_string(), Object::Name("Font".into())),
        ("Subtype".to_string(), Object::Name("TrueType".into())),
        ("BaseFont".to_string(), Object::Name("ABCDEF+Sans".into())),
        ("Encoding".to_string(), Object::Name("WinAnsiEncoding".into())),
        ("FirstChar".to_string(), Object::Integer(77)),
        ("LastChar".to_string(), Object::Integer(109)),
        (
            "Widths".to_string(),
            Object::Array(
                (77..=109)
                    .map(|c| Object::Integer(if c == 77 || c == 109 { 1000 } else { 0 }))
                    .collect(),
            ),
        ),
    ]));
    let info = crate::fonts::FontInfo::from_dict(&dict, &blank_doc()).ok();
    (dict, info)
}

/// Table 174, §12.7.3.3: a note whose /DA names a TrueType font of the
/// default resources is set in that font, as declared: the appearance's
/// font is that font's dictionary, the text is written in its codes and
/// measured in its widths. "Mmm" at 10 pt in full-em glyphs is 30 pt wide,
/// right-aligned at x = 97: it starts at 67.
#[test]
fn test_free_text_is_set_in_a_truetype_da_font_of_the_default_resources() {
    let mut d = free_text(utf16("Mmm"));
    d.insert("DA".to_string(), Object::String(b"/Tt 10 Tf 0 g".to_vec()));
    d.insert("Q".to_string(), Object::Integer(2));
    let ap = synthesise_with_fonts(&d, &direct, &|n| (n == "Tt").then(truetype_font)).unwrap();
    let font = &ap.form_dict["Resources"].as_dict().unwrap()["Font"]
        .as_dict()
        .unwrap()["F0"];
    let font = font.as_dict().unwrap();
    assert_eq!(font["Subtype"].as_name(), Some("TrueType"));
    assert_eq!(font["BaseFont"].as_name(), Some("ABCDEF+Sans"));
    let c = String::from_utf8(ap.content.clone()).unwrap();
    let tm = c.lines().find(|l| l.contains(" Tm ")).unwrap();
    let x: f32 = tm.split_whitespace().nth(4).unwrap().parse().unwrap();
    assert!((x - 67.0).abs() < 0.02, "starts at {x}: {tm}");
    assert!(tm.contains("(Mmm) Tj"), "{tm}");
}

/// A character the declared font has no glyph for is not drawn in another
/// face: the note's text is refused, and the render says why. The border
/// is still drawn.
#[test]
fn test_free_text_the_declared_font_cannot_show_is_refused_and_reported() {
    let _ = crate::extractors::warnings::drain_global_warnings();
    let mut d = free_text(utf16("Max"));
    d.insert("DA".to_string(), Object::String(b"/Tt 10 Tf 0 g".to_vec()));
    d.insert(
        "BS".to_string(),
        Object::Dictionary(HashMap::from([("W".to_string(), Object::Integer(2))])),
    );
    let ap = synthesise_with_fonts(&d, &direct, &|n| (n == "Tt").then(truetype_font)).unwrap();
    let c = String::from_utf8(ap.content.clone()).unwrap();
    assert!(c.contains(" re S") && !c.contains("Tj"), "{c}");
    let reported: Vec<String> = crate::extractors::warnings::drain_global_warnings()
        .into_iter()
        .map(|w| w.message)
        .collect();
    assert!(
        reported
            .iter()
            .any(|m| m.contains("/Tt") && m.contains("not drawn")),
        "{reported:?}"
    );
}

/// The conventional AcroForm font names need no default resources.
#[test]
fn test_free_text_in_a_conventional_font_name_needs_no_default_resources() {
    let mut d = free_text(utf16("Hello"));
    d.insert("DA".to_string(), Object::String(b"/TiBo 10 Tf 0 g".to_vec()));
    let ap = synthesise_with_fonts(&d, &direct, &|_| None).unwrap();
    assert_eq!(base_font_of(&ap), "Times-Bold");
    let helv = synthesise_with_fonts(&free_text(utf16("Hello")), &direct, &|_| None).unwrap();
    assert_eq!(base_font_of(&helv), "Helvetica");
}

/// A /DA font that is not a standard font here cannot be used: the note is
/// set in Helvetica, and the substitution is reported, not silent.
#[test]
fn test_free_text_in_an_unavailable_da_font_is_set_in_helvetica_and_reported() {
    let _ = crate::extractors::warnings::drain_global_warnings();
    let mut d = free_text(utf16("Hello"));
    d.insert("DA".to_string(), Object::String(b"/Fancy 10 Tf 0 g".to_vec()));
    let ap = synthesise_with_fonts(&d, &direct, &|_| None).unwrap();
    assert_eq!(base_font_of(&ap), "Helvetica");
    let reported: Vec<String> = crate::extractors::warnings::drain_global_warnings()
        .into_iter()
        .map(|w| w.message)
        .collect();
    assert!(
        reported
            .iter()
            .any(|m| m.contains("Fancy") && m.contains("Helvetica")),
        "{reported:?}"
    );
}

/// A tab is shown, and measured, as a space: right-aligned text with a
/// tab ends at the margin as the same text with a space does.
#[test]
fn test_a_tab_in_a_note_is_a_space() {
    let mut tabbed = free_text(utf16("a\tb"));
    tabbed.insert("Q".to_string(), Object::Integer(2));
    let mut spaced = free_text(utf16("a b"));
    spaced.insert("Q".to_string(), Object::Integer(2));
    assert_eq!(content(&tabbed), content(&spaced));
}

/// A line of a script written without spaces breaks between characters
/// at the box width.
#[test]
fn test_wrap_breaks_a_word_wider_than_the_line_between_characters() {
    let lines = wrap_helvetica("aaaaaaaaaaaaaaaaaaaa", 10.0, 30.0, 100);
    assert!(lines.len() > 1, "{lines:?}");
    assert!(lines.iter().all(|(_, w)| *w <= 30.0 + 1e-3), "{lines:?}");
    let joined: String = lines.iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(joined, "aaaaaaaaaaaaaaaaaaaa");
}

/// Delimiters inside a string stay escaped alongside the octal codes.
#[test]
fn test_escape_writes_codes_and_escapes_delimiters() {
    assert_eq!(escape("(a)\\\u{e9}\u{20ac}"), "\\(a\\)\\\\\\351\\200");
    assert_eq!(escape("\u{3a9}"), "");
}

fn pdf_string(s: &str) -> Object {
    Object::String(s.as_bytes().to_vec())
}

fn widget(entries: &[(&str, Object)]) -> HashMap<String, Object> {
    let mut d = dict(&[
        ("Subtype", Object::Name("Widget".into())),
        ("Rect", reals(&[0.0, 0.0, 100.0, 20.0])),
    ]);
    d.extend(dict(entries));
    d
}

/// The `Tf` size of a text field of 60 x `height` points with the size 0.
fn auto_size(height: f32, extra: &[(&str, Object)], value: &str) -> f32 {
    let mut entries = vec![
        ("FT", Object::Name("Tx".into())),
        ("Rect", reals(&[100.0, 700.0, 160.0, 700.0 + height])),
        ("DA", pdf_string("/Helv 0 Tf 0 g")),
        ("V", pdf_string(value)),
    ];
    entries.extend(extra.iter().cloned());
    let content = widget_content(&widget(&entries), &|_| None).expect("an appearance");
    let head = content.split(" Tf").next().unwrap();
    head.split_whitespace().last().unwrap().parse().unwrap()
}

/// A size of 0 is the reader's to choose (§12.7.3.3). Ours fills the box: the
/// widest cell of a comb field less 2 points, the box less 4 points for a line,
/// and 0.66 of the height where that is less.
#[test]
fn test_an_auto_size_fills_the_cell_or_the_line() {
    // Helvetica: `W` is 0.944 em wide.
    let comb = [
        ("Ff", Object::Integer(1 << 24)),
        ("MaxLen", Object::Integer(6)),
    ];
    for (height, extra, value, expected) in [
        (50.0, &comb[..], "WIW", (10.0 - 2.0) / 0.944),
        (50.0, &[], "WWW", (60.0 - 4.0) / (3.0 * 0.944)),
        (20.0, &[], "W", 20.0 * 0.66),
    ] {
        let size = auto_size(height, extra, value);
        assert!((size - expected).abs() < 0.05, "{value}: {size}, not {expected}");
    }
}

fn widget_content(d: &HashMap<String, Object>, form: FormEntry<'_>) -> Option<String> {
    synthesise_in_form(d, &direct, &|_| None, form).map(|ap| String::from_utf8(ap.content).unwrap())
}

#[test]
fn test_combo_box_shows_the_display_text_of_its_value() {
    let d = widget(&[
        ("FT", Object::Name("Ch".into())),
        ("Ff", Object::Integer(1 << 17)),
        ("V", pdf_string("b")),
        (
            "Opt",
            Object::Array(vec![
                Object::Array(vec![pdf_string("a"), pdf_string("First")]),
                Object::Array(vec![pdf_string("b"), pdf_string("Second")]),
            ]),
        ),
    ]);
    let content = widget_content(&d, &|_| None).expect("an appearance");
    assert!(content.contains("(Second) Tj"), "{content}");
}

#[test]
fn test_list_box_highlights_the_options_its_indices_select() {
    let d = widget(&[
        ("FT", Object::Name("Ch".into())),
        ("Opt", Object::Array(vec![pdf_string("One"), pdf_string("Two")])),
        ("I", Object::Array(vec![Object::Integer(1)])),
        ("DA", pdf_string("/Helv 8 Tf 0 g")),
    ]);
    let content = widget_content(&d, &|_| None).expect("an appearance");
    assert_eq!(content.matches(" re f").count(), 1, "one highlight: {content}");
    assert!(content.contains("(One) Tj") && content.contains("(Two) Tj"), "{content}");
}

#[test]
fn test_field_takes_the_forms_da_and_q_when_it_has_none() {
    let d = widget(&[("FT", Object::Name("Tx".into())), ("V", pdf_string("x"))]);
    let form = |key: &str| match key {
        "DA" => Some(pdf_string("/Helv 9 Tf 1 0 0 rg")),
        "Q" => Some(Object::Integer(2)),
        _ => None,
    };
    let content = widget_content(&d, &form).expect("an appearance");
    assert!(content.contains("/F0 9 Tf 1 0 0 rg"), "{content}");
    let field_own = widget(&[
        ("FT", Object::Name("Tx".into())),
        ("V", pdf_string("x")),
        ("DA", pdf_string("/Helv 7 Tf 0 g")),
    ]);
    let content = widget_content(&field_own, &form).expect("an appearance");
    assert!(content.contains("/F0 7 Tf 0 g"), "the field's own /DA wins: {content}");
}

#[test]
fn test_widget_background_and_border_come_from_its_appearance_characteristics() {
    let d = widget(&[
        ("FT", Object::Name("Tx".into())),
        ("V", pdf_string("x")),
        ("DA", pdf_string("/Helv 9 Tf 0 g")),
        (
            "MK",
            Object::Dictionary(dict(&[("BG", reals(&[1.0])), ("BC", reals(&[0.0, 0.0, 1.0]))])),
        ),
    ]);
    let content = widget_content(&d, &|_| None).expect("an appearance");
    assert!(content.contains("1 g\n0 0 100 20 re f"), "{content}");
    assert!(content.contains("0 0 1 RG"), "{content}");
}

#[test]
fn test_a_field_without_a_value_shows_only_its_box() {
    let boxed = widget(&[
        ("FT", Object::Name("Tx".into())),
        ("MK", Object::Dictionary(dict(&[("BC", reals(&[0.0]))]))),
    ]);
    let content = widget_content(&boxed, &|_| None).expect("the box");
    assert!(content.contains(" re S") && !content.contains("BT"), "{content}");
    let bare = widget(&[("FT", Object::Name("Tx".into()))]);
    assert!(widget_content(&bare, &|_| None).is_none());
}

#[test]
fn test_a_variable_text_widget_is_a_text_or_choice_field() {
    let tx = widget(&[("FT", Object::Name("Tx".into()))]);
    let btn = widget(&[("FT", Object::Name("Btn".into()))]);
    assert!(is_variable_text_widget(&tx, &direct));
    assert!(!is_variable_text_widget(&btn, &direct));
    assert!(!has_text_to_show(&tx, &direct));
}
