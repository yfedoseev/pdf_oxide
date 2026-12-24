use super::*;
use std::collections::HashMap;

fn name(s: &str) -> Object {
    Object::Name(s.to_string())
}

fn separation_cs(ink: &str) -> Object {
    Object::Array(vec![
        name("Separation"),
        name(ink),
        name("DeviceCMYK"),
        Object::Null,
    ])
}

fn device_n_cs(inks: &[&str]) -> Object {
    Object::Array(vec![
        name("DeviceN"),
        Object::Array(inks.iter().map(|s| name(s)).collect()),
        name("DeviceCMYK"),
        Object::Null,
    ])
}

#[test]
fn test_extracts_separation_ink_name() {
    let mut cs_dict = HashMap::new();
    cs_dict.insert("CS0".to_string(), separation_cs("Pantone-185"));
    let mut out = Vec::new();
    extract_inks_from_color_space_dict(&cs_dict, None, &mut out);
    assert_eq!(out, vec!["Pantone-185".to_string()]);
}

#[test]
fn test_extracts_devicen_ink_names_in_declared_order() {
    let mut cs_dict = HashMap::new();
    cs_dict.insert("CS0".to_string(), device_n_cs(&["Cyan", "Magenta", "SpotGold"]));
    let mut out = Vec::new();
    extract_inks_from_color_space_dict(&cs_dict, None, &mut out);
    assert_eq!(
        out,
        vec![
            "Cyan".to_string(),
            "Magenta".to_string(),
            "SpotGold".to_string()
        ]
    );
}

#[test]
fn test_skips_all_and_none_colorants() {
    // §8.6.6.4: /All and /None are reserved; never plate names.
    let mut cs_dict = HashMap::new();
    cs_dict.insert("CS0".to_string(), separation_cs("All"));
    cs_dict.insert("CS1".to_string(), separation_cs("None"));
    cs_dict.insert("CS2".to_string(), device_n_cs(&["All", "Spot1", "None"]));
    let mut out = Vec::new();
    extract_inks_from_color_space_dict(&cs_dict, None, &mut out);
    assert_eq!(out, vec!["Spot1".to_string()]);
}

#[test]
fn test_ignores_non_separation_color_spaces() {
    let mut cs_dict = HashMap::new();
    cs_dict.insert("CS0".to_string(), Object::Array(vec![name("ICCBased"), Object::Null]));
    cs_dict.insert("CS1".to_string(), name("DeviceCMYK"));
    let mut out = Vec::new();
    extract_inks_from_color_space_dict(&cs_dict, None, &mut out);
    assert!(out.is_empty());
}

/// Build a minimal PDF that embeds a single colour-space object with a
/// self-referential Pattern array `5 0 obj [/Pattern 5 0 R]`. Used by the
/// cycle-handling regression below — the array as stored on disk is the
/// minimal shape that triggers unbounded recursion in the inks walker
/// before the depth/visited-set guard was added.
fn build_pdf_with_self_referential_pattern_cs() -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();

    let off1 = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    let off2 = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    let off3 = pdf.len();
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /ColorSpace << /CS0 5 0 R >> >> >>\nendobj\n",
    );

    let off4 = pdf.len();
    pdf.extend_from_slice(b"4 0 obj\n<< /Length 0 >>\nstream\n\nendstream\nendobj\n");

    // Object 5: a Pattern colour-space array whose underlying space is a
    // reference back to itself — the cycle the regression guards against.
    let off5 = pdf.len();
    pdf.extend_from_slice(b"5 0 obj\n[/Pattern 5 0 R]\nendobj\n");

    let xref_off = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n");
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    pdf.extend_from_slice(format!("{:010} 00000 n \n", off1).as_bytes());
    pdf.extend_from_slice(format!("{:010} 00000 n \n", off2).as_bytes());
    pdf.extend_from_slice(format!("{:010} 00000 n \n", off3).as_bytes());
    pdf.extend_from_slice(format!("{:010} 00000 n \n", off4).as_bytes());
    pdf.extend_from_slice(format!("{:010} 00000 n \n", off5).as_bytes());
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n", xref_off).as_bytes(),
    );
    pdf
}

#[test]
fn test_self_referential_pattern_cs_does_not_stack_overflow() {
    // Regression: prior to the depth-bound + visited-set guard, a
    // self-referential Pattern colour space (§8.7.3.1) recursed through
    // `collect_inks_from_color_space` without termination and aborted
    // the process with a stack overflow. The fix records each indirect
    // underlying ref in a visited set and caps total walk depth at
    // `MAX_RECURSION_DEPTH`, mirroring `walk_form_xobject_tree_for_inks`.
    //
    // The call must return without panicking; the inks vector is left
    // empty because no concrete colorant ever surfaces on a self-cycle.
    let pdf = build_pdf_with_self_referential_pattern_cs();
    let doc = PdfDocument::from_bytes(pdf).expect("synthetic PDF should parse");

    // Resolve `5 0 R` to the on-disk Pattern array; this matches how the
    // page-level walker enters the helper after dereferencing a /ColorSpace
    // resource entry.
    let cs_def = doc
        .load_object(ObjectRef { id: 5, gen: 0 })
        .expect("object 5 should load");

    let mut out = Vec::new();
    let mut visited: std::collections::HashSet<ObjectRef> = std::collections::HashSet::new();
    // The bug is a stack overflow, so the assertion is simply that this
    // call returns. The visited-set must dedupe the self-reference on
    // first encounter; without the guard, the recursion is unbounded.
    super::collect_inks_from_color_space(&cs_def, Some(&doc), &mut out, &mut visited, 0);
    assert!(
        out.is_empty(),
        "self-referential Pattern colour space surfaces no concrete colorants"
    );
}

#[test]
fn test_get_page_inks_handles_self_referential_pattern_cs() {
    // End-to-end shape of the same regression: the public
    // `get_page_inks` entry point walks the resource dictionary and
    // hits the cycle through the same helper. Must not stack-overflow.
    let pdf = build_pdf_with_self_referential_pattern_cs();
    let doc = PdfDocument::from_bytes(pdf).expect("synthetic PDF should parse");
    let inks = doc.get_page_inks(0).expect("page-inks walk must not panic");
    assert!(inks.is_empty(), "self-cycle yields no plates");
}

/// A one-page file whose resources are `/Font 4 0 R /Shading << >>`, with
/// `objects` from object 4 on.
fn page_with_fonts(objects: &[String]) -> PdfDocument {
    let mut all = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] \
         /Resources << /Font 4 0 R /Shading << >> >> >>"
            .to_string(),
    ];
    all.extend_from_slice(objects);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut entries = "0000000000 65535 f \n".to_string();
    for (i, object) in all.iter().enumerate() {
        entries.push_str(&format!("{:010} 00000 n \n", pdf.len()));
        pdf.extend(format!("{} 0 obj\n{object}\nendobj\n", i + 1).into_bytes());
    }
    let (at, size) = (pdf.len(), all.len() + 1);
    let end = format!(
        "xref\n0 {size}\n{entries}trailer\n<< /Size {size} /Root 1 0 R >>\n\
         startxref\n{at}\n%%EOF\n"
    );
    pdf.extend(end.into_bytes());
    PdfDocument::from_bytes(pdf).unwrap()
}

fn walked(objects: &[String]) -> InksFound {
    page_with_fonts(objects).find_page_inks(0).unwrap()
}

fn glyph(content: &str) -> String {
    format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())
}

/// `count` entries with names of their own, each for what `value` gives.
fn entries(count: usize, value: impl Fn(usize) -> String) -> String {
    (0..count).map(|i| format!("/N{i} {} ", value(i))).collect()
}

fn drawn_font(rest: &str, glyphs: &str) -> String {
    format!("<< /Subtype /Type3 {rest} /CharProcs << {glyphs}>> >>")
}

/// Each glyph is read once however many names it has, and no more of them than
/// a real page can hold.
#[test]
fn test_the_glyphs_read_for_the_inks_of_a_page_are_bounded() {
    let shared = |_| "6 0 R".to_string();
    let each = |i| format!("{} 0 R", 6 + i);
    let one_glyph = [
        format!("<< {}>>", entries(300, |_| "5 0 R".to_string())),
        drawn_font("", &entries(300, shared)),
        glyph("q Q"),
    ];
    assert_eq!(walked(&one_glyph).glyphs_read, 1);

    let count = MAX_GLYPHS_READ_FOR_INKS + 1;
    let mut many = vec![
        "<< /F 5 0 R >>".to_string(),
        drawn_font("", &entries(count, each)),
    ];
    many.extend((0..count).map(|_| glyph("")));
    assert_eq!(walked(&many).glyphs_read, MAX_GLYPHS_READ_FOR_INKS);

    let mebibyte = 1 << 20;
    let mut large = vec![
        "<< /F 5 0 R >>".to_string(),
        drawn_font("", &entries(20, each)),
    ];
    large.extend((0..20).map(|_| glyph(&" ".repeat(mebibyte + 1))));
    assert_eq!(walked(&large).glyphs_read, MAX_GLYPH_BYTES_READ_FOR_INKS / mebibyte);
}

/// What is shared by many fonts or glyphs is gone through for each of them, and
/// counted each time, so that the sizes of a file do not multiply.
#[test]
fn test_the_entries_read_for_the_inks_of_a_page_are_bounded() {
    let own = drawn_font("/Resources << /Font 4 0 R >>", "");
    let fonts = |count| format!("<< {}>>", entries(count, |_| "<< /Subtype /Type3 >>".to_string()));
    let many_names = entries(3_000, |_| "0".to_string());
    let charprocs = "<< /Subtype /Type3 /CharProcs 5 0 R >>".to_string();
    let inks: String = (0..3_000).map(|i| format!("/Ink{i} ")).collect();
    let shading = format!("<< /ColorSpace [/DeviceN [{inks}] /DeviceGray null] >>");
    let shadings = format!("/Resources << /Shading << /S {shading} >> >>");
    let past = MAX_ENTRIES_READ_FOR_INKS + 1;
    for (what, objects) in [
        ("two fonts that lead to themselves", vec![format!("<< /A {own} /B {own} >>")]),
        (
            "one large dictionary of glyphs",
            vec![
                format!("<< {}>>", entries(3_000, |_| charprocs.clone())),
                format!("<< {many_names}>>"),
            ],
        ),
        (
            "one shading of many patterns",
            [
                vec!["<< /F 5 0 R >>".to_string()],
                vec![drawn_font(
                    &format!(
                        "/Resources << /Pattern << {}>> >>",
                        entries(3_000, |_| "<< /Shading 6 0 R >>".to_string())
                    ),
                    "/a 7 0 R ",
                )],
                vec![format!(
                    "<< /ColorSpace [/DeviceN 8 0 R /DeviceGray null] {many_names}>>"
                )],
                vec![glyph(
                    &(0..3_000)
                        .map(|i| format!("/N{i} scn "))
                        .collect::<String>(),
                )],
                vec![format!("[{inks}]")],
            ]
            .concat(),
        ),
        (
            "one large shading",
            [
                vec!["<< /F 5 0 R >>".to_string()],
                vec![drawn_font(
                    &shadings,
                    &entries(3_000, |i| format!("{} 0 R", 6 + i)),
                )],
                (0..3_000).map(|_| glyph("/S sh")).collect(),
            ]
            .concat(),
        ),
    ] {
        let read = walked(&objects).entries_read;
        assert!((past..past * 2).contains(&read), "{what}: {read}");
    }
    let read = walked(&[fonts(300)]).entries_read;
    assert!(read < 2_000, "300 ordinary fonts: {read}");
}
