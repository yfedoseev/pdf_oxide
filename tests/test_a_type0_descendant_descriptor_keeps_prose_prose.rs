//! A Type 0 font takes its weight and flags from the descendant descriptor,
//! but only the parts that cannot turn ordinary text into code, emphasis or
//! bold wholesale.

fn obj(buf: &mut Vec<u8>, off: &mut [usize], n: usize, body: &str) {
    off[n] = buf.len();
    buf.extend_from_slice(format!("{n} 0 obj\n{body}\nendobj\n").as_bytes());
}

/// A page showing one run of `codes` (4-hex-digit CIDs) in a Type 0 font whose
/// descendant carries `descriptor` and `w` (the /W array body, may be empty).
/// Every CID maps to a letter through /ToUnicode.
fn type0_page(descriptor: &str, w: &str, dw: u32, codes: &[u16]) -> Vec<u8> {
    type0_runs_page("Opaque", descriptor, w, dw, &[codes])
}

/// As [`type0_page`], the codes shown as separate runs a word space apart on
/// one line, in a font of the given base name.
fn type0_runs_page(base: &str, descriptor: &str, w: &str, dw: u32, runs: &[&[u16]]) -> Vec<u8> {
    let w_entry = if w.is_empty() {
        String::new()
    } else {
        format!("/W [{w}]")
    };
    type0_runs_page_entry(base, descriptor, &w_entry, dw, runs)
}

/// As [`type0_runs_page`], with the descendant's whole `/W` entry given
/// verbatim (empty for none), so a malformed one can be written.
fn type0_runs_page_entry(
    base: &str,
    descriptor: &str,
    w_entry: &str,
    dw: u32,
    runs: &[&[u16]],
) -> Vec<u8> {
    let mut content = String::from("BT /F1 12 Tf 72 700 Td ");
    for (i, codes) in runs.iter().enumerate() {
        let hex: String = codes.iter().map(|c| format!("{c:04X}")).collect();
        if i > 0 {
            content.push_str(&format!("{} 0 Td ", 6 * runs[i - 1].len() + 4));
        }
        content.push_str(&format!("<{hex}> Tj "));
    }
    content.push_str("ET");
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 9];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        &format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    );
    obj(
        &mut buf,
        &mut off,
        5,
        &format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /{base} /Encoding /Identity-H \
             /ToUnicode 8 0 R /DescendantFonts [6 0 R] >>"
        ),
    );
    obj(
        &mut buf,
        &mut off,
        6,
        &format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{base} \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 7 0 R /DW {dw} {w_entry} >>"
        ),
    );
    obj(&mut buf, &mut off, 7, descriptor);
    let mut cmap = String::from(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
         1 begincodespacerange <0000> <FFFF> endcodespacerange ",
    );
    cmap.push_str("26 beginbfchar ");
    for i in 0..26u16 {
        cmap.push_str(&format!("<{:04X}> <{:04X}> ", i + 1, 0x61 + i));
    }
    cmap.push_str("endbfchar endcmap end end");
    obj(
        &mut buf,
        &mut off,
        8,
        &format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
    );
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", off.len()).as_bytes());
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", off.len())
            .as_bytes(),
    );
    buf
}

fn descriptor(flags: u32, extra: &str) -> String {
    format!(
        "<< /Type /FontDescriptor /FontName /Opaque /Flags {flags} {extra} \
         /FontBBox [0 -200 1000 900] /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"
    )
}

#[test]
fn test_a_type0_fixed_pitch_flag_with_mixed_widths_is_not_code() {
    // Flags 33 = FixedPitch + Nonsymbolic, widths half and full em.
    let codes: Vec<u16> = (1..=12).collect();
    let pdf = type0_page(&descriptor(33, ""), "1 [500 1000 500 1000 500 1000]", 1000, &codes);
    let doc = pdf_oxide::PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(!md.contains('`'), "prose became code: {md:?}");
    let spans = doc.extract_spans(0).unwrap();
    assert!(spans.iter().all(|s| !s.is_monospace), "{spans:?}");
}

#[test]
fn test_a_type0_fixed_pitch_flag_with_equal_widths_stays_monospace() {
    let codes: Vec<u16> = (1..=6).collect();
    let pdf = type0_page(&descriptor(33, ""), "1 [600 600 600 600 600 600]", 600, &codes);
    let doc = pdf_oxide::PdfDocument::from_bytes(pdf).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    assert!(spans.iter().any(|s| s.is_monospace), "{spans:?}");
}

#[test]
fn test_a_type0_symbolic_subset_with_italic_bit_reads_as_italic() {
    // Flags 68 = Symbolic + Italic: subsetters commonly set Symbolic on any
    // subset, so the Italic bit of an anonymised face is the only statement.
    let codes: Vec<u16> = (1..=6).collect();
    let pdf = type0_page(&descriptor(68, ""), "", 500, &codes);
    let doc = pdf_oxide::PdfDocument::from_bytes(pdf).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    assert!(spans.iter().any(|s| s.is_italic), "{spans:?}");
    // The flag reaches the Markdown as emphasis, as the face's slant is the
    // only statement the file makes.
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(md.contains('*') || md.contains('_'), "no emphasis in {md:?}");
}

#[test]
fn test_a_type0_fixed_pitch_flag_with_default_width_only_stays_monospace() {
    // No /W entries, /DW 600: every glyph has the default width, so uniform.
    let codes: Vec<u16> = (1..=6).collect();
    let pdf = type0_page(&descriptor(33, ""), "", 600, &codes);
    let doc = pdf_oxide::PdfDocument::from_bytes(pdf).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    assert!(spans.iter().any(|s| s.is_monospace), "{spans:?}");
}

#[test]
fn test_a_type0_fixed_pitch_flag_with_a_malformed_widths_entry_is_not_code() {
    // /DW 1000 is stated, but /W is present and not a usable array (a dangling
    // reference, a number, an empty array): the widths are unknown, not uniform.
    let codes: Vec<u16> = (1..=12).collect();
    for entry in ["/W 99 0 R", "/W 7", "/W []"] {
        let pdf = type0_runs_page_entry("Opaque", &descriptor(33, ""), entry, 1000, &[&codes]);
        let doc = pdf_oxide::PdfDocument::from_bytes(pdf).unwrap();
        let spans = doc.extract_spans(0).unwrap();
        assert!(spans.iter().all(|s| !s.is_monospace), "{entry}: {spans:?}");
        let md = doc.to_markdown(0, &Default::default()).unwrap();
        assert!(!md.contains('`'), "{entry}: prose became code: {md:?}");
    }
}

#[test]
fn test_a_type0_stem_width_alone_does_not_make_text_bold() {
    let codes: Vec<u16> = (1..=6).collect();
    let d = "<< /Type /FontDescriptor /FontName /Opaque /Flags 32 \
             /FontBBox [0 -200 1000 900] /Ascent 800 /Descent -200 /CapHeight 700 /StemV 120 >>";
    let pdf = type0_page(d, "", 500, &codes);
    let doc = pdf_oxide::PdfDocument::from_bytes(pdf).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    assert!(spans.iter().all(|s| !s.font_weight.is_bold()), "{spans:?}");
}

#[test]
fn test_a_type0_stated_font_weight_still_makes_text_bold() {
    let codes: Vec<u16> = (1..=6).collect();
    let pdf = type0_page(&descriptor(32, "/FontWeight 700"), "", 500, &codes);
    let doc = pdf_oxide::PdfDocument::from_bytes(pdf).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    assert!(spans.iter().any(|s| s.font_weight.is_bold()), "{spans:?}");
}

#[test]
fn test_a_type0_nonsymbolic_italic_face_matches_a_simple_font() {
    let codes: Vec<u16> = (1..=6).collect();
    let pdf = type0_page(&descriptor(96, ""), "", 500, &codes);
    let doc = pdf_oxide::PdfDocument::from_bytes(pdf).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    assert!(spans.iter().any(|s| s.is_italic), "{spans:?}");
}

fn html_of(pdf: Vec<u8>) -> String {
    let doc = pdf_oxide::PdfDocument::from_bytes(pdf).unwrap();
    doc.to_html(0, &Default::default()).unwrap()
}

#[test]
fn test_a_type0_fixed_pitch_flag_with_mixed_widths_reads_as_the_same_page_without_it() {
    let codes: Vec<u16> = (1..=12).collect();
    let w = "1 [500 1000 500 1000 500 1000]";
    let flagged =
        pdf_oxide::PdfDocument::from_bytes(type0_page(&descriptor(33, ""), w, 1000, &codes))
            .unwrap();
    let plain =
        pdf_oxide::PdfDocument::from_bytes(type0_page(&descriptor(32, ""), w, 1000, &codes))
            .unwrap();
    let opts = pdf_oxide::converters::ConversionOptions::default();
    assert_eq!(flagged.to_markdown(0, &opts).unwrap(), plain.to_markdown(0, &opts).unwrap());
    assert_eq!(flagged.to_html(0, &opts).unwrap(), plain.to_html(0, &opts).unwrap());
}

#[test]
fn test_a_type0_italic_line_in_several_runs_is_one_emphasis_span() {
    let pdf =
        type0_runs_page("Opaque", &descriptor(96, ""), "", 500, &[&[1, 2, 3], &[4, 5], &[6, 7, 8]]);
    let html = html_of(pdf);
    assert_eq!(html.matches("<em>").count(), 1, "{html}");
    assert!(!html.contains("</em><em>") && !html.contains("</em> <em>"), "{html}");
}

#[test]
fn test_a_type0_regular_weight_in_the_descriptor_leaves_the_face_name_to_decide() {
    let codes: Vec<u16> = (1..=6).collect();
    let d = descriptor(32, "/FontWeight 400");
    let semibold = type0_runs_page("ABCDEE+Face-Sb-Estd", &d, "", 500, &[&codes]);
    let doc = pdf_oxide::PdfDocument::from_bytes(semibold).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    assert!(spans.iter().any(|s| s.font_weight.is_bold()), "{spans:?}");
}
