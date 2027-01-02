use super::*;

fn build_pdf(bodies: &[String]) -> Vec<u8> {
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", bodies.len() + 1).as_bytes(),
    );
    for off in &offsets {
        buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            bodies.len() + 1
        )
        .as_bytes(),
    );
    buf
}

fn stream(dict_extra: &str, content: &str) -> String {
    format!("<< {dict_extra} /Length {} >>\nstream\n{content}\nendstream", content.len())
}

/// A page drawing `/Fm1` (a form with its own `/Font` dictionary naming an
/// object that is not a font) `times` times.
fn page_drawing_a_form_with_an_unreadable_font(times: usize) -> Vec<u8> {
    let draws = "/Fm1 Do ".repeat(times);
    build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
             /Resources << /XObject << /Fm1 5 0 R >> >> >>"
            .to_string(),
        stream("", &draws),
        stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 300 200] \
                 /Resources << /Font << /F2 6 0 R >> >>",
            "BT /F2 12 Tf 20 100 Td (Form text) Tj ET",
        ),
        "[ 1 2 3 ]".to_string(),
    ])
}

fn bad_font_parses() -> usize {
    crate::fonts::font_dict::NON_DICTIONARY_PARSES.with(|c| c.get())
}

/// A font that cannot be built is attempted once per document, however
/// often the form that names it is drawn; each use still reports it.
#[test]
fn test_a_font_that_failed_to_build_is_not_parsed_again_by_each_use() {
    let doc =
        PdfDocument::from_bytes(page_drawing_a_form_with_an_unreadable_font(5)).expect("parse");
    let before = bad_font_parses();
    let text = doc.extract_text(0).expect("extract");
    assert!(text.contains("Form text"), "{text:?}");
    assert_eq!(bad_font_parses() - before, 1, "five draws, one parse");
    let warned: Vec<_> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.category.as_str() == "font_load_failed")
        .collect();
    assert_eq!(warned.len(), 1, "{warned:?}");
    assert!(warned[0].message.contains("F2"), "{}", warned[0].message);

    // A second extraction of the page reuses the recorded failure too.
    let _ = doc.extract_text(0).expect("again");
    assert_eq!(bad_font_parses() - before, 1);
}

/// Guard: a sound font is unaffected by the failure cache.
#[test]
fn test_a_sound_font_is_still_cached_and_used() {
    let bytes = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        stream("", "BT /F1 12 Tf 20 100 Td (Sound text) Tj ET"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ]);
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    assert!(doc.extract_text(0).expect("extract").contains("Sound text"));
    assert!(!doc
        .structured_warnings()
        .iter()
        .any(|w| w.category.as_str() == "font_load_failed"));
}

/// Pages of two lines, each with the fonts it names by number. A font has a
/// width for every CID (§9.7.4.3), so each holds a table of the same size.
/// They are subsets, which a process does not share between documents.
fn pages_with_fonts_of_many_widths(fonts: u32, pages: &[&[u32]]) -> PdfDocument {
    let to_unicode = "/CIDInit /ProcSet findresource begin begincmap\n\
                      1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                      1 beginbfrange <0041> <005A> <0041> endbfrange\nendcmap end";
    let first_page = 4 + fonts as usize;
    let kids: String = (0..pages.len())
        .map(|i| format!("{} 0 R ", first_page + 2 * i))
        .collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [{kids}] /Count {} >>", pages.len()),
        stream("", to_unicode),
    ];
    objects.extend((0..fonts).map(|n| {
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /SUBSET+Wide{n} /Encoding /Identity-H \
             /ToUnicode 3 0 R /DescendantFonts [<< /Type /Font /Subtype /CIDFontType2 \
             /BaseFont /SUBSET+Wide{n} /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) \
             /Supplement 0 >> /DW {} /W [0 65535 500] >>] >>",
            900 + n
        )
    }));
    for (at, named) in pages.iter().enumerate() {
        let (mut resources, mut content) = (String::new(), String::new());
        for (line, font) in named.iter().enumerate() {
            resources += &format!("/F{font} {} 0 R ", 4 + font);
            let y = 150 - 50 * line;
            content += &format!("BT /F{font} 12 Tf 1 0 0 1 20 {y} Tm <00410042> Tj ET ");
        }
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents {} 0 R \
             /Resources << /Font << {resources}>> >> >>",
            first_page + 2 * at + 1
        ));
        objects.push(stream("", &content));
    }
    PdfDocument::from_bytes(build_pdf(&objects)).unwrap()
}

fn refused_fonts(doc: &PdfDocument) -> usize {
    let refused = |w: &crate::extractors::warnings::Warning| {
        w.message.contains(crate::fonts::TOO_MANY_WIDTHS_BY_CID)
    };
    doc.structured_warnings()
        .iter()
        .filter(|w| refused(w))
        .count()
}

/// The fonts of pages already read make room for those of the next.
#[test]
fn test_fonts_that_are_only_cached_make_room_for_others() {
    let pages: [&[u32]; 5] = [&[0], &[1], &[2], &[3], &[0]];
    let doc = pages_with_fonts_of_many_widths(4, &pages);
    assert_eq!(doc.extract_text(0).unwrap().trim(), "AB");
    let one = doc.cid_tables_held();
    assert!(one >= 65536 * 8, "{one}");
    doc.set_max_cid_tables(one + one / 2);
    for page in 1..pages.len() {
        assert_eq!(doc.extract_text(page).unwrap().trim(), "AB", "page {page}");
        assert!(doc.cid_tables_held() <= one + one / 2);
    }
    assert_eq!(refused_fonts(&doc), 0);
}

/// A font refused while other fonts take all the room, those of a page read
/// at the same time for one, is read once they are gone.
#[test]
fn test_a_font_refused_for_want_of_room_is_read_later() {
    const MOST_CID_BYTES: usize = 2 * 1024 * 1024;
    let doc = pages_with_fonts_of_many_widths(1, &[&[0]]);
    let held_with_the_font = || {
        let mut extractor = crate::extractors::TextExtractor::new();
        let page = doc.load_object(ObjectRef::new(5, 0)).unwrap();
        let resources = &page.as_dict().unwrap()["Resources"];
        doc.load_fonts(resources, &mut extractor).unwrap();
        doc.cid_tables_held()
    };
    doc.set_max_cid_tables(MOST_CID_BYTES);
    let others = doc
        .hold_cid_tables(MOST_CID_BYTES)
        .expect("nothing else is held");
    for _ in 0..2 {
        assert_eq!(held_with_the_font(), MOST_CID_BYTES, "the font is not kept");
    }
    assert_eq!(refused_fonts(&doc), 1);
    drop(others);
    assert!(held_with_the_font() >= 65536 * 8, "the font is kept");
    assert_eq!(doc.extract_text(0).unwrap().trim(), "AB");
    assert_eq!(refused_fonts(&doc), 1);
}

/// The set of fonts kept for a form's `/Font` dictionary is that of the dictionary, not
/// the fonts of the page around it: those made the sets of many forms grow with the
/// page's fonts, and one page's font answered to a name on another.
#[test]
fn test_a_kept_font_set_has_the_fonts_of_its_dictionary() {
    let font = |base: &str| format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} >>");
    let form = |fonts: &str| {
        let entries = format!(
            "/Type /XObject /Subtype /Form /BBox [0 0 300 200] /Resources << /Font {fonts} >>"
        );
        stream(&entries, "BT /F2 12 Tf 20 100 Td (Form) Tj ET")
    };
    let doc = PdfDocument::from_bytes(build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
         /Resources << /Font 7 0 R /XObject << /X 5 0 R /Y 6 0 R >> >> >>"
            .to_string(),
        stream("", "BT /F1 12 Tf 20 150 Td (Page) Tj ET /X Do /Y Do"),
        form("8 0 R"),
        form("<< /F2 10 0 R >>"),
        "<< /F1 9 0 R /F2 9 0 R /F3 9 0 R >>".to_string(),
        "<< /F2 10 0 R >>".to_string(),
        font("Helvetica"),
        font("Courier"),
    ]))
    .expect("parse");
    doc.extract_text(0).expect("extract");
    let names = |id: u32| -> Vec<String> {
        let mut cache = doc.font_set_cache.lock_or_recover();
        let set = cache.get(&(ObjectRef::new(id, 0), false)).expect("kept");
        let mut names: Vec<String> = set.iter().map(|(name, _)| name.clone()).collect();
        names.sort_unstable();
        names
    };
    assert_eq!(names(7), ["F1", "F2", "F3"]);
    assert_eq!(names(8), ["F2"]);
}

/// All names of a `/Font` dictionary are read each time a form with it is painted; a form
/// painted without end stops when they were read for too long, and says so.
#[test]
fn test_names_of_fonts_are_read_within_a_limit() {
    let long = "N".repeat(8000);
    let doc = PdfDocument::from_bytes(build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [] /Count 0 >>".to_string(),
        format!("<< /Font << /{long} 4 0 R >> >>"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Font << /F1 4 0 R >> >>".to_string(),
    ]))
    .expect("parse");
    let mut page = crate::extractors::TextExtractor::new();
    let mut load = |id: u32| {
        let resources = doc.load_object(ObjectRef::new(id, 0)).expect("resources");
        doc.load_fonts(&resources, &mut page)
            .map_err(|e| e.to_string())
    };
    for _ in 0..=(1 << 28) / 8032 {
        assert_eq!(load(3), Ok(()));
    }
    assert_eq!(
        load(3),
        Err(
            "Font error: the names of the fonts of large resource dictionaries were read for \
             more than 268435456 bytes on one page; no more of them are"
                .to_string()
        )
    );
    assert_eq!(load(5), Ok(()), "a small dictionary is read however often");
}
