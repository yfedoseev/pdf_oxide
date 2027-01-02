use super::*;

fn name(name: &str) -> Object {
    Object::Name(name.to_string())
}

fn table(entries: &[(&str, &str)]) -> Table<Arc<Object>> {
    let named = |(key, space): &(&str, &str)| (key.to_string(), Arc::new(name(space)));
    Arc::new(entries.iter().map(named).collect())
}

/// A name is that of the innermost stream that has it; a default space only that of
/// the current resources, be they without any.
#[test]
fn test_a_name_is_looked_up_from_the_inside() {
    let page = ColorSpaces::default().within(table(&[
        ("A", "PageA"),
        ("B", "PageB"),
        ("DefaultRGB", "CalRGB"),
    ]));
    let form = page.within(table(&[("A", "FormA")]));
    let empty = page.within(table(&[]));
    let of = |spaces: &ColorSpaces| {
        ["A", "B", "DefaultRGB", "C"].map(|key| {
            spaces
                .get(key)
                .and_then(Object::as_name)
                .map(str::to_string)
        })
    };
    let some = |name: &str| Some(name.to_string());
    assert_eq!(of(&page), [some("PageA"), some("PageB"), some("CalRGB"), None]);
    assert_eq!(of(&form), [some("FormA"), some("PageB"), None, None]);
    assert_eq!(of(&empty), [some("PageA"), some("PageB"), None, None]);
}

/// Spaces reached through the same tables are the same, however often they were entered.
#[test]
fn test_the_same_tables_in_reach_are_the_same_spaces() {
    let (a, b) = (table(&[("A", "One")]), table(&[("A", "Two")]));
    let page = ColorSpaces::default().within(Arc::clone(&a));
    assert!(page.is(&page.clone()));
    assert!(page.within(Arc::clone(&b)).is(&page.within(Arc::clone(&b))));
    assert!(page.within(table(&[])).is(&page), "nothing of its own");
    assert!(!page.within(b).is(&page));
    assert!(!ColorSpaces::default().is(&page));
}

/// `count` fonts that are objects 10 and up, all named by object 5.
fn document_of_fonts(count: u32) -> PdfDocument {
    let names: String = (0..count)
        .map(|i| format!("/F{i} {} 0 R ", 10 + i))
        .collect();
    let mut objects = vec![
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R \
              /Resources << /XObject << /X 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, stream("", &"/X Do ".repeat(20))),
        (5, format!("<< /Font << {names}>> >>").into_bytes()),
        (
            6,
            stream("/Type /XObject /Subtype /Form /BBox [0 0 20 20] /Resources 5 0 R", "n"),
        ),
    ];
    for i in 0..count {
        let font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec();
        objects.push((10 + i, font));
    }
    PdfDocument::from_bytes(file(&objects)).expect("a small file")
}

/// A file of `objects`, each with its number.
fn file(objects: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut entries = String::new();
    for (id, body) in objects {
        entries.push_str(&format!("{id} 1\n{:010} 00000 n \n", pdf.len()));
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let (at, size) = (pdf.len(), objects.iter().map(|(id, _)| id + 1).max().unwrap_or(1));
    let end = format!(
        "xref\n0 1\n0000000000 65535 f \n{entries}trailer\n<< /Size {size} /Root 1 0 R >>\n\
         startxref\n{at}\n%%EOF\n"
    );
    pdf.extend_from_slice(end.as_bytes());
    pdf
}

fn stream(entries: &str, data: &str) -> Vec<u8> {
    format!("<< {entries} /Length {} >>\nstream\n{data}\nendstream", data.len()).into_bytes()
}

/// A font is read once for a page, however often the form that names it is drawn and
/// however many fonts it names.
#[test]
fn test_fonts_of_a_form_are_read_once_for_the_page() {
    let doc = document_of_fonts(600);
    crate::work::reset();
    crate::rendering::render_page(&doc, 0, &crate::rendering::RenderOptions::default())
        .expect("rendered");
    assert_eq!(crate::work::count(crate::work::Work::FontsReadForPage), 600);
}

/// A dictionary that several streams share is one table, and one written in a stream is
/// known by that stream.
#[test]
fn test_a_shared_dictionary_is_one_table() {
    let doc = document_of_fonts(3);
    let mut tables = ReadTables::default();
    let holder = ObjectRef::new(5, 0);
    let resources = doc.load_object(holder).expect("resources");
    let first = tables.fonts(&doc, &resources, Some(holder)).expect("read");
    let second = tables.fonts(&doc, &resources, Some(holder)).expect("read");
    assert!(Arc::ptr_eq(&first, &second));
    let mut names: Vec<&str> = first.keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(names, ["F0", "F1", "F2"]);
    let unknown = tables.fonts(&doc, &resources, None).expect("read");
    assert!(!Arc::ptr_eq(&first, &unknown));
}

/// A page whose content is `content`, with a form `/X` of its own fonts and spaces, a
/// DeviceN space `/N` with attributes, and two names for one graphics state.
fn document_that_paints(content: &str) -> PdfDocument {
    let objects = [
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R \
              /Resources 5 0 R >>"
                .to_vec(),
        ),
        (4, stream("", content)),
        (
            5,
            b"<< /ColorSpace 7 0 R /XObject << /X 6 0 R /Y 6 0 R >> \
              /ExtGState << /A 11 0 R /B 11 0 R >> >>"
                .to_vec(),
        ),
        (
            6,
            stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 20 20] \
                 /Resources << /ColorSpace 7 0 R /ExtGState << /A 11 0 R >> >>",
                "/N cs 0.5 0.5 0 0 0 scn 0 0 5 5 re f",
            ),
        ),
        (7, b"<< /N 8 0 R >>".to_vec()),
        (
            8,
            b"[/DeviceN [/Cyan /Magenta /Yellow /Black /Spot] /DeviceCMYK 9 0 R 10 0 R]".to_vec(),
        ),
        (
            9,
            stream(
                "/FunctionType 4 /Domain [0 1 0 1 0 1 0 1 0 1] /Range [0 1 0 1 0 1 0 1]",
                "{ pop }",
            ),
        ),
        (
            10,
            b"<< /Process << /ColorSpace /DeviceCMYK \
              /Components [/Cyan /Magenta /Yellow /Black] >> >>"
                .to_vec(),
        ),
        (11, b"<< /Type /ExtGState /ca 1 /OP true >>".to_vec()),
    ];
    PdfDocument::from_bytes(file(&objects)).expect("a small file")
}

/// More paints, and more drawings of a form, copy no more of the file's objects: neither
/// on the page nor on its plates.
#[test]
fn test_paints_copy_none_of_the_resources() {
    let copies = |content: &str, draw: &dyn Fn(&PdfDocument)| {
        let doc = document_that_paints(content);
        crate::work::reset();
        draw(&doc);
        crate::work::count(crate::work::Work::ObjectCopies)
    };
    let page = |doc: &PdfDocument| {
        let options = crate::rendering::RenderOptions::default();
        crate::rendering::render_page(doc, 0, &options).expect("rendered");
    };
    let plates = |doc: &PdfDocument| {
        crate::rendering::render_separations(doc, 0, 72).expect("rendered");
    };
    let paint = "/N cs 0.1 0.2 0.3 0.4 0.5 scn 0 0 9 9 re f ";
    for draw in [&page as &dyn Fn(&PdfDocument), &plates] {
        assert_eq!(copies(paint, draw), copies(&paint.repeat(50), draw));
    }
    let (few, many) = ("/X Do ".repeat(2), "/X Do ".repeat(50));
    assert_eq!(copies(&few, &page), copies(&many, &page));
}

/// The search for transparency reads each object once, under however many names.
#[test]
fn test_a_search_for_transparency_copies_nothing() {
    let doc = document_that_paints("");
    let resources = doc.get_page_resources(0).expect("resources");
    crate::work::reset();
    let sidecar = crate::rendering::sidecar::page_declares_transparency_or_overprint;
    assert!(sidecar(&doc, &resources));
    assert!(!crate::rendering::sidecar::page_declares_transparency(&doc, &resources));
    assert!(!crate::rendering::sidecar::page_declares_blend_mode(&doc, &resources));
    assert_eq!(crate::work::count(crate::work::Work::ObjectCopies), 0);
}
