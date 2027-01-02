use super::ResolveScope;

/// The allowance the amplification tests run under.
const TEST_BUDGET: usize = 512 * 1024;
use crate::document::PdfDocument;
use crate::object::Object;

fn document() -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
        "[10 20 30 40]",
        "2",
        "(note)",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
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
    PdfDocument::from_bytes(pdf).unwrap()
}

/// What the entries resolve to under one fresh budget, with the page's
/// warning raised when it ran out.
fn resolve(
    doc: &PdfDocument,
    dict: &std::collections::HashMap<String, Object>,
) -> std::collections::HashMap<String, Object> {
    let scope = ResolveScope::enter(TEST_BUDGET);
    let resolved = doc.resolve_annotation_entries(dict).into_owned();
    doc.report_resolve_refused(None, &scope.finish());
    resolved
}

/// A document of one page and the given extra objects, numbered from 4.
fn document_from(extra: &[(usize, &str)]) -> PdfDocument {
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_string(),
    ];
    for (id, body) in extra {
        while objects.len() < id - 1 {
            objects.push("null".to_string());
        }
        objects.push((*body).to_string());
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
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
    PdfDocument::from_bytes(pdf).unwrap()
}

#[test]
fn test_annotation_entries_are_followed_through_references() {
    let doc = document();
    let reference = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
    let dict = [
        ("Subtype", Object::Name("Square".to_string())),
        ("Rect", reference(4)),
        ("F", reference(5)),
        ("Contents", reference(6)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let _scope = ResolveScope::enter(TEST_BUDGET);
    let annotation = doc.parse_annotation(&Object::Dictionary(dict)).unwrap();
    assert_eq!(annotation.rect, Some([10.0, 20.0, 30.0, 40.0]));
    assert!(annotation.flags.is_hidden());
    assert_eq!(annotation.contents.as_deref(), Some("note"));
}
#[test]
fn test_ink_list_strokes_and_their_numbers_are_followed_through_references() {
    let doc = document_from(&[(4, "[1 2 5 0 R 4]"), (5, "3"), (6, "[7 0 R 8]"), (7, "9")]);
    let dict = [(
        "InkList".to_string(),
        Object::Array(vec![
            Object::Array(vec![Object::Integer(0), Object::Integer(0)]),
            Object::Reference(crate::object::ObjectRef::new(4, 0)),
            Object::Reference(crate::object::ObjectRef::new(6, 0)),
        ]),
    )]
    .into_iter()
    .collect();
    let resolved = resolve(&doc, &dict);
    let strokes = resolved["InkList"].as_array().unwrap();
    assert_eq!(strokes[1].as_array().unwrap()[2], Object::Integer(3));
    assert_eq!(strokes[2].as_array().unwrap()[0], Object::Integer(9));
    assert!(doc.structured_warnings().is_empty());
}

/// Every element of the list names an array of references to one array of
/// numbers: followed everywhere it is 50 x 50 x 50 objects.
#[test]
fn test_reference_amplification_in_an_ink_list_is_bounded_and_reported() {
    let numbers: Vec<String> = (0..50).map(|i| i.to_string()).collect();
    let to_b = vec!["5 0 R"; 50].join(" ");
    let doc = document_from(&[
        (4, &format!("[{to_b}]")),
        (5, &format!("[{}]", numbers.join(" "))),
    ]);
    let dict = [(
        "InkList".to_string(),
        Object::Array(
            (0..50)
                .map(|_| Object::Reference(crate::object::ObjectRef::new(4, 0)))
                .collect(),
        ),
    )]
    .into_iter()
    .collect();
    let started = crate::test_clock::thread_cpu();
    let resolved = resolve(&doc, &dict);
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(5)
    );
    let strokes = resolved["InkList"].as_array().unwrap();
    assert_eq!(strokes.len(), 50);
    // The elements of a stroke are resolved once, to the array of
    // numbers, and not followed again.
    let first = strokes[0].as_array().unwrap();
    assert!(first
        .iter()
        .all(|e| matches!(e, Object::Array(_) | Object::Reference(_))));
    assert!(
        doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("indirect objects")),
        "the exhausted budget is reported"
    );
}
/// One reference to a 100000-element array, named by every element of
/// /Vertices and every stroke of /InkList.
#[test]
fn test_one_huge_array_named_many_times_is_not_copied_into_every_entry() {
    let huge: Vec<String> = (0..100_000).map(|i| i.to_string()).collect();
    let doc = document_from(&[(4, &format!("[{}]", huge.join(" ")))]);
    let name = Object::Reference(crate::object::ObjectRef::new(4, 0));
    let dict = [
        ("Vertices".to_string(), Object::Array(vec![name.clone(); 500])),
        ("InkList".to_string(), Object::Array(vec![name; 500])),
    ]
    .into_iter()
    .collect();
    let started = crate::test_clock::thread_cpu();
    let resolved = resolve(&doc, &dict);
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(5)
    );
    let kept: usize = resolved["Vertices"]
        .as_array()
        .unwrap()
        .iter()
        .chain(resolved["InkList"].as_array().unwrap())
        .map(|e| e.as_array().map_or(0, Vec::len))
        .sum();
    assert!(kept <= 65_536, "{kept} elements copied in");
    assert!(
        doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("indirect objects")),
        "the refused load is reported"
    );
}
/// A reference to a large string, and one to a large nested array, named
/// thousands of times: each use is charged what it holds, so the output
/// stays within the budget however many references there are.
#[test]
fn test_references_to_a_large_string_or_nested_array_are_charged_by_their_size() {
    let string = format!("({})", "a".repeat(100_000));
    let numbers: Vec<String> = (0..20_000).map(|i| i.to_string()).collect();
    let nested = format!("[[{}]]", numbers.join(" "));
    let doc = document_from(&[(4, &string), (5, &nested)]);
    let name = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
    let dict = [
        ("QuadPoints".to_string(), Object::Array(vec![name(4); 3_000])),
        ("L".to_string(), Object::Array(vec![name(5); 1_000])),
    ]
    .into_iter()
    .collect();
    let started = crate::test_clock::thread_cpu();
    let resolved = resolve(&doc, &dict);
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(5)
    );
    let pulled_in: usize = ["QuadPoints", "L"]
        .iter()
        .flat_map(|k| resolved[*k].as_array().unwrap())
        .filter(|e| !matches!(e, Object::Reference(_)))
        .map(Object::deep_size)
        .sum();
    assert!(pulled_in <= TEST_BUDGET, "{pulled_in} bytes pulled in through references");
    assert!(
        doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("indirect objects")),
        "the refused loads are reported"
    );
}

/// An object that cannot be loaded costs a unit each time it is named.
#[test]
fn test_references_to_a_missing_object_are_charged_and_cannot_stall_the_read() {
    let doc = document_from(&[]);
    let missing = Object::Reference(crate::object::ObjectRef::new(900, 0));
    let dict = [("QuadPoints".to_string(), Object::Array(vec![missing; 100_000]))]
        .into_iter()
        .collect();
    let started = crate::test_clock::thread_cpu();
    let resolved = resolve(&doc, &dict);
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(5)
    );
    assert_eq!(resolved["QuadPoints"].as_array().unwrap().len(), 100_000);
}

/// Each of /D and /W fits the budget alone but not both: the one that
/// resolves is the first in key order, on every run and however the map
/// was built.
#[test]
fn test_budget_exhaustion_over_border_style_entries_is_deterministic() {
    // About 60% of the budget each.
    let each = (TEST_BUDGET * 6 / 10) / std::mem::size_of::<Object>();
    let numbers: Vec<String> = (0..each - 1).map(|i| (i % 10).to_string()).collect();
    let array = format!("[{}]", numbers.join(" "));
    let doc = document_from(&[(4, &array), (5, &array)]);
    let reference = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
    assert!(
        doc.load_object(crate::object::ObjectRef::new(4, 0))
            .unwrap()
            .deep_size()
            < TEST_BUDGET
    );
    for run in 0..20 {
        // A fresh map every time: its iteration order differs between them.
        let mut bs = std::collections::HashMap::new();
        let mut entries = vec![("W", 5), ("D", 4)];
        if run % 2 == 1 {
            entries.reverse();
        }
        for (key, id) in entries {
            bs.insert(key.to_string(), reference(id));
        }
        let dict = [("BS".to_string(), Object::Dictionary(bs))]
            .into_iter()
            .collect();
        let resolved = resolve(&doc, &dict);
        let bs = resolved["BS"].as_dict().unwrap();
        assert!(matches!(bs["D"], Object::Array(_)), "run {run}: D resolves");
        assert!(matches!(bs["W"], Object::Reference(_)), "run {run}: W is left");
    }
}

/// With the allowance used up, an indirect /Subtype or /F (a name or a
/// number that says how to read the annotation) still resolves, and an
/// entry that is not one of them is refused.
#[test]
fn test_subtype_and_flags_are_resolved_when_the_allowance_is_used_up() {
    let node = std::mem::size_of::<Object>();
    // Leaves less than one node: not even a small entry is affordable.
    let text = format!("({})", "a".repeat(TEST_BUDGET - node - node / 2));
    let doc = document_from(&[(4, &text), (5, "/Highlight"), (6, "2"), (7, "3")]);
    let reference = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
    let first = [("Contents".to_string(), reference(4))]
        .into_iter()
        .collect();
    let second = [
        ("Subtype".to_string(), reference(5)),
        ("F".to_string(), reference(6)),
        ("Q".to_string(), reference(7)),
    ]
    .into_iter()
    .collect();
    // One page: the first annotation uses the allowance up.
    let _scope = ResolveScope::enter(TEST_BUDGET);
    let drained = doc.resolve_annotation_entries(&first);
    let resolved = doc.resolve_annotation_entries(&second);
    assert!(matches!(drained["Contents"], Object::String(_)), "the text fits");
    assert_eq!(resolved["Subtype"], Object::Name("Highlight".into()));
    assert_eq!(resolved["F"], Object::Integer(2));
    assert!(matches!(resolved["Q"], Object::Reference(_)), "no room for the rest");
}

/// An indirect /Subtype that is a multi-megabyte name is refused like any
/// other entry, with a warning, while a normal one still resolves.
#[test]
fn test_an_oversized_subtype_name_is_refused() {
    let huge = format!("/{}", "n".repeat(5 * 1024 * 1024));
    let doc = document_from(&[(4, &huge), (5, "/Highlight")]);
    let reference = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
    let scope = ResolveScope::enter(TEST_BUDGET);
    let refused_entries = [("Subtype".to_string(), reference(4))]
        .into_iter()
        .collect();
    let refused = doc.resolve_annotation_entries(&refused_entries);
    let normal_entries = [("Subtype".to_string(), reference(5))]
        .into_iter()
        .collect();
    let normal = doc.resolve_annotation_entries(&normal_entries);
    doc.report_resolve_refused(None, &scope.finish());
    assert!(matches!(refused["Subtype"], Object::Reference(_)), "the huge name is refused");
    assert_eq!(normal["Subtype"], Object::Name("Highlight".into()));
    assert!(doc
        .structured_warnings()
        .iter()
        .any(|w| w.message.contains("/Subtype")));
}

/// A huge name, and a dictionary with enormous keys, each named by
/// thousands of references: their bytes are charged like a string's.
#[test]
fn test_references_to_a_huge_name_or_large_keys_are_charged_by_their_size() {
    let name = format!("/{}", "n".repeat(100_000));
    let keys = format!("<< /{} 1 /{} 2 >>", "a".repeat(50_000), "b".repeat(50_000));
    let doc = document_from(&[(4, &name), (5, &keys)]);
    let reference = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
    let dict = [
        ("QuadPoints".to_string(), Object::Array(vec![reference(4); 5_000])),
        ("BS".to_string(), reference(5)),
        ("L".to_string(), Object::Array(vec![reference(5); 5_000])),
    ]
    .into_iter()
    .collect();
    let started = crate::test_clock::thread_cpu();
    let resolved = resolve(&doc, &dict);
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(5)
    );
    let pulled_in: usize = ["QuadPoints", "L"]
        .iter()
        .flat_map(|k| resolved[*k].as_array().unwrap())
        .filter(|e| !matches!(e, Object::Reference(_)))
        .map(Object::deep_size)
        .sum();
    assert!(pulled_in <= TEST_BUDGET, "{pulled_in} bytes pulled in");
    assert!(
        doc.structured_warnings()
            .iter()
            .any(|w| w.message.contains("indirect objects")),
        "the refused loads are reported"
    );
}
