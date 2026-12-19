//! A narrow column of numbers or terms at the left of a body is lifted out of
//! it only when it is a rail of line numbers. A numbered clause list, a
//! glossary of acronyms and a table's number column stay with their text.

mod layout_support;

use layout_support::{in_order, page, prose_line, run, Run};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn surfaces(runs: &[Run]) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(page(runs)).unwrap();
    let opts = ConversionOptions::default();
    vec![
        ("extract_text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

/// Each marker is read before the text beside it and after the text of the
/// item above.
fn markers_stay_with_their_text(runs: &[Run], pairs: &[(String, String)]) {
    let mut needles: Vec<&str> = Vec::new();
    for (m, t) in pairs {
        needles.push(m);
        needles.push(t);
    }
    for (what, out) in surfaces(runs) {
        let flat = out.replace("\\.", ".");
        if let Err(e) = in_order(&flat, &needles) {
            panic!("{what}: {e}");
        }
        // And not gathered apart: the marker stands right before the words
        // its item opens with.
        for (m, t) in pairs {
            let lead: String = t.split_whitespace().take(3).collect::<Vec<_>>().join(" ");
            let ok = flat.match_indices(lead.as_str()).any(|(p, _)| {
                let before = &flat[..p];
                let tail: String = before.chars().rev().take(m.chars().count() + 4).collect();
                let tail: String = tail.chars().rev().collect();
                tail.contains(m.as_str())
            });
            assert!(ok, "{what}: {m:?} is apart from its text: {flat:?}");
        }
    }
}

#[test]
fn test_a_numbered_clause_list_keeps_its_numbers_with_its_clauses() {
    let mut runs = Vec::new();
    let mut pairs = Vec::new();
    for n in 0..14 {
        let y = 700.0 - 28.0 * n as f32;
        let marker = format!("{}.", n + 1);
        let first = prose_line(1, 2 * n, 10.0, 330.0);
        runs.push(run(54.0, y, 10.0, &marker));
        runs.push(run(90.0, y, 10.0, &first));
        runs.push(run(90.0, y - 12.0, 10.0, &prose_line(1, 2 * n + 1, 10.0, 330.0)));
        pairs.push((marker, first));
    }
    markers_stay_with_their_text(&runs, &pairs);
}

#[test]
fn test_a_glossary_of_acronyms_keeps_each_term_with_its_definition() {
    let terms = [
        "API", "CPU", "RAM", "GPU", "SQL", "DNS", "TCP", "UDP", "SSD", "USB", "PDF", "XML", "CSS",
        "RPC",
    ];
    let mut runs = Vec::new();
    let mut pairs = Vec::new();
    for (n, term) in terms.iter().enumerate() {
        let y = 700.0 - 28.0 * n as f32;
        let def = prose_line(1, 2 * n, 10.0, 330.0);
        runs.push(run(54.0, y, 10.0, term));
        runs.push(run(100.0, y, 10.0, &def));
        runs.push(run(100.0, y - 12.0, 10.0, &prose_line(1, 2 * n + 1, 10.0, 330.0)));
        pairs.push((term.to_string(), def));
    }
    markers_stay_with_their_text(&runs, &pairs);
}

#[test]
fn test_a_tables_number_column_keeps_each_number_with_its_row() {
    let mut runs = vec![
        run(54.0, 720.0, 10.0, "No."),
        run(100.0, 720.0, 10.0, "Description of the entry"),
    ];
    let mut pairs = Vec::new();
    for n in 0..14 {
        let y = 700.0 - 16.0 * n as f32;
        let text = prose_line(1, n, 10.0, 330.0);
        runs.push(run(54.0, y, 10.0, &format!("{}", n + 1)));
        runs.push(run(100.0, y, 10.0, &text));
        pairs.push((format!("{}", n + 1), text));
    }
    for (what, out) in surfaces(&runs) {
        for (m, t) in &pairs {
            let flat = out.replace('|', " ");
            let to = flat
                .find(t.as_str())
                .unwrap_or_else(|| panic!("{what}: {t:?} missing: {out:?}"));
            let before = &flat[..to];
            let tail: String = before
                .chars()
                .rev()
                .take(m.len() + 12)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            assert!(tail.contains(m.as_str()), "{what}: row {m} is apart from its text: {out:?}");
        }
    }
}
