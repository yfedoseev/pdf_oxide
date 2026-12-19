//! A list item opened by a marker of any script — a Cyrillic or Greek
//! letter, a CJK numeral with its enumeration comma or in brackets, a
//! circled number, Thai or full-width digits — starts its own item in a
//! tagged paragraph, as `2.` does, and is not run on into the line before.

mod common;

use common::scripts::tagged_paragraph;
use pdf_oxide::PdfDocument;

/// A first item that runs to the column's edge without ending a sentence,
/// and the next item's line, in each script's own marker.
const LISTS: [(&str, &str); 7] = [
    ("а) сад и река и утренний свет на камне", "б) тихая тропа к маленькому окну"),
    ("α) ο κήπος και το ποτάμι και το φως", "β) το ήσυχο μονοπάτι στο μικρό παράθυρο"),
    ("一、园中河水清晨光线石路安静小窗桌上", "二、绿田风后沿着园中河水"),
    ("（一）庭の小道を朝の光が静かに川の水は", "（二）窓の外には紙と机の上に"),
    ("① 园中河水清晨光线石路安静小窗桌上", "② 绿田风后沿着园中河水"),
    ("๑. สวนและแม่น้ำในแสงยามเช้าบนหิน", "๒. ทางเงียบไปยังหน้าต่างเล็ก"),
    ("１．园中河水清晨光线石路安静小窗桌上", "２．绿田风后沿着园中河水"),
];

#[test]
fn test_a_list_marker_in_any_script_starts_its_item() {
    let mut failures = Vec::new();
    for (first, second) in LISTS {
        let doc =
            PdfDocument::from_bytes(tagged_paragraph(&[(700.0, first), (676.0, second)])).unwrap();
        let md = doc.to_markdown(0, &Default::default()).unwrap();
        let joined = md
            .lines()
            .any(|l| l.contains(first.trim_end()) && l.contains(second));
        if joined {
            failures.push(format!("{second:?} ran on after {first:?}: {md:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
