//! In a narrow column set in 7 pt type on a 12 pt pitch, a gap that breaks
//! a paragraph by itself, a web address the column wrapped right after its
//! scheme is read as one paragraph: an unfinished address goes on at the
//! next line, as a hyphenated word does. Short lines of a list at the same
//! pitch, each of which could have taken the next line's first word, stay
//! apart. All text is invented.

mod common;

use common::run_page;

fn paragraphs(md: &str) -> Vec<String> {
    md.split("\n\n")
        .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|p| !p.is_empty())
        .collect()
}

#[test]
fn test_an_address_wrapped_after_its_scheme_reads_as_one_paragraph() {
    let page = "\
R0\t7\t100\t40\t700\tGarden notes, spring, 14-19. https://
R0\t7\t100\t40\t688\texample.org/notes/pond-and-reeds-0412
";
    let md = run_page::read(page, "md");
    let paras = paragraphs(&md);
    assert_eq!(paras.len(), 1, "one paragraph:\n{md}");
    assert!(paras[0].contains("example.org/notes/pond-and-reeds-0412"), "{md}");
}

#[test]
fn test_short_list_lines_at_the_same_pitch_stay_apart() {
    let page = "\
R0\t7\t100\t40\t700\tRiverside Allotment Society Office
R0\t7\t100\t40\t688\tNorth Lane Seed Library
R0\t7\t100\t40\t676\tHill Road Plant Nursery
";
    let md = run_page::read(page, "md");
    assert_eq!(paragraphs(&md).len(), 3, "three lines, three paragraphs:\n{md}");
}
