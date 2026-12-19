//! An index page in two columns. Each entry opens at its column's edge and
//! its continuation lines are indented past it, and there are more of them
//! than of entries. The right column opens with a heading set left of its
//! entries. The first line of each column is that column's first line, not a
//! header band over both: read as one, the left entry's first line was
//! joined to the right column's heading across the gutter, and its
//! hyphenated word was split by the heading.

mod common;

use common::text_pages::{line, text_pdf, Line};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<Line> {
    let s = 8.2;
    vec![
        line(37.9, 745.9, s, "Lorem fields. Sowing, seeding (with distri-"),
        line(287.5, 747.6, s, "Numeric Models"),
        line(48.7, 735.9, s, "bution) II"),
        line(38.1, 722.2, s, "Housing, rural, see Building works"),
        line(38.1, 708.5, s, "Heating, Airing, Cooling"),
        line(49.2, 698.2, s, "Studies of heat pump systems that use"),
        line(48.7, 688.3, s, "the ground as their source of heat"),
        line(48.9, 678.2, s, "over the year"),
        line(38.1, 664.5, s, "Haymaking, see Harvest machines"),
        line(49.0, 654.3, s, "Rain rate of the pulsed sprinkler as"),
        line(48.8, 644.2, s, "measured in the field"),
        line(49.1, 634.1, s, "Measures for rating the tillage tools"),
        line(48.9, 624.0, s, "in comparative trials"),
        line(298.5, 737.7, s, "Estimate of the course over time of"),
        line(298.6, 727.8, s, "contents held in the compartments"),
        line(298.6, 717.9, s, "of the land"),
        line(298.5, 707.9, s, "Numeric models for the transport of"),
        line(298.5, 697.8, s, "solutes held in the soil"),
        line(298.5, 684.1, s, "Grain dryers, the map of a batch"),
        line(298.5, 674.0, s, "Part one: Field trials"),
        line(298.5, 663.9, s, "Part two: A model of the moisture"),
        line(298.5, 653.8, s, "in the grain bed"),
        line(298.5, 640.1, s, "Storage, see Livestock care"),
    ]
}

fn squash(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_the_first_lines_of_two_index_columns_are_read_with_their_columns() {
    let doc = PdfDocument::from_bytes(text_pdf(&[page()], &[])).expect("open");
    let opts = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("md", doc.to_markdown(0, &opts).expect("md")),
    ] {
        let flat = squash(&out);
        assert!(
            !flat.contains("distri- Numeric") && !flat.contains("distri-Numeric"),
            "{surface}: the left entry's first line runs on into its own column:\n{out}"
        );
        let entry = flat.find("Lorem fields").expect("entry");
        let continued = flat.find("bution) II").expect("continuation");
        let heading = flat.find("Numeric Models").expect("heading");
        assert!(
            continued > entry && !(entry < heading && heading < continued),
            "{surface}: the heading is not read inside the left entry:\n{out}"
        );
    }
}
