//! A magazine page's display title, nine times the body's size, whose em box
//! reaches up over the folio and section line set above its capitals: it covers
//! no text, and is read in its place before its subtitle and the column under
//! it, not lifted to the page's end. All text is invented.

mod common;

use common::run_page::{before, read};

/// A folio and section line, the large title under them, a subtitle and a column.
const TITLE: &str = "\
F1\t8\t100\t72\t750\t12
F1\t8\t100\t110\t750\tWEEKEND TRAVEL
F1\t8\t100\t72\t738\tCoast and country
F1\t90\t100\t72\t660\tGARDENS
F1\t18\t100\t72\t620\tand the planting of the old valleys
F1\t10\t100\t72\t590\tThe board keeps a list of every garden that opens
F1\t10\t100\t72\t578\tto the public in the summer, with its hours and
F1\t10\t100\t72\t566\tthe way to reach it by train or by bus.
";

#[test]
fn test_a_display_title_reaching_over_a_folio_is_read_in_its_place() {
    for surface in ["text", "md", "html"] {
        let out = read(TITLE, surface);
        assert!(
            before(&out, "WEEKEND TRAVEL", "GARDENS")
                && before(&out, "GARDENS", "and the planting of the old valleys")
                && before(&out, "and the planting of the old valleys", "The board keeps"),
            "{surface}: the title is read in its place: {out}"
        );
    }
}
