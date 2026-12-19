//! A figure's grid of terms with subscripts, three cells a row, the middle
//! cell standing across the gutter of a two-column page: each row of the grid
//! is read whole, its three cells on one line, not cut at the gutter. All text
//! is invented.

mod common;

use common::run_page::read;

/// Two columns of text, the grid of five rows between their halves.
const GRID: &str = "\
F1\t10\t100\t72\t740\tLeft text line 0 about the boats
F1\t10\t100\t320\t740\tRight text line 0 about the trains
F1\t10\t100\t72\t728\tLeft text line 1 about the boats
F1\t10\t100\t320\t728\tRight text line 1 about the trains
F1\t10\t100\t72\t716\tLeft text line 2 about the boats
F1\t10\t100\t320\t716\tRight text line 2 about the trains
F1\t10\t100\t72\t704\tLeft text line 3 about the boats
F1\t10\t100\t320\t704\tRight text line 3 about the trains
F1\t10\t100\t72\t692\tLeft text line 4 about the boats
F1\t10\t100\t320\t692\tRight text line 4 about the trains
F1\t10\t100\t72\t680\tLeft text line 5 about the boats
F1\t10\t100\t320\t680\tRight text line 5 about the trains
F1\t10\t100\t150\t640\ta
F1\t7\t100\t155.56\t638\t0
F1\t10\t100\t159.45\t640\t + 
F1\t10\t100\t170.85\t640\tb
F1\t7\t100\t176.41\t638\t1
F1\t10\t100\t180.3\t640\t + 
F1\t10\t100\t191.7\t640\tc
F1\t7\t100\t196.7\t638\t2
F1\t10\t100\t262\t640\tp
F1\t7\t100\t267.56\t638\t0
F1\t10\t100\t271.45\t640\t + 
F1\t10\t100\t282.85\t640\tq
F1\t7\t100\t288.41\t638\t1
F1\t10\t100\t292.3\t640\t + 
F1\t10\t100\t303.7\t640\tr
F1\t7\t100\t307.03\t638\t2
F1\t10\t100\t374\t640\tu
F1\t7\t100\t379.56\t638\t0
F1\t10\t100\t383.45\t640\t + 
F1\t10\t100\t394.85\t640\tv
F1\t7\t100\t399.85\t638\t1
F1\t10\t100\t403.74\t640\t + 
F1\t10\t100\t415.14\t640\tw
F1\t7\t100\t422.36\t638\t2
F1\t10\t100\t150\t626\ta
F1\t7\t100\t155.56\t624\t1
F1\t10\t100\t159.45\t626\t + 
F1\t10\t100\t170.85\t626\tb
F1\t7\t100\t176.41\t624\t2
F1\t10\t100\t180.3\t626\t + 
F1\t10\t100\t191.7\t626\tc
F1\t7\t100\t196.7\t624\t3
F1\t10\t100\t262\t626\tp
F1\t7\t100\t267.56\t624\t1
F1\t10\t100\t271.45\t626\t + 
F1\t10\t100\t282.85\t626\tq
F1\t7\t100\t288.41\t624\t2
F1\t10\t100\t292.3\t626\t + 
F1\t10\t100\t303.7\t626\tr
F1\t7\t100\t307.03\t624\t3
F1\t10\t100\t374\t626\tu
F1\t7\t100\t379.56\t624\t1
F1\t10\t100\t383.45\t626\t + 
F1\t10\t100\t394.85\t626\tv
F1\t7\t100\t399.85\t624\t2
F1\t10\t100\t403.74\t626\t + 
F1\t10\t100\t415.14\t626\tw
F1\t7\t100\t422.36\t624\t3
F1\t10\t100\t150\t612\ta
F1\t7\t100\t155.56\t610\t2
F1\t10\t100\t159.45\t612\t + 
F1\t10\t100\t170.85\t612\tb
F1\t7\t100\t176.41\t610\t3
F1\t10\t100\t180.3\t612\t + 
F1\t10\t100\t191.7\t612\tc
F1\t7\t100\t196.7\t610\t4
F1\t10\t100\t262\t612\tp
F1\t7\t100\t267.56\t610\t2
F1\t10\t100\t271.45\t612\t + 
F1\t10\t100\t282.85\t612\tq
F1\t7\t100\t288.41\t610\t3
F1\t10\t100\t292.3\t612\t + 
F1\t10\t100\t303.7\t612\tr
F1\t7\t100\t307.03\t610\t4
F1\t10\t100\t374\t612\tu
F1\t7\t100\t379.56\t610\t2
F1\t10\t100\t383.45\t612\t + 
F1\t10\t100\t394.85\t612\tv
F1\t7\t100\t399.85\t610\t3
F1\t10\t100\t403.74\t612\t + 
F1\t10\t100\t415.14\t612\tw
F1\t7\t100\t422.36\t610\t4
F1\t10\t100\t150\t598\ta
F1\t7\t100\t155.56\t596\t3
F1\t10\t100\t159.45\t598\t + 
F1\t10\t100\t170.85\t598\tb
F1\t7\t100\t176.41\t596\t4
F1\t10\t100\t180.3\t598\t + 
F1\t10\t100\t191.7\t598\tc
F1\t7\t100\t196.7\t596\t5
F1\t10\t100\t262\t598\tp
F1\t7\t100\t267.56\t596\t3
F1\t10\t100\t271.45\t598\t + 
F1\t10\t100\t282.85\t598\tq
F1\t7\t100\t288.41\t596\t4
F1\t10\t100\t292.3\t598\t + 
F1\t10\t100\t303.7\t598\tr
F1\t7\t100\t307.03\t596\t5
F1\t10\t100\t374\t598\tu
F1\t7\t100\t379.56\t596\t3
F1\t10\t100\t383.45\t598\t + 
F1\t10\t100\t394.85\t598\tv
F1\t7\t100\t399.85\t596\t4
F1\t10\t100\t403.74\t598\t + 
F1\t10\t100\t415.14\t598\tw
F1\t7\t100\t422.36\t596\t5
F1\t10\t100\t150\t584\ta
F1\t7\t100\t155.56\t582\t4
F1\t10\t100\t159.45\t584\t + 
F1\t10\t100\t170.85\t584\tb
F1\t7\t100\t176.41\t582\t5
F1\t10\t100\t180.3\t584\t + 
F1\t10\t100\t191.7\t584\tc
F1\t7\t100\t196.7\t582\t6
F1\t10\t100\t262\t584\tp
F1\t7\t100\t267.56\t582\t4
F1\t10\t100\t271.45\t584\t + 
F1\t10\t100\t282.85\t584\tq
F1\t7\t100\t288.41\t582\t5
F1\t10\t100\t292.3\t584\t + 
F1\t10\t100\t303.7\t584\tr
F1\t7\t100\t307.03\t582\t6
F1\t10\t100\t374\t584\tu
F1\t7\t100\t379.56\t582\t4
F1\t10\t100\t383.45\t584\t + 
F1\t10\t100\t394.85\t584\tv
F1\t7\t100\t399.85\t582\t5
F1\t10\t100\t403.74\t584\t + 
F1\t10\t100\t415.14\t584\tw
F1\t7\t100\t422.36\t582\t6
F1\t10\t100\t72\t560\tLeft text line 6 about the boats
F1\t10\t100\t320\t560\tRight text line 6 about the trains
F1\t10\t100\t72\t548\tLeft text line 7 about the boats
F1\t10\t100\t320\t548\tRight text line 7 about the trains
F1\t10\t100\t72\t536\tLeft text line 8 about the boats
F1\t10\t100\t320\t536\tRight text line 8 about the trains
F1\t10\t100\t72\t524\tLeft text line 9 about the boats
F1\t10\t100\t320\t524\tRight text line 9 about the trains
F1\t10\t100\t72\t512\tLeft text line 10 about the boats
F1\t10\t100\t320\t512\tRight text line 10 about the trains
F1\t10\t100\t72\t500\tLeft text line 11 about the boats
F1\t10\t100\t320\t500\tRight text line 11 about the trains
";

#[test]
#[ignore = "open: a grid row crossing the gutter is cut into its left cell and the rest"]
fn test_a_figures_grid_of_terms_with_subscripts_reads_its_rows_whole_in_text() {
    let out = read(GRID, "text");
    let whole = out.lines().filter(|l| l.matches('+').count() == 6).count();
    assert_eq!(whole, 5, "each grid row is one line: {out}");
}
