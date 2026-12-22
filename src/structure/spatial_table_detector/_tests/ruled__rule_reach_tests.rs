use super::*;

/// Upright strokes of a figure two hundred points past a small table's
/// row rules are no column rules of that table; the column rule after
/// its row labels, inside the rules' extent, is.
#[test]
fn test_a_column_rule_far_past_the_row_rules_is_dropped() {
    let row = |y: f32| Edge {
        coord: y,
        start: 51.6,
        end: 298.3,
    };
    let col = |x: f32| Edge {
        coord: x,
        start: 700.0,
        end: 730.0,
    };
    let mut h = vec![row(739.1), row(725.8), row(695.9)];
    let mut v = vec![col(111.7), col(522.9), col(534.7)];
    filter_edges_by_reach(&mut h, &mut v);
    let xs: Vec<f32> = v.iter().map(|e| e.coord).collect();
    assert_eq!(xs, vec![111.7]);
    assert_eq!(h.len(), 3);
}

/// A running head's rule across the page is not one of a table's row
/// rules: measured with it, every column rule on the page was in reach.
#[test]
fn test_a_page_wide_head_rule_does_not_widen_the_tables_reach() {
    let row = |y: f32, start: f32, end: f32| Edge {
        coord: y,
        start,
        end,
    };
    let col = |x: f32| Edge {
        coord: x,
        start: 700.0,
        end: 730.0,
    };
    let mut h = vec![
        row(760.0, 36.0, 576.0),
        row(728.0, 51.6, 298.3),
        row(702.0, 51.6, 298.3),
    ];
    let mut v = vec![col(111.7), col(522.9), col(534.7)];
    filter_edges_by_reach(&mut h, &mut v);
    let xs: Vec<f32> = v.iter().map(|e| e.coord).collect();
    assert_eq!(xs, vec![111.7]);
}

/// A row rule level with a column rule but nowhere near it across the
/// page is not the table's; with no row rule level, a far rule (a page
/// border three table heights away) does not widen the reach of the
/// rules near the column rules.
#[test]
fn test_only_row_rules_across_and_near_the_column_rules_set_the_reach() {
    let col = |x: f32| Edge {
        coord: x,
        start: 700.0,
        end: 730.0,
    };
    let mut h = vec![
        Edge {
            coord: 715.0,
            start: 400.0,
            end: 560.0,
        },
        Edge {
            coord: 728.0,
            start: 51.6,
            end: 298.3,
        },
    ];
    let mut v = vec![col(111.7), col(522.9)];
    filter_edges_by_reach(&mut h, &mut v);
    assert_eq!(v.iter().map(|e| e.coord).collect::<Vec<_>>(), vec![111.7, 522.9]);

    let mut h = vec![
        Edge {
            coord: 755.0,
            start: 51.6,
            end: 298.3,
        },
        Edge {
            coord: 840.0,
            start: 0.0,
            end: 612.0,
        },
    ];
    let mut v = vec![col(111.7), col(522.9)];
    filter_edges_by_reach(&mut h, &mut v);
    assert_eq!(v.iter().map(|e| e.coord).collect::<Vec<_>>(), vec![111.7]);
}

/// A rule down the gutter the page's height is no column of a small
/// table: it neither makes the table's height the page's nor brings the
/// running head's rule across it into the table's rules, and a figure's
/// strokes beside the table stay out of its reach.
#[test]
fn test_a_gutter_rule_down_the_page_does_not_widen_the_tables_reach() {
    let col = |x: f32| Edge {
        coord: x,
        start: 700.0,
        end: 730.0,
    };
    let mut h = vec![
        Edge {
            coord: 760.0,
            start: 36.0,
            end: 576.0,
        },
        Edge {
            coord: 728.0,
            start: 51.6,
            end: 298.3,
        },
        Edge {
            coord: 702.0,
            start: 51.6,
            end: 298.3,
        },
    ];
    let mut v = vec![
        Edge {
            coord: 306.0,
            start: 50.0,
            end: 780.0,
        },
        col(111.7),
        col(522.9),
        col(534.7),
    ];
    filter_edges_by_reach(&mut h, &mut v);
    let xs: Vec<f32> = v.iter().map(|e| e.coord).collect();
    assert_eq!(xs, vec![306.0, 111.7]);
}

/// A row rule level with the column rules but standing clear of them
/// across the page is not one of the table's own: with none level, the
/// row rules within one table height set the reach, and they reach the
/// near column rule only.
#[test]
fn test_a_level_rule_clear_of_the_column_rules_does_not_set_the_reach() {
    let col = |x: f32| Edge {
        coord: x,
        start: 700.0,
        end: 730.0,
    };
    let mut h = vec![
        Edge {
            coord: 715.0,
            start: 0.0,
            end: 40.0,
        },
        Edge {
            coord: 690.0,
            start: 51.6,
            end: 298.3,
        },
    ];
    let mut v = vec![col(111.7), col(522.9)];
    filter_edges_by_reach(&mut h, &mut v);
    let xs: Vec<f32> = v.iter().map(|e| e.coord).collect();
    assert_eq!(xs, vec![111.7]);
}

/// A figure's short strokes outnumbering a table's column rules, the
/// figure set a hundred points below the table, do not set what a
/// column rule's length is: the table's own rules keep their reach and
/// the running head's rule across the page stays out of it.
#[test]
fn test_a_figure_below_a_table_does_not_set_its_column_rules() {
    let mut h = vec![
        Edge {
            coord: 760.0,
            start: 36.0,
            end: 576.0,
        },
        Edge {
            coord: 730.0,
            start: 51.6,
            end: 298.3,
        },
        Edge {
            coord: 690.0,
            start: 51.6,
            end: 298.3,
        },
    ];
    let mut v = vec![
        Edge {
            coord: 111.7,
            start: 690.0,
            end: 730.0,
        },
        Edge {
            coord: 200.0,
            start: 690.0,
            end: 730.0,
        },
    ];
    for k in 0..5 {
        let x = 400.0 + 25.0 * k as f32;
        v.push(Edge {
            coord: x,
            start: 580.0,
            end: 588.0,
        });
    }
    filter_edges_by_reach(&mut h, &mut v);
    let xs: Vec<f32> = v.iter().map(|e| e.coord).collect();
    assert_eq!(xs, vec![111.7, 200.0]);
}

/// Two column rules and as many short strokes of a figure: the strokes
/// are not what a column rule's length is, and the two keep their reach.
#[test]
fn test_two_column_rules_beside_as_many_short_strokes_keep_their_reach() {
    let mut h = vec![
        Edge {
            coord: 760.0,
            start: 36.0,
            end: 576.0,
        },
        Edge {
            coord: 730.0,
            start: 51.6,
            end: 298.3,
        },
        Edge {
            coord: 690.0,
            start: 51.6,
            end: 298.3,
        },
    ];
    let mut v = vec![
        Edge {
            coord: 111.7,
            start: 690.0,
            end: 730.0,
        },
        Edge {
            coord: 200.0,
            start: 690.0,
            end: 730.0,
        },
        Edge {
            coord: 522.9,
            start: 600.0,
            end: 606.0,
        },
        Edge {
            coord: 540.0,
            start: 600.0,
            end: 606.0,
        },
    ];
    filter_edges_by_reach(&mut h, &mut v);
    let xs: Vec<f32> = v.iter().map(|e| e.coord).collect();
    assert_eq!(xs, vec![111.7, 200.0]);
}

/// The reach of a plot's strokes costs work in step with their number:
/// eight times the strokes, about eight times the work, not sixty-four.
#[test]
fn test_the_reach_of_many_strokes_costs_work_in_step_with_them() {
    let work = |n: usize| -> usize {
        let mut h: Vec<Edge> = (0..n)
            .map(|k| {
                let x = 10.0 * k as f32;
                Edge {
                    coord: 100.0 + (k % 7) as f32 * 3.0,
                    start: x,
                    end: x + 6.0,
                }
            })
            .collect();
        let mut v: Vec<Edge> = (0..n)
            .map(|k| {
                let y = 100.0 + (k % 5) as f32 * 4.0;
                Edge {
                    coord: 10.0 * k as f32 + 3.0,
                    start: y,
                    end: y + 6.0,
                }
            })
            .collect();
        crate::work::reset();
        filter_edges_by_reach(&mut h, &mut v);
        crate::work::count(crate::work::Work::RuleEdges)
    };
    let (small, large) = (work(200), work(1600));
    assert!(small > 0);
    assert!(large <= small * 16, "work grew from {small} to {large}");
}

/// Gridlines across a plot over many short strokes set off their
/// height cost work in step with their number: eight times the lines and
/// strokes, about eight times the work. Asked pair by pair, every line
/// against every stroke in its reach, it grew sixty-four times.
#[test]
fn test_gridlines_over_many_strokes_cost_work_in_step_with_them() {
    let work = |n: usize| -> usize {
        let mut h: Vec<Edge> = (0..n)
            .map(|k| Edge {
                coord: 400.0 + 2.0 * k as f32,
                start: 0.0,
                end: 10.0 * n as f32,
            })
            .collect();
        let mut v: Vec<Edge> = (0..n)
            .map(|k| Edge {
                coord: 10.0 * k as f32 + 3.0,
                start: 100.0,
                end: 106.0,
            })
            .collect();
        crate::work::reset();
        filter_edges_by_reach(&mut h, &mut v);
        crate::work::count(crate::work::Work::RuleEdges)
    };
    let (small, large) = (work(200), work(1600));
    assert!(small > 0);
    assert!(large <= small * 16, "work grew from {small} to {large}");
}

/// A row rule underlining only the middle columns leaves the outer
/// column rules standing: they are measured against all the row rules.
#[test]
fn test_outer_column_rules_beside_a_partial_underline_stay() {
    let mut h = vec![
        Edge {
            coord: 700.0,
            start: 50.0,
            end: 400.0,
        },
        Edge {
            coord: 680.0,
            start: 150.0,
            end: 300.0,
        },
    ];
    let col = |x: f32| Edge {
        coord: x,
        start: 600.0,
        end: 650.0,
    };
    let mut v = vec![col(50.0), col(150.0), col(300.0), col(400.0), col(700.0)];
    filter_edges_by_reach(&mut h, &mut v);
    let xs: Vec<f32> = v.iter().map(|e| e.coord).collect();
    assert_eq!(xs, vec![50.0, 150.0, 300.0, 400.0]);
    assert_eq!(h.len(), 2);
}
