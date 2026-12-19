//! Table detection from drawn rules: the lines and boxes a page draws, their
//! edges and intersections, and the grids, strips and boxed regions read from
//! them. The text-only detection, which infers a table from the alignment and
//! spacing of runs where nothing is drawn, is the parent module.
//!
//! Like the parent, this is our own inference: ISO 32000-1 says nothing about
//! reading a table from drawn lines.

use super::*;

/// The filled boxes a page paints that are table primitives, by their extent
/// across a row and down a column, for [`continues_a_painted_row`].
pub(crate) struct PaintedBoxes {
    /// By (bottom, top) bucket: each box's (bottom, top, left, right).
    by_row: HashMap<(i64, i64), Vec<[f32; 4]>>,
    /// By (left, right) bucket: each box's (left, right, bottom, top).
    by_column: HashMap<(i64, i64), Vec<[f32; 4]>>,
}

/// How near two painted boxes' sides stand to be one side.
const PAINTED_SIDE_TOL: f32 = 1.0;

fn painted_bucket(v: f32) -> i64 {
    (v / (2.0 * PAINTED_SIDE_TOL)).floor() as i64
}

/// A path's box as (left, right, bottom, top), where it is a filled
/// rectangle.
fn painted_box(p: &crate::elements::PathContent) -> Option<[f32; 4]> {
    if !(p.has_fill() && p.is_rectangle()) {
        return None;
    }
    let b = p.bbox;
    let (x0, x1) = (b.x.min(b.x + b.width), b.x.max(b.x + b.width));
    let (y0, y1) = (b.y.min(b.y + b.height), b.y.max(b.y + b.height));
    [x0, x1, y0, y1]
        .iter()
        .all(|v| v.is_finite())
        .then_some([x0, x1, y0, y1])
}

impl PaintedBoxes {
    pub(crate) fn of<'a>(
        paths: impl IntoIterator<Item = &'a crate::elements::PathContent>,
    ) -> Self {
        let mut boxes = Self {
            by_row: HashMap::new(),
            by_column: HashMap::new(),
        };
        for p in paths {
            if !p.is_table_primitive() {
                continue;
            }
            let Some([x0, x1, y0, y1]) = painted_box(p) else {
                continue;
            };
            boxes
                .by_row
                .entry((painted_bucket(y0), painted_bucket(y1)))
                .or_default()
                .push([y0, y1, x0, x1]);
            boxes
                .by_column
                .entry((painted_bucket(x0), painted_bucket(x1)))
                .or_default()
                .push([x0, x1, y0, y1]);
        }
        boxes
    }
}

/// Whether `p` is a filled box too narrow to be taken alone (five points or
/// less one way, see `PathContent::is_table_primitive`) that continues a row
/// of painted boxes: it stands edge to edge with a painted box of the same
/// height on one of its long sides (or of the same width, in a column). A
/// table painted cell by cell sets such boxes as the padding between its
/// columns; the fill paints the box's area (ISO 32000-1:2008 §8.5.3), and its
/// sides are the cells' sides. A figure's small artwork stands alone.
pub(crate) fn continues_a_painted_row(
    p: &crate::elements::PathContent,
    boxes: &PaintedBoxes,
) -> bool {
    let Some([x0, x1, y0, y1]) = painted_box(p) else {
        return false;
    };
    let (w, h) = (x1 - x0, y1 - y0);
    let near = |a: f32, b: f32| (a - b).abs() <= PAINTED_SIDE_TOL;
    // The index to look in, the box's extent across it, and along it.
    let (index, across, along) = if w <= 5.0 && h > 5.0 && h < 1000.0 && w > 0.0 {
        (&boxes.by_row, (y0, y1), (x0, x1))
    } else if h <= 5.0 && w > 5.0 && w < 1000.0 && h > 0.0 {
        (&boxes.by_column, (x0, x1), (y0, y1))
    } else {
        return false;
    };
    let (k0, k1) = (painted_bucket(across.0), painted_bucket(across.1));
    (k0 - 1..=k0 + 1).any(|a| {
        (k1 - 1..=k1 + 1).any(|b| {
            index.get(&(a, b)).is_some_and(|list| {
                list.iter().any(|o| {
                    near(o[0], across.0)
                        && near(o[1], across.1)
                        && (near(o[2], along.1) || near(o[3], along.0))
                })
            })
        })
    })
}

fn cluster_values(values: &[f32], tolerance: f32) -> Vec<f32> {
    let mut clusters: Vec<f32> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    for &v in values {
        if let Some(idx) = clusters.iter().position(|&c| (v - c).abs() < tolerance) {
            counts[idx] += 1;
            clusters[idx] += (v - clusters[idx]) / counts[idx] as f32;
        } else {
            clusters.push(v);
            counts.push(1);
        }
    }
    clusters
}

pub(super) struct LineCluster {
    pub(super) lines: Vec<usize>,
    bbox: crate::geometry::Rect,
}

impl LineCluster {
    fn new(line_idx: usize, bbox: crate::geometry::Rect) -> Self {
        Self {
            lines: vec![line_idx],
            bbox,
        }
    }
    fn add(&mut self, line_idx: usize, bbox: crate::geometry::Rect) {
        self.lines.push(line_idx);
        self.bbox = self.bbox.union(&bbox);
    }
}

pub(super) fn group_lines_into_clusters(
    lines: &[crate::elements::PathContent],
    config: &TableDetectionConfig,
) -> Vec<LineCluster> {
    if lines.is_empty() {
        return Vec::new();
    }
    // All clustering geometry below works on RENDERED extents: a table rule
    // encoded as a 1 pt segment with a table-height stroke width must
    // cluster with (and span) the rules its drawn bar actually touches, not
    // the ones near its geometric speck. Computed once — pure
    // arithmetic per path.
    let rendered: Vec<crate::geometry::Rect> = lines.iter().map(|p| p.rendered_bbox()).collect();
    let mut uf = UnionFind::new(lines.len());
    // Rules and boxes, and the narrow painted boxes that continue a row of
    // painted boxes (see `continues_a_painted_row`).
    let painted = std::cell::OnceCell::new();
    let mut valid_indices: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, path)| {
            path.is_table_primitive()
                || continues_a_painted_row(path, painted.get_or_init(|| PaintedBoxes::of(lines)))
        })
        .map(|(i, _)| i)
        .collect();

    // Optimization: Sort by X-coordinate to enable sweep-line early exit (O(n log n))
    valid_indices.sort_by(|&a, &b| crate::utils::safe_float_cmp(rendered[a].x, rendered[b].x));

    const EXPANSION: f32 = 3.0;
    for i in 0..valid_indices.len() {
        let idx_a = valid_indices[i];
        let bbox_a = &rendered[idx_a];
        let expanded_a = crate::geometry::Rect::new(
            bbox_a.x - EXPANSION,
            bbox_a.y - EXPANSION,
            bbox_a.width + EXPANSION * 2.0,
            bbox_a.height + EXPANSION * 2.0,
        );

        for j in (i + 1)..valid_indices.len() {
            let idx_b = valid_indices[j];
            let bbox_b = &rendered[idx_b];

            // Optimization: If the next path's X-start is beyond our search threshold,
            // no subsequent paths in the sorted list can possibly intersect.
            if bbox_b.x > expanded_a.x + expanded_a.width {
                break;
            }

            let expanded_b = crate::geometry::Rect::new(
                bbox_b.x - EXPANSION,
                bbox_b.y - EXPANSION,
                bbox_b.width + EXPANSION * 2.0,
                bbox_b.height + EXPANSION * 2.0,
            );

            if expanded_a.intersects(&expanded_b) {
                uf.union(idx_a, idx_b);
            }
        }
    }
    let mut cluster_map: HashMap<usize, LineCluster> = HashMap::new();
    for i in valid_indices {
        let root = uf.find(i);
        let bbox = rendered[i];
        cluster_map
            .entry(root)
            .and_modify(|c| c.add(i, bbox))
            .or_insert_with(|| LineCluster::new(i, bbox));
    }

    // Post-processing: split clusters whose vertical lines occupy distinct Y-ranges.
    // This prevents a small bordered table (e.g. an invoice header) from merging
    // with a large main table that happens to be nearby vertically.
    // Deterministic order: `cluster_map` is a HashMap (per-process-randomized
    // iteration), so sort clusters by their first (smallest) line index — each
    // cluster's `lines` Vec is already ascending — to keep downstream table
    // boundary order stable across runs.
    let mut raw_clusters: Vec<LineCluster> = cluster_map.into_values().collect();
    raw_clusters.sort_by_key(|c| c.lines.first().copied().unwrap_or(usize::MAX));
    let mut result: Vec<LineCluster> = Vec::with_capacity(raw_clusters.len());
    const LINE_AXIS_TOL: f32 = 2.0;
    let v_split_gap = config.v_split_gap;

    for cluster in raw_clusters {
        // Collect Y-ranges of vertical lines in this cluster.
        let mut v_ranges: Vec<(usize, f32, f32)> = Vec::new(); // (line_idx, y_min, y_max)
        for &idx in &cluster.lines {
            let path = &lines[idx];
            if path.is_vertical_line(LINE_AXIS_TOL) && rendered[idx].height.abs() > 5.0 {
                let y_min = rendered[idx].y;
                let y_max = rendered[idx].y + rendered[idx].height;
                let (y_min, y_max) = if y_min <= y_max {
                    (y_min, y_max)
                } else {
                    (y_max, y_min)
                };
                v_ranges.push((idx, y_min, y_max));
            }
        }

        // Need at least 2 V-lines in different ranges to consider splitting.
        if v_ranges.len() < 2 {
            result.push(cluster);
            continue;
        }

        // Sort V-lines by their y_min and group into non-overlapping Y-range bands.
        v_ranges.sort_by(|a, b| crate::utils::safe_float_cmp(a.1, b.1));
        let mut bands: Vec<(f32, f32)> = Vec::new(); // merged Y-range bands
        let mut band_start = v_ranges[0].1;
        let mut band_end = v_ranges[0].2;
        for &(_, y_min, y_max) in &v_ranges[1..] {
            if y_min > band_end + v_split_gap {
                bands.push((band_start, band_end));
                band_start = y_min;
                band_end = y_max;
            } else {
                band_end = band_end.max(y_max);
            }
        }
        bands.push((band_start, band_end));

        if bands.len() < 2 {
            // All V-lines share one contiguous Y-range; no split needed.
            result.push(cluster);
            continue;
        }

        // Split: assign each line in the cluster to the band it best fits.
        let mut sub_clusters: Vec<Vec<usize>> = vec![Vec::new(); bands.len()];
        for &idx in &cluster.lines {
            let bbox = &rendered[idx];
            let line_y_mid = bbox.y + bbox.height * 0.5;
            // Find the band whose range contains (or is closest to) the line's midpoint.
            let mut best_band = 0;
            let mut best_dist = f32::MAX;
            for (bi, &(b_min, b_max)) in bands.iter().enumerate() {
                let dist = if line_y_mid >= b_min && line_y_mid <= b_max {
                    0.0
                } else {
                    (line_y_mid - b_min).abs().min((line_y_mid - b_max).abs())
                };
                if dist < best_dist {
                    best_dist = dist;
                    best_band = bi;
                }
            }
            sub_clusters[best_band].push(idx);
        }

        // Build LineCluster from each non-empty sub-cluster.
        for sub in sub_clusters {
            if sub.is_empty() {
                continue;
            }
            let first_bbox = rendered[sub[0]];
            let mut lc = LineCluster::new(sub[0], first_bbox);
            for &idx in &sub[1..] {
                lc.add(idx, rendered[idx]);
            }
            result.push(lc);
        }
    }

    result
}

/// (C) WS0.3b — detect a header text row sitting just ABOVE the grid's top
/// ruling (a header boxed only by the page-top, or unruled above the grid).
///
/// `row_ys` is sorted descending (`row_ys[0]` = the grid's top edge) and
/// `col_xs` sorted ascending (the detected column boundaries). If a tight band
/// immediately above the top ruling — up to ~1.5x the median grid row height —
/// holds text whose cells align to the EXISTING columns and that both spans
/// at least 2 distinct columns and reaches across at least half the extent, this
/// returns the y of a new top boundary that brackets exactly that header row.
/// Otherwise `None` (table unchanged).
///
/// The distinct-columns + horizontal-span gates keep a centred title or a
/// left-aligned caption above an already-correct table from being mistaken for
/// a header row (their words cluster together instead of spanning the columns),
/// so this never alters a table that already detects correctly.
pub(super) fn detect_header_row_above(
    spans: &[TextSpan],
    row_ys: &[f32],
    col_xs: &[f32],
) -> Option<f32> {
    /// Header band reaches at most this multiple of the median row height above
    /// the grid's top ruling.
    const WINDOW_ROWS: f32 = 1.5;
    /// Header cells must reach across at least this fraction of the column
    /// extent (rejects titles/captions whose words cluster together).
    const MIN_SPAN_FRAC: f32 = 0.5;

    if row_ys.len() < 2 || col_xs.len() < 2 {
        return None;
    }
    let grid_top = row_ys[0];
    let col_lo = *col_xs.first().unwrap();
    let col_hi = *col_xs.last().unwrap();
    let col_extent = col_hi - col_lo;
    if col_extent <= 0.0 {
        return None;
    }

    // Median grid row height from consecutive H-ruling gaps.
    let mut gaps: Vec<f32> = row_ys.windows(2).map(|w| (w[0] - w[1]).abs()).collect();
    gaps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let median_row_h = gaps[gaps.len() / 2];
    if median_row_h <= 0.0 {
        return None;
    }
    let window_top = grid_top + WINDOW_ROWS * median_row_h;

    // Gather aligned candidate spans in the band immediately above the top ruling.
    let mut cols_hit: Vec<usize> = Vec::new();
    let mut header_max_top = f32::NEG_INFINITY;
    let mut cx_min = f32::INFINITY;
    let mut cx_max = f32::NEG_INFINITY;
    let mut cy_min = f32::INFINITY;
    let mut cy_max = f32::NEG_INFINITY;
    for span in spans {
        let cy = span.bbox.center().y;
        if cy <= grid_top || cy > window_top {
            continue;
        }
        let cx = span.bbox.center().x;
        if cx < col_lo || cx > col_hi {
            continue; // outside the column extent → not aligned to a column
        }
        let Some(ci) = (0..col_xs.len() - 1).find(|&c| cx >= col_xs[c] && cx <= col_xs[c + 1])
        else {
            continue;
        };
        if !cols_hit.contains(&ci) {
            cols_hit.push(ci);
        }
        header_max_top = header_max_top.max(span.bbox.y + span.bbox.height);
        cx_min = cx_min.min(cx);
        cx_max = cx_max.max(cx);
        cy_min = cy_min.min(cy);
        cy_max = cy_max.max(cy);
    }

    // Gate: >= 2 distinct aligned columns, spanning >= half the column extent,
    // and forming a single tight row.
    if cols_hit.len() < 2 {
        return None;
    }
    if (cx_max - cx_min) < MIN_SPAN_FRAC * col_extent {
        return None;
    }
    if (cy_max - cy_min) > median_row_h {
        return None;
    }

    // New top boundary sits just above the header text so its row band brackets
    // exactly the header spans.
    Some(header_max_top + 1.0)
}

/// The most columns a ruled grid `width` points wide may have: the configured
/// ceiling, or as many as the text in it allows. A column holds a cell, and a
/// cell holds at least one glyph, so a grid is no wider than its width over an
/// em of its own text: a page of 6 pt figures ruled in eighteen columns 30 pt
/// wide is a table, so is a register's bit grid of one digit to a cell a
/// little over an em wide, and a hatching of hairlines two points apart is
/// not. Drawn rules decide the grid (ISO 32000-1:2008 §8.5.3);
/// this only keeps a fixed count from refusing a wide one.
pub(super) fn ruled_column_ceiling(
    config: &TableDetectionConfig,
    spans: &[TextSpan],
    left: f32,
    right: f32,
) -> usize {
    let mut sizes: Vec<f32> = spans
        .iter()
        .filter(|s| {
            !crate::utils::is_blank(&s.text)
                && s.font_size.is_finite()
                && s.font_size > 0.0
                && s.bbox.left() >= left - 1.0
                && s.bbox.right() <= right + 1.0
        })
        .map(|s| s.font_size)
        .collect();
    if sizes.is_empty() || right.partial_cmp(&left) != Some(std::cmp::Ordering::Greater) {
        return config.max_table_columns;
    }
    sizes.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    // Not below the smallest type that is read (a page of 0.1 pt "text"
    // would otherwise admit a column for every hairline), and never past the
    // widest grid a page of readable type holds.
    const SMALLEST_READABLE_EM: f32 = 4.0;
    const MOST_RULED_COLUMNS: usize = 100;
    let em = sizes[sizes.len() / 2].max(SMALLEST_READABLE_EM);
    let fits = ((right - left) / em).floor();
    let fits = if fits.is_finite() {
        (fits as usize).min(MOST_RULED_COLUMNS)
    } else {
        0
    };
    config.max_table_columns.max(fits)
}

pub(super) fn detect_tables_in_cluster(
    spans: &[TextSpan],
    all_lines: &[crate::elements::PathContent],
    cluster: &LineCluster,
    config: &TableDetectionConfig,
) -> Vec<Table> {
    const MIN_LINE_LENGTH: f32 = 5.0;
    const LINE_AXIS_TOL: f32 = 2.0;
    let mut h_ys: Vec<f32> = Vec::new();
    let mut v_xs: Vec<f32> = Vec::new();
    // Each vertical rule's x and the stretch of the page it runs down, and
    // each horizontal rule's y and the stretch it runs across.
    let mut v_runs: Vec<(f32, f32, f32)> = Vec::new();
    let mut h_runs: Vec<(f32, f32, f32)> = Vec::new();
    for &idx in &cluster.lines {
        let path = &all_lines[idx];
        // Rendered extents: a stroke-width-encoded rule's center and length
        // come from the drawn bar, not the geometric speck.
        let bbox = path.rendered_bbox();
        if path.is_horizontal_line(LINE_AXIS_TOL) && bbox.width > MIN_LINE_LENGTH {
            h_ys.push(bbox.center().y);
            h_runs.push((bbox.center().y, bbox.x, bbox.x + bbox.width));
        }
        if path.is_vertical_line(LINE_AXIS_TOL) && bbox.height.abs() > MIN_LINE_LENGTH {
            v_xs.push(bbox.center().x);
            let (y0, y1) = (bbox.y.min(bbox.y + bbox.height), bbox.y.max(bbox.y + bbox.height));
            v_runs.push((bbox.center().x, y0, y1));
        }
    }
    let mut row_ys = cluster_values(&h_ys, config.row_tolerance);
    let mut col_xs = cluster_values(&v_xs, config.column_tolerance);
    if row_ys.len() < 2 || col_xs.len() < 2 {
        return Vec::new();
    }
    row_ys.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));
    col_xs.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    // (C) WS0.3b — include a header text row sitting just ABOVE the grid's top
    // ruling (boxed by page-top / unruled above the grid) when its cells align
    // to the already-detected columns. Adds ONE row boundary above the top and
    // widens the span-assignment region to reach it; never adds columns. Returns
    // `None` (unchanged) unless the tight gate in `detect_header_row_above` holds.
    let mut assign_bbox = cluster.bbox;
    let mut inserted_header_row = false;
    if let Some(header_top) = detect_header_row_above(spans, &row_ys, &col_xs) {
        row_ys.insert(0, header_top);
        inserted_header_row = true;
        let new_height = (header_top - assign_bbox.y).max(assign_bbox.height);
        assign_bbox =
            crate::geometry::Rect::new(assign_bbox.x, assign_bbox.y, assign_bbox.width, new_height);
    }
    // A rule divides columns only where it runs beside text: its segments at
    // that x together cover at least half the height of some run in the
    // region. A sheet's frame carries zone ticks a few points long in its
    // margin band; taken as column boundaries, they cut the notes paragraph
    // inside the frame into a table of line fragments. Summed per x, a
    // divider drawn dashed or broken at every crossing still counts.
    let text_runs: Vec<(f32, f32)> = spans
        .iter()
        .filter(|sp| assign_bbox.intersects(&sp.bbox) && !crate::utils::is_blank(&sp.text))
        .map(|sp| {
            let (y0, y1) = (sp.bbox.y, sp.bbox.y + sp.bbox.height);
            (y0.min(y1), y0.max(y1))
        })
        .collect();
    col_xs.retain(|&x| {
        let segments: Vec<(f32, f32)> = v_runs
            .iter()
            .filter(|&&(vx, _, _)| (vx - x).abs() <= config.column_tolerance)
            .map(|&(_, y0, y1)| (y0, y1))
            .collect();
        text_runs.iter().any(|&(lo, hi)| {
            let covered: f32 = segments
                .iter()
                .map(|&(y0, y1)| (y1.min(hi) - y0.max(lo)).max(0.0))
                .sum();
            covered >= 0.5 * (hi - lo)
        })
    });
    if col_xs.len() < 2 {
        return Vec::new();
    }
    let num_rows = row_ys.len() - 1;
    let num_cols = col_xs.len() - 1;
    if num_cols < config.min_table_columns
        || num_cols > ruled_column_ceiling(config, spans, col_xs[0], col_xs[col_xs.len() - 1])
    {
        return Vec::new();
    }
    let mut cells: Vec<Vec<Vec<usize>>> = vec![vec![Vec::new(); num_cols]; num_rows];
    let mut assigned_any = false;
    for (orig_idx, span) in spans.iter().enumerate() {
        if !assign_bbox.intersects(&span.bbox) {
            continue;
        }
        let cx = span.bbox.center().x;
        let cy = span.bbox.center().y;
        let row_idx = (0..num_rows).find(|&r| cy <= row_ys[r] && cy >= row_ys[r + 1]);
        let col_idx = (0..num_cols).find(|&c| cx >= col_xs[c] && cx <= col_xs[c + 1]);
        if let (Some(r), Some(c)) = (row_idx, col_idx) {
            cells[r][c].push(orig_idx);
            assigned_any = true;
        }
    }
    if !assigned_any {
        return Vec::new();
    }
    let columns: Vec<ColumnCluster> = (0..num_cols)
        .map(|c| ColumnCluster {
            x_center: (col_xs[c] + col_xs[c + 1]) / 2.0,
            x_min: col_xs[c],
            x_max: col_xs[c + 1],
            span_indices: Vec::new(),
        })
        .collect();
    let all_rows: Vec<RowCluster> = (0..num_rows)
        .map(|r| RowCluster {
            y_center: (row_ys[r] + row_ys[r + 1]) / 2.0,
            y_min: row_ys[r + 1],
            y_max: row_ys[r],
            span_indices: Vec::new(),
        })
        .collect();
    let grid_full = GridStructure {
        columns: columns.clone(),
        rows: all_rows.clone(),
        cells: cells.clone(),
    };
    let mut tables = Vec::new();
    let mut current_start_row = 0;
    while current_start_row < num_rows {
        if grid_full.is_row_empty(current_start_row) {
            current_start_row += 1;
            continue;
        }
        let mut current_end_row = current_start_row;
        while current_end_row < num_rows {
            if grid_full.is_row_empty(current_end_row) {
                break;
            }
            current_end_row += 1;
        }
        if current_end_row > current_start_row {
            let sub_cells = cells[current_start_row..current_end_row].to_vec();
            let sub_rows = all_rows[current_start_row..current_end_row].to_vec();
            let mut grid = GridStructure {
                columns: columns.clone(),
                rows: sub_rows,
                cells: sub_cells,
            };
            grid = grid.trim_empty_columns();
            // A table's rules cross: its row rules run across its columns
            // and its column rules down its rows, meeting at the cells'
            // corners. A diagram's wire stubs and the edges of separate
            // boxes line up into rows and columns but never meet.
            let col_bounds: Vec<f32> = grid
                .columns
                .iter()
                .map(|c| c.x_min)
                .chain(grid.columns.last().map(|c| c.x_max))
                .collect();
            let row_bounds = &row_ys[current_start_row..=current_end_row];
            let rules_meet = h_runs
                .iter()
                .filter(|&&(y, _, _)| {
                    row_bounds
                        .iter()
                        .any(|&b| (b - y).abs() <= config.row_tolerance)
                })
                .any(|&(y, x0, x1)| {
                    v_runs.iter().any(|&(x, y0, y1)| {
                        col_bounds
                            .iter()
                            .any(|&b| (b - x).abs() <= config.column_tolerance)
                            && x >= x0 - SNAP_TOL
                            && x <= x1 + SNAP_TOL
                            && y >= y0 - SNAP_TOL
                            && y <= y1 + SNAP_TOL
                    })
                });
            if rules_meet && validate_table_structure_internal(&grid, config) {
                // (C) WS0.3b — the inserted header row (global row 0) lives in the
                // first non-empty run, so it is local row 0 of this sub-table when
                // `current_start_row == 0`. Protect it from colspan merging.
                let protected_header_rows =
                    usize::from(inserted_header_row && current_start_row == 0);
                let mut table = grid_to_table(
                    &grid,
                    spans,
                    Some(detect_merged_cells_visually(
                        &grid,
                        spans,
                        cluster,
                        all_lines,
                        protected_header_rows,
                    )),
                );
                let mut min_y = f32::INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                for r in &grid.rows {
                    min_y = min_y.min(r.y_min);
                    max_y = max_y.max(r.y_max);
                }
                table.bbox = Some(crate::geometry::Rect::new(
                    cluster.bbox.x,
                    min_y,
                    cluster.bbox.width,
                    max_y - min_y,
                ));
                let mut header_rows_detected = 0;
                let table_width = cluster.bbox.width;
                for r in 0..table.rows.len().min(3) {
                    let row_bottom = grid.rows[r].y_min;
                    let has_separator = cluster.lines.iter().any(|&idx| {
                        let path = &all_lines[idx];
                        let rendered = path.rendered_bbox();
                        path.is_horizontal_line(LINE_AXIS_TOL)
                            && rendered.width > table_width * 0.8
                            && (rendered.center().y - row_bottom).abs() < config.row_tolerance
                    });
                    if has_separator {
                        header_rows_detected = r + 1;
                    } else if r == 0 && table.rows[r].has_colspan() {
                        header_rows_detected = 1;
                    } else {
                        break;
                    }
                }
                if header_rows_detected > 0 {
                    table.has_header = true;
                    for r in 0..header_rows_detected {
                        if r < table.rows.len() {
                            table.rows[r].is_header = true;
                            for cell in &mut table.rows[r].cells {
                                cell.is_header = true;
                            }
                        }
                    }
                }
                tables.push(table);
            }
        }
        current_start_row = current_end_row + 1;
    }
    tables
}

fn detect_merged_cells_visually(
    grid: &GridStructure,
    spans: &[TextSpan],
    cluster: &LineCluster,
    all_lines: &[crate::elements::PathContent],
    protected_header_rows: usize,
) -> Vec<Vec<CellMergeInfo>> {
    let num_rows = grid.cells.len();
    let num_cols = grid.columns.len();
    const LINE_TOLERANCE: f32 = 2.0;
    let mut merge_info: Vec<Vec<CellMergeInfo>> = (0..num_rows)
        .map(|_| {
            (0..num_cols)
                .map(|_| CellMergeInfo {
                    colspan: 1,
                    rowspan: 1,
                    covered: false,
                })
                .collect()
        })
        .collect();
    for r in 0..num_rows {
        // (C) WS0.3b — a header row reconstructed from the unruled strip ABOVE
        // the grid has no vertical rulings in its band, which would otherwise
        // colspan-merge its distinct column cells into one (dropping every cell
        // but the first). Its cells were already verified to align to separate
        // columns, so skip colspan merging for these leading rows.
        if r < protected_header_rows {
            continue;
        }
        let mut c = 0;
        while c < num_cols {
            if merge_info[r][c].covered {
                c += 1;
                continue;
            }
            let mut colspan = 1;
            let mut cell_text_width: f32 = 0.0;
            for &idx in &grid.cells[r][c] {
                cell_text_width = cell_text_width.max(spans[idx].bbox.width);
            }
            let mut total_cell_width = grid.columns[c].x_max - grid.columns[c].x_min;
            for next_c in (c + 1)..num_cols {
                let separator_x = grid.columns[next_c].x_min;
                let y_min = grid.rows[r].y_min;
                let y_max = grid.rows[r].y_max;
                let has_separator = cluster.lines.iter().any(|&idx| {
                    let path = &all_lines[idx];
                    // Rendered extents: a stroke-width-encoded column rule
                    // crosses every row its drawn bar spans, not just the
                    // band around its geometric midline.
                    let rendered = path.rendered_bbox();
                    path.is_vertical_line(LINE_TOLERANCE)
                        && (rendered.center().x - separator_x).abs() < LINE_TOLERANCE
                        && rendered.y < y_max
                        && (rendered.y + rendered.height) > y_min
                });
                if !has_separator || (cell_text_width > total_cell_width + 2.0) {
                    colspan += 1;
                    total_cell_width += grid.columns[next_c].x_max - grid.columns[next_c].x_min;
                } else {
                    break;
                }
            }
            if colspan > 1 {
                merge_info[r][c].colspan = colspan;
                for i in 1..colspan {
                    merge_info[r][c + i as usize].covered = true;
                }
            }
            c += colspan as usize;
        }
    }
    for c in 0..num_cols {
        let mut r = 0;
        while r < num_rows {
            if merge_info[r][c].covered {
                r += 1;
                continue;
            }
            let mut rowspan = 1;
            let current_colspan = merge_info[r][c].colspan;
            for next_r in (r + 1)..num_rows {
                let separator_y = grid.rows[next_r].y_max;
                let x_min = grid.columns[c].x_min;
                let x_max = grid.columns[c + current_colspan as usize - 1].x_max;
                let has_separator = cluster.lines.iter().any(|&idx| {
                    let path = &all_lines[idx];
                    // Rendered extents, mirroring the colspan check above: a
                    // row rule encoded as a short vertical segment with a
                    // table-width stroke spans every column its drawn bar
                    // crosses.
                    let rendered = path.rendered_bbox();
                    path.is_horizontal_line(LINE_TOLERANCE)
                        && (rendered.center().y - separator_y).abs() < LINE_TOLERANCE
                        && rendered.x < x_max
                        && (rendered.x + rendered.width) > x_min
                });
                if !has_separator {
                    rowspan += 1;
                } else {
                    break;
                }
            }
            if rowspan > 1 {
                merge_info[r][c].rowspan = rowspan;
                for i in 1..rowspan {
                    merge_info[r + i as usize][c].covered = true;
                    for j in 1..current_colspan {
                        merge_info[r + i as usize][c + j as usize].covered = true;
                    }
                }
            }
            r += rowspan as usize;
        }
    }
    merge_info
}

// ---------------------------------------------------------------------------
// Intersection-based table detection (edges, intersections, cells, tables)
// ---------------------------------------------------------------------------

/// Snap tolerance: parallel lines within this distance share a coordinate.
pub(super) const SNAP_TOL: f32 = 3.0;
/// Join tolerance: collinear segments within this gap are merged.
pub(super) const JOIN_TOL: f32 = 3.0;
/// Minimum edge length after merging; shorter edges are discarded.
pub(super) const MIN_EDGE_LEN: f32 = 5.0;
/// Minimum number of short segments at the same coordinate to consider them a
/// dotted/dashed line candidate.
pub(super) const DOTTED_MIN_SEGMENTS: usize = 3;
/// Minimum total span (in pt) of collinear short segments to reconstitute them
/// as a single continuous edge.
pub(super) const DOTTED_MIN_SPAN: f32 = 50.0;
/// Snap precision for grouping dotted-line segments by coordinate (0.1 pt).
const DOTTED_COORD_SNAP: f32 = 10.0; // multiplier: coord * DOTTED_COORD_SNAP → i32 key

/// A horizontal or vertical edge (segment).
#[derive(Debug, Clone, Copy)]
pub(super) struct Edge {
    /// For H edges: the shared y coordinate. For V edges: the shared x coordinate.
    pub(super) coord: f32,
    /// Start of the range (min x for H, min y for V).
    pub(super) start: f32,
    /// End of the range (max x for H, max y for V).
    pub(super) end: f32,
}

/// An intersection point on the grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Intersection {
    pub(super) x: f32,
    pub(super) y: f32,
}

/// A rectangular cell defined by four corner intersections.
#[derive(Debug, Clone, Copy)]
pub(super) struct IntersectionCell {
    pub(super) x1: f32,
    pub(super) y1: f32,
    pub(super) x2: f32,
    pub(super) y2: f32,
}

/// Extract horizontal and vertical edges from path content, decomposing rectangles.
pub(super) fn extract_edges(lines: &[crate::elements::PathContent]) -> (Vec<Edge>, Vec<Edge>) {
    const LINE_AXIS_TOL: f32 = 2.0;
    #[cfg(test)]
    EDGE_EXTRACTIONS.with(|n| n.set(n.get() + 1));
    let mut h_edges: Vec<Edge> = Vec::new();
    let mut v_edges: Vec<Edge> = Vec::new();

    // A box filled behind a line of text and set in from the column rules
    // on either side is a highlight within a cell: its edges stop short of
    // the cell's sides, so they draw neither a row rule nor a column rule.
    // Taken as rules, they split a cell of two lines into two rows and the
    // value centred beside it fell between them.
    let column_rules: Vec<(f32, f32, f32)> = lines
        .iter()
        .filter(|p| p.is_vertical_line(LINE_AXIS_TOL))
        .map(|p| {
            let r = p.rendered_bbox();
            (r.center().x, r.top().min(r.bottom()), r.top().max(r.bottom()))
        })
        .collect();
    // The boxes that could be highlights, each by its sides, all asked of
    // the rules together: a page that draws many boxes among many rules
    // asks each box of every rule only through the index.
    let filled_box = |path: &crate::elements::PathContent| {
        path.stroke_color.is_none()
            && path.fill_color.is_some()
            && path.is_rectangle()
            && !path.is_horizontal_line(LINE_AXIS_TOL)
            && !path.is_vertical_line(LINE_AXIS_TOL)
    };
    let boxes: Vec<(usize, InsetBox)> = lines
        .iter()
        .enumerate()
        .filter(|(_, p)| filled_box(p))
        .map(|(i, p)| {
            let b = &p.bbox;
            (
                i,
                InsetBox {
                    left: b.left(),
                    right: b.right(),
                    y0: b.top().min(b.bottom()),
                    y1: b.top().max(b.bottom()),
                },
            )
        })
        .collect();
    let mut highlight = vec![false; lines.len()];
    if !boxes.is_empty() && !column_rules.is_empty() {
        let set_in =
            inset_between_rules(&boxes.iter().map(|(_, b)| *b).collect::<Vec<_>>(), &column_rules);
        for ((i, _), inset) in boxes.iter().zip(set_in) {
            highlight[*i] = inset;
        }
    }

    // A box only filled, in white, with no coloured fill drawn under it,
    // paints nothing the reader sees: a fill paints its interior in the
    // nonstroking colour (ISO 32000-1:2008 §8.5.3.3.1) and the page's backdrop
    // is white and opaque (§11.2, `docs/spec/pdf.md`:21887), so white over
    // the backdrop shows nothing: it bounds no cell. Only coloured path fills
    // are asked for; a white box over an image, a shading, text or a stroke is
    // visible yet judged unseen here (a limit of reading paths alone). A
    // word processor shades each line of a paragraph so, edge to edge, and
    // the boxes made a table of a column of prose. Over a coloured fill a
    // white box is visible and stays. A thin bar is a rule whatever its
    // colour (a caller may pass the rules alone, without the fills under
    // them). The coloured fills are found through bands of the page's height,
    // so a page of many fills asks each white box of only the fills it meets;
    // a fill taller than a page of bands (a background, or a malformed
    // height) is asked of every box instead of entered in each band, and a
    // white box of any height reads only the bands that hold a fill.
    // A white box is still a cell of a grid the page draws when it stands
    // in a row of boxes set side by side and its column of boxes reaches a
    // coloured head that stands in a row of boxes too: a line-item table's
    // white rows under its dark header, a heat map's lightest row over its
    // darker ones (`cell_of_a_drawn_grid`). A box alone in its row — a
    // callout's body under its title bar, a shaded paragraph under a heading
    // band, a word processor's shaded lines — stays unseen (a layout
    // heuristic: the spec gives an untagged page's table no structure).
    const BAND: f32 = 48.0;
    const MAX_BANDS: i64 = 64;
    let white = |c: &crate::model::Color| c.r >= 0.98 && c.g >= 0.98 && c.b >= 0.98;
    let span_bands = |r: &crate::geometry::Rect| -> Option<(i64, i64)> {
        let (y0, y1) = (r.top().min(r.bottom()), r.top().max(r.bottom()));
        (y0.is_finite() && y1.is_finite())
            .then(|| ((y0 / BAND).floor() as i64, (y1 / BAND).floor() as i64))
    };
    let mut coloured_by_band: std::collections::BTreeMap<i64, Vec<usize>> =
        std::collections::BTreeMap::new();
    let mut tall_coloured: Vec<usize> = Vec::new();
    for (i, p) in lines.iter().enumerate() {
        if p.fill_color.as_ref().is_some_and(|c| !white(c)) {
            match span_bands(&p.bbox) {
                Some((b0, b1)) if b1.saturating_sub(b0) < MAX_BANDS => {
                    for band in b0..=b1 {
                        coloured_by_band.entry(band).or_default().push(i);
                    }
                },
                _ => tall_coloured.push(i),
            }
        }
    }
    // Every filled box by band, for the boxes beside a white one in its row.
    let mut boxes_by_band: std::collections::BTreeMap<i64, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, p) in lines.iter().enumerate() {
        if filled_box(p) {
            if let Some((b0, b1)) =
                span_bands(&p.bbox).filter(|(b0, b1)| b1.saturating_sub(*b0) < MAX_BANDS)
            {
                for band in b0..=b1 {
                    boxes_by_band.entry(band).or_default().push(i);
                }
            }
        }
    }
    let ends = |r: &crate::geometry::Rect| (r.top().min(r.bottom()), r.top().max(r.bottom()));
    let near = |a: f32, b: f32| (a - b).abs() <= SNAP_TOL;
    // The bands a box's height (with the snap on either side) falls in, or
    // `None` for a box that is not finite or taller than a page of bands.
    let bands_of = |y0: f32, y1: f32| -> Option<(i64, i64)> {
        let lo = ((y0 - SNAP_TOL) / BAND).floor() as i64;
        let hi = ((y1 + SNAP_TOL) / BAND).floor() as i64;
        (y0.is_finite() && y1.is_finite() && hi.saturating_sub(lo) < MAX_BANDS).then_some((lo, hi))
    };
    // A box of `k`'s own row set against one side of it.
    let neighbour = |k: usize| -> Option<usize> {
        let b = &lines[k].bbox;
        let (y0, y1) = ends(b);
        let (lo, hi) = bands_of(y0, y1)?;
        boxes_by_band.range(lo..=hi).find_map(|(_, ks)| {
            ks.iter().copied().find(|&j| {
                let r = &lines[j].bbox;
                let (r0, r1) = ends(r);
                j != k
                    && near(r0, y0)
                    && near(r1, y1)
                    && (near(r.right(), b.left()) || near(r.left(), b.right()))
            })
        })
    };
    let beside = |k: usize| neighbour(k).is_some();
    // A coloured box set edge to edge above (`up`) or below box `k` whose
    // width covers `k`'s: a header bar drawn across several columns, or a
    // header cell spanning two of them.
    let head_over = |k: usize, up: bool| -> Option<usize> {
        let b = &lines[k].bbox;
        let (y0, y1) = ends(b);
        let edge = if up { y1 } else { y0 };
        let (lo, hi) = bands_of(edge, edge)?;
        boxes_by_band.range(lo..=hi).find_map(|(_, ks)| {
            ks.iter().copied().find(|&j| {
                let r = &lines[j].bbox;
                let (r0, r1) = ends(r);
                j != k
                    && !lines[j].fill_color.as_ref().is_some_and(white)
                    && r.left() <= b.left() + SNAP_TOL
                    && r.right() >= b.right() - SNAP_TOL
                    && if up { near(r0, y1) } else { near(r1, y0) }
            })
        })
    };
    // The box of `k`'s width set edge to edge above (`up`) or below it.
    let stacked = |k: usize, up: bool| -> Option<usize> {
        let b = &lines[k].bbox;
        let (y0, y1) = ends(b);
        let edge = if up { y1 } else { y0 };
        let (lo, hi) = bands_of(edge, edge)?;
        boxes_by_band.range(lo..=hi).find_map(|(_, ks)| {
            ks.iter().copied().find(|&j| {
                let r = &lines[j].bbox;
                let (r0, r1) = ends(r);
                j != k
                    && near(r.left(), b.left())
                    && near(r.right(), b.right())
                    && if up { near(r0, y1) } else { near(r1, y0) }
            })
        })
    };
    // A white box is a cell of a drawn grid when it stands in a row of boxes
    // and its column of boxes, stacked edge to edge, reaches a coloured box
    // of its width that stands in a row of boxes too: the header of a table
    // whose white rows, however many, are its body; or a coloured bar drawn
    // across the box and the box beside it, a header over two columns or
    // more. A white box alone in its row, or a column whose coloured head is
    // alone in its row and covers no column beside it (a callout's title bar
    // over its body, two callouts set apart), is no cell. Two callouts set
    // edge to edge, bar against bar and body against body, draw a grid of
    // two columns and are read as one: from paths alone the two are the
    // same drawing.
    let cell_of_a_drawn_grid = |i: usize| -> bool {
        if !beside(i) {
            return false;
        }
        // A head drawn across `at` and the box beside it in its row: one
        // header bar over two columns or more.
        let headed_across = |at: usize, up: bool| {
            let (Some(h), Some(n)) = (head_over(at, up), neighbour(at)) else {
                return false;
            };
            let (r, o) = (&lines[h].bbox, &lines[n].bbox);
            r.left() <= o.left() + SNAP_TOL && r.right() >= o.right() - SNAP_TOL
        };
        for up in [true, false] {
            let mut at = i;
            // A column is a page of rows at most.
            for _ in 0..MAX_BANDS {
                if headed_across(at, up) {
                    return true;
                }
                let Some(j) = stacked(at, up) else { break };
                if !lines[j].fill_color.as_ref().is_some_and(white) {
                    if beside(j) {
                        return true;
                    }
                    break;
                }
                at = j;
            }
        }
        false
    };
    let unseen = |i: usize, path: &crate::elements::PathContent| {
        filled_box(path)
            && path.fill_color.as_ref().is_some_and(white)
            && !tall_coloured
                .iter()
                .take_while(|&&k| k < i)
                .any(|&k| lines[k].bbox.intersects(&path.bbox))
            // Only the bands that hold a fill are read, however tall the box.
            && span_bands(&path.bbox).is_some_and(|(b0, b1)| {
                !coloured_by_band.range(b0..=b1).any(|(_, under)| {
                    under
                        .iter()
                        .take_while(|&&k| k < i)
                        .any(|&k| lines[k].bbox.intersects(&path.bbox))
                })
            })
            && !cell_of_a_drawn_grid(i)
    };

    for (i, (path, &highlight)) in lines.iter().zip(&highlight).enumerate() {
        // A thin filled bar is a rule, whatever stands beside it; only a box
        // is a highlight.
        if highlight || unseen(i, path) {
            continue;
        }
        let bbox = &path.bbox;
        if path.is_horizontal_line(LINE_AXIS_TOL) {
            // Rendered extents so a stroke-width-encoded rule contributes
            // the edge its drawn bar covers, not its geometric speck
            // Identical to `bbox` for ordinary thin rules.
            let rendered = path.rendered_bbox();
            h_edges.push(Edge {
                coord: rendered.center().y,
                start: rendered.left(),
                end: rendered.right(),
            });
        } else if path.is_vertical_line(LINE_AXIS_TOL) {
            let rendered = path.rendered_bbox();
            v_edges.push(Edge {
                coord: rendered.center().x,
                start: rendered.top(),
                end: rendered.bottom(),
            });
        } else if path.is_rectangle() {
            // Decompose rectangle into 4 edges.
            let (l, r, t, b) = (bbox.left(), bbox.right(), bbox.top(), bbox.bottom());
            h_edges.push(Edge {
                coord: t,
                start: l,
                end: r,
            });
            h_edges.push(Edge {
                coord: b,
                start: l,
                end: r,
            });
            v_edges.push(Edge {
                coord: l,
                start: t,
                end: b,
            });
            v_edges.push(Edge {
                coord: r,
                start: t,
                end: b,
            });
        }
    }
    (h_edges, v_edges)
}

/// A filled box asked whether it is a highlight set in between column
/// rules: its left and right sides, and its lower and upper edges.
#[derive(Debug, Clone, Copy)]
pub(super) struct InsetBox {
    pub(super) left: f32,
    pub(super) right: f32,
    pub(super) y0: f32,
    pub(super) y1: f32,
}

/// A key for `x` whose integer order is the float order of finite values,
/// so a sorted map can be ranged by it. `-0.0` takes the key of `0.0` (they
/// compare equal as floats); without that, a range from `0.0` to `-0.0` had
/// its start above its end and the map refused it with a panic.
fn ordered_key(x: f32) -> u32 {
    let bits = (x + 0.0).to_bits();
    if bits >> 31 == 1 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

#[cfg(test)]
thread_local! {
    /// How many column rules this thread's highlight checks have visited.
    static RULE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many times this thread has extracted a set of rules' edges.
    static EDGE_EXTRACTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many times this thread has worked out a grid's own text size.
    static GRID_TEXT_SIZES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many times this thread has worked out a grid's own text size.
#[cfg(test)]
pub(crate) fn grid_text_sizes() -> usize {
    GRID_TEXT_SIZES.with(|n| n.get())
}

/// How many column rules this thread's highlight checks have visited.
#[cfg(test)]
pub(crate) fn rule_visits() -> usize {
    RULE_VISITS.with(|n| n.get())
}

/// How many times this thread has extracted a set of rules' edges.
#[cfg(test)]
pub(crate) fn edge_extractions() -> usize {
    EDGE_EXTRACTIONS.with(|n| n.get())
}

#[inline]
fn count_rule_visit() {
    #[cfg(test)]
    RULE_VISITS.with(|n| n.set(n.get() + 1));
}

/// For each box, whether it is a highlight set in from the column rules
/// (`(x, lower, upper)`): a rule beside its full height stands to its left
/// and one to its right, past [`SNAP_TOL`], and no rule runs along either
/// of its sides where it stands.
///
/// The same answer, box by box, as asking every rule of every box; the
/// rules are indexed so that a page of many boxes among many rules is not
/// the product of the two. A rule stands to the left of a box beside it
/// when, of the rules left of the box's left side, one starts at or below
/// the box's lower edge (within the tolerance) and ends at or above its
/// upper edge: the rules are taken in order of `x`, and the highest end
/// among those starting low enough is kept per start, in a Fenwick tree
/// over the rules' starts.
pub(super) fn inset_between_rules(boxes: &[InsetBox], rules: &[(f32, f32, f32)]) -> Vec<bool> {
    // Rules with no number in them stand beside nothing: every comparison
    // with them fails.
    let ordered: Vec<(f32, f32, f32)> = rules
        .iter()
        .copied()
        .filter(|(x, r0, r1)| !x.is_nan() && !r0.is_nan() && !r1.is_nan())
        .collect();
    let mut starts: Vec<f32> = ordered.iter().map(|r| r.1).collect();
    starts.sort_by(f32::total_cmp);
    // Each rule's place among the starts, a place of its own among equal
    // ones.
    let mut by_start: Vec<usize> = (0..ordered.len()).collect();
    by_start.sort_by(|&a, &b| ordered[a].1.total_cmp(&ordered[b].1));
    let mut place = vec![0usize; ordered.len()];
    for (k, &r) in by_start.iter().enumerate() {
        place[r] = k;
    }
    // Whether, of the rules `admit` lets in as the boxes are taken in
    // order of `key`, one is beside the box.
    let beside_among = |rule_order: &[usize],
                        box_order: &[usize],
                        key: &dyn Fn(&InsetBox) -> f32,
                        admit: &dyn Fn(f32, f32) -> bool|
     -> Vec<bool> {
        let mut out = vec![false; boxes.len()];
        let mut tree = vec![f32::NEG_INFINITY; ordered.len() + 1];
        let mut next = 0;
        for &b in box_order {
            let bx = &boxes[b];
            let threshold = key(bx);
            while next < rule_order.len() && admit(ordered[rule_order[next]].0, threshold) {
                count_rule_visit();
                let r = rule_order[next];
                let mut k = place[r] + 1;
                while k < tree.len() {
                    tree[k] = tree[k].max(ordered[r].2);
                    k += k & k.wrapping_neg();
                }
                next += 1;
            }
            let (low, high) = (bx.y0 + SNAP_TOL, bx.y1 - SNAP_TOL);
            if high.is_nan() || high == f32::NEG_INFINITY {
                // A box with no upper edge: asked of each admitted rule.
                out[b] = rule_order[..next].iter().any(|&r| {
                    count_rule_visit();
                    ordered[r].1 <= low && ordered[r].2 >= high
                });
                continue;
            }
            let mut k = starts.partition_point(|&v| v <= low);
            let mut highest = f32::NEG_INFINITY;
            while k > 0 {
                count_rule_visit();
                highest = highest.max(tree[k]);
                k &= k - 1;
            }
            out[b] = highest >= high;
        }
        out
    };
    let measured = |key: &dyn Fn(&InsetBox) -> f32| -> Vec<usize> {
        (0..boxes.len())
            .filter(|&b| !key(&boxes[b]).is_nan())
            .collect()
    };
    let left_key = |b: &InsetBox| b.left - SNAP_TOL;
    let right_key = |b: &InsetBox| b.right + SNAP_TOL;
    let mut rules_by_x: Vec<usize> = (0..ordered.len()).collect();
    rules_by_x.sort_by(|&a, &b| ordered[a].0.total_cmp(&ordered[b].0));
    let mut boxes_left = measured(&left_key);
    boxes_left.sort_by(|&a, &b| left_key(&boxes[a]).total_cmp(&left_key(&boxes[b])));
    let ruled_left = beside_among(&rules_by_x, &boxes_left, &left_key, &|x, t| x < t);
    let rules_by_x_down: Vec<usize> = rules_by_x.iter().rev().copied().collect();
    let mut boxes_right = measured(&right_key);
    boxes_right.sort_by(|&a, &b| right_key(&boxes[b]).total_cmp(&right_key(&boxes[a])));
    let ruled_right = beside_among(&rules_by_x_down, &boxes_right, &right_key, &|x, t| x > t);

    // A rule along a side: only the rules near that side in `x` can be.
    let mut along: Vec<(f32, f32, f32)> = rules.iter().copied().filter(|r| !r.0.is_nan()).collect();
    along.sort_by(|a, b| a.0.total_cmp(&b.0));
    let along_side = |side: f32, y0: f32, y1: f32| {
        if !side.is_finite() {
            // No rule's distance from an unbounded side is within the
            // tolerance.
            return false;
        }
        let reach = 2.0 * SNAP_TOL + side.abs() * 4.0 * f32::EPSILON;
        let from = along.partition_point(|r| r.0 < side - reach);
        along[from..]
            .iter()
            .take_while(|r| r.0 <= side + reach)
            .any(|&(x, r0, r1)| {
                count_rule_visit();
                (x - side).abs() <= SNAP_TOL && r1.min(y1) - r0.max(y0) > 0.0
            })
    };
    boxes
        .iter()
        .enumerate()
        .map(|(b, bx)| {
            ruled_left[b]
                && ruled_right[b]
                && !along_side(bx.left, bx.y0, bx.y1)
                && !along_side(bx.right, bx.y0, bx.y1)
        })
        .collect()
}

/// How far apart, at most, the end of one horizontal rule segment and the
/// start of the next may be for the two to meet at a junction: they abut,
/// with no gap a dash or a word space would leave.
const JUNCTION_TOL: f32 = 0.5;

/// The most junctions a page's rules may have for their dividers to be
/// read: a table's rules meet a few hundred times; past this the rules are
/// a drawing's, and they mark no columns.
const MAX_JUNCTIONS: usize = 4096;

/// Whether a written cell of `table` holds text on both sides of one of
/// `dividers` (vertical edges: `coord` the x, `start..end` the y extent),
/// level with the divider: the cell runs across a column the page draws.
/// The dividers speak for the columns only where they mark about as many
/// as the table has, a border between each two: junctions that part a few
/// groups of columns (two tables side by side, a head over column groups)
/// leave the columns inside each group to the text.
pub(super) fn cell_runs_across_a_divider(table: &Table, dividers: &[Edge]) -> bool {
    let Some(b) = table.bbox else {
        return false;
    };
    let (top, foot) = (b.y.min(b.y + b.height), b.y.max(b.y + b.height));
    let (left, right) = (b.left().min(b.right()), b.left().max(b.right()));
    let mut xs: Vec<f32> = dividers
        .iter()
        .filter(|d| d.coord > left + SNAP_TOL && d.coord < right - SNAP_TOL)
        .filter(|d| d.end > top && d.start < foot)
        .map(|d| d.coord)
        .collect();
    xs.sort_by(f32::total_cmp);
    xs.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);
    if xs.is_empty() || xs.len() + 2 < table.col_count {
        return false;
    }
    table.rows.iter().flat_map(|r| r.cells.iter()).any(|cell| {
        dividers.iter().any(|d| {
            let level = |s: &&TextSpan| {
                let y = s.bbox.center().y;
                y >= d.start && y <= d.end
            };
            let (mut left, mut right) = (false, false);
            for s in cell.spans.iter().filter(level) {
                let (x0, x1) = (s.bbox.x, s.bbox.x + s.bbox.width);
                left |= x1 <= d.coord + SNAP_TOL && x0 < d.coord - SNAP_TOL;
                right |= x0 >= d.coord - SNAP_TOL && x1 > d.coord + SNAP_TOL;
            }
            left && right
        })
    })
}

/// The column dividers a table's horizontal rules mark where they are drawn
/// a segment per column: each rule broken where one cell's border ends and
/// the next one's begins, at the same x on every rule. A rule drawn so is a
/// row of cell borders (ISO 32000-1:2008 §8.5.3: each segment is a stroke of
/// its own), and the x where its segments meet is where a column ends, as
/// lattice table readers take cells from where their border segments meet.
/// They are read where a table's cells are tested for boxes of its rules
/// ([`RuleEdges`]) and where a table read from the text between rules is
/// checked against the columns the page draws
/// ([`cell_runs_across_a_divider`]); the grid search joins the segments and
/// takes none.
///
/// A junction is two segments of one rule, each at least `MIN_EDGE_LEN`
/// long, the second starting within [`JUNCTION_TOL`] of the first's end,
/// where no vertical edge of the page's own (`v_edges`) meets it: cells
/// drawn as boxes or filled rectangles break their rules where their own
/// sides stand, and those sides already divide the rows; a divider drawn
/// from such junctions would run on past the boxes, through the space
/// between two tables.
/// An x where two rules or more have one is a divider, drawn as a vertical
/// edge between each two consecutive such rules: the rows they bound are
/// split there. With `spans`, a divider is left out of a band where text
/// runs across its x — a heading over two columns crosses where their
/// borders meet, and the band stays one cell there. Rules drawn as one
/// stroke each have no junctions and give no dividers.
pub(super) fn junction_dividers(
    h_edges: &[Edge],
    v_edges: &[Edge],
    spans: Option<&[TextSpan]>,
) -> Vec<Edge> {
    let mut rules: Vec<Edge> = h_edges
        .iter()
        .filter(|e| {
            e.coord.is_finite()
                && e.start.is_finite()
                && e.end.is_finite()
                && e.end - e.start >= MIN_EDGE_LEN
        })
        .copied()
        .collect();
    snap_edges(&mut rules);
    rules.sort_by(|a, b| {
        crate::utils::safe_float_cmp(a.coord, b.coord)
            .then_with(|| crate::utils::safe_float_cmp(a.start, b.start))
    });
    // (x, y) of every place two segments of one rule meet; past the bound,
    // before any further work, the page divides nothing.
    let meetings: Vec<(f32, f32)> = rules
        .windows(2)
        .filter(|w| w[0].coord == w[1].coord && (w[1].start - w[0].end).abs() <= JUNCTION_TOL)
        .map(|w| (0.5 * (w[0].end + w[1].start), w[0].coord))
        .collect();
    if meetings.len() < 2 || meetings.len() > MAX_JUNCTIONS {
        return Vec::new();
    }
    // The page's own vertical edges by x, found by search: a meeting a drawn
    // side passes through is no junction.
    let mut sides: Vec<&Edge> = v_edges
        .iter()
        .filter(|v| v.coord.is_finite() && v.start.is_finite() && v.end.is_finite())
        .collect();
    sides.sort_by(|a, b| crate::utils::safe_float_cmp(a.coord, b.coord));
    let mut junctions: Vec<(f32, f32)> = meetings
        .into_iter()
        .filter(|&(x, y)| {
            let first = sides.partition_point(|v| v.coord < x - SNAP_TOL);
            !sides[first..]
                .iter()
                .take_while(|v| v.coord <= x + SNAP_TOL)
                .any(|v| v.start - SNAP_TOL <= y && v.end + SNAP_TOL >= y)
        })
        .collect();
    if junctions.len() < 2 {
        return Vec::new();
    }
    junctions.sort_by(|a, b| {
        crate::utils::safe_float_cmp(a.0, b.0).then_with(|| crate::utils::safe_float_cmp(a.1, b.1))
    });
    // The text's (centre y, left, right), by centre y, read once: a band's
    // runs are the ones between its rules, found by search.
    let mut runs: Vec<(f32, f32, f32)> = spans
        .unwrap_or(&[])
        .iter()
        .filter(|s| !crate::utils::is_blank(&s.text))
        .map(|s| {
            let b = s.page_bbox();
            (b.y + 0.5 * b.height, b.left(), b.right())
        })
        .filter(|r| r.0.is_finite() && r.1.is_finite() && r.2.is_finite())
        .collect();
    runs.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    let crosses = |x: f32, lo: f32, hi: f32| {
        let first = runs.partition_point(|r| r.0 <= lo);
        runs[first..]
            .iter()
            .take_while(|r| r.0 < hi)
            .any(|r| r.1 < x - JUNCTION_TOL && r.2 > x + JUNCTION_TOL)
    };
    let mut dividers = Vec::new();
    let mut i = 0;
    while i < junctions.len() {
        // The junctions at one x, within the snap tolerance of the first.
        let mut j = i + 1;
        while j < junctions.len() && junctions[j].0 - junctions[i].0 <= SNAP_TOL {
            j += 1;
        }
        let x = junctions[i].0;
        let mut ys: Vec<f32> = junctions[i..j].iter().map(|p| p.1).collect();
        ys.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        ys.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);
        for w in ys.windows(2) {
            if !crosses(x, w[0], w[1]) {
                dividers.push(Edge {
                    coord: x,
                    start: w[0],
                    end: w[1],
                });
            }
        }
        i = j;
    }
    dividers
}

/// Snap parallel edges within `SNAP_TOL` to the same coordinate, join collinear
/// segments within `JOIN_TOL`, and discard edges shorter than `MIN_EDGE_LEN`.
pub(super) fn snap_and_merge(edges: &mut Vec<Edge>) {
    snap_edges(edges);
    join_collinear_edges(edges);
    reconstitute_dotted_lines(edges);
}

/// Phase 1: Sort edges by coord and snap nearby coordinates (within `SNAP_TOL`)
/// to the first coordinate in each group.
fn snap_edges(edges: &mut [Edge]) {
    if edges.is_empty() {
        return;
    }
    // Sort by coord so nearby lines are adjacent.
    edges.sort_by(|a, b| crate::utils::safe_float_cmp(a.coord, b.coord));

    let mut i = 0;
    while i < edges.len() {
        let base_coord = edges[i].coord;
        let mut j = i + 1;
        while j < edges.len() && (edges[j].coord - base_coord).abs() <= SNAP_TOL {
            edges[j].coord = base_coord;
            j += 1;
        }
        i = j;
    }
}

/// Phase 2: Sort by (coord, start) and merge overlapping or adjacent collinear
/// segments into single edges.
fn join_collinear_edges(edges: &mut Vec<Edge>) {
    if edges.is_empty() {
        return;
    }
    // Sort by coord then start so a single sweep handles chains of touching
    // segments regardless of the order they were originally collected.
    edges.sort_by(|a, b| {
        crate::utils::safe_float_cmp(a.coord, b.coord)
            .then_with(|| crate::utils::safe_float_cmp(a.start, b.start))
    });

    let mut merged: Vec<Edge> = Vec::new();
    for &edge in edges.iter() {
        // Use SNAP_TOL for the coord comparison (not f32::EPSILON) so that
        // edges whose coords were snapped from slightly different originals
        // still join correctly.
        let should_merge = merged.last().is_some_and(|prev: &Edge| {
            (prev.coord - edge.coord).abs() <= SNAP_TOL && edge.start <= prev.end + JOIN_TOL
        });
        if should_merge {
            let prev = merged.last_mut().unwrap();
            prev.end = prev.end.max(edge.end);
        } else {
            merged.push(edge);
        }
    }

    *edges = merged;
}

/// Phase 3: Group short segments (below `MIN_EDGE_LEN`) by coordinate.  When a
/// group has >= `DOTTED_MIN_SEGMENTS` members spanning >= `DOTTED_MIN_SPAN`
/// points, replace them with a single long edge. Short segments that do not
/// qualify are discarded.
fn reconstitute_dotted_lines(edges: &mut Vec<Edge>) {
    let mut dotted_groups: HashMap<i32, Vec<Edge>> = HashMap::new();
    let mut long_edges: Vec<Edge> = Vec::new();

    for &edge in edges.iter() {
        if (edge.end - edge.start) >= MIN_EDGE_LEN {
            long_edges.push(edge);
        } else {
            let key = (edge.coord * DOTTED_COORD_SNAP).round() as i32;
            dotted_groups.entry(key).or_default().push(edge);
        }
    }

    // Iterate in sorted key order: `dotted_groups` is a HashMap (per-process-
    // randomized), and the reconstituted edges are appended to `long_edges`
    // (which becomes `*edges`), so HashMap order would leak into edge order and,
    // downstream, table-cell/region order. Sorting the snapped-coordinate keys
    // makes it deterministic.
    let mut dotted_keys: Vec<i32> = dotted_groups.keys().copied().collect();
    dotted_keys.sort_unstable();
    for key in dotted_keys {
        let segments = &dotted_groups[&key];
        if segments.len() >= DOTTED_MIN_SEGMENTS {
            let min_start = segments
                .iter()
                .map(|e| e.start)
                .min_by(|a, b| crate::utils::safe_float_cmp(*a, *b))
                .unwrap();
            let max_end = segments
                .iter()
                .map(|e| e.end)
                .max_by(|a, b| crate::utils::safe_float_cmp(*a, *b))
                .unwrap();
            let total_span = max_end - min_start;
            if total_span >= DOTTED_MIN_SPAN {
                // Use the coordinate of the first segment (they are all snapped
                // to the same value within SNAP_TOL anyway).
                long_edges.push(Edge {
                    coord: segments[0].coord,
                    start: min_start,
                    end: max_end,
                });
            }
        }
    }

    // No additional short-edge discard needed: long_edges already excludes
    // short segments that were not reconstituted.
    *edges = long_edges;
}

/// `h_edges` and `v_edges` without the rules no rule of the other kind
/// reaches: a column rule stands within the extent of the row rules level
/// with the column rules, taken together, give or take a tenth of it; a row
/// rule has a column rule within its own extent, give or take a tenth of its
/// length.
///
/// Where row and column rules do not cross, the grid is projected from every
/// column rule's x across every row rule's y. A figure beside a small table
/// draws strokes nearly upright two hundred points past the table's row
/// rules, and projected across them they made the figure's labels cells of
/// the table. A column rule set under a header's rules, as a form draws its
/// columns apart from the rules above, stands within their extent and stays;
/// so does an outer column rule beside a row rule that underlines only the
/// middle columns, as long as another row rule reaches it.
fn filter_edges_by_reach(h_edges: &mut Vec<Edge>, v_edges: &mut Vec<Edge>) {
    let finite = |e: &&Edge| e.coord.is_finite() && e.start.is_finite() && e.end.is_finite();
    // The row rules of the table's own height: those level with some column
    // rule and reaching across it. A running head's rule or a footer's runs
    // across the page; taken into the extent it would reach every column
    // rule on the page. Where no row rule is level with a column rule (rules
    // above a table's header, its columns drawn below), the row rules within
    // one table height of the column rules are the table's, and failing
    // those, every row rule.
    // The candidate grid's column rules. A row rule many times as wide as
    // the page's row rules (a running head's rule across the page) crosses
    // every stroke on the page and says nothing of which are the table's,
    // so the grid's own column rules are those within the reach, across the
    // page, of a row rule at most half again as wide as the median row rule.
    // Among them a stroke many times as long as they run (a rule down the
    // gutter between two columns of text, the page's height) is no column
    // of a small table: taken in, it made the table's height the page's and
    // the running head's rule level with it. A rule counts while it is at
    // most twice the lower median length of the grid's own rules.
    let width = |h: &Edge| (h.end - h.start).abs();
    let mut widths: Vec<f32> = h_edges.iter().filter(finite).map(width).collect();
    widths.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let median_width = widths.get(widths.len() / 2).copied().unwrap_or(0.0);
    // The reaches of the typical row rules, merged and in order across the
    // page, each column rule looked up in them: a plot of thousands of
    // strokes is asked once per stroke, not once per stroke and rule.
    let mut reaches: Vec<(f32, f32)> = h_edges
        .iter()
        .filter(finite)
        .filter(|h| width(h) <= 1.5 * median_width)
        .map(|h| {
            let tol = 0.1 * width(h);
            (h.start.min(h.end) - tol, h.start.max(h.end) + tol)
        })
        .collect();
    reaches.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    let mut merged: Vec<(f32, f32)> = Vec::with_capacity(reaches.len());
    for (a, b) in reaches {
        crate::work::add(crate::work::Work::RuleEdges, 1);
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let in_a_reach = |x: f32| {
        crate::work::add(crate::work::Work::RuleEdges, 1);
        let k = merged.partition_point(|r| r.0 <= x);
        k > 0 && x <= merged[k - 1].1
    };
    let own_rules: Vec<&Edge> = v_edges
        .iter()
        .filter(finite)
        .filter(|v| in_a_reach(v.coord))
        .collect();
    let length = |v: &Edge| (v.end - v.start).abs();
    let mut lengths: Vec<f32> = own_rules.iter().map(|v| length(v)).collect();
    lengths.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    let typical = lengths
        .get(lengths.len().saturating_sub(1) / 2)
        .copied()
        .unwrap_or(0.0);
    let columns: Vec<&Edge> = own_rules
        .into_iter()
        .filter(|v| length(v) <= 2.0 * typical)
        .collect();
    let v_lo = columns
        .iter()
        .map(|v| v.start.min(v.end))
        .fold(f32::INFINITY, f32::min);
    let v_hi = columns
        .iter()
        .map(|v| v.start.max(v.end))
        .fold(f32::NEG_INFINITY, f32::max);
    // The row rules level with a column rule and reaching across it, by one
    // sweep up the page: the column rules whose height (with the snap) holds
    // the sweep's height stand in an ordered set by their place across the
    // page, and a row rule asks that set for one within its reach. A plot's
    // gridlines across the page over many short strokes cost a step per
    // rule and stroke, not a step per pair.
    let key = ordered_key;
    let mut opens: Vec<(f32, u32)> = columns
        .iter()
        .map(|v| (v.start.min(v.end) - SNAP_TOL, key(v.coord)))
        .collect();
    let mut closes: Vec<(f32, u32)> = columns
        .iter()
        .map(|v| (v.start.max(v.end) + SNAP_TOL, key(v.coord)))
        .collect();
    opens.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    closes.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    let mut rows_up: Vec<&Edge> = h_edges.iter().filter(finite).collect();
    rows_up.sort_by(|a, b| crate::utils::safe_float_cmp(a.coord, b.coord));
    let mut standing: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    let (mut o, mut c) = (0, 0);
    let mut own: Vec<&Edge> = Vec::new();
    for h in rows_up {
        while o < opens.len() && opens[o].0 <= h.coord {
            crate::work::add(crate::work::Work::RuleEdges, 1);
            *standing.entry(opens[o].1).or_insert(0) += 1;
            o += 1;
        }
        while c < closes.len() && closes[c].0 < h.coord {
            crate::work::add(crate::work::Work::RuleEdges, 1);
            if let std::collections::btree_map::Entry::Occupied(mut e) = standing.entry(closes[c].1)
            {
                *e.get_mut() -= 1;
                if *e.get() == 0 {
                    e.remove();
                }
            }
            c += 1;
        }
        crate::work::add(crate::work::Work::RuleEdges, 1);
        let tol = 0.1 * (h.end - h.start).abs();
        let (lo, hi) = (h.start.min(h.end) - tol, h.start.max(h.end) + tol);
        if lo <= hi && standing.range(key(lo)..=key(hi)).next().is_some() {
            own.push(h);
        }
    }
    let near: Vec<&Edge> = if own.is_empty() {
        let height = v_hi - v_lo;
        h_edges
            .iter()
            .filter(finite)
            .filter(|h| h.coord >= v_lo - height && h.coord <= v_hi + height)
            .collect()
    } else {
        Vec::new()
    };
    let rows: Vec<&Edge> = if !own.is_empty() {
        own
    } else if !near.is_empty() {
        near
    } else {
        h_edges.iter().filter(finite).collect()
    };
    let (lo, hi) = rows
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), h| {
            (lo.min(h.start.min(h.end)), hi.max(h.start.max(h.end)))
        });
    let tol = 0.1 * (hi - lo);
    v_edges.retain(|v| v.coord >= lo - tol && v.coord <= hi + tol);
    let mut xs: Vec<f32> = v_edges.iter().map(|v| v.coord).collect();
    xs.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    h_edges.retain(|h| {
        crate::work::add(crate::work::Work::RuleEdges, 1);
        let tol = 0.1 * (h.end - h.start).abs();
        let (a, b) = (h.start.min(h.end) - tol, h.start.max(h.end) + tol);
        let k = xs.partition_point(|&x| x < a);
        k < xs.len() && xs[k] <= b
    });
}

/// Find all intersection points where an H edge and a V edge actually cross.
pub(super) fn find_intersections(h_edges: &[Edge], v_edges: &[Edge]) -> Vec<Intersection> {
    let mut pts: Vec<Intersection> = Vec::new();
    // The vertical edges by x, so each horizontal edge visits only those
    // standing within its own extent: the sweep is not quadratic in the
    // page's rules, and a grid of many separate strokes is read whole.
    let finite = |e: &&Edge| e.coord.is_finite() && e.start.is_finite() && e.end.is_finite();
    let mut by_x: Vec<&Edge> = v_edges.iter().filter(finite).collect();
    by_x.sort_by(|a, b| crate::utils::safe_float_cmp(a.coord, b.coord));
    for h in h_edges.iter().filter(finite) {
        let first = by_x.partition_point(|v| v.coord < h.start - SNAP_TOL);
        for v in by_x[first..]
            .iter()
            .take_while(|v| v.coord <= h.end + SNAP_TOL)
        {
            // H edge spans x=[h.start, h.end] at y=h.coord
            // V edge spans y=[v.start, v.end] at x=v.coord
            if h.coord >= v.start - SNAP_TOL && h.coord <= v.end + SNAP_TOL {
                pts.push(Intersection {
                    x: v.coord,
                    y: h.coord,
                });
            }
        }
    }
    // Deduplicate (snap-level)
    pts.sort_by(|a, b| {
        crate::utils::safe_float_cmp(a.x, b.x).then_with(|| crate::utils::safe_float_cmp(a.y, b.y))
    });
    pts.dedup_by(|a, b| (a.x - b.x).abs() <= SNAP_TOL && (a.y - b.y).abs() <= SNAP_TOL);
    pts
}

/// Build cells from intersection points.
/// A cell exists when all four corners (x1,y1), (x2,y1), (x1,y2), (x2,y2) are present
/// and there is no intermediate intersection between them on either axis.
#[cfg(test)]
pub(super) fn build_cells_from_intersections(pts: &[Intersection]) -> Vec<IntersectionCell> {
    build_cells_from_ruled_intersections(pts, None)
}

/// [`build_cells_from_intersections`], and with the page's rules a cell
/// the nearest corner does not close: where a divider below or above ends
/// at a row rule, its end is a corner with no partner across the row, and
/// the cell runs on along the row's rules to the first corner that closes
/// it with a drawn side — a title row across a section whose dividers start
/// under it, as a reader of ruled tables walks the rules (lattice table
/// readers find their cells the same way).
pub(super) fn build_cells_from_ruled_intersections(
    pts: &[Intersection],
    rules: Option<(&[Edge], &[Edge])>,
) -> Vec<IntersectionCell> {
    use std::collections::BTreeSet;

    // Collect unique sorted X and Y coordinates.
    let mut xs: Vec<f32> = pts.iter().map(|p| p.x).collect();
    let mut ys: Vec<f32> = pts.iter().map(|p| p.y).collect();
    xs.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    xs.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);
    ys.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    ys.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);

    // Build a fast lookup: quantize to (xi, yi) indices.
    // The first coordinate within snap of a value, by binary search on the
    // sorted axis — the same one a scan from the start finds.
    let nearest = |axis: &[f32], v: f32| -> Option<usize> {
        let i = axis.partition_point(|&c| c < v - SNAP_TOL);
        (i < axis.len() && (axis[i] - v).abs() <= SNAP_TOL).then_some(i)
    };
    let x_idx = |xv: f32| nearest(&xs, xv);
    let y_idx = |yv: f32| nearest(&ys, yv);

    let nx = xs.len();
    let ny = ys.len();
    // present[yi * nx + xi] = true if intersection exists
    let mut present: BTreeSet<usize> = BTreeSet::new();
    for p in pts {
        if let (Some(xi), Some(yi)) = (x_idx(p.x), y_idx(p.y)) {
            present.insert(yi * nx + xi);
        }
    }
    // A point alone on its row or its column is no cell's corner — a cell
    // has two corners on each of its edges. Left in, it stops the search for
    // the next corner below or to the right: a short stroke that meets one
    // rule, such as a bar over a signal name, kept its cell from closing.
    // Dropping one can leave another alone, so the counts are kept and
    // every point they reach re-checked.
    let mut on_row = vec![0usize; ny];
    let mut on_col = vec![0usize; nx];
    for &k in &present {
        on_row[k / nx] += 1;
        on_col[k % nx] += 1;
    }
    let mut pending: Vec<usize> = present.iter().copied().collect();
    while let Some(k) = pending.pop() {
        let (yi, xi) = (k / nx, k % nx);
        if !present.contains(&k) || (on_row[yi] >= 2 && on_col[xi] >= 2) {
            continue;
        }
        present.remove(&k);
        on_row[yi] -= 1;
        on_col[xi] -= 1;
        pending.extend((0..nx).map(|o| yi * nx + o).filter(|o| present.contains(o)));
        pending.extend((0..ny).map(|o| o * nx + xi).filter(|o| present.contains(o)));
    }

    let has = |xi: usize, yi: usize| -> bool { present.contains(&(yi * nx + xi)) };

    let mut cells = Vec::new();
    let sorted_rules = rules.map(|(h, v)| (sorted_by_coord(h), sorted_by_coord(v)));
    for yi in 0..ny {
        // How far along this row a cell the rules close already reaches: a
        // corner inside it starts no cell of its own.
        let mut reached = f32::NEG_INFINITY;
        for xi in 0..nx {
            if !has(xi, yi) {
                continue;
            }
            // Find next X with an intersection on the same Y row.
            let next_xi = ((xi + 1)..nx).find(|&nxi| has(nxi, yi));
            // Find next Y with an intersection on the same X column.
            let next_yi = ((yi + 1)..ny).find(|&nyi| has(xi, nyi));

            if let (Some(nxi), Some(nyi)) = (next_xi, next_yi) {
                // Check diagonal corner exists.
                if has(nxi, nyi) {
                    cells.push(IntersectionCell {
                        x1: xs[xi],
                        y1: ys[yi],
                        x2: xs[nxi],
                        y2: ys[nyi],
                    });
                } else if let Some((h_edges, v_edges)) = sorted_rules
                    .as_ref()
                    .filter(|_| xs[xi] >= reached - SNAP_TOL)
                {
                    let along = |y: f32, a: f32, b: f32| {
                        edges_at(h_edges, y)
                            .iter()
                            .any(|e| e.start <= a + SNAP_TOL && e.end >= b - SNAP_TOL)
                    };
                    let down = |x: f32, a: f32, b: f32| {
                        edges_at(v_edges, x)
                            .iter()
                            .any(|e| e.start <= a + SNAP_TOL && e.end >= b - SNAP_TOL)
                    };
                    let (bottom, top) = (ys[yi], ys[nyi]);
                    let found_right = cells.len();
                    for far in (nxi + 1..nx).filter(|&f| has(f, yi)) {
                        if !(along(bottom, xs[xi], xs[far]) && along(top, xs[xi], xs[far])) {
                            break;
                        }
                        if has(far, nyi) && down(xs[far], bottom, top) {
                            cells.push(IntersectionCell {
                                x1: xs[xi],
                                y1: bottom,
                                x2: xs[far],
                                y2: top,
                            });
                            reached = xs[far];
                            break;
                        }
                    }
                    // Or up the column: a cell spanning rows, whose inner
                    // row rule stops at its side, closes at the first corner
                    // above the rules reach.
                    if cells.len() == found_right {
                        let (left, right) = (xs[xi], xs[nxi]);
                        let mut checked = nyi;
                        for far in (nyi + 1..ny).filter(|&f| has(xi, f)) {
                            let up = ys[far];
                            if !(down(left, bottom, up) && down(right, bottom, up)) {
                                break;
                            }
                            // The row lines it leaves out are drawn by the
                            // cells beside it, ending at its sides, and none
                            // runs into it — as the merge of unruled rows
                            // reads a cell spanning rows.
                            // Each row line once: those past the last
                            // corner tried were checked on the way here.
                            let spans_rows = ys[checked..far].iter().all(|&y| {
                                let at = edges_at(h_edges, y);
                                at.iter().any(|e| {
                                    ((e.end - left).abs() <= SNAP_TOL && e.start < left - SNAP_TOL)
                                        || ((e.start - right).abs() <= SNAP_TOL
                                            && e.end > right + SNAP_TOL)
                                }) && !at
                                    .iter()
                                    .any(|e| e.end > left + SNAP_TOL && e.start < right - SNAP_TOL)
                            });
                            if !spans_rows {
                                break;
                            }
                            checked = far;
                            if has(nxi, far) && along(up, left, right) {
                                cells.push(IntersectionCell {
                                    x1: left,
                                    y1: bottom,
                                    x2: right,
                                    y2: up,
                                });
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    cells
}

/// The centre of a run as the page draws it.
///
/// A run's box is laid out along its own baseline from its origin: for a run
/// turned a quarter turn (a column header set upright), `width` is its
/// advance up the page and `height` its size across, so the box's own centre
/// lies off to the side of the glyphs, in the next column. §9.4.4: the text
/// matrix sets the writing direction; the run occupies its advance along it.
/// [`TextSpan::page_bbox`] is the box the glyphs fill, in the frame the page
/// is read in.
pub(super) fn drawn_center(span: &TextSpan) -> (f32, f32) {
    let c = span.page_bbox().center();
    (c.x, c.y)
}

/// The x of a grid's open side, if it has one: where every row rule of the
/// grid runs on past its outer divider (`left`: the first, else the last) to
/// one x, further than the snap tolerance beyond it, and text stands between
/// that x and the divider in two rows or more.
///
/// A ruled form often draws no frame at its sides: the row rules end where the
/// boxes end, and no vertical closes the outer column. Its cells are no less
/// bounded — by the rules above and below and the divider — and the rules'
/// common end is the table's edge, as lattice table readers take a table's
/// outer edge from the extreme of its rules. Without it, the outer column's
/// text was no cell's and its labels were read into the next box.
pub(super) fn open_side_edge(
    xs: &[f32],
    ys: &[f32],
    h_edges: &[Edge],
    v_edges: &[Edge],
    spans: &[TextSpan],
    left: bool,
) -> Option<(f32, Vec<f32>)> {
    let inner = if left { *xs.first()? } else { *xs.last()? };
    // The row lines whose rules run on past the outer divider; a rule
    // between the sub-rows of cells that span them stops short of it, or
    // stops at it: a booktabs table's partial rule under a group of rows
    // starts at the divider beside the group's label, and the label's cell
    // spans the group.
    let mut ends: Vec<f32> = Vec::with_capacity(ys.len());
    let mut reaching: Vec<f32> = Vec::with_capacity(ys.len());
    let mut stopped: Vec<f32> = Vec::new();
    for &y in ys {
        let end = h_edges
            .iter()
            .filter(|e| {
                (e.coord - y).abs() <= SNAP_TOL
                    && e.start <= inner + SNAP_TOL
                    && e.end >= inner - SNAP_TOL
            })
            .map(|e| if left { e.start } else { e.end })
            .reduce(|a, b| if left { a.min(b) } else { a.max(b) });
        match end {
            Some(end) if (end - inner).abs() > SNAP_TOL => {
                ends.push(end);
                reaching.push(y);
            },
            Some(_) => stopped.push(y),
            None => {},
        }
    }
    if reaching.len() < 2 || (reaching.first() != ys.first() || reaching.last() != ys.last()) {
        return None;
    }
    let ys = &reaching[..];
    let lo = ends.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = ends.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if (hi - lo).is_nan() || hi - lo > SNAP_TOL {
        return None;
    }
    let edge = if left { lo } else { hi };
    let (x1, x2) = if left { (edge, inner) } else { (inner, edge) };
    if (x2 - x1).is_nan() || x2 - x1 <= SNAP_TOL {
        return None;
    }
    // The band is one column: no rule divides it anywhere down the grid. A
    // form whose rows each draw dividers of their own has them inside the
    // band, and a row of tick boxes draws its boxes there; neither is one
    // column of the grid.
    let (y_lo, y_hi) = (*ys.first()?, *ys.last()?);
    if v_edges.iter().any(|v| {
        v.coord > x1 + SNAP_TOL
            && v.coord < x2 - SNAP_TOL
            && v.end.min(y_hi) - v.start.max(y_lo) > SNAP_TOL
    }) {
        return None;
    }
    // Nor across it at a line that is no row line of the grid: a band with
    // boxes of its own (entry boxes beside a label) is no column of one cell
    // per row.
    let row_line = |y: f32| ys.iter().any(|r| (r - y).abs() <= SNAP_TOL);
    if h_edges.iter().any(|h| {
        h.coord > y_lo + SNAP_TOL
            && h.coord < y_hi - SNAP_TOL
            && !row_line(h.coord)
            && h.end.min(x2) - h.start.max(x1) >= 0.5 * (x2 - x1)
    }) {
        return None;
    }
    // Text in two rows of the band or more: a column of entries, not a
    // stray label beside the grid.
    let rows_with_text = ys
        .windows(2)
        .filter(|w| {
            spans.iter().any(|s| {
                let (cx, cy) = drawn_center(s);
                !crate::utils::is_blank(&s.text) && cx > x1 && cx < x2 && cy > w[0] && cy < w[1]
            })
        })
        .count();
    if rows_with_text < 2 {
        return None;
    }
    // A row line whose rule stops at the divider still parts the band's
    // rows where the band's text stands on both sides of it between the row
    // lines around it, each side's level with a cell of the grid in the same
    // sub-row: the figures of two rows, set open beside a partial rule under
    // the label columns, are two rows' cells, not one. A line with the
    // band's text on one side alone — a group's label beside the sub-rows a
    // partial rule parts — leaves that text's cell spanning them, and so
    // does a cell of the band wrapped across the line, whose lines below
    // the first stand level with no row of the grid.
    let inside = |s: &TextSpan| {
        let (cx, _) = drawn_center(s);
        cx > x1 && cx < x2
    };
    let text_in = |lo: f32, hi: f32| {
        let within = |s: &&TextSpan| {
            let (_, cy) = drawn_center(s);
            !crate::utils::is_blank(&s.text) && cy > lo && cy < hi
        };
        spans.iter().filter(within).filter(|s| inside(s)).any(|b| {
            let (_, by) = drawn_center(b);
            spans.iter().filter(within).filter(|s| !inside(s)).any(|g| {
                let (gx, gy) = drawn_center(g);
                let in_grid = if left { gx > inner } else { gx < inner };
                in_grid && (gy - by).abs() <= 0.5 * run_em(b).max(run_em(g))
            })
        })
    };
    let mut row_lines = ys.to_vec();
    for &y in &stopped {
        let below = ys
            .iter()
            .copied()
            .filter(|&r| r < y)
            .fold(f32::NEG_INFINITY, f32::max);
        let above = ys
            .iter()
            .copied()
            .filter(|&r| r > y)
            .fold(f32::INFINITY, f32::min);
        if below.is_finite() && above.is_finite() && text_in(below, y) && text_in(y, above) {
            row_lines.push(y);
        }
    }
    row_lines.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    Some((edge, row_lines))
}

/// The y of a grid's open end, if it has one: where every column rule of the
/// grid (`bottom`: under its lowest row rule, else over its highest) runs on
/// to one y, further than the snap tolerance beyond it, with no rule across
/// the band between, and text stands in the band.
///
/// A table often draws no rule under its last row: the column rules stop
/// where the row ends, and the row is no less bounded — by the rule above,
/// the column rules and their common end. Its cells' text was no cell's, and
/// was read across the columns as lines of the page. Lattice table readers
/// take a table's outer edge from the extreme of its rules in the same way
/// ([`open_side_edge`] is the same reading of an open side).
pub(super) fn open_end_edge(
    xs: &[f32],
    ys: &[f32],
    h_edges: &[Edge],
    v_edges: &[Edge],
    spans: &[TextSpan],
    bottom: bool,
) -> Option<f32> {
    let inner = if bottom { *ys.first()? } else { *ys.last()? };
    let (grid_lo, grid_hi) = (*ys.first()?, *ys.last()?);
    let mut ends: Vec<f32> = Vec::with_capacity(xs.len());
    for &x in xs {
        // A column boundary no rule draws anywhere down the grid — the edge
        // of an open side, a gutter between columns of text the rules leave
        // open — has no rule to run on: the column rules that are drawn
        // close the band.
        let drawn = v_edges.iter().any(|e| {
            (e.coord - x).abs() <= SNAP_TOL && e.end.min(grid_hi) - e.start.max(grid_lo) > SNAP_TOL
        });
        if !drawn {
            continue;
        }
        let end = v_edges
            .iter()
            .filter(|e| {
                (e.coord - x).abs() <= SNAP_TOL
                    && e.start <= inner + SNAP_TOL
                    && e.end >= inner - SNAP_TOL
            })
            .map(|e| if bottom { e.start } else { e.end })
            .reduce(|a, b| if bottom { a.min(b) } else { a.max(b) })?;
        ends.push(end);
    }
    if ends.len() < 2 {
        return None;
    }
    let lo = ends.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = ends.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if (hi - lo).is_nan() || hi - lo > SNAP_TOL {
        return None;
    }
    let edge = if bottom { lo } else { hi };
    let (y1, y2) = if bottom { (edge, inner) } else { (inner, edge) };
    if (y2 - y1).is_nan() || y2 - y1 <= SNAP_TOL {
        return None;
    }
    let (x_lo, x_hi) = (*xs.first()?, *xs.last()?);
    // No rule across the band: a rule there would have made a row line.
    if h_edges.iter().any(|h| {
        h.coord > y1 + SNAP_TOL
            && h.coord < y2 - SNAP_TOL
            && h.end.min(x_hi) - h.start.max(x_lo) > SNAP_TOL
    }) {
        return None;
    }
    // Text in the band, and none of it running on over the grid's outer
    // rules or set on beside them within two em: a line that goes on past
    // them (a header over more columns than the rules draw, a caption) is no
    // row the column rules close.
    let mut holds_text = false;
    for s in spans.iter().filter(|s| !crate::utils::is_blank(&s.text)) {
        let (cx, cy) = drawn_center(s);
        if cy <= y1 || cy >= y2 {
            continue;
        }
        let (l, r) = (s.bbox.x, s.bbox.x + s.bbox.width.abs());
        let reach = 2.0 * run_em(s);
        if r <= x_lo - reach || l >= x_hi + reach {
            continue;
        }
        if l < x_lo - SNAP_TOL || r > x_hi + SNAP_TOL {
            return None;
        }
        holds_text |= cx > x_lo && cx < x_hi;
    }
    // The column rules run through the band: a cell's words stand between
    // two of them, and a piece of words a word space apart that one strikes
    // through (a caption under the pictures of a grid) is no cell's.
    let band: Vec<TextSpan> = spans
        .iter()
        .filter(|s| {
            let (cx, cy) = drawn_center(s);
            !crate::utils::is_blank(&s.text) && cy > y1 && cy < y2 && cx > x_lo && cx < x_hi
        })
        .cloned()
        .collect();
    // Nor does a cell of the band hold words set a gutter apart on one line
    // (an em and a half or more): those are columns the rules do not draw,
    // the band no row of this grid.
    for (runs, em) in lines_of_runs(&band) {
        let pieces = pieces_of_line(&band, &runs, em);
        for &(l, r) in &pieces {
            if xs.iter().any(|&x| l < x - SNAP_TOL && r > x + SNAP_TOL) {
                return None;
            }
        }
        for w in xs.windows(2) {
            let inside: Vec<&(f32, f32)> = pieces
                .iter()
                .filter(|p| p.0 >= w[0] && p.1 <= w[1])
                .collect();
            if inside.windows(2).any(|p| p[1].0 - p[0].1 >= 1.5 * em) {
                return None;
            }
        }
    }
    // The band's text is one row's: its lines follow each other at their
    // leading. Lines set far apart in it (labels under the pictures of a
    // grid the column rules run through) are not one row of cells.
    let mut lines: Vec<(f32, f32)> = spans
        .iter()
        .filter(|s| !crate::utils::is_blank(&s.text))
        .map(|s| (drawn_center(s), run_em(s)))
        .filter(|&((cx, cy), _)| cx > x_lo && cx < x_hi && cy > y1 && cy < y2)
        .map(|((_, cy), em)| (cy, em))
        .collect();
    lines.sort_by(|a, b| a.0.total_cmp(&b.0));
    if lines
        .windows(2)
        .any(|w| w[1].0 - w[0].0 > 3.0 * w[0].1.max(w[1].1))
    {
        return None;
    }
    holds_text.then_some(edge)
}

/// The gutters of an open side's band between `x1` and `x2`, over the rows
/// from `y_lo` to `y_hi`: the x of each strip an em wide or more that no
/// line of several cells crosses, with text on both sides of it on three
/// lines or more.
///
/// The rules of a booktabs table divide its label columns and leave the
/// columns of figures beside them open, set apart by white space alone, as
/// the columns of an unruled table are. [`open_side_edge`] reads the band
/// the row rules run on into as one column; where its text stands in
/// columns, a gutter that holds down its lines is a column boundary the
/// rules do not draw, as it is for a table read from text alone.
///
/// A heading over the columns of figures — a line above every line of the
/// band's body whose pieces each stand over two columns or more, reaching
/// the body's text on both sides of the gutters they cross — names the
/// columns and leaves their gutters, whether it is one piece over all of
/// them or a group heading over each pair. Below the headings, a line of
/// one piece tells nothing of where the columns part: a cell's wrapped
/// line, a row with one cell filled. It may cross the gutters only as a
/// spanning row does, over two or more of them; one crossing a single
/// gutter runs a cell's text across it, and the gutter is none. A line
/// empty on one side of a gutter is a row with an empty cell there.
pub(super) fn band_gutters(x1: f32, x2: f32, y_lo: f32, y_hi: f32, spans: &[TextSpan]) -> Vec<f32> {
    const MIN_LINES: usize = 3;
    let band: Vec<TextSpan> = spans
        .iter()
        .filter(|s| {
            let (cx, cy) = drawn_center(s);
            !crate::utils::is_blank(&s.text) && cx > x1 && cx < x2 && cy > y_lo && cy < y_hi
        })
        .cloned()
        .collect();
    // Top first.
    let lines: Vec<(Vec<(f32, f32)>, f32)> = lines_of_runs(&band)
        .into_iter()
        .map(|(runs, em)| (pieces_of_line(&band, &runs, em), em))
        .collect();
    if lines.len() < MIN_LINES {
        return Vec::new();
    }
    let em = lines.iter().map(|l| l.1).fold(0.0f32, f32::max);
    let enters = |p: &(f32, f32), s: &(f32, f32)| p.0 < s.1 && p.1 > s.0;
    // The strips an em wide or more that no piece of a line of several
    // cells among `body` covers, with text on both sides on three of them.
    let strips_of = |body: &[(Vec<(f32, f32)>, f32)]| -> Vec<(f32, f32)> {
        let celled: Vec<&Vec<(f32, f32)>> =
            body.iter().map(|l| &l.0).filter(|l| l.len() >= 2).collect();
        let mut pieces: Vec<(f32, f32)> = celled.iter().flat_map(|l| l.iter().copied()).collect();
        pieces.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut free: Vec<(f32, f32)> = Vec::new();
        let mut reach = f32::NEG_INFINITY;
        for (l, r) in pieces {
            if reach.is_finite() && l > reach {
                free.push((reach, l));
            }
            reach = reach.max(r);
        }
        free.into_iter()
            .filter(|&(a, b)| b - a >= em)
            .filter(|&(a, b)| {
                celled
                    .iter()
                    .filter(|line| line.iter().any(|p| p.1 <= a) && line.iter().any(|p| p.0 >= b))
                    .count()
                    >= MIN_LINES
            })
            .collect()
    };
    // The headings: the top lines, each crossing a gutter of the lines below
    // it, every piece that crosses one standing over the body's text on both
    // sides of every gutter it crosses.
    let mut top = 0;
    while lines.len() - top > MIN_LINES {
        let body = &lines[top + 1..];
        let strips = strips_of(body);
        let over = |from: f32, to: f32| {
            body.iter()
                .flat_map(|l| l.0.iter())
                .any(|q| q.0 < to && q.1 > from)
        };
        let crossed: Vec<(&(f32, f32), &(f32, f32))> = lines[top]
            .0
            .iter()
            .flat_map(|p| {
                strips
                    .iter()
                    .filter(move |s| enters(p, s))
                    .map(move |s| (p, s))
            })
            .collect();
        let heading = !crossed.is_empty()
            && crossed
                .iter()
                .all(|(p, s)| p.0 < s.0 && p.1 > s.1 && over(p.0, s.0) && over(s.1, p.1));
        if !heading {
            break;
        }
        top += 1;
    }
    let body = &lines[top..];
    let strips = strips_of(body);
    let single: Vec<&(f32, f32)> = body
        .iter()
        .filter(|l| l.0.len() < 2)
        .flat_map(|l| l.0.iter())
        .collect();
    strips
        .iter()
        .filter(|s| {
            single
                .iter()
                .all(|p| !enters(p, s) || strips.iter().filter(|t| enters(p, t)).count() >= 2)
        })
        .map(|&(a, b)| 0.5 * (a + b))
        .collect()
}

/// Edges by their coordinate, for finding the edges that lie on a line
/// without reading every edge of the page: the tests that ask whether a cell
/// side is ruled read every rule for every cell, O(cells × rules) on a long
/// ruled table.
///
/// [`Self::near`] gives a superset of the edges whose coordinate is within
/// [`SNAP_TOL`] of a line, in their original order, so a sum over them adds
/// in the order a pass over all the edges does; each caller applies its own
/// exact test. An edge whose coordinate is not finite lies within the
/// tolerance of no line and is left out.
pub(super) struct EdgesByCoord {
    by_coord: Vec<(f32, usize)>,
}

impl EdgesByCoord {
    pub(super) fn new(edges: &[Edge]) -> Self {
        let mut by_coord: Vec<(f32, usize)> = edges
            .iter()
            .enumerate()
            .filter(|(_, e)| e.coord.is_finite())
            .map(|(i, e)| (e.coord, i))
            .collect();
        by_coord.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        Self { by_coord }
    }

    /// The indices of the edges that can lie within [`SNAP_TOL`] of `at`,
    /// ascending.
    pub(super) fn near(&self, at: f32) -> Vec<usize> {
        if !at.is_finite() {
            return Vec::new();
        }
        let reach = 2.0 * SNAP_TOL + 1e-5 * at.abs();
        let (lo, hi) = (at - reach, at + reach);
        let a = self.by_coord.partition_point(|&(c, _)| c < lo);
        let b = self.by_coord.partition_point(|&(c, _)| c <= hi).max(a);
        let mut found: Vec<usize> = self.by_coord[a..b].iter().map(|&(_, i)| i).collect();
        crate::work::add(crate::work::Work::RuleEdges, found.len() + 1);
        found.sort_unstable();
        found
    }

    /// The indices of the edges whose coordinate `c` has `lo < c < hi`, in
    /// no particular order (for a test of whether any edge qualifies). An
    /// edge whose coordinate is not finite satisfies no such bound with a
    /// finite end, and none with `+inf` either, and is not listed.
    pub(super) fn strictly_between(&self, lo: f32, hi: f32) -> impl Iterator<Item = usize> + '_ {
        let a = self.by_coord.partition_point(|&(c, _)| c <= lo);
        let found = self.by_coord[a..].iter().take_while(move |&&(c, _)| c < hi);
        crate::work::add(crate::work::Work::RuleEdges, 1);
        found.map(|&(_, i)| {
            crate::work::add(crate::work::Work::RuleEdges, 1);
            i
        })
    }
}

/// The first index in `0..limit` of `values` within [`SNAP_TOL`] of `at`, as
/// a search from the start finds it. `ascending` says `values` are finite and
/// in ascending order, where the search starts at the window and stops past
/// it.
fn first_within_tol(values: &[f32], limit: usize, at: f32, ascending: bool) -> Option<usize> {
    let limit = limit.min(values.len());
    if !ascending || !at.is_finite() {
        return (0..limit).find(|&i| (values[i] - at).abs() <= SNAP_TOL);
    }
    let reach = 2.0 * SNAP_TOL + 1e-5 * at.abs();
    let start = values[..limit].partition_point(|&v| v < at - reach);
    (start..limit)
        .take_while(|&i| values[i] <= at + reach)
        .find(|&i| (values[i] - at).abs() <= SNAP_TOL)
}

/// Whether `values` are finite and in ascending order.
fn finite_ascending(values: &[f32]) -> bool {
    values.iter().all(|v| v.is_finite()) && values.windows(2).all(|w| w[0] <= w[1])
}

/// The cells that are not the gap between two tables.
///
/// Two tables stacked in the same columns line their rules up, and the
/// band between them (a note set under the first, the second's heading)
/// closes into a row of corner points: the first table's last rule above
/// it, the second's first rule below. Such a band is far taller than the
/// grid's rows, has neither side drawn, and holds a note set in smaller
/// type than the tables' that runs out past it; taken for a row, it joined the
/// two tables and set the note's words in cells, printed again as text. A
/// cell of a real table that tall (wrapped text, a cell spanning rows) has
/// its sides drawn and is kept.
pub(super) fn without_open_gaps_between_tables(
    cells: Vec<IntersectionCell>,
    spanning: Vec<bool>,
    v_edges: &[Edge],
    spans: &[TextSpan],
) -> (Vec<IntersectionCell>, Vec<bool>) {
    if cells.len() < 3 {
        return (cells, spanning);
    }
    let mut heights: Vec<f32> = cells.iter().map(|c| c.y2 - c.y1).collect();
    heights.sort_by(f32::total_cmp);
    let median = heights[heights.len() / 2];
    let v_index = EdgesByCoord::new(v_edges);
    let side_drawn = |x: f32, c: &IntersectionCell| {
        let covered: f32 = v_index
            .near(x)
            .into_iter()
            .map(|i| &v_edges[i])
            .filter(|v| (v.coord - x).abs() <= SNAP_TOL)
            .map(|v| (v.end.min(c.y2) - v.start.max(c.y1)).max(0.0))
            .sum();
        covered >= 0.5 * (c.y2 - c.y1)
    };
    let inside = |s: &TextSpan, c: &IntersectionCell| {
        let (cx, cy) = (s.bbox.x + s.bbox.width / 2.0, s.bbox.y + s.bbox.height / 2.0);
        !crate::utils::is_blank(&s.text) && cx > c.x1 && cx < c.x2 && cy > c.y1 && cy < c.y2
    };
    // The size of the grid's own text, in its rows of ordinary height. It
    // is asked for only by a tall band with neither side drawn, and most
    // grids have none: worked out for every grid, it set each of the page's
    // runs against each of the grid's cells.
    let grid_size = std::cell::OnceCell::new();
    let grid_size = || {
        *grid_size.get_or_init(|| {
            #[cfg(test)]
            GRID_TEXT_SIZES.with(|n| n.set(n.get() + 1));
            let mut sizes: Vec<f32> = spans
                .iter()
                .filter(|s| {
                    cells
                        .iter()
                        .any(|c| c.y2 - c.y1 <= 2.5 * median && inside(s, c))
                })
                .map(|s| s.font_size)
                .collect();
            sizes.sort_by(f32::total_cmp);
            sizes.get(sizes.len() / 2).copied().unwrap_or(0.0)
        })
    };
    // A note set across the page between two tables: smaller type than the
    // tables', running out past the band on a side.
    let a_note = |c: &IntersectionCell| {
        let grid_size = grid_size();
        if grid_size.is_nan() || grid_size <= 0.0 {
            return false;
        }
        let text: Vec<&TextSpan> = spans
            .iter()
            .filter(|s| {
                let cy = s.bbox.y + s.bbox.height / 2.0;
                !crate::utils::is_blank(&s.text)
                    && cy > c.y1
                    && cy < c.y2
                    && s.bbox.x + s.bbox.width > c.x1
                    && s.bbox.x < c.x2
            })
            .collect();
        text.iter().any(|s| {
            s.font_size < 0.85 * grid_size
                && (s.bbox.x < c.x1 - SNAP_TOL || s.bbox.x + s.bbox.width > c.x2 + SNAP_TOL)
        })
    };
    let kept: Vec<bool> = cells
        .iter()
        .map(|c| {
            c.y2 - c.y1 <= 2.5 * median || side_drawn(c.x1, c) || side_drawn(c.x2, c) || !a_note(c)
        })
        .collect();
    cells
        .into_iter()
        .zip(spanning)
        .zip(kept)
        .filter_map(|(cell, kept)| kept.then_some(cell))
        .unzip()
}

/// The cells closed by rules across them, above and below.
///
/// Framed boxes standing side by side line their corners up, and the gap
/// between two of them closes into a cell of corner points; no rule runs
/// across it — a connector drawn across it from one box to the next is a
/// rule on one side at most, labelled or not — and it is no cell: taken for
/// one, it joined the boxes of a flowchart into a table (lattice readers,
/// too, take a cell only where edges join all four of its corners). A cell
/// spanning rows, joined from such pieces by
/// [`merge_cells_across_unruled_rows`], is closed by rules above and below
/// and is kept, and so is a band whose columns are not drawn: its row
/// rules run across it.
///
/// The pieces of a column that [`merge_cells_across_unruled_rows`] leaves
/// apart because their text is set row by row (`rows`) are kept too: rules
/// close their run above and below, and the line between them is the rows'
/// line the cells beside draw.
pub(super) fn without_gaps_between_boxes(
    cells: Vec<IntersectionCell>,
    spanning: Vec<bool>,
    h_edges: &[Edge],
    rows: &[bool],
) -> (Vec<IntersectionCell>, Vec<bool>) {
    let h_index = EdgesByCoord::new(h_edges);
    let along_row = |y: f32, a: f32, b: f32| {
        h_index.near(y).into_iter().map(|i| &h_edges[i]).any(|e| {
            (e.coord - y).abs() <= SNAP_TOL && e.start <= a + SNAP_TOL && e.end >= b - SNAP_TOL
        })
    };
    cells
        .into_iter()
        .zip(spanning)
        .enumerate()
        .filter(|(i, (c, _))| {
            rows.get(*i).copied().unwrap_or(false)
                || (along_row(c.y1, c.x1, c.x2) && along_row(c.y2, c.x1, c.x2))
        })
        .map(|(_, cs)| cs)
        .unzip()
}

/// Cells stacked in one column with no rule drawn between them are one cell.
///
/// A corner point says only that some rule meets the cell's edge line there —
/// a row rule drawn a column at a time ends at the divider — not that a rule
/// crosses this cell; the corners above and below a cell that spans rows are
/// real junctions, so `build_cells_from_intersections` cut it at every row line
/// of the table and dealt each line of its text to another row. A cell is
/// bounded where a rule is drawn along its side, as lattice table readers
/// build cells from drawn edges: here, where half the side's width or more is
/// ruled, the test `UnruledBoundaries` applies to a cell's vertical sides.
///
/// Returns the cells and, for each, whether it is one such merged cell.
#[cfg(test)]
pub(super) fn merge_cells_across_unruled_rows(
    cells: Vec<IntersectionCell>,
    h_edges: &[Edge],
    v_edges: &[Edge],
    spans: &[TextSpan],
) -> (Vec<IntersectionCell>, Vec<bool>) {
    let (cells, spanning, _) =
        merge_cells_across_unruled_rows_by_rows(cells, h_edges, v_edges, spans);
    (cells, spanning)
}

/// [`merge_cells_across_unruled_rows`], with, for each cell, whether it is a
/// piece of a run left apart because its text is set row by row.
pub(super) fn merge_cells_across_unruled_rows_by_rows(
    mut cells: Vec<IntersectionCell>,
    h_edges: &[Edge],
    v_edges: &[Edge],
    spans: &[TextSpan],
) -> (Vec<IntersectionCell>, Vec<bool>, Vec<bool>) {
    let h_index = EdgesByCoord::new(h_edges);
    let v_index = EdgesByCoord::new(v_edges);
    let ruled = |y: f32, x1: f32, x2: f32| -> bool {
        let width = x2 - x1;
        let covered: f32 = h_index
            .near(y)
            .into_iter()
            .map(|i| &h_edges[i])
            .filter(|e| (e.coord - y).abs() <= SNAP_TOL)
            .map(|e| (e.end.min(x2) - e.start.max(x1)).max(0.0))
            .sum();
        width.is_nan() || width <= 0.0 || covered >= 0.5 * width
    };
    let close = |a: f32, b: f32| (a - b).abs() <= SNAP_TOL;
    cells.sort_by(|a, b| {
        crate::utils::safe_float_cmp(a.x1, b.x1)
            .then_with(|| crate::utils::safe_float_cmp(a.x2, b.x2))
            .then_with(|| crate::utils::safe_float_cmp(a.y1, b.y1))
    });
    let all_cells = cells.clone();
    // Every row line of the grid: a cell built over several of them — no
    // corner point on its sides where a row line meets the cells beside it —
    // spans those rows as a merged run does.
    let mut row_lines: Vec<f32> = cells.iter().flat_map(|c| [c.y1, c.y2]).collect();
    row_lines.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    row_lines.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);
    // Runs of cells stacked in one column with no rule between them.
    let mut runs: Vec<Vec<IntersectionCell>> = Vec::new();
    for c in cells {
        if let Some(run) = runs.last_mut() {
            let below = run[run.len() - 1];
            if close(below.x1, c.x1)
                && close(below.x2, c.x2)
                && close(below.y2, c.y1)
                && !ruled(below.y2, below.x1, below.x2)
            {
                run.push(c);
                continue;
            }
        }
        runs.push(vec![c]);
    }
    // A row line the cells beside the column draw: a rule at `y` that ends
    // at the column's left side or starts at its right one, coming from
    // outside it, or that does so at the far side of neighbouring cells which
    // themselves span past `y` (two adjacent cells each spanning a block of
    // rows: the rule stops at the first of them). Only the cells of this
    // grid lead to the rule, so a rule elsewhere on the page at the same
    // height does not count.
    let spans_past = |c: &IntersectionCell, y: f32| c.y1 < y - SNAP_TOL && c.y2 > y + SNAP_TOL;
    // The cells by height, for the cell beside a side that spans past a row
    // line: a cell spans past `y` only when `y` is strictly inside its
    // extent, so it is listed in `y`'s band; of those passing the scan's
    // test, the first in `all_cells`'s order is the one the scan found.
    let by_height = crate::layout::cell_band_index::CellBandIndex::new(
        all_cells.iter().map(|c| (c.y1, c.y2)),
        2.0 * SNAP_TOL,
    );
    let beside = |y: f32, at: &dyn Fn(&IntersectionCell) -> bool| -> Option<usize> {
        let band = by_height.band(y);
        let near = by_height.near(band, band);
        crate::work::add(crate::work::Work::RuleEdges, near.len() + 1);
        near.into_iter()
            .filter(|&i| at(&all_cells[i]) && spans_past(&all_cells[i], y))
            .min()
    };
    // The text's drawn centres by y, blank runs and centres whose y is not a
    // finite number left out (such a centre lies strictly inside no cell).
    let mut centres: Vec<(f32, f32)> = spans
        .iter()
        .filter(|s| !crate::utils::is_blank(&s.text))
        .map(drawn_center)
        .filter(|(_, cy)| cy.is_finite())
        .collect();
    centres.sort_by(|a, b| a.1.total_cmp(&b.1));
    // The height of a line of the text: the median drawn height of its runs.
    let line_height = {
        let mut h: Vec<f32> = spans
            .iter()
            .filter(|s| !crate::utils::is_blank(&s.text))
            .map(|s| s.bbox.height)
            .filter(|h| h.is_finite() && *h > 0.0)
            .collect();
        h.sort_by(|a, b| a.total_cmp(b));
        h.get(h.len() / 2).copied().unwrap_or(0.0)
    };
    let meets_side = |y: f32, x1: f32, x2: f32| -> bool {
        let mut x = x1;
        for _ in 0..8 {
            if h_index.near(y).into_iter().map(|i| &h_edges[i]).any(|e| {
                (e.coord - y).abs() <= SNAP_TOL && close(e.end, x) && e.start < x - SNAP_TOL
            }) {
                return true;
            }
            match beside(y, &|c| close(c.x2, x)) {
                Some(i) => x = all_cells[i].x1,
                None => break,
            }
        }
        let mut x = x2;
        for _ in 0..8 {
            if h_index.near(y).into_iter().map(|i| &h_edges[i]).any(|e| {
                (e.coord - y).abs() <= SNAP_TOL && close(e.start, x) && e.end > x + SNAP_TOL
            }) {
                return true;
            }
            match beside(y, &|c| close(c.x1, x)) {
                Some(i) => x = all_cells[i].x2,
                None => break,
            }
        }
        false
    };
    // A run is one cell only where rules close it above and below, the
    // row lines it leaves out are drawn by the cells beside it. The narrow
    // strip between two figure panels, whose frames' edges stop at the
    // panels, is ruled nowhere; a band across the page has nothing beside
    // it. Neither is a cell spanning rows: each keeps the pieces the corner
    // points gave it.
    let mut merged: Vec<IntersectionCell> = Vec::with_capacity(runs.len());
    let mut spanning: Vec<bool> = Vec::with_capacity(runs.len());
    let mut by_rows: Vec<bool> = Vec::with_capacity(runs.len());
    for run in runs {
        let (first, last) = (run[0], run[run.len() - 1]);
        // And it holds text: the empty gap between two boxes of a diagram,
        // closed by their edges, is no cell of a table.
        let holds_text = || {
            let from = centres.partition_point(|&(_, cy)| cy <= first.y1);
            crate::work::add(crate::work::Work::RuleEdges, 1);
            centres[from..]
                .iter()
                .take_while(|&&(_, cy)| cy < last.y2)
                .any(|&(cx, cy)| {
                    crate::work::add(crate::work::Work::RuleEdges, 1);
                    cx > first.x1 && cx < first.x2 && cy > first.y1 && cy < last.y2
                })
        };
        // And nothing is drawn inside it: a box framed within the run — a
        // diagram's node between two others — is a box of its own, not a
        // cell's interior.
        let framed_inside = || {
            v_index
                .strictly_between(first.x1 + SNAP_TOL, first.x2 - SNAP_TOL)
                .map(|i| &v_edges[i])
                .any(|v| {
                    v.coord > first.x1 + SNAP_TOL
                        && v.coord < first.x2 - SNAP_TOL
                        && v.end.min(last.y2) - v.start.max(first.y1) > SNAP_TOL
                })
        };
        // And its sides are drawn the whole way down: a cell that spans rows
        // is one box. The strip between two columns of figure panels has the
        // panels' frames for sides, broken where one panel ends and the next
        // begins.
        let side_drawn = |x: f32| {
            let height = last.y2 - first.y1;
            let covered: f32 = v_index
                .near(x)
                .into_iter()
                .map(|i| &v_edges[i])
                .filter(|v| (v.coord - x).abs() <= SNAP_TOL)
                .map(|v| (v.end.min(last.y2) - v.start.max(first.y1)).max(0.0))
                .sum();
            covered >= height - 2.0 * SNAP_TOL
        };
        // The row lines inside it, each drawn by the cells beside it.
        // `row_lines` is sorted with any line that is not a number last, so
        // the lines inside lie between the first above the run's bottom and
        // the first at or past its top.
        let (low, high) = (first.y1 + SNAP_TOL, last.y2 - SNAP_TOL);
        let from = row_lines.partition_point(|y| *y <= low);
        let inner: Vec<f32> = row_lines[from..]
            .iter()
            .copied()
            .take_while(|y| *y < high)
            .filter(|y| *y > low && *y < high)
            .collect();
        // And its text is not set row by row: where the run is of several
        // pieces, each holding text whose every line stands level with text
        // beside the column, the figures of each row stand in their row — a
        // column left unshaded between shaded ones, whose row lines only the
        // shading beside it draws — and the pieces are the rows' cells
        // ([`without_gaps_between_boxes`] keeps them). A cell built over
        // several rows in one piece is a label spanning them, whatever its
        // line stands level with: no corner point parts it.
        let set_row_by_row = || {
            let in_column = |cx: f32| cx > first.x1 && cx < first.x2;
            run.len() > 1
                && run.iter().all(|piece| {
                    let from = centres.partition_point(|&(_, cy)| cy <= piece.y1);
                    let mine: Vec<(f32, f32)> = centres[from..]
                        .iter()
                        .copied()
                        .take_while(|&(_, cy)| cy < piece.y2)
                        .filter(|&(cx, _)| in_column(cx))
                        .collect();
                    !mine.is_empty()
                        && mine.iter().all(|&(_, cy)| {
                            // Level: on the baseline of text beside, within
                            // a quarter of a line. Cells set in one row share
                            // their baseline; the lines of a cell spanning
                            // the rows follow its own leading, off the rows'.
                            let level = 0.25 * line_height;
                            let lo = centres.partition_point(|&(_, y)| y < cy - level);
                            centres[lo..]
                                .iter()
                                .take_while(|&&(_, y)| y <= cy + level)
                                .any(|&(x, _)| !in_column(x))
                        })
                })
        };
        let one_cell = !inner.is_empty()
            && holds_text()
            && !framed_inside()
            && side_drawn(first.x1)
            && side_drawn(first.x2)
            && ruled(first.y1, first.x1, first.x2)
            && ruled(last.y2, last.x1, last.x2)
            && inner.iter().all(|y| meets_side(*y, first.x1, first.x2));
        if one_cell && !set_row_by_row() {
            merged.push(IntersectionCell {
                y2: last.y2,
                ..first
            });
            spanning.push(true);
            by_rows.push(false);
        } else {
            spanning.extend(run.iter().map(|_| false));
            by_rows.extend(run.iter().map(|_| one_cell));
            merged.extend(run);
        }
    }
    (merged, spanning, by_rows)
}

/// Build grid cells from the Cartesian product of H-edge Y-positions and V-edge X-positions.
///
/// This "extended grid" approach handles the case where horizontal and vertical lines
/// don't physically intersect (e.g., H-lines in a header area and V tick marks in a data
/// area). Instead of requiring actual crossings, we project every unique V-line X coordinate
/// across every unique H-line Y coordinate to create virtual grid intersections.
///
/// Where the page's rules fall into families of their own, one above another
/// — tables stacked on a page, each ruled across its own width — each family
/// is a grid of its own: its rows are its rules, its columns the dividers
/// standing within its width and height, and its outer sides where its rules
/// end (ISO 32000-1:2008 §8.5.3: a stroke paints its own extent). One grid
/// across them all gave a table the columns of the others, cutting its own
/// lines of text.
pub(super) fn build_extended_grid_cells(
    h_edges: &[Edge],
    v_edges: &[Edge],
) -> Vec<IntersectionCell> {
    if let Some(families) = stacked_rule_families(h_edges, v_edges) {
        // Each family's extent, and whether it is closed where its dividers
        // end (a rule of it is no rule of the page, but the dividers' far
        // end).
        let extents: Vec<(f32, f32, f32, f32, bool)> = families
            .iter()
            .map(|f| {
                let (l, r) = f
                    .iter()
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, r), e| {
                        (l.min(e.start), r.max(e.end))
                    });
                let (low, high) = height_of(f);
                let cut = f.iter().any(|r| {
                    !h_edges
                        .iter()
                        .any(|h| h.coord == r.coord && h.start == r.start && h.end == r.end)
                });
                (l, r, low, high, cut)
            })
            .collect();
        // Whether `x` is a side of a frame whose rule ends at `end`, outward
        // being `dir`: at the end, or just past it where the frame's corner
        // is drawn as a piece of its own.
        let side = |x: f32, end: f32, dir: f32| {
            let out = (x - end) * dir;
            (-SNAP_TOL..=2.0 * SNAP_TOL).contains(&out)
        };
        // A divider that is another table's own: in the height of a family
        // closed where its dividers end, or a side of a family's frame.
        let of_a_table = |v: &Edge| {
            extents.iter().any(|&(l, r, low, high, cut)| {
                v.end >= low - SNAP_TOL
                    && v.start <= high + SNAP_TOL
                    && (cut || side(v.coord, l, -1.0) || side(v.coord, r, 1.0))
            })
        };
        let mut cells = Vec::new();
        for family in &families {
            let (left, right) = family
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, r), e| {
                    (l.min(e.start), r.max(e.end))
                });
            let (low, high) = height_of(family);
            let dividers: Vec<Edge> = v_edges
                .iter()
                .filter(|v| {
                    v.coord > left + SNAP_TOL
                        && v.coord < right - SNAP_TOL
                        && v.end >= low - SNAP_TOL
                        && v.start <= high + SNAP_TOL
                })
                .copied()
                .collect();
            // A family with no divider of its own whose width a divider
            // stands in, above or below it, is not a table of its own: a
            // header's rules over a data area's ticks, or a rule-only table
            // stacked with tables whose dividers part only their name
            // columns. The page is then read as one grid. A divider of a
            // table stacked with it and closed where its dividers end, a side
            // of another table's frame, or none in its width at all, leaves
            // it a table of one column between its rules.
            if dividers.is_empty()
                && v_edges.iter().any(|v| {
                    v.coord > left + SNAP_TOL && v.coord < right - SNAP_TOL && !of_a_table(v)
                })
            {
                return page_wide_grid_cells(h_edges, v_edges);
            }
            let rows: Vec<Edge> = family.clone();
            let mut sides = dividers;
            for x in [left, right] {
                sides.push(Edge {
                    coord: x,
                    start: low,
                    end: high,
                });
            }
            cells.extend(page_wide_grid_cells(&rows, &sides));
        }
        return cells;
    }
    page_wide_grid_cells(h_edges, v_edges)
}

/// The page's rules as families stacked one above another, each of two
/// rules or more lined up across one width ([`x_coherent_rule_families`]),
/// no family's height overlapping another's, and every rule in one; `None`
/// where they are not (one table's rules, or rules of no such order).
pub(super) fn stacked_rule_families(h_edges: &[Edge], v_edges: &[Edge]) -> Option<Vec<Vec<Edge>>> {
    // The families pair every rule with every other: a page of more rules
    // than tables carry (a plot's gridlines) is read as one grid.
    const MAX_FAMILY_RULES: usize = 200;
    if h_edges.len() > MAX_FAMILY_RULES {
        return None;
    }
    let all: Vec<&Edge> = h_edges.iter().filter(|e| e.coord.is_finite()).collect();
    if all.len() != h_edges.len() {
        return None;
    }
    // Rules of one width with another family's rules between them belong
    // to two tables of that width, one above and one below: each family is
    // cut into its runs of rules adjacent in height.
    let coherent = x_coherent_rule_families(&all);
    let mut by_height: Vec<(f32, usize, &Edge)> = coherent
        .iter()
        .enumerate()
        .flat_map(|(k, f)| f.iter().map(move |&e| (e.coord, k, e)))
        .collect();
    by_height.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    let mut families: Vec<Vec<Edge>> = Vec::new();
    let mut last: Option<usize> = None;
    for (_, k, e) in by_height {
        match (last, families.last_mut()) {
            (Some(l), Some(run)) if l == k => run.push(*e),
            _ => families.push(vec![*e]),
        }
        last = Some(k);
    }
    // A table ends where its dividers end: a band between two rules of a
    // family, of two widths, whose every divider hangs from one of its
    // rules and stops short of the other is no row, but the end of the
    // table on that rule's side; the family is cut there, the table closed
    // at its dividers' far end as if ruled there.
    let families: Vec<Vec<Edge>> = families
        .into_iter()
        .flat_map(|f| cut_where_dividers_end(f, v_edges))
        .collect();
    if families.len() < 2 || families.iter().any(|f| f.len() < 2) {
        return None;
    }
    let mut heights: Vec<(f32, f32)> = families.iter().map(|f| height_of(f)).collect();
    heights.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    if heights.windows(2).any(|w| w[1].0 <= w[0].1 + SNAP_TOL) {
        return None;
    }
    Some(families)
}

/// How far a divider drawn from `from`, along its length, reaches: its
/// other end, or past it where pieces of it meet end to end (a divider
/// drawn a row at a time).
fn divider_reach(v: &Edge, from: f32, v_edges: &[Edge]) -> f32 {
    let down = (v.start - from).abs() <= SNAP_TOL;
    let mut far = if down { v.end } else { v.start };
    for _ in 0..v_edges.len() {
        let next = v_edges.iter().find(|w| {
            (w.coord - v.coord).abs() <= SNAP_TOL
                && if down {
                    (w.start - far).abs() <= SNAP_TOL && w.end > far + SNAP_TOL
                } else {
                    (w.end - far).abs() <= SNAP_TOL && w.start < far - SNAP_TOL
                }
        });
        match next {
            Some(w) => far = if down { w.end } else { w.start },
            None => break,
        }
    }
    far
}

/// A family of rules (each of nearly one width) cut where its table ends:
/// at a band between rules of two widths whose dividers all hang from one
/// of its rules and cross less than half of it, the part on that rule's
/// side closed by a rule at the dividers' far end.
fn cut_where_dividers_end(mut family: Vec<Edge>, v_edges: &[Edge]) -> Vec<Vec<Edge>> {
    family.sort_by(|a, b| crate::utils::safe_float_cmp(a.coord, b.coord));
    let (left, right) = family
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, r), e| (l.min(e.start), r.max(e.end)));
    let inside = |v: &&Edge| v.coord > left + SNAP_TOL && v.coord < right - SNAP_TOL;
    // The far ends of the dividers hanging from rule `at` towards `toward`.
    let hanging = |at: f32, toward: f32| -> Vec<f32> {
        v_edges
            .iter()
            .filter(inside)
            .filter(|v| {
                let from_end = (v.end - at).abs() <= SNAP_TOL && toward < at;
                let from_start = (v.start - at).abs() <= SNAP_TOL && toward > at;
                from_end || from_start
            })
            .map(|v| divider_reach(v, at, v_edges))
            .collect()
    };
    if family.len() == 1 {
        return vec![family];
    }
    let mut parts: Vec<Vec<Edge>> = Vec::new();
    let mut part: Vec<Edge> = vec![family[0]];
    for w in family.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        // One table's rules are drawn across one width; a band between
        // rules of two widths may be the end of one table over another's
        // rules. Between rules of one width it is a band of one table,
        // however short its dividers (a head ruled down to its body).
        let one_width =
            (lo.start - hi.start).abs() <= SNAP_TOL && (lo.end - hi.end).abs() <= SNAP_TOL;
        let crossing: Vec<&Edge> = v_edges
            .iter()
            .filter(inside)
            .filter(|v| v.end > lo.coord + SNAP_TOL && v.start < hi.coord - SNAP_TOL)
            .collect();
        let from_lo = hanging(lo.coord, hi.coord);
        let from_hi = hanging(hi.coord, lo.coord);
        // Every divider in the band hangs from the one rule (in pieces or
        // whole) and none reaches past their far end, which stops short of
        // the other rule: across less than half the band. A divider set a
        // little off the rules, as rules-only tables draw them, crosses it.
        let half = (hi.coord - lo.coord) / 2.0;
        let up = from_hi.iter().copied().fold(f32::INFINITY, f32::min);
        let down = from_lo.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !one_width
            && !crossing.is_empty()
            && up.is_finite()
            && hi.coord - up < half
            && crossing.iter().all(|v| v.start >= up - SNAP_TOL)
        {
            parts.push(std::mem::take(&mut part));
            part = vec![Edge { coord: up, ..hi }, hi];
        } else if !one_width
            && !crossing.is_empty()
            && down.is_finite()
            && down - lo.coord < half
            && crossing.iter().all(|v| v.end <= down + SNAP_TOL)
        {
            part.push(Edge { coord: down, ..lo });
            parts.push(std::mem::take(&mut part));
            part = vec![hi];
        } else {
            part.push(hi);
        }
    }
    parts.push(part);
    parts
}

/// The lowest and highest of a family's rules.
fn height_of(family: &[Edge]) -> (f32, f32) {
    family
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), e| (l.min(e.coord), h.max(e.coord)))
}

/// The grid of every rule's height across every divider's position: the
/// extended grid of one family of rules, or of a page's rules where they
/// form no families.
pub(super) fn page_wide_grid_cells(h_edges: &[Edge], v_edges: &[Edge]) -> Vec<IntersectionCell> {
    // Collect unique Y positions from H edges (the row boundaries).
    let mut ys: Vec<f32> = h_edges.iter().map(|e| e.coord).collect();
    ys.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    ys.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);

    // Collect unique X positions from V edges (the column boundaries).
    let mut xs: Vec<f32> = v_edges.iter().map(|e| e.coord).collect();
    xs.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    xs.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);

    if xs.len() < 2 || ys.len() < 2 {
        return Vec::new();
    }

    // Build cells from every adjacent pair of X and Y values.
    let mut cells = Vec::new();
    for yi in 0..ys.len() - 1 {
        for xi in 0..xs.len() - 1 {
            cells.push(IntersectionCell {
                x1: xs[xi],
                y1: ys[yi],
                x2: xs[xi + 1],
                y2: ys[yi + 1],
            });
        }
    }
    cells
}

/// Group cells that share edges into tables using union-find.
#[cfg(test)]
pub(super) fn group_cells_into_tables(cells: &[IntersectionCell]) -> Vec<Vec<usize>> {
    group_cells_into_tables_with(cells, &[])
}

/// `group_cells_into_tables`, where `spanning[i]` marks a cell that spans the
/// rows of the cells beside it (see `merge_cells_across_unruled_rows`); an
/// empty slice marks none.
/// `groups` with each title band joined to the table it heads.
///
/// A ruled section opening with a title row across all its columns draws
/// that row with no dividers: the row is a cell of the page's frame, in the
/// one-column group of frame-wide cells, not in the section's group. A cell
/// of a one-column group that holds text, on no row of a group of columns,
/// with rules drawn down both its sides, and sitting directly on top of a
/// group of columns as wide as itself is that group's title row: a header
/// cell spanning every column (ISO 32000-1:2008 §14.8.5.7, Table 349
/// `ColSpan`).
///
/// The frame's sides run through its title row. A gap between two tables
/// is closed above and below by their rules and lines up at their corners,
/// but no rule is drawn down its sides: text set there, such as a heading
/// between a grid and the box below it, is no row of either.
fn with_title_bands(
    mut groups: Vec<Vec<usize>>,
    cells: &[IntersectionCell],
    spans: &[TextSpan],
    v_edges: &[Edge],
) -> Vec<Vec<usize>> {
    let v_index = EdgesByCoord::new(v_edges);
    // Half the side's height or more is drawn, as for a cell's sides in
    // `merge_cells_across_unruled_rows`.
    let side_ruled = |x: f32, y1: f32, y2: f32| -> bool {
        let height = y2 - y1;
        let covered: f32 = v_index
            .near(x)
            .into_iter()
            .map(|i| &v_edges[i])
            .filter(|e| (e.coord - x).abs() <= SNAP_TOL)
            .map(|e| (e.end.min(y2) - e.start.max(y1)).max(0.0))
            .sum();
        height > 0.0 && covered >= 0.5 * height
    };
    let one_column = |g: &[usize]| {
        g.iter().all(|&i| {
            (cells[i].x1 - cells[g[0]].x1).abs() <= SNAP_TOL
                && (cells[i].x2 - cells[g[0]].x2).abs() <= SNAP_TOL
        })
    };
    let extent = |g: &[usize]| {
        g.iter().fold(
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY),
            |(x0, x1, y0, y1), &i| {
                let c = &cells[i];
                (x0.min(c.x1), x1.max(c.x2), y0.min(c.y1), y1.max(c.y2))
            },
        )
    };
    let holds_text = |c: &IntersectionCell| {
        spans.iter().any(|s| {
            let (cx, cy) = drawn_center(s);
            !crate::utils::is_blank(&s.text) && cx > c.x1 && cx < c.x2 && cy > c.y1 && cy < c.y2
        })
    };
    let mut moves: Vec<(usize, usize, usize)> = Vec::new(); // (from group, cell, to group)
    for (gi, g) in groups.iter().enumerate() {
        if !one_column(g) {
            continue;
        }
        for &ci in g {
            let c = &cells[ci];
            let on_a_grid_row = groups.iter().any(|h| {
                !one_column(h)
                    && h.iter()
                        .any(|&j| cells[j].y1 < c.y2 - SNAP_TOL && cells[j].y2 > c.y1 + SNAP_TOL)
            });
            if on_a_grid_row
                || !holds_text(c)
                || !(side_ruled(c.x1, c.y1, c.y2) && side_ruled(c.x2, c.y1, c.y2))
            {
                continue;
            }
            let heads = groups.iter().position(|h| {
                if one_column(h) {
                    return false;
                }
                let (x0, x1, _, top) = extent(h);
                (x0 - c.x1).abs() <= SNAP_TOL
                    && (x1 - c.x2).abs() <= SNAP_TOL
                    && (top - c.y1).abs() <= SNAP_TOL
            });
            if let Some(hi) = heads {
                moves.push((gi, ci, hi));
            }
        }
    }
    for (gi, ci, hi) in moves {
        groups[gi].retain(|&i| i != ci);
        groups[hi].push(ci);
    }
    groups.retain(|g| !g.is_empty());
    groups
}

pub(super) fn group_cells_into_tables_with(
    cells: &[IntersectionCell],
    spanning: &[bool],
) -> Vec<Vec<usize>> {
    if cells.is_empty() {
        return Vec::new();
    }
    let n = cells.len();
    let mut uf = UnionFind::new(n);

    // Sweep-line prune for the O(n²) edge-adjacency scan (the hot loop on dense
    // ruled pages — CFR regulatory megafiles, #26). BOTH adjacency tests below
    // require the cells' y-extents to touch within SNAP_TOL: horizontal
    // adjacency needs one height within the other (so cj.y1 ≤ ci.y2), and vertical
    // adjacency needs cj.y1 ≈ ci.y2 (also ≤ ci.y2 + SNAP_TOL). Iterating cells
    // in ascending-y1 order lets us `break` the inner loop once a candidate's
    // y1 clears ci.y2 + SNAP_TOL — every later candidate has an even larger y1
    // and cannot share an edge. We `union` by ORIGINAL index, and union is
    // order-independent, so the resulting partition is byte-identical to the
    // full O(n²) scan; only provably-non-adjacent pairs are skipped.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| crate::utils::safe_float_cmp(cells[a].y1, cells[b].y1));
    for a in 0..n {
        let i = order[a];
        let ci = &cells[i];
        let y_limit = ci.y2 + SNAP_TOL;
        for &j in order.iter().skip(a + 1) {
            let cj = &cells[j];
            if cj.y1 > y_limit {
                break; // sorted by y1 → no later cell can touch ci's y-extent
            }
            // Horizontal adjacency: a shared vertical edge and the same
            // height — or, beside a cell spanning rows, a height within its
            // own, so the spanning cell joins the cells beside it.
            let within = |a: &IntersectionCell, b: &IntersectionCell| {
                a.y1 >= b.y1 - SNAP_TOL && a.y2 <= b.y2 + SNAP_TOL
            };
            let spans = |k: usize| spanning.get(k).copied().unwrap_or(false);
            let same_height =
                (ci.y1 - cj.y1).abs() <= SNAP_TOL && (ci.y2 - cj.y2).abs() <= SNAP_TOL;
            let shares_edge = (((ci.x2 - cj.x1).abs() <= SNAP_TOL
                || (ci.x1 - cj.x2).abs() <= SNAP_TOL)
                && (same_height || (spans(i) && within(cj, ci)) || (spans(j) && within(ci, cj))))
                || // Vertical adjacency (share a horizontal edge)
                (((ci.y2 - cj.y1).abs() <= SNAP_TOL || (ci.y1 - cj.y2).abs() <= SNAP_TOL)
                    && (ci.x1 - cj.x1).abs() <= SNAP_TOL
                    && (ci.x2 - cj.x2).abs() <= SNAP_TOL);
            if shares_edge {
                uf.union(i, j);
            }
        }
    }

    // Collect groups in a DETERMINISTIC order. `groups()` returns a HashMap
    // whose iteration order is randomized per-process (Rust `RandomState`), so
    // `into_values().collect()` would yield table clusters in a different order
    // each run — leaking non-deterministic reading order on multi-table / figure
    // pages (e.g. matrix-figure pages with several detected regions). Each
    // group's `Vec` is already ascending (built `for i in 0..n`); sort the outer
    // list by each group's first (smallest) cell index so table order is stable.
    let mut groups: Vec<Vec<usize>> = uf.groups().into_values().collect();
    groups.sort_by_key(|g| g.first().copied().unwrap_or(usize::MAX));
    groups
}

/// Split table rows that contain text spans at multiple distinct Y positions into sub-rows.
///
/// This handles the hybrid case where column boundaries come from vertical lines but there
/// are no horizontal lines between individual rows. In that scenario the intersection-based
/// pipeline produces a single mega-row; this function detects multiple Y-clusters within
/// each row and splits accordingly.
///
/// `h_rules` are the page's horizontal rules: one drawn across a row, inside
/// it, is a boundary the page set between two of its lines.
pub(super) fn split_rows_by_text_positions(
    table_rows: Vec<TableRow>,
    row_cell_span_indices: &[Vec<Vec<usize>>],
    spans: &[TextSpan],
    config: &TableDetectionConfig,
    h_rules: &[Edge],
) -> Vec<TableRow> {
    let mut result: Vec<TableRow> = Vec::new();
    let mut rules_by_height: Vec<&Edge> = h_rules.iter().filter(|e| e.coord.is_finite()).collect();
    rules_by_height.sort_by(|a, b| crate::utils::safe_float_cmp(a.coord, b.coord));

    for (row_idx, row) in table_rows.into_iter().enumerate() {
        let cell_indices = &row_cell_span_indices[row_idx];

        // Collect the Y-centers of the row's line-sized spans across all
        // columns. A superscript or subscript is set smaller than its line
        // and sits off its line's centre — `cm³`, `s⁻¹`, `T_c` — so it would
        // make a cluster of its own that no other column carries, and the
        // covering test below would then hold the row to be a wrapped cell:
        // a two-column parameter table whose labels carry units came back as
        // one body row with each column's six values in a single cell, and
        // the page read its labels, then its values, where it had read the
        // rows before. Only spans at
        // least eight tenths of the row's dominant size vote for the rows;
        // every span is then dealt to the nearest row it voted for or not.
        let dominant_size = {
            let mut sizes: Vec<f32> = cell_indices
                .iter()
                .flatten()
                .filter_map(|&idx| spans.get(idx))
                .map(|s| s.font_size)
                .filter(|f| f.is_finite() && *f > 0.0)
                .collect();
            sizes.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            sizes.get(sizes.len() / 2).copied().unwrap_or(0.0)
        };
        let line_sized = |s: &TextSpan| s.font_size >= 0.8 * dominant_size;
        let mut all_ys: Vec<f32> = Vec::new();
        for col_spans in cell_indices {
            for &idx in col_spans {
                if let Some(s) = spans.get(idx) {
                    if line_sized(s) {
                        all_ys.push(s.bbox.center().y);
                    }
                }
            }
        }

        if all_ys.len() <= 1 {
            // 0 or 1 span total -- nothing to split.
            result.push(row);
            continue;
        }

        // Cluster Y positions using the configured row_tolerance.
        all_ys.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        let mut y_clusters: Vec<f32> = Vec::new();
        for &y in &all_ys {
            let merged = y_clusters
                .last()
                .is_some_and(|&last| (y - last).abs() < config.row_tolerance);
            if merged {
                // Update cluster center as running average.
                let last = y_clusters.last_mut().unwrap();
                *last = (*last + y) / 2.0;
            } else {
                y_clusters.push(y);
            }
        }

        if y_clusters.len() <= 1 {
            // All spans are on the same Y line -- no split needed.
            result.push(row);
            continue;
        }

        // Are these Y positions rows, or the continuation lines of a wrapped
        // cell? A fully ruled four-column grid came back as five rows,
        // because a cell whose text wrapped onto two and three lines had each
        // continuation line made a row of its own, with the neighbouring
        // column empty beside it.
        //
        // The two shapes differ in how the text is distributed across the
        // columns, which tells them apart: where the
        // rows were never ruled, **every** column carries text at **every** Y
        // position, because that is what makes them rows; where a cell merely
        // wrapped, only the wrapping column has text at the extra positions and
        // the cell beside it is a single line.
        //
        // Two columns are required rather than all of them, so that a genuine
        // unruled table with an empty cell still splits, while a wrapped cell
        // cannot qualify: its continuation lines exist in its own column alone.
        //
        // Capped at the band's own column count, because a band with one column
        // can never satisfy a two-column test and must keep splitting — an
        // invoice's `Balance Due` / `$500.00` header box is one column between
        // two vertical rules whose two lines are two rows, and it has no
        // neighbouring cell to be left empty, which is the harm this guard
        // exists to prevent. `test_invoice_still_separate_tables` pins it.
        //
        // The band count is NOT the discriminator, though it looks like one.
        // A booktabs table's row-group is bounded above and below by rules and
        // crossed by hairlines, so the intersection grid yields several bands
        // *and* the eight unruled rows inside one of them still have to be
        // split from their text — which is what
        // `test_rule_bounded_row_group_is_a_table_even_where_its_cells_are_not_boxed`
        // pins, and what a gate on `table_rows.len()` breaks.
        //
        // "Every position" is too strict for rows, though: an unruled table
        // whose rows hold an empty cell — a form's key/value block where one
        // key has no value — has a column missing a position or two, and its
        // rows stayed one. So with two columns or more, the positions are
        // rows where two columns hold text at every one of them, or where
        // every column with text holds it at more than half of them. A row
        // whose cells wrapped has a cell that did not — one line among
        // several positions — and its wrapped cells rarely share a count.
        // The rules drawn across this row, nearly its whole width, from its
        // top to its bottom: by height from the page's rules, sorted once.
        let (row_left, row_right, row_top, row_bottom) =
            row.cells.iter().filter_map(|c| c.bbox).fold(
                (f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::INFINITY),
                |(l, r, t, b), c| {
                    (
                        l.min(c.x.min(c.x + c.width)),
                        r.max(c.x.max(c.x + c.width)),
                        t.max(c.y.max(c.y + c.height)),
                        b.min(c.y.min(c.y + c.height)),
                    )
                },
            );
        let row_rules: Vec<f32> = if row_right > row_left && row_top > row_bottom {
            let from = rules_by_height.partition_point(|e| e.coord < row_bottom - SNAP_TOL);
            rules_by_height[from..]
                .iter()
                .take_while(|e| e.coord <= row_top + SNAP_TOL)
                .filter(|e| {
                    e.end.min(row_right) - e.start.max(row_left)
                        >= (row_right - row_left) * SECTION_DIVIDER_WIDTH_RATIO
                })
                .map(|e| e.coord)
                .collect()
        } else {
            Vec::new()
        };
        let has_text_at = |ci: usize, cy: f32| {
            cell_indices[ci].iter().any(|&idx| {
                spans.get(idx).is_some_and(|sp| {
                    line_sized(sp) && (sp.bbox.center().y - cy).abs() < config.row_tolerance
                })
            })
        };
        let are_rows = if cell_indices.len() < 2 {
            // One column has no neighbour to leave empty: its lines are rows
            // where it covers them all.
            y_clusters
                .iter()
                .all(|&cy| (0..cell_indices.len()).any(|ci| has_text_at(ci, cy)))
        } else {
            let coverage: Vec<usize> = (0..cell_indices.len())
                .map(|ci| y_clusters.iter().filter(|&&cy| has_text_at(ci, cy)).count())
                .filter(|&n| n > 0)
                .collect();
            // Two columns at every line (a form's header boxes: every number
            // on the first line, two labels on all three), or every column at
            // most of them (rows with an empty cell). A wrapped row meets
            // neither: its single-line cells hold one line among several,
            // and its wrapped cells rarely wrap to the same count.
            let full = coverage.iter().filter(|&&n| n == y_clusters.len()).count();
            // A wrapped cell's missing lines are at its bottom when it is set
            // from the top, at its top when set from the bottom; an empty
            // cell of a row leaves a line missing between others. So the
            // "most lines" test needs a column with a gap between two of
            // its lines.
            let mut top_down = y_clusters.clone();
            top_down.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));
            let gap_inside = (0..cell_indices.len()).any(|ci| {
                let held: Vec<bool> = top_down.iter().map(|&cy| has_text_at(ci, cy)).collect();
                let first_held = held.iter().position(|&h| h);
                let last_held = held.iter().rposition(|&h| h);
                first_held
                    .zip(last_held)
                    .is_some_and(|(first, last)| held[first..last].iter().any(|&h| !h))
            });
            // Rows with an empty cell still hold their key: one column has
            // text at every line. Without one, the lines are a wrapped
            // block's, each column breaking where its own text wraps. And
            // one-line rows step down at one pitch; a chart's labels, placed
            // at its data, stand at whatever spacing the data gives them.
            //
            // A step a rule is drawn across (§8.5.3: a stroked line), as wide
            // as the row nearly, is no step of the rows' pitch: the page drew
            // the boundary there and left room for it, as the rule between
            // two groups of a table set with rules only. A wrapped cell's
            // lines are never parted by a rule struck through its paragraph.
            let ruled_between =
                |upper: f32, lower: f32| row_rules.iter().any(|&y| y < upper && y > lower);
            let mut steps: Vec<f32> = top_down
                .windows(2)
                .filter(|w| !ruled_between(w[0], w[1]))
                .map(|w| w[0] - w[1])
                .collect();
            steps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            let evenly_pitched = steps.get(steps.len() / 2).is_some_and(|&median| {
                median > 0.0 && steps.iter().all(|&g| (g - median).abs() <= median * 0.25)
            });
            // The tally's lattice below counts every step: a blank line with
            // a rule drawn in it is still the step skipped between groups.
            let mut steps: Vec<f32> = top_down.windows(2).map(|w| w[0] - w[1]).collect();
            steps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            // A tally set in ruled columns keeps no column full and no pitch
            // even: a column's empty cells and a blank line between groups
            // break both. Its lines are still rows: most of them are shared,
            // two columns or more holding text at each, and they step down
            // on one pitch with a blank line across every column, a whole
            // step skipped, between its groups. A wrapped cell's extra lines
            // stand in its own column alone, and two cells of paragraphs side
            // by side part their paragraphs each at its own line, never at
            // one blank line across both.
            let on_lattice = steps.get(steps.len() / 2).is_some_and(|&median| {
                let multiple = |g: f32| {
                    let k = (g / median).round();
                    (k >= 1.0 && (g - k * median).abs() <= median * 0.25).then_some(k)
                };
                median > 0.0
                    && steps.iter().all(|&g| multiple(g).is_some())
                    && steps.iter().any(|&g| multiple(g).is_some_and(|k| k >= 2.0))
            });
            let shared = y_clusters
                .iter()
                .filter(|&&cy| {
                    (0..cell_indices.len())
                        .filter(|&ci| has_text_at(ci, cy))
                        .count()
                        >= 2
                })
                .count();
            // And a tally's lines are entries — short, or a label and its
            // count far apart — where prose wraps: a line of one run of words
            // ending where the next line's first word would not have fit
            // (see `broken_by_hand_before`). Cells of paragraphs side by side
            // whose paragraphs break at one line share that blank line with
            // a tally; their lines wrap, and they stay a cell each.
            let wraps_like_prose = || {
                let (mut breaks, mut wrapped) = (0usize, 0usize);
                for (ci, col) in cell_indices.iter().enumerate() {
                    let Some(b) = row.cells.get(ci).and_then(|c| c.bbox) else {
                        continue;
                    };
                    // Per line, top first: (left, right, widest gap between
                    // runs, size, first word's width); None where blank.
                    let lines: Vec<Option<(f32, f32, f32, f32, f32)>> = top_down
                        .iter()
                        .map(|&cy| {
                            let mut runs: Vec<&TextSpan> = col
                                .iter()
                                .filter_map(|&idx| spans.get(idx))
                                .filter(|sp| {
                                    line_sized(sp)
                                        && !crate::utils::is_blank(&sp.text)
                                        && (sp.bbox.center().y - cy).abs() < config.row_tolerance
                                })
                                .collect();
                            runs.sort_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x));
                            let first = runs.first()?;
                            let mut gap = 0.0f32;
                            for w in runs.windows(2) {
                                gap = gap.max(w[1].bbox.x - (w[0].bbox.x + w[0].bbox.width));
                            }
                            let right = runs
                                .iter()
                                .map(|r| r.bbox.x + r.bbox.width)
                                .fold(f32::NEG_INFINITY, f32::max);
                            let em = runs.iter().map(|r| r.font_size).fold(0.0f32, f32::max);
                            Some((first.bbox.x, right, gap, em, first_word_width(first)))
                        })
                        .collect();
                    let left = lines
                        .iter()
                        .flatten()
                        .map(|l| l.0)
                        .fold(f32::INFINITY, f32::min);
                    let (bx0, bx1) = (b.x.min(b.x + b.width), b.x.max(b.x + b.width));
                    let measure = bx1 - (left - bx0).max(0.0);
                    for w in lines.windows(2) {
                        if let [Some(prev), Some(next)] = w {
                            breaks += 1;
                            if prev.2 <= prev.3 && measure - prev.1 <= next.4 + prev.3 {
                                wrapped += 1;
                            }
                        }
                    }
                }
                breaks > 0 && 2 * wrapped >= breaks
            };
            full >= 2
                || (gap_inside
                    && full >= 1
                    && evenly_pitched
                    && coverage.len() >= 2
                    && coverage.iter().all(|&n| n * 2 > y_clusters.len()))
                || (gap_inside
                    && on_lattice
                    && shared >= 2
                    && 2 * shared > y_clusters.len()
                    && !wraps_like_prose())
        };
        if !are_rows {
            result.push(row);
            continue;
        }

        // Sort clusters descending (higher y = top of page in PDF coords, displayed first).
        y_clusters.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a));

        let num_cols = row.cells.len();

        // Build one new row per Y-cluster.
        for &cluster_y in &y_clusters {
            let mut new_row = TableRow::new(row.is_header);
            for ci in 0..num_cols {
                // Collect spans in this cell that belong to this Y-cluster.
                let matching_indices: Vec<usize> = cell_indices[ci]
                    .iter()
                    .copied()
                    .filter(|&idx| {
                        spans
                            .get(idx)
                            .map(|s| {
                                let sy = s.bbox.center().y;
                                // Assign span to nearest cluster.
                                y_clusters
                                    .iter()
                                    .min_by_key(|&&cy| ((sy - cy).abs() * 1000.0) as i32)
                                    .is_some_and(|&nearest| (nearest - cluster_y).abs() < 0.01)
                            })
                            .unwrap_or(false)
                    })
                    .collect();

                let cell_text = extract_cell_text(&matching_indices, spans);
                let mcids: Vec<u32> = matching_indices
                    .iter()
                    .filter_map(|&idx| spans.get(idx).and_then(|s| s.mcid))
                    .collect();

                // Compute bbox from matching spans, fall back to original cell bbox.
                // The cell keeps its own extent across the row — its sides
                // are the column's rules — and takes its height from its
                // lines.
                let cell_bbox = if matching_indices.is_empty() {
                    row.cells[ci].bbox
                } else {
                    let mut b = spans[matching_indices[0]].bbox;
                    for &idx in &matching_indices[1..] {
                        b = b.union(&spans[idx].bbox);
                    }
                    Some(match row.cells[ci].bbox {
                        Some(cb) => crate::geometry::Rect::new(cb.x, b.y, cb.width, b.height),
                        None => b,
                    })
                };

                let cell_spans = matching_indices
                    .iter()
                    .filter_map(|&idx| spans.get(idx).cloned())
                    .collect::<Vec<_>>();

                new_row.cells.push(TableCell {
                    text: cell_text,
                    spans: cell_spans,
                    colspan: row.cells[ci].colspan,
                    rowspan: 1,
                    mcids,
                    bbox: cell_bbox,
                    is_header: row.is_header,
                });
            }
            result.push(new_row);
        }
    }

    result
}

/// Strip form-template numbering and decorative rules from table rows.
///
/// A form template may print a line number in a cell beside its value — `1`
/// and then `$14.60`. Numbering is found from the page, not from the shape of
/// the cell's text: a separate span holding one digit, at the cell's left
/// edge, set apart from the content by a visible gap, in a row whose number
/// is one more than the numbered row above it, at the same x — numbering
/// counts its lines. A cell whose text only
/// *looks* like `digit + space + more` — a note reference fused with a year
/// (`4 2024`), a lakh-grouped amount (`2 50 000`) — is one span, and is data;
/// so is a row of lone digits, and the `-` a statement prints for nil.
///
/// A run of three or more dashes or underscores filling a cell is a rule drawn
/// in text, and is cleared. A row that held only such rules is removed rather
/// than left empty: an empty row splits the table there, and a typewriter
/// totals underline would cut the totals row off. Rows empty on the page are
/// kept, since they are section separators.
pub(super) fn strip_form_numbering_artifacts(table_rows: &mut Vec<TableRow>) {
    // A row is a candidate when the same digit opens two of its cells or
    // more, and half its filled cells: the stray line numbers a form sets
    // beside each field. One cell opening with a digit and a gap — a range
    // "2 5.5", minimum and maximum as two runs — is a value.
    let candidates: Vec<Option<NumberedRow>> = table_rows.iter().map(numbered_row).collect();
    // Numbering counts its lines: the number rises by one from a numbered
    // row to the next, set at the same x. A lone row whose cells happen to
    // open with one digit — a "1 9" range beside a "1 Wages" label — has
    // no such sequence and keeps every digit it shows.
    let listed: Vec<usize> = (0..candidates.len())
        .filter(|&r| candidates[r].is_some())
        .collect();
    let mut numbered = vec![false; table_rows.len()];
    for w in listed.windows(2) {
        let (Some(a), Some(b)) = (&candidates[w[0]], &candidates[w[1]]) else {
            continue;
        };
        if b.digit as u32 == a.digit as u32 + 1 && a.shares_a_number_column_with(b) {
            numbered[w[0]] = true;
            numbered[w[1]] = true;
        }
    }
    for (row, (candidate, numbered)) in table_rows
        .iter_mut()
        .zip(candidates.into_iter().zip(numbered))
    {
        let Some(candidate) = candidate.filter(|_| numbered) else {
            continue;
        };
        let digit = candidate.digit;
        let mut stripped = vec![false; row.cells.len()];
        for (i, rest, _) in candidate.cells {
            let cell = &mut row.cells[i];
            cell.text = rest;
            // The number's run goes with its text, so the cell's runs
            // and its text agree.
            if let Some(at) = cell
                .spans
                .iter()
                .enumerate()
                .filter(|(_, s)| s.text.trim() == digit.to_string())
                .min_by(|a, b| crate::utils::safe_float_cmp(a.1.bbox.x, b.1.bbox.x))
                .map(|(k, _)| k)
            {
                cell.spans.remove(at);
            }
            stripped[i] = true;
        }
        // In a numbered row, a cell holding only the row's number is
        // numbering too. A cell the strip just reduced keeps what is left
        // — the "9" of a range is a value — and so does any other digit.
        for (cell, stripped) in row.cells.iter_mut().zip(stripped) {
            let t = cell.text.trim();
            if !stripped && cell.spans.len() <= 1 && t.chars().eq(std::iter::once(digit)) {
                cell.text.clear();
            }
        }
    }

    let is_rule = |t: &str| t.chars().count() >= 3 && t.chars().all(|c| c == '-' || c == '_');
    table_rows.retain_mut(|row| {
        let empty_on_page = row.cells.iter().all(|c| crate::utils::is_blank(&c.text));
        let mut cleared = false;
        for cell in &mut row.cells {
            if is_rule(cell.text.trim()) {
                cell.text.clear();
                cleared = true;
            }
        }
        empty_on_page || !cleared || row.cells.iter().any(|c| !crate::utils::is_blank(&c.text))
    });
}

/// A row whose cells open with one form line number: the digit, and per
/// numbered cell its index, its text without the number and the number's x.
struct NumberedRow {
    digit: char,
    cells: Vec<(usize, String, f32)>,
    em: f32,
}

impl NumberedRow {
    /// Whether some number of `self` and some number of `other` stand at
    /// one x, within half an em: the column a form prints its numbers in.
    fn shares_a_number_column_with(&self, other: &NumberedRow) -> bool {
        let tol = 0.5 * self.em.max(other.em);
        self.cells
            .iter()
            .any(|a| other.cells.iter().any(|b| (a.2 - b.2).abs() <= tol))
    }
}

/// The row's form line number, when the same digit opens two of its cells
/// or more and half its filled cells (see [`without_numbering`]).
fn numbered_row(row: &TableRow) -> Option<NumberedRow> {
    let mut digit = None;
    let mut em: f32 = 1.0;
    let mut cells = Vec::new();
    for (i, c) in row.cells.iter().enumerate() {
        let Some(d) = numbering_digit(c) else {
            continue;
        };
        let Some(rest) = without_numbering(c) else {
            continue;
        };
        if digit.is_some_and(|first| first != d) {
            return None;
        }
        digit = Some(d);
        let number = c
            .spans
            .iter()
            .min_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x))?;
        em = em.max(number.font_size.abs());
        cells.push((i, rest, number.bbox.x));
    }
    let filled = row
        .cells
        .iter()
        .filter(|c| !crate::utils::is_blank(&c.text))
        .count();
    if cells.len() < 2 || 2 * cells.len() < filled {
        return None;
    }
    Some(NumberedRow {
        digit: digit?,
        cells,
        em,
    })
}

/// The digit opening `cell` as a form line number would (see
/// [`without_numbering`]).
fn numbering_digit(cell: &TableCell) -> Option<char> {
    without_numbering(cell)?;
    let first = cell
        .spans
        .iter()
        .min_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x))?;
    first.text.trim().chars().next()
}

/// The cell's text without its form line number, when the cell has one: a
/// separate span of one digit (1-9) at its left edge, followed on its own line
/// by content at least half an em to its right.
///
/// A number numbers the line it is on. A contour plot's gridlines make cells
/// too, and a label `1` set above and left of a `0.75` is a label of its own:
/// the content it would number has to share its baseline (within half an em)
/// and be the nearest run to its right there.
pub(super) fn without_numbering(cell: &TableCell) -> Option<String> {
    if cell.spans.len() < 2 {
        return None;
    }
    let mut spans: Vec<&TextSpan> = cell.spans.iter().collect();
    spans.sort_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x));
    let number = spans[0];
    let digit = number.text.trim();
    if digit.len() != 1 || !matches!(digit.as_bytes()[0], b'1'..=b'9') {
        return None;
    }
    let em = number.font_size.abs().max(1.0);
    let next = spans[1..]
        .iter()
        .copied()
        .filter(|s| (s.bbox.y - number.bbox.y).abs() <= 0.5 * em)
        .min_by(|a, b| crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x))?;
    let gap = next.bbox.x - (number.bbox.x + number.bbox.width);
    if gap < number.font_size * 0.5 {
        return None;
    }
    let rest = cell.text.trim().strip_prefix(digit)?;
    Some(rest.trim_start().to_string())
}

/// Detect tables from intersections of horizontal and vertical edges, then assign text.
///
/// This is the usual lattice-reading pipeline:
/// `Edges -> Snap/Merge -> Intersections -> Cells -> Table Groups`
pub(super) fn detect_tables_from_intersections(
    spans: &[TextSpan],
    lines: &[crate::elements::PathContent],
    config: &TableDetectionConfig,
) -> Vec<Table> {
    let groups = build_grid_from_lines(lines, spans, config);
    let unruled = unruled_cell_boundaries(lines);
    // The page's rules: rows the grid did not part are parted where one is
    // drawn across them; tables are split at the full-width ones below.
    let (mut h_edges, mut v_edges) = extract_edges(lines);
    snap_and_merge(&mut h_edges);

    let mut tables = Vec::new();
    let mut small = Vec::new();
    for (group_cells, group_spanning, xs, ys, num_cols) in &groups {
        let Some((table_rows, row_cell_span_indices)) = assign_spans_to_intersection_grid_with(
            group_cells,
            group_spanning,
            xs,
            ys,
            *num_cols,
            spans,
            unruled.as_ref(),
        ) else {
            continue;
        };
        let sub_tables = finalize_intersection_tables(
            table_rows,
            &row_cell_span_indices,
            spans,
            config,
            &h_edges,
            *num_cols,
            &mut small,
        );
        tables.extend(sub_tables);
    }
    // A part under the cell minimum is kept where it is a box of the page's
    // rules between the same outer sides as a table kept on the page.
    if !small.is_empty() && !tables.is_empty() {
        let sides: Vec<(f32, f32)> = tables
            .iter()
            .filter_map(|t| t.bbox.map(|b| (b.left(), b.right())))
            .collect();
        let rules = RuleEdges::of(lines);
        tables.extend(
            small
                .into_iter()
                .filter(|t| is_a_section_of_the_frame(t, &sides, &rules)),
        );
    }

    merge_vertically_adjacent_tables(&mut tables);

    // Post-merge: split tables at section dividers — full-width horizontal
    // lines that indicate separate form sections within a single grid.
    // Use merged H-edges (to detect full-width lines) but only snap (do NOT
    // join) V-edges — joining would merge separate per-section V-segments
    // into a single long edge, hiding the section boundary discontinuity.
    snap_edges(&mut v_edges); // snap only, don't join
    tables = split_tables_at_section_dividers(tables, &h_edges, &v_edges, config);

    tables
        .into_iter()
        .map(without_columns_no_cell_begins_at)
        .map(with_row_spans_in_their_first_row)
        .collect()
}

/// `table` with each cell whose box covers several rows written as a table
/// writes a cell spanning rows: in the first row it covers, with those rows
/// as its rowspan, and no cell in its column in the rows below (ISO
/// 32000-1:2008 §14.8.5.7, Table 349 `RowSpan`).
///
/// The grid carries such a cell in the row of its text, beside an empty
/// cell in each other row it covers, through the passes that split and
/// join tables; this is the form it leaves in.
fn with_row_spans_in_their_first_row(mut table: Table) -> Table {
    // Each cell moved is one pass over the table; a table past this many
    // cells keeps the form the grid carried it in — every cell's text still
    // in its row — rather than cost a pass per cell.
    const MAX_CELLS_TO_RESPAN: usize = 5_000;
    if table.rows.iter().map(|r| r.cells.len()).sum::<usize>() > MAX_CELLS_TO_RESPAN {
        return table;
    }
    let row_band = |row: &TableRow| -> Option<(f32, f32)> {
        let b = row
            .cells
            .iter()
            .filter(|c| c.rowspan <= 1)
            .find_map(|c| c.bbox)?;
        Some((b.y.min(b.y + b.height), b.y.max(b.y + b.height)))
    };
    // Cells whose rows hold something in their columns: no span for them.
    let mut kept: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    loop {
        let bands: Vec<Option<(f32, f32)>> = table.rows.iter().map(row_band).collect();
        // The first cell whose box covers another row's band, with the rows.
        let plan = {
            let (placed, _) = table.placements();
            let mut plan: Option<(usize, usize, usize, usize, usize)> = None;
            'find: for (r, row) in placed.iter().enumerate() {
                for (k, &(col, cell)) in row.iter().enumerate() {
                    if cell.rowspan > 1
                        || crate::utils::is_blank(&cell.text)
                        || kept.contains(&(r, col))
                    {
                        continue;
                    }
                    let Some(b) = cell.bbox else { continue };
                    let (lo, hi) = (b.y.min(b.y + b.height), b.y.max(b.y + b.height));
                    let inside = |i: usize| {
                        bands[i].is_some_and(|(a, z)| {
                            let mid = (a + z) / 2.0;
                            mid > lo + SNAP_TOL && mid < hi - SNAP_TOL
                        })
                    };
                    let mut top = r;
                    while top > 0 && inside(top - 1) {
                        top -= 1;
                    }
                    let mut bottom = r;
                    while bottom + 1 < bands.len() && inside(bottom + 1) {
                        bottom += 1;
                    }
                    if bottom > top {
                        plan = Some((r, k, col, top, bottom));
                        break 'find;
                    }
                }
            }
            plan
        };
        let Some((r, k, col, top, bottom)) = plan else {
            return table;
        };
        // The empty cells the spanning one covers in each other row, across
        // every column it spans, read before anything moves.
        let span_cols = col..col + table.rows[r].cells[k].colspan.max(1) as usize;
        let covered: Option<Vec<(usize, Vec<usize>)>> = {
            let (placed, _) = table.placements();
            (top..=bottom)
                .filter(|&row| row != r)
                .map(|row| {
                    let at: Vec<usize> = placed[row]
                        .iter()
                        .enumerate()
                        .filter(|(_, &(c, _))| span_cols.contains(&c))
                        .map(|(i, _)| i)
                        .collect();
                    let empty = at
                        .iter()
                        .all(|&i| crate::utils::is_blank(&placed[row][i].1.text));
                    let whole = at
                        .iter()
                        .map(|&i| placed[row][i].1.colspan.max(1) as usize)
                        .sum::<usize>()
                        == span_cols.len();
                    (empty && whole && !at.is_empty()).then_some((row, at))
                })
                .collect()
        };
        let Some(covered) = covered else {
            // A covered row holds something in the columns: no span.
            kept.insert((r, col));
            continue;
        };
        let mut cell = table.rows[r].cells.remove(k);
        cell.rowspan = (bottom - top + 1) as u32;
        let mut spanning = Some(cell);
        for (row, at) in covered {
            // Remove from the right so the indices still hold.
            for (n, &i) in at.iter().enumerate().rev() {
                if row == top && n == 0 {
                    table.rows[row].cells[i] = spanning.take().expect("placed once");
                } else {
                    table.rows[row].cells.remove(i);
                }
            }
        }
        if let Some(cell) = spanning {
            // The cell's own row is the first it covers.
            table.rows[r].cells.insert(k, cell);
        }
    }
}

/// `table` without the column boundaries none of its cells begins at.
///
/// The intersection grid takes its columns from every cell of a group of
/// touching cells; a table ruled above or below another, with other
/// columns, shares that group until the two are split apart, and keeps the
/// other's boundaries. Where no cell of the table begins, the page draws no
/// rule: the cells there span across it, and it is no column of this table.
fn without_columns_no_cell_begins_at(mut table: Table) -> Table {
    let (placed, width) = table.placements();
    let mut begins = vec![false; width];
    for row in &placed {
        for &(col, _) in row {
            begins[col] = true;
        }
    }
    if begins.iter().all(|&b| b) {
        return table;
    }
    // Each cell's first column, row by row in cell order.
    let starts: Vec<Vec<usize>> = placed
        .iter()
        .map(|row| row.iter().map(|&(col, _)| col).collect())
        .collect();
    for (row, cols) in table.rows.iter_mut().zip(&starts) {
        for (cell, &col) in row.cells.iter_mut().zip(cols) {
            let span = cell.colspan.max(1) as usize;
            let unbegun = (col + 1..col + span).filter(|&c| !begins[c]).count();
            cell.colspan = (span - unbegun) as u32;
        }
    }
    table.col_count = begins.iter().filter(|&&b| b).count();
    table
}

/// Steps 1-4: extract edges, find intersections, build cells, and group them
/// into per-table cell groups with their grid boundaries.
///
/// Returns one `(group_cells, xs, ys, num_cols)` tuple per table group.
fn build_grid_from_lines(
    lines: &[crate::elements::PathContent],
    spans: &[TextSpan],
    config: &TableDetectionConfig,
) -> Vec<(Vec<IntersectionCell>, Vec<bool>, Vec<f32>, Vec<f32>, usize)> {
    // Step 1: Extract and preprocess edges.
    let (mut h_edges, mut v_edges) = extract_edges(lines);
    snap_and_merge(&mut h_edges);
    snap_and_merge(&mut v_edges);

    if h_edges.len() < 2 || v_edges.len() < 2 {
        return Vec::new();
    }

    // Step 2: Find intersections.
    let intersections = find_intersections(&h_edges, &v_edges);

    // Step 2b: When intersections are sparse (< 4), filter out orphan edges
    // that have no plausible counterpart before building the extended grid.
    // This prevents unrelated edges (e.g., decorative lines far from the table)
    // from polluting the grid.
    if intersections.len() < 4 {
        filter_edges_by_reach(&mut h_edges, &mut v_edges);
        if h_edges.len() < 2 || v_edges.len() < 2 {
            return Vec::new();
        }
    }

    // Step 3: Build cells.
    let (cells, spanning) = if intersections.len() >= 4 {
        let c = build_cells_from_ruled_intersections(&intersections, Some((&h_edges, &v_edges)));
        if c.is_empty() {
            // Lines exist but don't form real intersection cells — try extended grid.
            let c = build_extended_grid_cells(&h_edges, &v_edges);
            let none = vec![false; c.len()];
            (c, none)
        } else {
            let (c, spanning, by_rows) =
                merge_cells_across_unruled_rows_by_rows(c, &h_edges, &v_edges, spans);
            let (c, spanning) = without_gaps_between_boxes(c, spanning, &h_edges, &by_rows);
            without_open_gaps_between_tables(c, spanning, &v_edges, spans)
        }
    } else {
        // H and V lines don't physically cross (e.g. Census table: H-lines in
        // header area, V tick marks in data area). Build a virtual grid by
        // projecting all V-line X positions across all H-line Y positions.
        let c = build_extended_grid_cells(&h_edges, &v_edges);
        let none = vec![false; c.len()];
        (c, none)
    };
    if cells.is_empty() {
        return Vec::new();
    }

    // Step 4: Group cells into tables and compute grid boundaries per group.
    let table_groups =
        with_title_bands(group_cells_into_tables_with(&cells, &spanning), &cells, spans, &v_edges);
    let mut result = Vec::new();
    for group in &table_groups {
        let mut group_cells: Vec<IntersectionCell> = group.iter().map(|&i| cells[i]).collect();
        let mut group_spanning: Vec<bool> = group.iter().map(|&i| spanning[i]).collect();

        // Determine unique sorted X and Y boundaries for this table.
        let mut xs: Vec<f32> = Vec::new();
        let mut ys: Vec<f32> = Vec::new();
        for c in &group_cells {
            xs.push(c.x1);
            xs.push(c.x2);
            ys.push(c.y1);
            ys.push(c.y2);
        }
        xs.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        xs.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);
        ys.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        ys.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);

        // An open side: the row rules run on past the outer divider to one x
        // and text stands there — that x is the table's edge, and the band
        // a column of one cell per row.
        // Only a grid of two columns and two rows or more: a lone box or
        // strip is no table to extend.
        if xs.len() >= 3 && ys.len() >= 3 {
            for left in [true, false] {
                let Some((edge, row_lines)) =
                    open_side_edge(&xs, &ys, &h_edges, &v_edges, spans, left)
                else {
                    continue;
                };
                let inner = if left { xs[0] } else { xs[xs.len() - 1] };
                let (x1, x2) = if left { (edge, inner) } else { (inner, edge) };
                // A cell of the band between each two row lines its rules
                // reach: one cell per row of the grid, or one per group of
                // sub-rows where the rows between stop short of the band.
                // A cell over several sub-rows spans them, as the merge of
                // unruled rows makes a cell spanning: the row lines it leaves
                // out stop at its side.
                // The band's text may stand in columns the rules leave open:
                // a cell of each between its gutters.
                let gutters = band_gutters(x1, x2, ys[0], ys[ys.len() - 1], spans);
                let bounds: Vec<f32> = std::iter::once(x1)
                    .chain(gutters.iter().copied())
                    .chain(std::iter::once(x2))
                    .collect();
                group_spanning.resize(group_cells.len(), false);
                for w in row_lines.windows(2) {
                    let spans_rows = ys
                        .iter()
                        .any(|&y| y > w[0] + SNAP_TOL && y < w[1] - SNAP_TOL);
                    for b in bounds.windows(2) {
                        group_cells.push(IntersectionCell {
                            x1: b[0],
                            y1: w[0],
                            x2: b[1],
                            y2: w[1],
                        });
                        group_spanning.push(spans_rows);
                    }
                }
                if left {
                    xs.insert(0, edge);
                } else {
                    xs.push(edge);
                }
                xs.extend(gutters);
                xs.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            }
        }

        // An open end: every column rule runs on past the last row rule to
        // one y and text stands there — that y closes a row of the grid.
        if xs.len() >= 3 && ys.len() >= 2 {
            for bottom in [true, false] {
                let Some(edge) = open_end_edge(&xs, &ys, &h_edges, &v_edges, spans, bottom) else {
                    continue;
                };
                let inner = if bottom { ys[0] } else { ys[ys.len() - 1] };
                let (y1, y2) = if bottom { (edge, inner) } else { (inner, edge) };
                group_spanning.resize(group_cells.len(), false);
                for w in xs.windows(2) {
                    group_cells.push(IntersectionCell {
                        x1: w[0],
                        y1,
                        x2: w[1],
                        y2,
                    });
                    group_spanning.push(false);
                }
                if bottom {
                    ys.insert(0, edge);
                } else {
                    ys.push(edge);
                }
            }
        }

        let num_cols = if xs.len() >= 2 {
            xs.len() - 1
        } else {
            continue;
        };
        if ys.len() < 2 {
            continue;
        }

        if num_cols < config.min_table_columns
            || num_cols > ruled_column_ceiling(config, spans, xs[0], xs[xs.len() - 1])
        {
            continue;
        }

        group_spanning.resize(group_cells.len(), false);
        result.push((group_cells, group_spanning, xs, ys, num_cols));
    }
    result
}

/// Assign text spans to grid cells and build table rows with per-cell span
/// indices. Returns `None` when the grid is degenerate.
#[cfg(test)]
pub(super) fn assign_spans_to_intersection_grid(
    group_cells: &[IntersectionCell],
    xs: &[f32],
    ys: &[f32],
    num_cols: usize,
    spans: &[TextSpan],
) -> Option<(Vec<TableRow>, Vec<Vec<Vec<usize>>>)> {
    assign_spans_to_intersection_grid_with(group_cells, &[], xs, ys, num_cols, spans, None)
}

/// The rules a page draws, to tell where a ruled grid's cell spans columns.
///
/// A cell that spans two columns of a ruled table is one cell: the rule
/// between the columns stops at its top and starts again under it. The
/// intersection grid takes its columns from the rules of the whole table,
/// and the corners above and below such a cell are real junctions, so the
/// grid cut the cell in two at a rule the page does not draw there; each
/// line of the cell's text was dealt to both halves by where its words fell
/// (`A1 example link column` | `span. One two tree four`). ISO 32000-1 leaves
/// a table's structure to the reader for untagged content (Table 337, NOTE
/// 2); lattice table readers build a cell only from edges the page draws.
///
/// `None` where the rules do not cross: a grid projected from rules that
/// never meet (`build_extended_grid_cells`) has no drawn cell sides to read.
pub(super) struct UnruledBoundaries {
    v_edges: Vec<Edge>,
    h_edges: Vec<Edge>,
}

impl UnruledBoundaries {
    /// Whether the page draws no rule at `x` down the band `y_lo..y_hi`: less
    /// than half the band's height is ruled there.
    fn unruled(&self, x: f32, y_lo: f32, y_hi: f32) -> bool {
        let height = y_hi - y_lo;
        if height.is_nan() || height <= 0.0 {
            return false;
        }
        let ruled: f32 = self
            .v_edges
            .iter()
            .filter(|e| (e.coord - x).abs() <= SNAP_TOL)
            .map(|e| (e.end.min(y_hi) - e.start.max(y_lo)).max(0.0))
            .sum();
        ruled < 0.5 * height
    }

    /// Whether the page draws a rule at `y` across `x_lo..x_hi`: nine tenths
    /// of the span or more is ruled there.
    fn ruled_across(&self, y: f32, x_lo: f32, x_hi: f32) -> bool {
        let width = x_hi - x_lo;
        if width.is_nan() || width <= 0.0 {
            return false;
        }
        let ruled: f32 = self
            .h_edges
            .iter()
            .filter(|e| (e.coord - y).abs() <= SNAP_TOL)
            .map(|e| (e.end.min(x_hi) - e.start.max(x_lo)).max(0.0))
            .sum();
        ruled >= 0.9 * width
    }
}

pub(super) fn unruled_cell_boundaries(
    lines: &[crate::elements::PathContent],
) -> Option<UnruledBoundaries> {
    let (mut h_edges, mut v_edges) = extract_edges(lines);
    snap_and_merge(&mut h_edges);
    snap_and_merge(&mut v_edges);
    (find_intersections(&h_edges, &v_edges).len() >= 4)
        .then_some(UnruledBoundaries { v_edges, h_edges })
}

/// The widest gap between two runs that still reads as one line of text,
/// against the larger of the two runs' sizes: wider is a column gap.
const RUN_GAP_EM: f32 = 0.6;

/// Whether the runs dealt to two neighbouring cells of a row, `left` and
/// `right` of the boundary at `x`, read as one block of text across it.
///
/// A spanning cell's text is set with no regard for the column boundary it
/// covers: a run is drawn across it, or a line steps over it a word space
/// apart. Two columns' entries stand apart on every line they share: a
/// table's label and the value beside it are a column gap apart, however
/// long a label runs elsewhere in the row. So the text reads across only
/// where something crosses — a run whose ink lies a quarter em or more on
/// each side of `x`, or a line continuing over it a word space apart — and
/// no line has entries on both sides standing further apart than that.
/// The unruled boundary alone does not decide it: a booktabs table rules
/// its header columns and leaves its body open, and a method name running
/// past the header's rule sits a column gap from the type letter beside it.
fn text_reads_across(left: &[usize], right: &[usize], spans: &[TextSpan], x: f32) -> bool {
    // How far a run's ink must reach past `x` on each side to be drawn
    // across it rather than touching it with a side bearing.
    const CROSSING_EM: f32 = 0.25;
    let em = |i: usize| spans[i].font_size.max(1.0);
    let right_edge = |i: usize| spans[i].bbox.x + spans[i].bbox.width;
    let same_line =
        |a: usize, b: usize| (spans[a].bbox.y - spans[b].bbox.y).abs() <= 0.3 * em(a).max(em(b));
    let crosses = |i: usize| {
        let reach = CROSSING_EM * em(i);
        x - spans[i].bbox.x >= reach && right_edge(i) - x >= reach
    };
    let mut reads_across = false;
    for &a in left {
        // One line at a time: its last run left of the boundary and the
        // first run right of it.
        if left
            .iter()
            .any(|&o| o != a && same_line(o, a) && right_edge(o) > right_edge(a))
        {
            continue;
        }
        let Some(b) = right
            .iter()
            .copied()
            .filter(|&b| same_line(a, b))
            .min_by(|&p, &q| crate::utils::safe_float_cmp(spans[p].bbox.x, spans[q].bbox.x))
        else {
            continue;
        };
        if crosses(a) || crosses(b) {
            reads_across = true;
            continue;
        }
        let gap = spans[b].bbox.x - right_edge(a);
        if gap <= RUN_GAP_EM * em(a).max(em(b)) {
            reads_across = true;
        } else {
            return false;
        }
    }
    reads_across || left.iter().chain(right).any(|&i| crosses(i))
}

/// `assign_spans_to_intersection_grid`, merging the cells of a row across a
/// column boundary the page leaves unruled in that row (see
/// `UnruledBoundaries`) into one cell spanning those columns.
pub(super) fn assign_spans_to_intersection_grid_with(
    group_cells: &[IntersectionCell],
    spanning: &[bool],
    xs: &[f32],
    ys: &[f32],
    num_cols: usize,
    spans: &[TextSpan],
    unruled: Option<&UnruledBoundaries>,
) -> Option<(Vec<TableRow>, Vec<Vec<Vec<usize>>>)> {
    let num_rows = if ys.len() >= 2 {
        ys.len() - 1
    } else {
        return None;
    };

    // Map each cell to a (row, col) position. Finite boundaries in ascending
    // order are searched from the window a cell's edge can fall in; others
    // from the start, as before.
    let (xs_ascending, ys_ascending) = (finite_ascending(xs), finite_ascending(ys));
    let col_of = |x: f32| -> Option<usize> { first_within_tol(xs, num_cols, x, xs_ascending) };
    let row_of = |y: f32| -> Option<usize> { first_within_tol(ys, num_rows, y, ys_ascending) };

    // Cells that span rows (`spanning`: no rule is drawn between the rows,
    // see `merge_cells_across_unruled_rows`) keep their text whole: the cell
    // is in the row its first line is in, and the rows it covers hold empty
    // cells (a table of rectangular rows has no other way to say a cell
    // spans). A cell taller than a row for want of a corner point keeps the
    // row it starts in, as before.
    let boundary_of = |y: f32| -> Option<usize> { first_within_tol(ys, ys.len(), y, ys_ascending) };
    // (first column, first row, last row, the column after its last)
    let mut tall: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut grid_has_cell = vec![vec![false; num_cols]; num_rows];
    // A cell wider than one column of the grid — the grid's columns are the
    // union of every cell's sides in the group, and a table ruled under
    // another with other columns lends it boundaries its own cells do not
    // draw — spans the columns its box covers: the column after its last.
    let mut reach = vec![vec![0usize; num_cols]; num_rows];
    let column_after =
        |x: f32| -> Option<usize> { first_within_tol(xs, xs.len(), x, xs_ascending) };
    for (k, c) in group_cells.iter().enumerate() {
        if let (Some(ci), Some(ri)) = (col_of(c.x1), row_of(c.y1)) {
            match boundary_of(c.y2) {
                Some(top) if spanning.get(k).copied().unwrap_or(false) && top >= ri + 2 => {
                    let after = column_after(c.x2).unwrap_or(ci + 1).clamp(ci + 1, num_cols);
                    tall.push((ci, ri, top - 1, after))
                },
                _ => {
                    grid_has_cell[ri][ci] = true;
                    reach[ri][ci] = column_after(c.x2).unwrap_or(ci + 1).clamp(ci + 1, num_cols);
                },
            }
        }
    }
    // The first row-spanning cell covering each grid position, as the scan
    // of `tall` finds it: filled in `tall`'s order, the first to cover a
    // position keeps it. Spanning cells do not overlap in a drawn grid, so
    // their areas sum to at most the grid's; where malformed ones would make
    // filling the grid cost more than the scans it saves, the scan answers.
    let tall_area: usize = tall
        .iter()
        .map(|(c, a, b, after)| after.saturating_sub(*c) * (b + 1).saturating_sub(*a))
        .sum();
    let first_tall: Option<Vec<Option<usize>>> =
        (!tall.is_empty() && tall_area <= 4 * num_rows * num_cols + 64).then(|| {
            let mut grid = vec![None; num_rows * num_cols];
            for (k, (c, a, b, after)) in tall.iter().enumerate() {
                for r in *a..=(*b).min(num_rows.saturating_sub(1)) {
                    for col in *c..(*after).min(num_cols) {
                        grid[r * num_cols + col].get_or_insert(k);
                    }
                }
            }
            grid
        });
    let tall_covering = |r: usize, c: usize| -> Option<usize> {
        match &first_tall {
            Some(grid) if r < num_rows && c < num_cols => {
                crate::work::add(crate::work::Work::RuleEdges, 1);
                grid[r * num_cols + c]
            },
            _ => {
                crate::work::add(crate::work::Work::RuleEdges, tall.len());
                tall.iter().position(|(tc, a, b, after)| {
                    (*tc..*after).contains(&c) && (*a..=*b).contains(&r)
                })
            },
        }
    };
    // The cell whose box covers column `c` of row `r`.
    let owner = |r: usize, c: usize| -> Option<usize> {
        (0..=c)
            .rev()
            .find(|&o| grid_has_cell[r][o] && reach[r][o] > c)
    };

    // Assign text spans to grid cells based on center point. Prefer the exact
    // interval before applying snap tolerance: expanding every interval makes
    // points near an internal boundary match both neighbours, and `find()`
    // would always bias them into the earlier row or column.
    let mut grid_spans: Vec<Vec<Vec<usize>>> = vec![vec![Vec::new(); num_cols]; num_rows];
    let mut tall_spans: Vec<Vec<usize>> = vec![Vec::new(); tall.len()];
    // Runs in a column of a row where no cell stands: (row, column, run).
    let mut open: Vec<(usize, usize, usize)> = Vec::new();
    for (idx, span) in spans.iter().enumerate() {
        let (cx, cy) = drawn_center(span);
        let col_idx = grid_interval_for_extent(
            cx,
            span.bbox.x,
            span.bbox.x + span.bbox.width,
            xs,
            xs_ascending,
        );
        let row_idx = grid_interval_for_extent(
            cy,
            span.bbox.y.min(span.bbox.y + span.bbox.height),
            span.bbox.y.max(span.bbox.y + span.bbox.height),
            ys,
            ys_ascending,
        );
        if let (Some(ci), Some(ri)) = (col_idx, row_idx) {
            if let Some(k) = tall_covering(ri, ci) {
                tall_spans[k].push(idx);
            } else if let Some(o) = owner(ri, ci) {
                grid_spans[ri][o].push(idx);
            } else {
                open.push((ri, ci, idx));
            }
        }
    }
    // A run that stands where the row draws no cell — beside a row of entry
    // boxes, past the short rule that begins them — is text of the cell its
    // line runs on from: the nearest cell to its left in the row, with only
    // open space between, when the run continues one of that cell's lines.
    // It continues a line when it begins inside the cell and is drawn on
    // across the open boundary (§9.4.4: a run's glyphs go where the text
    // matrix puts them, not where the rules are), or when it stands on the
    // line of a run the cell already reads, a word space or less after it.
    // That cell then spans the open columns up to the run, so the words are
    // read with it and none is lost to a column no cell holds. A run set a
    // column gap away — a stamp in the open space, the value of a row ruled
    // under its first columns only — continues no line of the cell and is
    // left out of it, as before. A column a row-spanning cell covers is not
    // open: the search stops there, and the spanning cell keeps its column.
    let covered_by_tall = |r: usize, c: usize| tall_covering(r, c).is_some();
    // Left to right in each row, so a run joins after the run it follows.
    open.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then(crate::utils::safe_float_cmp(spans[a.2].bbox.x, spans[b.2].bbox.x))
    });
    // A run standing between two cells of its own row, joining neither, is
    // in a cell of that row the page leaves unruled: an unshaded row between
    // shaded ones draws no box, and its cells' corners come only from the
    // rows above and below, where a cell spanning two columns leaves one
    // out. Left out, the run was read after the table while its row read an
    // empty cell in its place. Such a position is a cell when cells of its
    // own row stand on both sides of it, and the rows above and below each
    // have a cell over its column with a side on one of the column's edges,
    // so its sides are the grid's columns; a label between two boxes of a
    // form row, under open space or under a box drawn across the whole
    // form, is not. The positions are decided on the grid as found, before any run
    // joins a cell, and taken after.
    // Whether row `r` has a cell over column `c` one of whose sides is a
    // side of that column: the column's edges are the row's own, not a
    // title or notes box drawn across the whole table.
    let side_over = |r: usize, c: usize| -> bool {
        (0..=c)
            .rev()
            .any(|o| grid_has_cell[r][o] && reach[r][o] > c && (o == c || reach[r][o] == c + 1))
            || tall.iter().any(|&(tc, a, b, after)| {
                (a..=b).contains(&r) && (tc..after).contains(&c) && (tc == c || after == c + 1)
            })
    };
    let cell_between: std::collections::HashSet<(usize, usize)> = open
        .iter()
        .map(|&(ri, ci, _)| (ri, ci))
        .filter(|&(ri, ci)| {
            let standing = |c: usize| grid_has_cell[ri][c] && !covered_by_tall(ri, c);
            ri > 0
                && ri + 1 < num_rows
                && (0..ci).any(standing)
                && (ci + 1..num_cols).any(standing)
                && side_over(ri - 1, ci)
                && side_over(ri + 1, ci)
        })
        .collect();
    let mut taken: Vec<(usize, usize, usize)> = Vec::new();
    for (ri, ci, idx) in open {
        let fits = |s: &TextSpan| {
            s.bbox.x >= xs[ci] - SNAP_TOL && s.bbox.x + s.bbox.width <= xs[ci + 1] + SNAP_TOL
        };
        let between = cell_between.contains(&(ri, ci)) && fits(&spans[idx]);
        let mut owner_col = None;
        for c in (0..ci).rev() {
            if covered_by_tall(ri, c) {
                break;
            }
            if grid_has_cell[ri][c] {
                owner_col = Some(c);
                break;
            }
        }
        let Some(o) = owner_col else {
            if between {
                taken.push((ri, ci, idx));
            }
            continue;
        };
        let run = &spans[idx];
        let em = |s: &TextSpan| s.font_size.max(1.0);
        let begins_inside = run.bbox.x >= xs[o] - SNAP_TOL && run.bbox.x < xs[reach[ri][o]];
        // The cell's runs and the runs already joined to it, in the
        // columns up to and including the run's own.
        let follows_a_run_of_the_cell = (o..=ci)
            .flat_map(|c| grid_spans[ri][c].iter())
            .map(|&j| &spans[j])
            .any(|prev| {
                let gap = run.bbox.x - (prev.bbox.x + prev.bbox.width);
                (prev.bbox.y - run.bbox.y).abs() <= 0.3 * em(prev).max(em(run))
                    && run.bbox.x > prev.bbox.x
                    && gap <= RUN_GAP_EM * em(prev).max(em(run))
            });
        // The open space is the cell's own: the row's rules run across it
        // above and below, its far side is ruled down the row and its near
        // side is not, as a form's cell is drawn round a box inside it.
        // Labels set over a drawing, text in space no rule closes, and a box
        // of its own beside the cell (ruled down its near side, its corner
        // missed by the grid) are not.
        let (from, to) = (xs[reach[ri][o].min(ci)], xs[ci + 1]);
        let enclosed = unruled.is_some_and(|u| {
            u.ruled_across(ys[ri], from, to)
                && u.ruled_across(ys[ri + 1], from, to)
                && !u.unruled(to, ys[ri], ys[ri + 1])
                && u.unruled(from, ys[ri], ys[ri + 1])
        });
        if !enclosed || (!begins_inside && !follows_a_run_of_the_cell) {
            if between && !begins_inside && !follows_a_run_of_the_cell {
                taken.push((ri, ci, idx));
            }
            continue;
        }
        if reach[ri][o] <= ci {
            reach[ri][o] = ci + 1;
        }
        grid_spans[ri][ci].push(idx);
    }
    for (ri, ci, idx) in taken {
        grid_has_cell[ri][ci] = true;
        reach[ri][ci] = ci + 1;
        grid_spans[ri][ci].push(idx);
    }
    // The rows a spanning cell covers, by the row it is written in: its box
    // is the whole cell, so every line of its text is inside a cell of the
    // table and none is read again outside it.
    let mut covers: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    for (k, (ci, first, last, after)) in tall.iter().enumerate() {
        // The row of the cell's first (highest) line.
        let home = tall_spans[k]
            .iter()
            .filter_map(|&i| spans.get(i))
            .map(|s| drawn_center(s).1)
            .max_by(|a, b| crate::utils::safe_float_cmp(*a, *b))
            .and_then(|y| grid_interval_for_point(y, ys))
            .unwrap_or(*last)
            .clamp(*first, *last);
        grid_has_cell[home][*ci] = true;
        reach[home][*ci] = *after;
        grid_spans[home][*ci] = std::mem::take(&mut tall_spans[k]);
        covers.insert((home, *ci), (*first, *last));
    }

    // Build rows sorted top-to-bottom for the table.
    // In PDF coordinates, higher y = higher on page, so sort rows descending by y.
    let mut row_order: Vec<usize> = (0..num_rows).collect();
    row_order.sort_by(|&a, &b| crate::utils::safe_float_cmp(ys[b], ys[a]));

    let mut table_rows = Vec::new();
    // Track span indices per cell alongside table_rows for text-based row splitting.
    let mut row_cell_span_indices: Vec<Vec<Vec<usize>>> = Vec::new();
    for &ri in &row_order {
        let mut row = TableRow::new(false);
        let mut cell_indices_for_row: Vec<Vec<usize>> = Vec::new();
        let mut ci = 0;
        while ci < num_cols {
            if !grid_has_cell[ri][ci] {
                // Still emit empty cell so column count stays consistent.
                row.cells.push(TableCell {
                    text: String::new(),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: Vec::new(),
                    bbox: Some(crate::geometry::Rect::new(
                        xs[ci],
                        ys[ri],
                        xs[ci + 1] - xs[ci],
                        ys[ri + 1] - ys[ri],
                    )),
                    is_header: false,
                });
                cell_indices_for_row.push(Vec::new());
                ci += 1;
                continue;
            }
            // The columns this cell spans: on while the page draws no rule
            // between this column and the next down the row, and the cell's
            // text reads across that boundary as one block (see
            // `text_reads_across`).
            let text_crosses = |c: usize| -> bool {
                text_reads_across(&grid_spans[ri][c - 1], &grid_spans[ri][c], spans, xs[c])
            };
            let mut last = reach[ri][ci].max(ci + 1) - 1;
            while last + 1 < num_cols
                && grid_has_cell[ri][last + 1]
                && unruled.is_some_and(|u| u.unruled(xs[last + 1], ys[ri], ys[ri + 1]))
                && text_crosses(last + 1)
            {
                last += 1;
            }
            let mut members: Vec<usize> = (ci..=last)
                .flat_map(|c| grid_spans[ri][c].iter().copied())
                .collect();
            // The cell's runs in reading order: line by line, each line left
            // to right, as the cell's text is read (`cell_lines`), whatever
            // columns it spans. A row band of each run's box put a run that
            // took a lowered script into itself, its box dropped with the
            // script, after the rest of its line in Markdown and HTML, while
            // the cell's text read it in place. A cell of turned runs is
            // read in its own frame (`turned_cell_text`) and keeps its order.
            let runs: Vec<&TextSpan> = members.iter().map(|&k| &spans[k]).collect();
            if runs.iter().all(|s| {
                let r = s.rotation_degrees.rem_euclid(360.0);
                r < 0.5 || r > 359.5
            }) {
                members = super::cell_lines(&runs)
                    .into_iter()
                    .flatten()
                    .map(|k| members[k])
                    .collect();
            }
            let cell_text = extract_cell_text(&members, spans);
            let mcids: Vec<u32> = members
                .iter()
                .filter_map(|&idx| spans.get(idx).and_then(|s| s.mcid))
                .collect();
            let (low, high) = covers.get(&(ri, ci)).copied().unwrap_or((ri, ri));
            let cell_bbox = crate::geometry::Rect::new(
                xs[ci],
                ys[low],
                xs[last + 1] - xs[ci],
                ys[high + 1] - ys[low],
            );
            let cell_spans = members
                .iter()
                .filter_map(|&idx| spans.get(idx).cloned())
                .collect::<Vec<_>>();

            row.cells.push(TableCell {
                text: cell_text,
                spans: cell_spans,
                colspan: (last - ci + 1) as u32,
                rowspan: 1,
                mcids,
                bbox: Some(cell_bbox),
                is_header: false,
            });
            cell_indices_for_row.push(members);
            ci = last + 1;
        }
        table_rows.push(row);
        row_cell_span_indices.push(cell_indices_for_row);
    }

    Some((table_rows, row_cell_span_indices))
}

/// Return the grid interval containing `point`.
///
/// Internal boundaries are half-open and belong to the interval on their
/// right. Snap tolerance is reserved for points just outside the grid, where
/// there is no neighbouring interval to compete for ownership.
pub(super) fn grid_interval_for_point(point: f32, boundaries: &[f32]) -> Option<usize> {
    let interval_count = boundaries.len().checked_sub(1)?;
    if interval_count == 0 || !point.is_finite() {
        return None;
    }

    if point < boundaries[0] {
        return (boundaries[0] - point <= SNAP_TOL).then_some(0);
    }
    if point > boundaries[interval_count] {
        return (point - boundaries[interval_count] <= SNAP_TOL).then_some(interval_count - 1);
    }

    (0..interval_count).find(|&index| {
        point >= boundaries[index]
            && (point < boundaries[index + 1]
                || (index + 1 == interval_count && point <= boundaries[index + 1]))
    })
}

/// [`grid_interval_for_point`] over boundaries known to be finite and in
/// ascending order: the interval is found by bisection. The interval holding
/// `point` is the one after the last boundary at or before it (internal
/// boundaries belong to the interval on their right), and a point on the last
/// boundary is in the last interval, as the search from the start finds them.
fn grid_interval_for_point_ascending(point: f32, boundaries: &[f32]) -> Option<usize> {
    let interval_count = boundaries.len().checked_sub(1)?;
    if interval_count == 0 || !point.is_finite() {
        return None;
    }
    if point < boundaries[0] {
        return (boundaries[0] - point <= SNAP_TOL).then_some(0);
    }
    if point > boundaries[interval_count] {
        return (point - boundaries[interval_count] <= SNAP_TOL).then_some(interval_count - 1);
    }
    let at_or_before = boundaries.partition_point(|&b| b <= point);
    Some((at_or_before - 1).min(interval_count - 1))
}

/// [`grid_interval_for_point`] for a run's centre, where a centre just outside
/// the grid counts only if the run's own extent `lo..hi` reaches into it: a
/// caption set under a table, its centre a few points below the last rule, is
/// beside the table and not a line of its last row, however small its type.
/// Reaching in means a quarter of the extent or more inside the grid: a run's
/// box is its em, taller than its letters, so a line set just under a rule
/// overlaps it by a sliver its glyphs never touch, and stays outside.
///
/// `ascending` says `boundaries` are finite and in ascending order, where the
/// interval is found by bisection.
fn grid_interval_for_extent(
    centre: f32,
    lo: f32,
    hi: f32,
    boundaries: &[f32],
    ascending: bool,
) -> Option<usize> {
    let interval = if ascending {
        grid_interval_for_point_ascending(centre, boundaries)?
    } else {
        grid_interval_for_point(centre, boundaries)?
    };
    let (first, last) = (boundaries[0], *boundaries.last()?);
    let outside = centre < first || centre > last;
    let inside = hi.min(last) - lo.max(first);
    (!outside || inside >= 0.25 * (hi - lo)).then_some(interval)
}

/// Row splitting, form-artifact stripping, empty-row splitting, and bbox
/// computation. Produces the final `Table` entries for one table group.
fn finalize_intersection_tables(
    table_rows: Vec<TableRow>,
    row_cell_span_indices: &[Vec<Vec<usize>>],
    spans: &[TextSpan],
    config: &TableDetectionConfig,
    h_rules: &[Edge],
    num_cols: usize,
    small: &mut Vec<Table>,
) -> Vec<Table> {
    // Hybrid row splitting: if a row contains text spans at multiple distinct
    // Y positions (no horizontal lines between them), split into sub-rows
    // based on text Y-clustering.
    let mut table_rows =
        split_rows_by_text_positions(table_rows, row_cell_span_indices, spans, config, h_rules);

    // Post-process: strip form template numbering artifacts.
    // Form templates sometimes embed single-digit numbering (e.g. "1", "5") as
    // separate text spans that get concatenated to cell text as a prefix.
    strip_form_numbering_artifacts(&mut table_rows);

    // Split on completely empty rows (same strategy as cluster-based approach).
    let mut tables = Vec::new();
    let mut sub_start = 0;
    while sub_start < table_rows.len() {
        // Skip leading empty rows.
        let row_is_empty = |r: &TableRow| r.cells.iter().all(|c| c.text.is_empty());
        if row_is_empty(&table_rows[sub_start]) {
            sub_start += 1;
            continue;
        }
        let mut sub_end = sub_start + 1;
        while sub_end < table_rows.len() && !row_is_empty(&table_rows[sub_end]) {
            sub_end += 1;
        }
        let sub_rows: Vec<TableRow> = table_rows[sub_start..sub_end].to_vec();
        let filled = filled_grid_positions(&sub_rows);
        // A part of two filled cells or more under the minimum is handed
        // back in `small`: whether it stands as a section of a table kept
        // on the page is known once every group is read.
        if filled >= config.min_table_cells.min(2) {
            // Compute bbox from the cells in this sub-table.
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for r in &sub_rows {
                for c in &r.cells {
                    if let Some(b) = c.bbox {
                        min_x = min_x.min(b.left());
                        min_y = min_y.min(b.top());
                        max_x = max_x.max(b.right());
                        max_y = max_y.max(b.bottom());
                    }
                }
            }
            let sub_bbox = if min_x.is_finite() {
                Some(crate::geometry::Rect::new(min_x, min_y, max_x - min_x, max_y - min_y))
            } else {
                None
            };
            // A ruled table's first row set bold, or larger, over plain rows
            // is its header, as the other table paths read it.
            let mut sub_rows = sub_rows;
            let has_header = first_row_is_styled_header(&sub_rows);
            if has_header {
                sub_rows[0].is_header = true;
                for cell in &mut sub_rows[0].cells {
                    cell.is_header = true;
                }
            }
            let table = Table {
                rows: sub_rows,
                has_header,
                col_count: num_cols,
                bbox: sub_bbox,
                tagged: None,
            };
            if filled >= config.min_table_cells {
                tables.push(table);
            } else {
                small.push(table);
            }
        }
        sub_start = sub_end;
    }
    tables
}

/// The grid positions a table's filled cells cover.
///
/// A cell spanning two columns fills both: a ruled table's size is its grid,
/// whichever of its cells the page draws across a column rule. Counted one
/// per cell, a two-by-two form box whose heading spans both columns held
/// three cells and fell under the minimum, and its rows went to the prose
/// flow out of order.
fn filled_grid_positions(rows: &[TableRow]) -> usize {
    rows.iter()
        .flat_map(|r| r.cells.iter())
        .filter(|c| !c.text.is_empty())
        .map(|c| c.colspan.max(1) as usize)
        .sum()
}

/// Minimum fraction of the table width that an H-edge must span to qualify
/// as a section divider.
const SECTION_DIVIDER_WIDTH_RATIO: f32 = 0.80;

/// Split each table at interior horizontal edges that span nearly the full
/// table width ("section dividers").  Returns a new list of tables where each
/// original table may have been broken into multiple smaller ones.
fn split_tables_at_section_dividers(
    tables: Vec<Table>,
    h_edges: &[Edge],
    v_edges: &[Edge],
    config: &TableDetectionConfig,
) -> Vec<Table> {
    let mut result = Vec::new();
    for table in tables {
        let parts = split_table_at_section_dividers(table, h_edges, v_edges, config);
        result.extend(parts);
    }
    result
}

/// How far, in points, a run may overhang a column boundary and still be
/// read as inside its column.
const CROSS_TOL: f32 = 1.0;

/// Split a single table at section divider lines.
///
/// A section divider is a full-width H-edge at a Y position where few or no
/// V-edges cross through — indicating that the vertical lines stop at that
/// boundary (separate bordered sections stacked vertically).
fn split_table_at_section_dividers(
    table: Table,
    h_edges: &[Edge],
    v_edges: &[Edge],
    config: &TableDetectionConfig,
) -> Vec<Table> {
    let Some(bbox) = table.bbox else {
        return vec![table];
    };
    if table.rows.len() < 2 {
        return vec![table];
    }

    let table_width = bbox.right() - bbox.left();
    if table_width <= 0.0 {
        return vec![table];
    }

    // Collect Y-coordinates of H-edges that qualify as section dividers:
    // - span >= SECTION_DIVIDER_WIDTH_RATIO of the table width
    // - fall within the table's vertical range (not at the very top or bottom)
    // - few V-edges cross through that Y (sections have separate vertical grids)
    let top = bbox.top();
    let bottom = bbox.bottom();
    let margin = 2.0; // pts – ignore edges at the very top/bottom boundary

    // Count how many V-edges (within the table's X-range) cross each candidate Y.
    // V-edges have coord=X, start=minY, end=maxY.
    let table_left = bbox.left();
    let table_right = bbox.right();
    let relevant_v_edges: Vec<&Edge> = v_edges
        .iter()
        .filter(|e| e.coord >= table_left - SNAP_TOL && e.coord <= table_right + SNAP_TOL)
        .collect();

    // The vertical edges by band of their extent: each rule asks only for
    // the edges that reach its height. Every rule read every edge, and a
    // table stroked cell by cell has an edge for every cell's side.
    const EDGE_BAND: f32 = 16.0;
    let v_bands = crate::layout::cell_band_index::CellBandIndex::new(
        relevant_v_edges.iter().map(|v| (v.start, v.end)),
        EDGE_BAND,
    );

    let mut divider_ys: Vec<f32> = Vec::new();
    for edge in h_edges {
        // Edge must overlap the table's horizontal extent significantly.
        let overlap_start = edge.start.max(table_left);
        let overlap_end = edge.end.min(table_right);
        let overlap = overlap_end - overlap_start;
        if overlap < table_width * SECTION_DIVIDER_WIDTH_RATIO {
            continue;
        }
        // Edge must be interior (not the top or bottom border of the table).
        let y = edge.coord;
        if y <= top + margin || y >= bottom - margin {
            continue;
        }
        // Count V-edges that cross through this Y-coordinate (i.e., their
        // vertical span straddles it with clearance on both sides).
        let cross_margin = SNAP_TOL + 1.0;
        // The edges that can cross, end at or start at the rule: their
        // extent reaches within `cross_margin` of `y`, so their bands meet
        // the rule's, a band either side for the rounding. In their order.
        let mut at_rule = v_bands.near(
            v_bands.band(y - cross_margin).saturating_sub(1),
            v_bands.band(y + cross_margin).saturating_add(1),
        );
        at_rule.sort_unstable();
        let at_rule: Vec<&Edge> = at_rule.into_iter().map(|k| relevant_v_edges[k]).collect();
        crate::work::add(crate::work::Work::RuleEdges, at_rule.len() + 1);
        let crossings = at_rule
            .iter()
            .filter(|v| v.start < y - cross_margin && v.end > y + cross_margin)
            .count();
        // A true section divider has no (or very few) V-edges crossing through.
        // Regular grid row boundaries have many V-edges crossing.
        if crossings > 1 {
            continue;
        }
        // The V-edges are only snapped here, not joined, so a rule the
        // columns run through in two pieces — a table whose borders are
        // stroked cell by cell, one vertical segment between each pair of
        // horizontal rules, as a word processor draws them — is crossed by
        // none. Such a rule is not a divider either: the columns above it
        // continue below it. A divider is where the columns change — a form
        // whose sections have their own vertical rules, at their own x.
        //
        // A band that draws no vertical edges of its own — a contents table's
        // unshaded paragraph rows between shaded chapter rows — neither starts
        // nor ends a column: where nothing meets the rule from one side, the
        // columns on that side are the nearest ones beyond the band.
        let ends_above: Vec<f32> = at_rule
            .iter()
            .filter(|v| (v.end - y).abs() <= cross_margin && v.start < y - cross_margin)
            .map(|v| v.coord)
            .collect();
        let starts_below: Vec<f32> = at_rule
            .iter()
            .filter(|v| (v.start - y).abs() <= cross_margin && v.end > y + cross_margin)
            .map(|v| v.coord)
            .collect();
        // The columns met from one side, or — where nothing meets the rule
        // from that side — the nearest ones beyond, with how far beyond.
        let nearest = |side: &[f32], beyond: &dyn Fn(&Edge) -> Option<f32>| -> (Vec<f32>, f32) {
            if !side.is_empty() {
                return (side.to_vec(), 0.0);
            }
            let Some(closest) = relevant_v_edges
                .iter()
                .filter_map(|v| beyond(v))
                .min_by(|a, b| crate::utils::safe_float_cmp(*a, *b))
            else {
                return (Vec::new(), 0.0);
            };
            let xs = relevant_v_edges
                .iter()
                .filter(|v| beyond(v).is_some_and(|d| d - closest <= cross_margin))
                .map(|v| v.coord)
                .collect();
            (xs, closest)
        };
        // Distance from the rule to an edge wholly on each side of it, within
        // the table.
        let (ends_above, band_above) = nearest(&ends_above, &|v: &Edge| {
            (v.end < y - cross_margin && v.end >= top - margin).then_some(y - v.end)
        });
        let (starts_below, band_below) = nearest(&starts_below, &|v: &Edge| {
            (v.start > y + cross_margin && v.start <= bottom + margin).then_some(v.start - y)
        });
        let same_x = |a: &[f32], b: &[f32]| {
            a.iter()
                .all(|x| b.iter().any(|z| (x - z).abs() <= SNAP_TOL))
        };
        // A band without vertical edges is part of the columns only while its
        // text keeps to them: a contents table's unshaded rows set each entry
        // inside a column, where a paragraph between two tables runs across
        // their column boundaries.
        let interior: Vec<f32> = {
            let mut xs = ends_above.clone();
            xs.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            if xs.len() > 2 {
                xs[1..xs.len() - 1].to_vec()
            } else {
                Vec::new()
            }
        };
        let (band_lo, band_hi) = (y - band_above, y + band_below);
        // And only while it holds rows of the table: an empty band between
        // two tables drawn one under the other with the same columns is the
        // gap between two tables, not unshaded rows of one.
        let in_band = |sp: &&TextSpan| {
            let cy = sp.bbox.y + sp.bbox.height / 2.0;
            cy > band_lo && cy < band_hi
        };
        // Rows of the table lay text out across its columns — an entry and
        // its page number — so the band's text has to stand in at least two
        // of them; a lone run in one column is a caption or a section label
        // between two tables. Only a rule with a band beside it asks: the
        // table's runs are gathered for it alone, not for every rule.
        let band_keeps_to_columns = band_above == 0.0 && band_below == 0.0 || {
            let band_spans: Vec<&TextSpan> = table
                .rows
                .iter()
                .flat_map(|r| &r.cells)
                .flat_map(|c| &c.spans)
                .filter(in_band)
                .collect();
            let columns_used = {
                let mut used: Vec<usize> = band_spans
                    .iter()
                    .map(|sp| interior.partition_point(|&x| x <= sp.bbox.x + CROSS_TOL))
                    .collect();
                used.sort_unstable();
                used.dedup();
                used.len()
            };
            columns_used >= 2
                && !band_spans.iter().any(|sp| {
                    interior.iter().any(|&x| {
                        sp.bbox.x < x - CROSS_TOL && sp.bbox.x + sp.bbox.width > x + CROSS_TOL
                    })
                })
        };
        // The columns continue where most of them run on across the rule.
        // A register table divides each register's bits its own way, but
        // keeps its name, bits and reset columns; a form's next section
        // brings columns of its own, sharing one boundary at most.
        // Interior boundaries only: the frame's two sides run on past any
        // divider.
        let interior_of = |xs: &[f32]| -> Vec<f32> {
            xs.iter()
                .copied()
                .filter(|x| *x > table_left + SNAP_TOL && *x < table_right - SNAP_TOL)
                .collect()
        };
        let (inner_above, inner_below) = (interior_of(&ends_above), interior_of(&starts_below));
        let shared = inner_above
            .iter()
            .filter(|x| inner_below.iter().any(|z| (*x - z).abs() <= SNAP_TOL))
            .count();
        let fewer = inner_above.len().min(inner_below.len());
        let most_run_on = shared >= 2 && 2 * shared >= fewer;
        let columns_continue = !ends_above.is_empty()
            && !starts_below.is_empty()
            && ((same_x(&ends_above, &starts_below) && same_x(&starts_below, &ends_above))
                || most_run_on)
            && band_keeps_to_columns;
        if !columns_continue {
            divider_ys.push(y);
        }
    }

    if divider_ys.is_empty() {
        return vec![table];
    }

    divider_ys.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    divider_ys.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);

    // Find which row indices the dividers fall between.
    // A divider Y falls "between row i and row i+1" if it sits between the
    // bottom of row i and the top of row i+1 (with tolerance).
    //
    // Build a list of row bboxes (top, bottom) for matching.
    let row_bounds: Vec<Option<(f32, f32)>> = table
        .rows
        .iter()
        .map(|row| {
            let mut rmin = f32::INFINITY;
            let mut rmax = f32::NEG_INFINITY;
            for c in &row.cells {
                if let Some(b) = c.bbox {
                    rmin = rmin.min(b.top());
                    rmax = rmax.max(b.bottom());
                }
            }
            if rmin.is_finite() {
                Some((rmin, rmax))
            } else {
                None
            }
        })
        .collect();

    // Determine split-after indices: row indices after which to split.
    // A divider at Y should split after the row whose bottom (max Y) is at
    // or near that Y, OR before the row whose top (min Y) is at or near Y.
    // Deal each row to the section its centre falls in. The rows are dealt
    // by position rather than split by index because a table merged from
    // several cell groups — a form whose sections have their own columns —
    // does not list its rows top to bottom.
    let section_of = |bounds: (f32, f32)| -> usize {
        let centre = (bounds.0 + bounds.1) / 2.0;
        divider_ys.iter().filter(|&&dy| dy < centre).count()
    };
    let num_cols = table.col_count;
    let mut sections: Vec<Vec<TableRow>> = vec![Vec::new(); divider_ys.len() + 1];
    for (row, bounds) in table.rows.into_iter().zip(row_bounds.iter()) {
        let section = bounds.map(section_of).unwrap_or(0);
        sections[section].push(row);
    }
    // Emit top to bottom (larger y first), as the rows of a table are read.
    let sub_tables: Vec<Vec<TableRow>> = sections
        .into_iter()
        .rev()
        .filter(|rows| !rows.is_empty())
        .collect();
    if sub_tables.len() < 2 {
        return vec![Table {
            rows: sub_tables.into_iter().flatten().collect(),
            has_header: false,
            col_count: num_cols,
            bbox: Some(bbox),
            tagged: None,
        }];
    }
    let all_rows: Vec<TableRow> = sub_tables.iter().flatten().cloned().collect();

    let mut parts: Vec<(Table, usize)> = Vec::new();
    for sub_rows in sub_tables {
        let filled = filled_grid_positions(&sub_rows);
        // Compute bbox for sub-table.
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for r in &sub_rows {
            for c in &r.cells {
                if let Some(b) = c.bbox {
                    min_x = min_x.min(b.left());
                    min_y = min_y.min(b.top());
                    max_x = max_x.max(b.right());
                    max_y = max_y.max(b.bottom());
                }
            }
        }
        let sub_bbox = if min_x.is_finite() {
            Some(crate::geometry::Rect::new(min_x, min_y, max_x - min_x, max_y - min_y))
        } else {
            None
        };
        parts.push((
            Table {
                rows: sub_rows,
                has_header: false,
                col_count: num_cols,
                bbox: sub_bbox,
                tagged: None,
            },
            filled,
        ));
    }
    let full = |t: &Table| t.bbox.map(|b| (b.left(), b.right()));
    let sides: Vec<(f32, f32)> = parts
        .iter()
        .filter(|(_, filled)| *filled >= config.min_table_cells)
        .filter_map(|(t, _)| full(t))
        .collect();
    let rules = std::cell::OnceCell::new();
    let mut result = Vec::new();
    for (part, filled) in parts {
        let keep = filled >= config.min_table_cells
            || (filled >= 2
                && is_a_section_of_the_frame(
                    &part,
                    &sides,
                    rules.get_or_init(|| RuleEdges::from_edges(h_edges, v_edges)),
                ));
        if keep {
            result.push(part);
        }
    }

    if result.is_empty() {
        // Don't lose data; return original if all sub-tables were too small.
        return vec![Table {
            rows: all_rows,
            has_header: false,
            col_count: num_cols,
            bbox: Some(bbox),
            tagged: None,
        }];
    }

    result
}

/// Whether `part`, a section of a grid under the cell minimum, is kept
/// beside the sections kept with it, whose outer sides are `sides`: it is a
/// box of the page's rules (`rules`) between the same outer sides as one of
/// them, one part of a form the page frames at one width (a box of two
/// labelled cells under a grid of signatures). A bar or a framed line
/// standing alone has no such sibling.
pub(super) fn is_a_section_of_the_frame(
    part: &Table,
    sides: &[(f32, f32)],
    rules: &RuleEdges,
) -> bool {
    part.bbox.is_some_and(|b| {
        sides
            .iter()
            .any(|&(l, r)| (l - b.left()).abs() <= SNAP_TOL && (r - b.right()).abs() <= SNAP_TOL)
    }) && cells_are_ruled_boxes_in(part, rules)
}

/// Maximum vertical gap (in points) between two table bboxes to consider them
/// adjacent and merge them into a single table.
pub(super) const ADJACENT_TABLE_MERGE_GAP: f32 = 20.0;

/// How far apart two fragments' left or right edges may lie and still be
/// fragments of one table: a rule's stroke width, as
/// `consolidate_adjacent_table_fragments` allows.
const MERGE_EDGE_TOLERANCE: f32 = 2.0;

/// Merge tables that are vertically adjacent (small gap between bottom of one
/// and top of another) and are fragments of one grid: the same column count
/// over the same left and right edges. Rows are never padded to fit.
pub(super) fn merge_vertically_adjacent_tables(tables: &mut Vec<Table>) {
    if tables.len() < 2 {
        return;
    }

    // Top of the page first: the highest upper edge in PDF coordinates, where
    // y grows upward (`Rect::top` is the smaller y, the box's lower edge).
    // The fragment above is merged first, so the rows run down the page.
    tables.sort_by(|a, b| {
        let ay = a.bbox.map_or(f32::NEG_INFINITY, |bb| bb.y + bb.height);
        let by = b.bbox.map_or(f32::NEG_INFINITY, |bb| bb.y + bb.height);
        crate::utils::safe_float_cmp(by, ay)
    });

    let mut merged: Vec<Table> = Vec::new();
    for table in tables.drain(..) {
        // Fragments of one table share its columns: the same number, over the
        // same horizontal extent, since they are cut from one grid of rules.
        // Stacked tables that differ in either — an invoice's items and the
        // totals block beneath them — are separate tables, and merging them
        // put values under columns they were never in.
        let should_merge = merged.last().is_some_and(|prev: &Table| {
            if prev.col_count != table.col_count {
                return false;
            }
            match (prev.bbox, table.bbox) {
                (Some(pb), Some(tb)) => {
                    let same_columns = (pb.left() - tb.left()).abs() <= MERGE_EDGE_TOLERANCE
                        && (pb.right() - tb.right()).abs() <= MERGE_EDGE_TOLERANCE;
                    // Vertical gap: distance between bottom of prev and top of current.
                    let gap = (tb.top() - pb.bottom())
                        .abs()
                        .min((pb.top() - tb.bottom()).abs());
                    same_columns && gap <= ADJACENT_TABLE_MERGE_GAP
                },
                _ => false,
            }
        });

        if should_merge {
            let prev = merged.last_mut().unwrap();
            let incoming_rows = table.rows;
            prev.rows.extend(incoming_rows);
            // Update bbox to encompass both.
            if let (Some(pb), Some(tb)) = (prev.bbox, table.bbox) {
                let min_x = pb.left().min(tb.left());
                let min_y = pb.top().min(tb.top());
                let max_x = pb.right().max(tb.right());
                let max_y = pb.bottom().max(tb.bottom());
                prev.bbox =
                    Some(crate::geometry::Rect::new(min_x, min_y, max_x - min_x, max_y - min_y));
            }
            prev.has_header = prev.has_header || table.has_header;
        } else {
            merged.push(table);
        }
    }

    *tables = merged;
}

/// True when the page carries vertical-ruling evidence that should route
/// table detection through the grid pipelines instead of the
/// horizontal-rule-bounded fallback.
///
/// A vertical line counts as RULING evidence only when its drawn bar
/// crosses at least TWO of the horizontal rules: a ruling vertical bounds
/// cells BETWEEN row rules, so it spans from one rule to another (a
/// stroke-width-encoded column bar crosses every row rule of its table).
/// Anything that crosses fewer says nothing about how the page's tables
/// are ruled: an isolated heavy-stroked speck (tick mark, list dash)
/// crosses nothing, and the short dash segments of a decorative dashed
/// BOX border cross at most the one rule their box happens to overlap.
/// Both were disabling the horizontal-rule fallback page-wide, which is
/// precisely what scattered booktabs tables on pages carrying a
/// dash-bordered affiliation box. Rectangles (decomposed into edges) keep
/// their pre-existing veto.
fn has_vertical_ruling_evidence(lines: &[crate::elements::PathContent], h_edges: &[Edge]) -> bool {
    const LINE_AXIS_TOL: f32 = 2.0;
    lines.iter().any(|path| {
        if path.is_horizontal_line(LINE_AXIS_TOL) {
            return false;
        }
        if path.is_vertical_line(LINE_AXIS_TOL) {
            let r = path.rendered_bbox();
            // Count DISTINCT rule levels crossed, not raw edges: one dashed
            // rule is several collinear edges at the same y, and a border
            // "joint" speck sitting on it would otherwise read as crossing
            // two rules while touching only one.
            let mut crossed_ys: Vec<f32> = h_edges
                .iter()
                .filter(|h| {
                    r.y <= h.coord
                        && (r.y + r.height) >= h.coord
                        && (r.x + r.width) >= h.start
                        && r.x <= h.end
                })
                .map(|h| h.coord)
                .collect();
            crossed_ys.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            crossed_ys.dedup_by(|a, b| (*a - *b).abs() <= LINE_AXIS_TOL);
            return crossed_ys.len() >= 2;
        }
        path.is_rectangle()
    })
}

/// Group wide H-edges into x-range-coherent FAMILIES, in emission order,
/// so only rules that could bound the same table ever pair up. This fixes
/// two failure shapes in one move: a page of scattered fraction bars never
/// forms a family (no fake table from unrelated equation rules), and a
/// decorative dashed border whose y-position interleaves a real table's
/// rules lands in its own family instead of splitting the table's rules
/// apart in the adjacent-pair walk (which silently dropped the table on
/// real dash-boxed pages).
pub(super) fn x_coherent_rule_families<'a>(wide: &[&'a Edge]) -> Vec<Vec<&'a Edge>> {
    // A table's boundary rules line up: booktabs top/sub-header/bottom
    // rules share their x-range to within a point (overlap/union ≈ 1.0),
    // while unrelated wide strokes — displayed-equation fraction bars,
    // decorative borders — share at most a common left margin
    // (overlap/union ≲ 0.8 even when x-starts coincide, since widths
    // differ). 0.85 splits the two populations with margin on both sides.
    const X_COHERENCE: f32 = 0.85;

    let mut uf = UnionFind::new(wide.len());
    for i in 0..wide.len() {
        for j in (i + 1)..wide.len() {
            let (a, b) = (wide[i], wide[j]);
            let overlap = a.end.min(b.end) - a.start.max(b.start);
            let union = a.end.max(b.end) - a.start.min(b.start);
            if union > 0.0 && overlap / union >= X_COHERENCE {
                uf.union(i, j);
            }
        }
    }
    // Keyed by union-find root in a BTreeMap, not a HashMap: HashMap iteration
    // order is randomized per process, and the sort below cannot recover from
    // that on its own. Families are grouped by X-RANGE COHERENCE, so `coord`
    // (the Y of a horizontal rule) is not unique across families — two rule
    // families side by side, or a decorative border sharing a table's top-rule
    // Y, tie on `a[0].coord`. `sort_by` is stable, so a tie leaves the input
    // order intact, and with a HashMap that input order is per-process random:
    // the two families then emit their tables in a different order each run,
    // which reorders the rendered table blocks in the assembled page text.
    // The BTreeMap makes the collected order deterministic; the root tiebreak
    // makes the emitted order a total order over the families, so it depends
    // only on page geometry and edge input order. Each family's `Vec` is pushed
    // in ascending `wide` index order, so `a[0]` is still the family's first
    // rule and non-tied pages sort exactly as before (byte-identical).
    let mut families: std::collections::BTreeMap<usize, Vec<&'a Edge>> =
        std::collections::BTreeMap::new();
    for (i, e) in wide.iter().enumerate() {
        families.entry(uf.find(i)).or_default().push(e);
    }
    let mut families: Vec<(usize, Vec<&'a Edge>)> = families.into_iter().collect();
    // The family's leftmost rule start, for the tie-break below.
    let left_edge = |f: &Vec<&'a Edge>| {
        f.iter()
            .map(|e| e.start)
            .fold(f32::INFINITY, |acc, x| if x < acc { x } else { acc })
    };
    families.sort_by(|(root_a, a), (root_b, b)| {
        crate::utils::safe_float_cmp(a[0].coord, b[0].coord)
            // Two families tie on `coord` whenever they share a rule Y — side
            // by side tables under one top rule, or a decorative border level
            // with a table's own. This used to fall through to the union-find
            // root, which traces back to the order the edges arrived in, which
            // is content-stream drawing order. **Drawing order is not a
            // reading-order signal**: a page whose right-hand table happened to
            // be stroked first emitted right before left, deterministically and
            // wrongly, on every run.
            //
            // Minimum x is a reading-order signal for side-by-side tables, and
            // it depends on the page rather than on how the producer sequenced
            // its operators. The root remains as the last resort so the
            // ordering is still total — two families sharing both a rule Y and
            // a left edge are geometrically indistinguishable, and something
            // has to break that or the sort is unstable across processes.
            .then_with(|| crate::utils::safe_float_cmp(left_edge(a), left_edge(b)))
            .then_with(|| root_a.cmp(root_b))
    });
    families.into_iter().map(|(_root, f)| f).collect()
}

/// A two-row candidate whose rows each sit between their own pair of rules.
///
/// Rules around a paragraph — an annotation's underline, a page border, a
/// banner's top and bottom lines — lie above and below the text, never
/// between two of its lines, which is why two rows between rules are taken
/// for prose. A rule between the rows as well, each rule spanning the rows'
/// text, is a table ruled row by row: a booktabs header over its one body
/// row is exactly that (rule, header, rule, row, rule).
fn two_rows_ruled_apart(table: &Table, h_edges: &[Edge]) -> bool {
    if table.rows.len() != 2 {
        return false;
    }
    let centre = |row: &crate::structure::TableRow| -> Option<f32> {
        let ys: Vec<f32> = row
            .cells
            .iter()
            .flat_map(|c| c.spans.iter())
            .map(|s| s.bbox.y + s.bbox.height * 0.5)
            .collect();
        (!ys.is_empty()).then(|| ys.iter().sum::<f32>() / ys.len() as f32)
    };
    let (Some(a), Some(b), Some(bbox)) =
        (centre(&table.rows[0]), centre(&table.rows[1]), table.bbox)
    else {
        return false;
    };
    let (top, bottom) = if a > b { (a, b) } else { (b, a) };
    let spans_text = |e: &&Edge| e.start <= bbox.x + 1.0 && e.end >= bbox.x + bbox.width - 1.0;
    let ruled = |lo: f32, hi: f32| {
        h_edges
            .iter()
            .filter(spans_text)
            .any(|e| e.coord > lo && e.coord < hi)
    };
    let pitch = top - bottom;
    ruled(bottom, top) && ruled(top, top + pitch) && ruled(bottom - pitch, bottom)
}

/// The x-range of a table read between rules, from each rule's x-range, top
/// first. Where the first and last rules span the same x-range (to within
/// [`SNAP_TOL`]) and every rule between them lies within it, they frame the
/// table, and it is as wide as they are: a rule between them may run under a
/// group of columns only, as one under a heading over two value columns
/// starts past the row labels, and narrowed to it the table left its labels
/// out. Rules that frame nothing, as a rule under each line of a contents
/// page, about as long as that line's text, some running past the first and
/// last, leave the table where every rule runs.
pub(super) fn table_x_range(ranges: &[(f32, f32)]) -> (f32, f32) {
    let (Some(&top), Some(&bottom)) = (ranges.first(), ranges.last()) else {
        return (f32::MIN, f32::MAX);
    };
    let frame = (top.0.max(bottom.0), top.1.min(bottom.1));
    let framed = (top.0 - bottom.0).abs() <= SNAP_TOL
        && (top.1 - bottom.1).abs() <= SNAP_TOL
        && ranges
            .iter()
            .all(|&(xs, xe)| xs >= frame.0 - SNAP_TOL && xe <= frame.1 + SNAP_TOL);
    if framed {
        frame
    } else {
        ranges
            .iter()
            .fold((f32::MIN, f32::MAX), |(s, e), &(xs, xe)| (s.max(xs), e.min(xe)))
    }
}

/// Detect tables in regions bounded by horizontal rules (H-lines) when no vertical
/// lines are present.  Groups H-edges by Y-position to find horizontal table
/// boundaries, then runs text-edge detection on the spans within each bounded
/// region.  This is the "H-lines define regions, text defines columns" hybrid.
/// `whole_first`: try each rule family as one table before its bands. Off
/// for the supplementary pass beside grid tables, where a whole-family
/// table would cover the grid's and be dropped, taking the bands' rows
/// with it.
pub(super) fn detect_tables_from_horizontal_rules(
    spans: &[TextSpan],
    h_edges: &[Edge],
    config: &TableDetectionConfig,
    whole_first: bool,
    inside: &[crate::geometry::Rect],
) -> Vec<Table> {
    const Y_SNAP: f32 = 4.0;
    let min_width = min_rule_width(spans);

    // Keep only wide H-edges.
    let wide: Vec<&Edge> = h_edges
        .iter()
        .filter(|e| (e.end - e.start) >= min_width)
        .collect();
    if wide.len() < 2 {
        return Vec::new();
    }

    let families = x_coherent_rule_families(&wide);
    debug_assert!(inside.is_empty() || !whole_first, "boxes are tested on the bands-only read");

    let mut tables = Vec::new();
    // With boxes to test against (no whole-family read is pushed then: that
    // caller asks for bands only), the bands are gathered first: where every
    // one lies inside a box of `inside`, none is searched (below).
    let mut bands: Vec<Vec<TextSpan>> = Vec::new();

    for family in &families {
        // Cluster this family's edges by Y-coordinate (snap within Y_SNAP).
        let mut y_coords: Vec<f32> = Vec::new();
        for e in family {
            let merged = y_coords
                .iter_mut()
                .find(|y| (e.coord - **y).abs() <= Y_SNAP);
            if merged.is_none() {
                y_coords.push(e.coord);
            }
        }
        y_coords.sort_by(|a, b| crate::utils::safe_float_cmp(*b, *a)); // descending (top first in PDF coords)

        if y_coords.len() < 2 {
            continue;
        }

        // For each cluster, compute the X-range (union of the FAMILY's
        // edges in that cluster).
        let x_range_for_y = |target_y: f32| -> (f32, f32) {
            let mut min_x = f32::MAX;
            let mut max_x = f32::MIN;
            for e in family {
                if (e.coord - target_y).abs() <= Y_SNAP {
                    if e.start < min_x {
                        min_x = e.start;
                    }
                    if e.end > max_x {
                        max_x = e.end;
                    }
                }
            }
            (min_x, max_x)
        };

        // Consider adjacent Y-pairs within the family as potential table regions.
        // The rules of one table bound one table. Its columns are found over
        // the whole of it first: a clinical table ruled under its header and
        // between its sections carries a p-Value on one row of each section,
        // and detected band by band each section was a three-row table whose
        // p-Value column, present on one row, fell to the coverage bar and
        // folded into the neighbouring cell. Over the whole table the
        // column stands in its own lane on a third of the rows.
        //
        // A family is cut into tables at a gap between rules several times
        // the median: the running head's rule at the top of the page is
        // x-coherent with the table's but three hundred points above it, and
        // the region between them is the page. Where a group does not read
        // as one table, its bands are tried one by one as before.
        let mut groups: Vec<Vec<f32>> = vec![vec![y_coords[0]]];
        if y_coords.len() >= 3 {
            let mut gaps: Vec<f32> = y_coords.windows(2).map(|w| w[0] - w[1]).collect();
            gaps.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
            let median_gap = gaps[gaps.len() / 2].max(1.0);
            for w in y_coords.windows(2) {
                if w[0] - w[1] > 4.0 * median_gap {
                    groups.push(Vec::new());
                }
                groups.last_mut().unwrap().push(w[1]);
            }
        } else {
            groups[0].extend_from_slice(&y_coords[1..]);
        }
        let mut whole_ranges: Vec<(f32, f32)> = Vec::new();
        for group in groups.iter().filter(|g| whole_first && g.len() >= 3) {
            let (y_top, y_bot) = (group[0], group[group.len() - 1]);
            let ranges: Vec<(f32, f32)> = group.iter().map(|&y| x_range_for_y(y)).collect();
            let (x_start, x_end) = table_x_range(&ranges);
            if x_end - x_start < min_width {
                continue;
            }
            let pad = 2.0;
            let region_spans: Vec<TextSpan> = spans
                .iter()
                .filter(|s| {
                    let c = s.bbox.center();
                    c.y <= y_top + pad
                        && c.y >= y_bot - pad
                        && c.x >= x_start - pad
                        && c.x <= x_end + pad
                })
                .cloned()
                .collect();
            let whole = detect_tables_from_spans(&region_spans, config);
            // The whole is taken only where it holds the region's text, to
            // within two per cent: a table that reads its groups but drops
            // their label rows is not the table, and the bands would have
            // kept the labels.
            let region_chars: usize = region_spans
                .iter()
                .map(|s| s.text.chars().filter(|c| !c.is_whitespace()).count())
                .sum();
            let table_chars: usize = whole
                .iter()
                .flat_map(|t| t.rows.iter())
                .flat_map(|r| r.cells.iter())
                .map(|c| c.text.chars().filter(|c| !c.is_whitespace()).count())
                .sum();
            // A row per band: `n` rules bound `n - 1` bands, so a table
            // ruled above its first row and below each row has one rule
            // more than rows, and a booktabs header over one body row is
            // three rules and two rows.
            if whole.len() == 1
                && whole[0].rows.len() + 1 >= group.len()
                && table_chars * 50 >= region_chars * 49
            {
                tables.extend(whole);
                whole_ranges.push((y_bot, y_top));
            }
        }

        for pair in y_coords.windows(2) {
            let y_top = pair[0];
            let y_bot = pair[1];
            if whole_ranges
                .iter()
                .any(|&(lo, hi)| y_bot >= lo - Y_SNAP && y_top <= hi + Y_SNAP)
            {
                continue;
            }
            // Both H-lines must span significant width and overlap in X.
            let (x1_start, x1_end) = x_range_for_y(y_top);
            let (x2_start, x2_end) = x_range_for_y(y_bot);
            let x_overlap_start = x1_start.max(x2_start);
            let x_overlap_end = x1_end.min(x2_end);
            if x_overlap_end - x_overlap_start < min_width {
                continue;
            }

            // Collect spans within this Y-range and X-range (with small padding).
            let pad = 2.0;
            let mut region_spans: Vec<TextSpan> = Vec::new();
            let mut outside_width = 0.0f32;
            let mut inside_width = 0.0f32;
            for s in spans {
                let cy = s.bbox.center().y;
                if cy > y_top + pad || cy < y_bot - pad {
                    continue;
                }
                let cx = s.bbox.center().x;
                if cx >= x_overlap_start - pad && cx <= x_overlap_end + pad {
                    inside_width += s.bbox.width.max(0.0);
                    region_spans.push(s.clone());
                } else {
                    outside_width += s.bbox.width.max(0.0);
                }
            }

            if region_spans.is_empty() {
                continue;
            }

            // A pair of rules bounds a table only if the band's text is
            // horizontally CONTAINED by the rules: a table's boundary
            // rules span the rows they rule, while a fraction bar floats
            // inside surrounding math that continues to its left and
            // right (relation symbols, equation numbers). X-range-coherent
            // vinculums from an aligned multi-step derivation pass the
            // family check above, but the text spilling past the bars
            // gives them away — when a third of the band's text mass lies
            // outside the rules, they don't bound anything. (Division-free
            // so a band of zero-width spans compares 0 > 0 instead of
            // taking a NaN branch.)
            if outside_width > (outside_width + inside_width) * 0.3 {
                continue;
            }

            // Letter-spaced monospace guard: framed code and console
            // listings (zines, technical reports) draw each glyph on a
            // terminal-font grid, so the band's "words" are mostly single
            // characters whose aligned x positions look exactly like
            // column boundaries — identifiers shatter into single letters
            // (`s e g f a u l t`), addresses into single digits
            // (`0 0 : 1 4`). A real table's cells are words and numbers:
            // one-third single LETTERS or one-half single characters of
            // any kind is spread-out text, not a grid. (The digit
            // threshold is the looser of the two so genuine single-digit
            // table columns, which sit among multi-char label cells, stay
            // under it.)
            let word_count = region_spans.len();
            let mut single_any = 0usize;
            let mut single_alpha = 0usize;
            for rs in &region_spans {
                let mut chars = rs.text.trim().chars();
                if let (Some(c), None) = (chars.next(), chars.next()) {
                    single_any += 1;
                    if c.is_alphabetic() {
                        single_alpha += 1;
                    }
                }
            }
            if word_count > 0 && (single_alpha * 3 >= word_count || single_any * 2 >= word_count) {
                continue;
            }

            if inside.is_empty() {
                // Searched where they are found, so a band's tables stand in
                // the order they always did among the whole-family reads.
                crate::work::add(crate::work::Work::RuleBandDetections, 1);
                let mut detected = detect_tables_from_spans(&region_spans, config);
                tables.append(&mut detected);
            } else {
                bands.push(region_spans);
            }
        }
    }
    // A band's table is drawn from the band's runs, so its box lies within
    // their extent. Where every band's runs have a size and their extent
    // lies inside one of `inside`'s boxes, every band's table lies inside
    // it too, and a caller dropping a band a box covers drops them all:
    // none is searched.
    let within = |band: &[TextSpan]| {
        if band
            .iter()
            .any(|s| !(s.bbox.width > 0.0 && s.bbox.height > 0.0))
        {
            return false;
        }
        let (x0, y0, x1, y1) = band.iter().fold(
            (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
            |(x0, y0, x1, y1), s| {
                (
                    x0.min(s.bbox.x),
                    y0.min(s.bbox.y),
                    x1.max(s.bbox.x + s.bbox.width),
                    y1.max(s.bbox.y + s.bbox.height),
                )
            },
        );
        inside
            .iter()
            .any(|b| b.x <= x0 && b.y <= y0 && x1 <= b.x + b.width && y1 <= b.y + b.height)
    };
    if !inside.is_empty() && bands.iter().all(|b| within(b)) {
        // What the skip stands on, checked where assertions are on: every
        // band's table is one the caller drops as covered by a box of
        // `inside` (most of its height overlapped, its measure crossed).
        #[cfg(debug_assertions)]
        for band in &bands {
            for t in detect_tables_from_spans(band, config) {
                debug_assert!(
                    t.bbox.is_none_or(|bb| inside.iter().any(|lb| {
                        let overlap = (lb.y + lb.height).min(bb.y + bb.height) - lb.y.max(bb.y);
                        overlap > 0.5 * bb.height
                            && lb.x < bb.x + bb.width
                            && bb.x < lb.x + lb.width
                    })),
                    "a band's table outside the boxes its runs lie in: {:?}",
                    t.bbox
                );
            }
        }
        return Vec::new();
    }
    for region_spans in &bands {
        crate::work::add(crate::work::Work::RuleBandDetections, 1);
        let mut detected = detect_tables_from_spans(region_spans, config);
        tables.append(&mut detected);
    }

    // Two families can bracket the same text — a dash-bordered decorative
    // box drawn around (or through) a ruled table gives both the box's
    // border family and the table's rule family a region over the same
    // rows, and each detects its own copy. Keep the TIGHTER detection when
    // two overlap: the looser region also swallows neighbouring lines
    // (footnotes, captions) as junk rows.
    let mut keep: Vec<bool> = vec![true; tables.len()];
    for i in 0..tables.len() {
        for j in (i + 1)..tables.len() {
            if !keep[i] || !keep[j] {
                continue;
            }
            let (Some(a), Some(b)) = (tables[i].bbox, tables[j].bbox) else {
                continue;
            };
            let ov_w = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
            let ov_h = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);
            if ov_w <= 0.0 || ov_h <= 0.0 {
                continue;
            }
            let ov_area = ov_w * ov_h;
            let min_area = (a.width * a.height).min(b.width * b.height);
            if min_area > 0.0 && ov_area / min_area > 0.5 {
                // Overlapping duplicates: drop the larger (looser) one.
                if a.width * a.height >= b.width * b.height {
                    keep[i] = false;
                } else {
                    keep[j] = false;
                }
            }
        }
    }
    let mut it = keep.iter();
    tables.retain(|_| *it.next().unwrap_or(&true));

    tables
}

/// Whether a detected table is the tick labels of several boxed regions —
/// the plots of a figure — rather than a table.
///
/// A row of framed plots puts five short numbers down the left edge of each
/// frame on the same rows across the row; the grid reads the frames' edges
/// as rules and the labels between them as cells, and `.md` emitted a
/// 12 × 5 table of tick marks. Their frames tell them apart: a table's cells
/// are not boxed a column at a time. The table is declined when two or more
/// rectangles of the page, each at least three rows tall, hold runs from
/// three or more of its rows,
/// inside them or within an em and a half of their edge — axis labels stand
/// just outside their frame — a filled box with no outline and one of the
/// table's runs inside it is a shaded cell or band, and a box sharing a side
/// with another is one of a grid's boxes, not a frame. A rectangle that holds every run with its
/// sides on the table's (a bordered table's border) keeps the table; one
/// standing well apart from it (a figure's outer frame) is not counted, nor
/// one that spans the table's width (a shaded row band holds one row's
/// cells and is not a frame).
pub(crate) fn labels_of_boxed_regions(
    table: &Table,
    lines: &[crate::elements::PathContent],
) -> bool {
    const MIN_FRAME_SIDE: f32 = 20.0;
    const MIN_ROWS_PER_FRAME: usize = 3;
    // (row index, run)
    let runs: Vec<(usize, &TextSpan)> = table
        .rows
        .iter()
        .enumerate()
        .flat_map(|(ri, r)| {
            r.cells
                .iter()
                .flat_map(move |c| c.spans.iter().map(move |s| (ri, s)))
        })
        .filter(|(_, s)| !crate::utils::is_blank(&s.text))
        .collect();
    if runs.is_empty() || table.rows.len() < MIN_ROWS_PER_FRAME {
        return false;
    }
    let table_width = table.bbox.map(|b| b.width).unwrap_or(f32::MAX);
    // A frame is many rows tall; a cell's own border rectangle — a
    // producer that strokes every cell as a `re` — is one row tall, and its
    // margin would reach the rows beside it.
    let row_height = {
        let mut heights: Vec<f32> = runs
            .iter()
            .map(|(_, s)| s.bbox.height.max(s.font_size))
            .collect();
        heights.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        heights[heights.len() / 2].max(1.0)
    };
    let min_frame_height = (3.0 * row_height).max(MIN_FRAME_SIDE);
    // The boxes tall enough to frame a plot. Boxes that share a side with
    // another — a table's column boxes, tiling its grid — are the grid's own;
    // the frames of a figure's plots stand apart, their labels between them.
    let tall: Vec<&crate::elements::PathContent> = lines
        .iter()
        .filter(|p| p.is_rectangle())
        .filter(|p| p.bbox.width >= MIN_FRAME_SIDE && p.bbox.height >= min_frame_height)
        .collect();
    // Sides by coordinate, in buckets two snap tolerances wide: a box looks
    // only at the boxes whose sides fall in its own sides' buckets, so the
    // check stays linear in the page's boxes, not quadratic.
    let bucket = |v: f32| (v / (2.0 * SNAP_TOL)).floor() as i64;
    let mut sides: [HashMap<i64, Vec<usize>>; 4] = Default::default();
    for (i, p) in tall.iter().enumerate() {
        let b = p.bbox;
        for (side, v) in [b.x, b.x + b.width, b.y, b.y + b.height]
            .into_iter()
            .enumerate()
        {
            sides[side].entry(bucket(v)).or_default().push(i);
        }
    }
    let near = |u: f32, v: f32| (u - v).abs() <= 2.0 * SNAP_TOL;
    // Whether box `i` shares a side with another: its right side on one's
    // left, its left on one's right, its top on one's bottom, or its bottom
    // on one's top.
    let abuts_another = |i: usize| {
        let a = tall[i].bbox;
        let probes = [
            (0, a.x + a.width, true),
            (1, a.x, true),
            (2, a.y + a.height, false),
            (3, a.y, false),
        ];
        probes.iter().any(|&(side, v, across)| {
            let k = bucket(v);
            (k - 1..=k + 1).any(|key| {
                sides[side].get(&key).is_some_and(|ids| {
                    ids.iter().any(|&j| {
                        let z = tall[j].bbox;
                        let edge = [z.x, z.x + z.width, z.y, z.y + z.height][side];
                        // The whole side is shared: boxes side by side stand
                        // on one top and one bottom, stacked boxes on one
                        // left and one right — a grid's tiling, not boxes of a
                        // drawing that merely touch.
                        j != i
                            && near(v, edge)
                            && if across {
                                near(a.y, z.y) && near(a.y + a.height, z.y + z.height)
                            } else {
                                near(a.x, z.x) && near(a.x + a.width, z.x + z.width)
                            }
                    })
                })
            })
        })
    };
    // The table's cells' boxes by corner, for a constant-time look-up of a
    // box drawn on one of them.
    let corner = |x: f32, y: f32| (bucket(x), bucket(y));
    let mut cell_boxes: HashMap<(i64, i64), Vec<crate::geometry::Rect>> = HashMap::new();
    for cb in table
        .rows
        .iter()
        .flat_map(|r| r.cells.iter())
        .filter_map(|c| c.bbox)
    {
        cell_boxes.entry(corner(cb.x, cb.y)).or_default().push(cb);
    }
    let mut frames = 0usize;
    for (i, path) in tall.iter().enumerate() {
        let b = path.bbox;
        if abuts_another(i) {
            continue;
        }
        // A box drawn on one of the table's own cells — a shaded cell, its
        // fill on the cell's rules — is the cell, not a frame around a
        // figure's labels.
        let (kx, ky) = corner(b.x, b.y);
        let on_a_cell = (kx - 1..=kx + 1).any(|x| {
            (ky - 1..=ky + 1).any(|y| {
                cell_boxes.get(&(x, y)).is_some_and(|cbs| {
                    cbs.iter().any(|cb| {
                        near(cb.x, b.x)
                            && near(cb.x + cb.width, b.x + b.width)
                            && near(cb.y, b.y)
                            && near(cb.y + cb.height, b.y + b.height)
                    })
                })
            })
        });
        if on_a_cell {
            continue;
        }
        let beside = |s: &TextSpan| {
            let margin = 1.5 * s.font_size.max(1.0);
            let sb = &s.bbox;
            sb.x - margin < b.x + b.width
                && sb.x + sb.width + margin > b.x
                && sb.y - margin < b.y + b.height
                && sb.y + sb.height + margin > b.y
        };
        let held: Vec<usize> = runs
            .iter()
            .filter(|(_, s)| beside(s))
            .map(|(ri, _)| *ri)
            .collect();
        // A box around every run: a bordered table's border, its sides on
        // the table's own — the table is bordered, not plots; or the frame of
        // a whole figure, standing apart from the labels read as a table —
        // no frame of one plot.
        if held.len() == runs.len() {
            let on_the_table = table.bbox.is_some_and(|t| {
                let near = |a: f32, z: f32| (a - z).abs() <= 2.0 * row_height;
                near(t.x, b.x)
                    && near(t.x + t.width, b.x + b.width)
                    && near(t.y, b.y)
                    && near(t.y + t.height, b.y + b.height)
            });
            if on_the_table {
                return false;
            }
            continue;
        }
        if b.width >= 0.8 * table_width {
            continue;
        }
        // A plot's labels — its scale's values, its title — stand just
        // outside its frame, and the table read from them has no run inside
        // one; a filled box with no outline, as tall as the lines of the
        // table's it holds, is a shaded cell or a band behind text, not a
        // plot's frame. (A stroked box with labels in it — a diagram's
        // block — or a filled plot panel still is.)
        let inside: Vec<&TextSpan> = runs
            .iter()
            .map(|(_, s)| *s)
            .filter(|s| {
                let (cx, cy) = (s.bbox.x + s.bbox.width / 2.0, s.bbox.y + s.bbox.height / 2.0);
                cx > b.x && cx < b.x + b.width && cy > b.y && cy < b.y + b.height
            })
            .collect();
        // Shading is as tall as the lines it lies behind, a line of padding
        // at most beside them; a filled plot panel stands far taller than
        // the few labels inside it.
        let as_tall_as_its_lines = || {
            let em = inside
                .iter()
                .map(|s| s.font_size.abs())
                .fold(1.0f32, f32::max);
            let mut ys: Vec<f32> = inside.iter().map(|s| s.bbox.y).collect();
            ys.sort_by(|a, z| crate::utils::safe_float_cmp(*a, *z));
            ys.dedup_by(|a, z| (*a - *z).abs() <= 0.5 * em);
            b.height <= (ys.len() + 1) as f32 * 1.5 * em
        };
        if !inside.is_empty() && path.stroke_color.is_none() && as_tall_as_its_lines() {
            continue;
        }
        let mut rows = held;
        rows.sort_unstable();
        rows.dedup();
        if rows.len() >= MIN_ROWS_PER_FRAME {
            frames += 1;
        }
    }
    frames >= 2
}

/// The edges at a coordinate (within [`SNAP_TOL`]), by binary search over
/// edges sorted by coordinate: a question about one rule line looks at the
/// edges on that line, not at every edge of the page.
fn edges_at(sorted: &[Edge], coord: f32) -> &[Edge] {
    let lo = sorted.partition_point(|e| e.coord < coord - SNAP_TOL);
    let hi = sorted.partition_point(|e| e.coord <= coord + SNAP_TOL);
    &sorted[lo..hi.max(lo)]
}

/// `edges` sorted by coordinate, non-finite ones left out, for [`edges_at`].
fn sorted_by_coord(edges: &[Edge]) -> Vec<Edge> {
    let mut v: Vec<Edge> = edges
        .iter()
        .filter(|e| e.coord.is_finite() && e.start.is_finite() && e.end.is_finite())
        .copied()
        .collect();
    v.sort_by(|a, b| crate::utils::safe_float_cmp(a.coord, b.coord));
    v
}

/// A page's rules as snapped and joined edges, built once for the questions
/// asked of every table on the page.
pub(crate) struct RuleEdges {
    h: Vec<Edge>,
    v: Vec<Edge>,
    /// The page's own vertical edges, joined: the ones a grid search
    /// takes (junction dividers are read only for the box test).
    own_v: usize,
}

impl RuleEdges {
    pub(crate) fn of(lines: &[crate::elements::PathContent]) -> Self {
        let (mut h, mut v) = extract_edges(lines);
        let dividers = junction_dividers(&h, &v, None);
        snap_and_merge(&mut h);
        let mut own = v.clone();
        snap_and_merge(&mut own);
        let own_v = own.len();
        v.extend(dividers);
        snap_and_merge(&mut v);
        Self {
            h: sorted_by_coord(&h),
            v: sorted_by_coord(&v),
            own_v,
        }
    }

    /// The rules of `h` and `v`, already snapped and joined: the page's own
    /// edges, with no junction dividers.
    pub(super) fn from_edges(h: &[Edge], v: &[Edge]) -> Self {
        Self {
            h: sorted_by_coord(h),
            v: sorted_by_coord(v),
            own_v: v.len(),
        }
    }

    /// How many grid positions the rules make: horizontal edges times
    /// vertical ones, the size every grid search over them is measured in.
    /// The vertical ones counted are the page's own, the ones a search
    /// takes.
    pub(crate) fn grid_size(&self) -> usize {
        self.h.len().saturating_mul(self.own_v)
    }
}

/// Whether a vertical rule runs down `x` over at least 0.8 of `y0..y1`.
fn side_drawn(edges: &RuleEdges, x: f32, y0: f32, y1: f32) -> bool {
    let sum: f32 = edges_at(&edges.v, x)
        .iter()
        .map(|e| (e.end.min(y1) - e.start.max(y0)).max(0.0))
        .sum();
    y1 > y0 && sum >= 0.8 * (y1 - y0)
}

/// Whether a horizontal rule runs along `y` over at least 0.8 of `x0..x1`.
fn rule_drawn(edges: &RuleEdges, y: f32, x0: f32, x1: f32) -> bool {
    let sum: f32 = edges_at(&edges.h, y)
        .iter()
        .map(|e| (e.end.min(x1) - e.start.max(x0)).max(0.0))
        .sum();
    x1 > x0 && sum >= 0.8 * (x1 - x0)
}

/// `table` without a band at its top or its foot that the page left open:
/// one cell across all its columns with no rule down either of its sides,
/// a line of text set in the gap between two ruled blocks rather than a
/// box of the one below or above it. `None` when neither edge row is one.
pub(super) fn without_an_open_band_at_its_edge(table: &Table, edges: &RuleEdges) -> Option<Table> {
    if table.rows.len() < 2 {
        return None;
    }
    let open_band = |row: &crate::structure::table_extractor::TableRow| {
        let [cell] = row.cells.as_slice() else {
            return false;
        };
        let Some(b) = cell.bbox else {
            return false;
        };
        let (x0, x1) = (b.x.min(b.x + b.width), b.x.max(b.x + b.width));
        let (y0, y1) = (b.y.min(b.y + b.height), b.y.max(b.y + b.height));
        cell.colspan as usize >= table.col_count
            && !side_drawn(edges, x0, y0, y1)
            && !side_drawn(edges, x1, y0, y1)
    };
    let last = table.rows.len() - 1;
    let drop = if open_band(&table.rows[0]) {
        0
    } else if open_band(&table.rows[last]) {
        last
    } else {
        return None;
    };
    let mut kept = table.clone();
    kept.rows.remove(drop);
    let cells = kept
        .rows
        .iter()
        .flat_map(|r| r.cells.iter())
        .filter_map(|c| c.bbox);
    kept.bbox = cells
        .map(|b| {
            crate::geometry::Rect::from_points(
                b.x.min(b.x + b.width),
                b.y.min(b.y + b.height),
                b.x.max(b.x + b.width),
                b.y.max(b.y + b.height),
            )
        })
        .reduce(|a, b| a.union(&b));
    Some(kept)
}

/// Whether `table` is one row of boxes the page closes on all four sides,
/// two of them filled at least: a box drawn with a divider is a row of
/// cells (§14.8.4.3.4), whatever stands above or below it.
pub(super) fn is_one_row_of_closed_boxes(table: &Table, edges: &RuleEdges) -> bool {
    let [row] = table.rows.as_slice() else {
        return false;
    };
    row.cells.len() >= 2
        && row
            .cells
            .iter()
            .filter(|c| !crate::utils::is_blank(&c.text))
            .count()
            >= 2
        && row.cells.iter().all(|c| {
            let Some(b) = c.bbox else {
                return false;
            };
            let (x0, x1) = (b.x.min(b.x + b.width), b.x.max(b.x + b.width));
            let (y0, y1) = (b.y.min(b.y + b.height), b.y.max(b.y + b.height));
            side_drawn(edges, x0, y0, y1)
                && side_drawn(edges, x1, y0, y1)
                && rule_drawn(edges, y0, x0, x1)
                && rule_drawn(edges, y1, x0, x1)
        })
}

/// Whether every cell of `table` is a box of drawn rules: a rule runs along
/// each of its four sides. Such a table is a lattice, and its rules make its
/// cells (ISO 32000-1:2008 §8.5.3 strokes and fills draw the rules; a table
/// is rows of cells, §14.8.4.3.4). What its cells say does not unmake it —
/// the checks that tell a grid of aligned words from prose are for tables
/// read from text alone, as lattice table readers keep every ruled grid.
///
/// The grid is a lattice only where its own rules divide it — an inner side
/// of one of its cells drawn the cell's height — in two dimensions, two rows
/// at least, or one row that is not a strip ([`reads_as_a_strip`]): a
/// scale's values set on its ticks, or words boxed within a line of text.
/// Its cells hold what a table holds: two filled cells at least, and half
/// of them; an empty grid (graph paper, a form's comb of boxes) is drawing,
/// not a table. And its boxes are cells, not frames around rows of lines
/// ([`frames_rows_of_lines`]). `edges` are the page's rules, built once
/// ([`RuleEdges::of`]).
///
/// A cell with no rule along its top or foot is a line of a band the row
/// split cut into its lines, and its box is that band, closed by the rules
/// beyond it. Such a band counts where it holds two rows or more written in
/// two columns or more, and where the page rules the body across the table:
/// two rules or more, each one stroke over most of its width. A framed
/// paragraph is one column's lines; panels set side by side, each ruled by
/// its own gridlines, have no stroke across them.
pub(crate) fn cells_are_ruled_boxes_in(table: &Table, edges: &RuleEdges) -> bool {
    crate::work::add(crate::work::Work::RuledBoxTests, 1);
    let covered = |edges: &[Edge], coord: f32, a: f32, b: f32| {
        let len = b - a;
        let sum: f32 = edges_at(edges, coord)
            .iter()
            .map(|e| (e.end.min(b) - e.start.max(a)).max(0.0))
            .sum();
        len > 0.0 && sum >= 0.8 * len
    };
    // The table's two outer sides may be left open — its row rules run out
    // to the edge, where no vertical is drawn — and its cells there are
    // still boxes of the rules: the rules above and below close them.
    let (left_edge, right_edge) = table
        .rows
        .iter()
        .flat_map(|r| r.cells.iter())
        .filter_map(|c| c.bbox)
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, r), b| {
            (l.min(b.x.min(b.x + b.width)), r.max(b.x.max(b.x + b.width)))
        });
    let outer = |x: f32| (x - left_edge).abs() <= SNAP_TOL || (x - right_edge).abs() <= SNAP_TOL;
    // The nearest rule across `x0..x1` at or beyond `y` going `down` (to
    // lower coordinates) or up: where a column's cells, split a line a row,
    // reach the rule that closes the band they were cut from.
    let rule_beyond = |y: f32, x0: f32, x1: f32, down: bool| -> Option<f32> {
        let found = |e: &Edge| covered(&edges.h, e.coord, x0, x1).then_some(e.coord);
        if down {
            let end = edges.h.partition_point(|e| e.coord <= y + SNAP_TOL);
            edges.h[..end].iter().rev().find_map(found)
        } else {
            let start = edges.h.partition_point(|e| e.coord < y - SNAP_TOL);
            edges.h[start..].iter().find_map(found)
        }
    };
    let (mut cells, mut filled, mut inner_drawn, mut walked) = (0usize, 0usize, false, false);
    // The bands cells reached beyond their own sides, and each cell's row,
    // height (its centre) and, written, where it stands across.
    let mut reached: Vec<(f32, f32)> = Vec::new();
    let mut placed: Vec<(usize, f32, Option<f32>)> = Vec::new();
    for (row, cell) in table
        .rows
        .iter()
        .enumerate()
        .flat_map(|(k, r)| r.cells.iter().map(move |c| (k, c)))
    {
        let Some(b) = cell.bbox else {
            return false;
        };
        let (x0, x1) = (b.x.min(b.x + b.width), b.x.max(b.x + b.width));
        let (mut y0, mut y1) = (b.y.min(b.y + b.height), b.y.max(b.y + b.height));
        let written = !crate::utils::is_blank(&cell.text);
        placed.push((row, (y0 + y1) / 2.0, written.then_some(x0)));
        // A side with no rule along it continues the band the page drew:
        // the cell is a line of a band cut into its lines, and the band is
        // the box, closed by the nearest rules across the cell's width.
        if !(covered(&edges.h, y0, x0, x1) && covered(&edges.h, y1, x0, x1)) {
            let (Some(low), Some(high)) =
                (rule_beyond(y0, x0, x1, true), rule_beyond(y1, x0, x1, false))
            else {
                return false;
            };
            // A cell whose own text crosses a rule is two bands merged, not
            // a line of one band.
            if rule_beyond(y0 + 2.0 * SNAP_TOL, x0, x1, false).is_some_and(|r| r < y1 - SNAP_TOL) {
                return false;
            }
            (y0, y1) = (low, high);
            walked = true;
            reached.push((low, high));
        }
        for x in [x0, x1] {
            if outer(x) {
                continue;
            }
            if !covered(&edges.v, x, y0, y1) {
                return false;
            }
            inner_drawn = true;
        }
        cells += 1;
        if !crate::utils::is_blank(&cell.text) {
            filled += 1;
        }
    }
    // Bands cut into their lines are a lattice's only where the page rules
    // its body into bands: two rules or more across the table (each one
    // stroke over most of its width, below) between its top and its foot. A
    // frame ruled under its head and down its columns around paragraphs side
    // by side has bands of no rule of their own.
    if walked {
        // A band cut into its lines holds two rows or more, written in two
        // columns or more: a row's cells wrapped beside each other, or a
        // name beside the lines its band rules apart. A box holding one
        // column's lines is a framed paragraph.
        reached.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        reached.dedup_by(|a, b| (a.0 - b.0).abs() <= SNAP_TOL && (a.1 - b.1).abs() <= SNAP_TOL);
        let cut = reached.iter().any(|&(low, high)| {
            let inside = || placed.iter().filter(move |p| p.1 > low && p.1 < high);
            let mut rows: Vec<usize> = inside().map(|p| p.0).collect();
            rows.sort_unstable();
            rows.dedup();
            let mut columns: Vec<f32> = inside().filter_map(|p| p.2).collect();
            columns.sort_by(f32::total_cmp);
            columns.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);
            rows.len() >= 2 && columns.len() >= 2
        });
        if !cut {
            return false;
        }
        // A rule runs across the table where its pieces, meeting end to end,
        // make one stroke over most of its width; gridlines of panels set
        // side by side leave the gaps between them, and no one stroke spans
        // the most of the table.
        let continuous = |y: f32, a: f32, b: f32| -> bool {
            let lo = edges.h.partition_point(|e| e.coord < y - SNAP_TOL);
            let mut pieces: Vec<(f32, f32)> = edges.h[lo..]
                .iter()
                .take_while(|e| e.coord <= y + SNAP_TOL)
                .map(|e| (e.start.min(e.end).max(a), e.start.max(e.end).min(b)))
                .filter(|(start, end)| end > start)
                .collect();
            pieces.sort_by(|p, q| p.0.total_cmp(&q.0));
            let (mut from, mut reach, mut longest) = (f32::NAN, f32::NEG_INFINITY, 0.0f32);
            for (start, end) in pieces {
                if start > reach + SNAP_TOL {
                    from = start;
                }
                reach = reach.max(end);
                longest = longest.max(reach - from);
            }
            b > a && longest >= 0.8 * (b - a)
        };
        let (lowest, highest) = table
            .rows
            .iter()
            .flat_map(|r| r.cells.iter())
            .filter_map(|c| c.bbox)
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(t, f), b| {
                (t.min(b.y.min(b.y + b.height)), f.max(b.y.max(b.y + b.height)))
            });
        let lo = edges.h.partition_point(|e| e.coord <= lowest + SNAP_TOL);
        let hi = edges.h.partition_point(|e| e.coord < highest - SNAP_TOL);
        let mut across: Vec<f32> = edges.h[lo..hi.max(lo)]
            .iter()
            .filter(|e| continuous(e.coord, left_edge, right_edge))
            .map(|e| e.coord)
            .collect();
        across.dedup_by(|a, b| (*a - *b).abs() <= SNAP_TOL);
        if across.len() < 2 {
            return false;
        }
    }
    (table.rows.len() >= 2 || !reads_as_a_strip(table))
        && cells >= 2
        && inner_drawn
        && filled >= 2
        && 2 * filled >= cells
        && !frames_rows_of_lines(table)
}

/// Whether `table`'s one ruled row is a strip rather than a row of cells:
/// a row of bare figures or of single characters, no box naming what the
/// others hold (a scale's values, a sequence's or an array's elements); a scale whose values are set on its ticks — half its
/// filled boxes or more hold a run that a side of the row's boxes runs
/// through the middle of —
/// or words boxed within a line of text, read across the boxes as one
/// line, no more than a word space apart from one box to the next. A row of
/// cells holds its text inside its boxes, a gutter apart.
pub(super) fn reads_as_a_strip(table: &Table) -> bool {
    let [row] = table.rows.as_slice() else {
        return false;
    };
    // The inner sides of the row's boxes.
    let boxes: Vec<(f32, f32)> = row
        .cells
        .iter()
        .filter_map(|c| c.bbox)
        .map(|b| (b.x.min(b.x + b.width), b.x.max(b.x + b.width)))
        .collect();
    let left = boxes.iter().map(|b| b.0).fold(f32::INFINITY, f32::min);
    let right = boxes.iter().map(|b| b.1).fold(f32::NEG_INFINITY, f32::max);
    let sides: Vec<f32> = boxes
        .iter()
        .flat_map(|&(a, z)| [a, z])
        .filter(|&x| x > left + SNAP_TOL && x < right - SNAP_TOL)
        .collect();
    let mut filled: Vec<(f32, f32, f32, f32, f32)> = Vec::new();
    let mut on_a_rule = 0usize;
    for cell in &row.cells {
        let runs: Vec<&TextSpan> = cell
            .spans
            .iter()
            .filter(|s| !crate::utils::is_blank(&s.text))
            .collect();
        if runs.is_empty() {
            continue;
        }
        let x0 = runs.iter().map(|s| s.bbox.x).fold(f32::INFINITY, f32::min);
        let x1 = runs
            .iter()
            .map(|s| s.bbox.x + s.bbox.width.abs())
            .fold(f32::NEG_INFINITY, f32::max);
        let y = runs.iter().map(|s| s.bbox.y).fold(f32::INFINITY, f32::min);
        let em = runs
            .iter()
            .map(|s| s.font_size.abs())
            .fold(1.0f32, f32::max);
        // A boundary of the row's boxes through the middle of the run: a
        // value set on a tick, between two boxes, not inside one.
        let crossed = runs.iter().any(|s| {
            let w = s.bbox.width.abs();
            let (a, z) = (s.bbox.x + 0.2 * w, s.bbox.x + 0.8 * w);
            sides.iter().any(|&x| x > a && x < z)
        });
        if crossed {
            on_a_rule += 1;
        }
        filled.push((x0, x1, y, em, 0.0));
    }
    if filled.len() < 2 {
        return false;
    }
    if 2 * on_a_rule >= filled.len() {
        return true;
    }
    // A row of bare figures — a scale's values, an array's elements — names
    // no column: nothing in it labels what the boxes hold, and one row of
    // them arranges nothing in two dimensions.
    let bare_figure = |t: &str| {
        t.chars().any(char::is_numeric)
            && t.chars().all(|c| {
                c.is_numeric()
                    || c.is_whitespace()
                    || "+-\u{2212}\u{2013}.,%\u{00B1}\u{00D7}()".contains(c)
            })
    };
    // So is a row of single characters, one to a box: a sequence or an
    // array drawn as boxes, its elements unlabelled.
    let one_character = |t: &str| t.chars().count() == 1;
    if row
        .cells
        .iter()
        .filter(|c| !crate::utils::is_blank(&c.text))
        .all(|c| bare_figure(c.text.trim()) || one_character(c.text.trim()))
    {
        return true;
    }
    filled.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    filled.windows(2).all(|w| {
        let em = w[0].3.max(w[1].3);
        (w[0].2 - w[1].2).abs() <= 0.5 * em && w[1].0 - w[0].1 <= 0.4 * em
    })
}

/// A line of text in a cell: its baseline, where it starts and ends, how
/// wide its first word is, and its font size.
struct CellLine {
    y: f32,
    x0: f32,
    x1: f32,
    first_word: f32,
    em: f32,
}

/// The lines of `cell`'s text, top first: its runs grouped by baseline,
/// within half the larger font size.
fn lines_of_cell(cell: &TableCell) -> Vec<CellLine> {
    let mut runs: Vec<&TextSpan> = cell
        .spans
        .iter()
        .filter(|s| !crate::utils::is_blank(&s.text))
        .collect();
    runs.sort_by(|a, b| {
        crate::utils::safe_float_cmp(b.bbox.y, a.bbox.y)
            .then(crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x))
    });
    let mut lines: Vec<CellLine> = Vec::new();
    for s in runs {
        let em = s.font_size.abs().max(1.0);
        let (x0, x1) = (s.bbox.x, s.bbox.x + s.bbox.width.abs());
        match lines.last_mut() {
            Some(l) if (l.y - s.bbox.y).abs() <= 0.5 * l.em.max(em) => {
                if x0 < l.x0 {
                    l.x0 = x0;
                    l.first_word = first_word_width(s);
                }
                l.x1 = l.x1.max(x1);
                l.em = l.em.max(em);
            },
            _ => lines.push(CellLine {
                y: s.bbox.y,
                x0,
                x1,
                first_word: first_word_width(s),
                em,
            }),
        }
    }
    lines
}

/// The width of run `s` up to its first line-break opportunity (Unicode
/// Standard Annex #14) — its first word, or in a script written without
/// spaces its first character — as its share of the run's width by
/// characters.
fn first_word_width(s: &TextSpan) -> f32 {
    let text = s.text.trim();
    let chars = text.chars().count().max(1) as f32;
    let end = unicode_linebreak::linebreaks(text)
        .next()
        .map_or(text.len(), |(i, _)| i);
    let word = text[..end].trim_end().chars().count() as f32;
    s.bbox.width.abs() * word / chars
}

/// Whether one of `cell`'s lines ends where the next line's first word
/// would still have fit after it, with room to spare: the line was broken
/// on purpose — each line an entry of its own — not wrapped at the cell's
/// edge as a paragraph's lines are. The cell's text measure is its box less
/// the padding its text keeps from the left rule, on the right as well.
fn breaks_lines_by_hand(cell: &TableCell, lines: &[CellLine]) -> bool {
    (1..lines.len()).any(|k| broken_by_hand_before(cell, lines, k))
}

/// Whether line `k` of `cell`'s `lines` (top first) begins after a line
/// that ended where this line's first word would still have fit after it,
/// with room to spare (see [`breaks_lines_by_hand`]).
fn broken_by_hand_before(cell: &TableCell, lines: &[CellLine], k: usize) -> bool {
    let Some(b) = cell.bbox else {
        return false;
    };
    if k == 0 || k >= lines.len() {
        return false;
    }
    let left = lines.iter().map(|l| l.x0).fold(f32::INFINITY, f32::min);
    let (bx0, bx1) = (b.x.min(b.x + b.width), b.x.max(b.x + b.width));
    let right = bx1 - (left - bx0).max(0.0);
    right - lines[k - 1].x1 > lines[k].first_word + lines[k - 1].em
}

/// How many of the lines `a` stand on the baseline of a line of `b`.
fn shared_baselines(a: &[CellLine], b: &[CellLine]) -> usize {
    a.iter()
        .filter(|x| b.iter().any(|z| (x.y - z.y).abs() <= 0.5 * x.em.max(z.em)))
        .count()
}

/// Whether two of the cells of one row — each with its lines — hold lines
/// that pair up on two baselines or more, one of the two broken line by line
/// by hand ([`breaks_lines_by_hand`]): the row's boxes hold rows of lines
/// side by side, not a cell's text each.
fn cells_hold_rows_of_lines(cells: &[(&TableCell, &[CellLine])]) -> bool {
    cells.iter().enumerate().any(|(i, (a_cell, a))| {
        a.len() >= 2
            && cells[i + 1..].iter().any(|(b_cell, b)| {
                b.len() >= 2
                    && shared_baselines(a, b) >= 2
                    && (breaks_lines_by_hand(a_cell, a) || breaks_lines_by_hand(b_cell, b))
            })
    })
}

/// For each row of `table`, whether another of its rows holds a cell of two
/// lines or more. A page that rules rows around cells of several lines draws
/// the rows it has, and a cell's lines are its own, however they break: a
/// row's lines are taken for rows the page did not draw only where the
/// table's other rows are one line each — the header over an invoice's
/// items, whose items stand in one box with no rule between them.
fn other_rows_hold_lines(table: &Table) -> Vec<bool> {
    let tall: Vec<bool> = table
        .rows
        .iter()
        .map(|r| r.cells.iter().any(|c| lines_of_cell(c).len() >= 2))
        .collect();
    (0..tall.len())
        .map(|r| tall.iter().enumerate().any(|(k, &t)| k != r && t))
        .collect()
}

/// Whether the boxes of a row run on below their lines, empty, at least as
/// far as the lines reach: columns ruled down the page for a list of
/// entries, the entries at their top and room left under them — not boxes
/// drawn close around the lines they hold, as a header's are.
fn leaves_room_below(cells: &[TableCell], lines: &[Vec<CellLine>]) -> bool {
    let bottom = cells
        .iter()
        .filter_map(|c| c.bbox)
        .map(|b| b.y.min(b.y + b.height))
        .fold(f32::INFINITY, f32::min);
    let lowest = lines
        .iter()
        .flatten()
        .map(|l| l.y)
        .fold(f32::INFINITY, f32::min);
    let top = lines
        .iter()
        .flatten()
        .map(|l| l.y + l.em)
        .fold(f32::NEG_INFINITY, f32::max);
    bottom.is_finite() && lowest.is_finite() && lowest - bottom >= top - lowest
}

/// `table` with each row whose boxes hold rows of lines side by side
/// ([`cells_hold_rows_of_lines`]) — a box drawn around each column of an
/// invoice's items, no rule between the items — cut into one row per line,
/// where the table's other rows are a line each ([`other_rows_hold_lines`]):
/// a baseline that two of its cells' lines stand on begins a row, as does a
/// line beside no other after a line broken by hand (a closing note under
/// the items); a line that continues a wrapped line (a description's second
/// line) stays with the row above it. Only a row whose boxes run on below
/// their lines ([`leaves_room_below`]) is cut — a header's boxes, their
/// labels each set over two lines, are drawn close around them — and rows a
/// cell above spans into, and rows with a cell spanning rows, are left whole.
pub(super) fn with_rows_of_framed_lines(mut table: Table) -> Table {
    let rows_of_lines_drawn = other_rows_hold_lines(&table);
    let mut covered = 0u32;
    let mut rows = Vec::with_capacity(table.rows.len());
    for (r, row) in std::mem::take(&mut table.rows).into_iter().enumerate() {
        let spans_rows = row.cells.iter().any(|c| c.rowspan > 1);
        let lines: Vec<Vec<CellLine>> = row.cells.iter().map(lines_of_cell).collect();
        let cells: Vec<(&TableCell, &[CellLine])> = row
            .cells
            .iter()
            .zip(&lines)
            .map(|(c, l)| (c, l.as_slice()))
            .collect();
        let held = covered > 0;
        let reach = row
            .cells
            .iter()
            .map(|c| c.rowspan.max(1))
            .max()
            .unwrap_or(1)
            - 1;
        covered = covered.saturating_sub(1).max(reach);
        if held
            || spans_rows
            || rows_of_lines_drawn[r]
            || !leaves_room_below(&row.cells, &lines)
            || !cells_hold_rows_of_lines(&cells)
        {
            rows.push(row);
            continue;
        }
        // Where the rows begin: a baseline two cells' lines share, or a
        // line alone after a line broken by hand; top first.
        let mut starts: Vec<(f32, f32)> = Vec::new();
        for (i, a) in lines.iter().enumerate() {
            for (k, l) in a.iter().enumerate() {
                let beside = lines.iter().enumerate().any(|(j, b)| {
                    j != i && b.iter().any(|z| (l.y - z.y).abs() <= 0.5 * l.em.max(z.em))
                });
                if (beside || broken_by_hand_before(&row.cells[i], a, k))
                    && !starts
                        .iter()
                        .any(|&(y, em)| (y - l.y).abs() <= 0.5 * em.max(l.em))
                {
                    starts.push((l.y, l.em));
                }
            }
        }
        starts.sort_by(|a, b| crate::utils::safe_float_cmp(b.0, a.0));
        // The sub-row a run belongs to: the lowest start at or above it.
        let slot = |y: f32, em: f32| {
            starts
                .iter()
                .rposition(|&(sy, sem)| y <= sy + 0.5 * sem.max(em))
                .unwrap_or(0)
        };
        let mut sub: Vec<TableRow> = (0..starts.len())
            .map(|_| TableRow::new(row.is_header))
            .collect();
        for cell in &row.cells {
            let mut parts: Vec<TableCell> = (0..starts.len())
                .map(|_| {
                    let mut c = TableCell::new(String::new(), cell.is_header);
                    c.colspan = cell.colspan;
                    c
                })
                .collect();
            for s in &cell.spans {
                parts[slot(s.bbox.y, s.font_size.abs().max(1.0))]
                    .spans
                    .push(s.clone());
            }
            for (k, part) in parts.iter_mut().enumerate() {
                let mut ls = lines_of_cell(part);
                ls.sort_by(|a, b| crate::utils::safe_float_cmp(b.y, a.y));
                let mut runs: Vec<&TextSpan> = part
                    .spans
                    .iter()
                    .filter(|s| !crate::utils::is_blank(&s.text))
                    .collect();
                runs.sort_by(|a, b| {
                    crate::utils::safe_float_cmp(b.bbox.y, a.bbox.y)
                        .then(crate::utils::safe_float_cmp(a.bbox.x, b.bbox.x))
                });
                let text = ls
                    .iter()
                    .map(|l| {
                        runs.iter()
                            .filter(|s| (s.bbox.y - l.y).abs() <= 0.5 * l.em)
                            .map(|s| s.text.trim())
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                part.text = text;
                part.mcids = part.spans.iter().filter_map(|s| s.mcid).collect();
                // The part's box: the cell's sides, between the lines
                // around it.
                if let Some(b) = cell.bbox {
                    let (lo, hi) = (b.y.min(b.y + b.height), b.y.max(b.y + b.height));
                    let top = if k == 0 {
                        hi
                    } else {
                        (starts[k - 1].0 + starts[k].0) / 2.0 + 0.5 * starts[k].1
                    };
                    let bottom = if k + 1 == starts.len() {
                        lo
                    } else {
                        (starts[k].0 + starts[k + 1].0) / 2.0 + 0.5 * starts[k + 1].1
                    };
                    part.bbox = Some(crate::geometry::Rect::new(
                        b.x.min(b.x + b.width),
                        bottom,
                        b.width.abs(),
                        (top - bottom).max(0.0),
                    ));
                }
            }
            for (k, part) in parts.into_iter().enumerate() {
                sub[k].cells.push(part);
            }
        }
        rows.extend(sub);
    }
    table.rows = rows;
    table
}

/// Whether a box of `table` over several rows frames those rows' lines
/// rather than holding a cell's text: its lines stand on the baselines of
/// two of the spanned rows' cells — a form's section of numbered lines
/// beside a ruled column of line numbers. (Boxes of one row whose lines pair
/// up side by side are cut into rows instead,
/// [`with_rows_of_framed_lines`].)
pub(super) fn frames_rows_of_lines(table: &Table) -> bool {
    let (placed, _) = table.placements();
    let lines: Vec<Vec<(usize, &TableCell, Vec<CellLine>)>> = placed
        .iter()
        .map(|row| {
            row.iter()
                .map(|&(col, cell)| (col, cell, lines_of_cell(cell)))
                .collect()
        })
        .collect();
    for (r, row) in lines.iter().enumerate() {
        for (i, (_, a_cell, a)) in row.iter().enumerate() {
            if a.len() < 2 {
                continue;
            }
            let span = a_cell.rowspan.max(1) as usize;
            if span < 2 {
                continue;
            }
            // A frame's lines are entries, each broken where the next would
            // still have fit; a head cell's label wrapped at its box's edge
            // (a two-word label over a head of two rows) is one cell's
            // text, whatever baselines its lines happen to share.
            if !breaks_lines_by_hand(a_cell, a) {
                continue;
            }
            let rows_met = lines[r..(r + span).min(lines.len())]
                .iter()
                .enumerate()
                .filter(|(k, other)| {
                    other
                        .iter()
                        .enumerate()
                        .any(|(m, (_, _, b))| !(*k == 0 && m == i) && shared_baselines(a, b) >= 1)
                })
                .count();
            if rows_met >= 2 {
                return true;
            }
        }
    }
    false
}

/// The narrowest horizontal rule that bounds a rule-banded table, in
/// multiples of the text's median size: wide enough to run over two short
/// columns of it. A rule's width is the page's to choose (ISO 32000-1:2008
/// §8.5.3); what makes it a table's rule is that it runs across the text it
/// bounds.
const MIN_RULE_WIDTH_EM: f32 = 8.0;

/// The narrowest region of column dividers and rules read as a table where
/// no grid table covers it: the region's frame is not drawn, so its width
/// is all that tells it from a diagram's boxes and wires.
const DIVIDED_REGION_MIN_WIDTH: f32 = 100.0;

/// The smallest text the rule-band width is measured against: below it a
/// band of rows is not read. Only [`lines_can_bound_a_table`] uses it, to
/// decide before the page's text is read whether a rule could be wide
/// enough.
const SMALLEST_TABLE_TEXT: f32 = 4.0;

/// [`MIN_RULE_WIDTH_EM`] of the median size of `spans`.
fn min_rule_width(spans: &[TextSpan]) -> f32 {
    let mut sizes: Vec<f32> = spans
        .iter()
        .map(|s| s.font_size.abs())
        .filter(|f| f.is_finite() && *f > 0.0)
        .collect();
    if sizes.is_empty() {
        return MIN_RULE_WIDTH_EM * SMALLEST_TABLE_TEXT;
    }
    sizes.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
    MIN_RULE_WIDTH_EM * sizes[(sizes.len() - 1) / 2].max(SMALLEST_TABLE_TEXT)
}

/// Whether `lines` could bound a table for [`detect_tables_with_lines`] under a
/// strategy that reads tables from rules. A necessary condition, cheap enough
/// to ask before the page's words are assembled, which is most of the cost:
///
/// - the intersection grid needs two horizontal and two vertical edges
///   (`build_grid_from_lines`), counted after snapping and joining, which
///   only ever lowers the count;
/// - a line cluster needs two horizontal and two vertical rules
///   (`detect_tables_in_cluster`), a subset of those edges;
/// - a rule-banded table needs two horizontal rules at least
///   [`MIN_RULE_WIDTH_EM`] of the smallest table text wide after joining
///   (`detect_tables_from_horizontal_rules`).
///
/// `false` means none of the three can produce a table from these lines. It
/// says nothing about the text-only strategies, which need no lines.
pub(crate) fn lines_can_bound_a_table(lines: &[crate::elements::PathContent]) -> bool {
    let (mut h_edges, v_edges) = extract_edges(lines);
    if h_edges.len() >= 2 && v_edges.len() >= 2 {
        return true;
    }
    snap_and_merge(&mut h_edges);
    h_edges
        .iter()
        .filter(|e| e.end - e.start >= MIN_RULE_WIDTH_EM * SMALLEST_TABLE_TEXT)
        .count()
        >= 2
}

/// The lines of `lines` that are not a grid drawn over running text.
///
/// A rule of a table runs between its cells' text; a grid drawn through the
/// middle of the glyphs of the text it crosses — the layout grid of a
/// template left on a page in hairlines — rules no cells. A vertical line
/// strikes the text when it passes through a glyph's middle (its middle three fifths
/// across) on three text lines or more, and on a quarter of the text lines
/// it crosses or more; a horizontal one when it passes through the middle of
/// the glyphs of two runs or more (their middle two fifths up), a quarter of
/// the runs it crosses or more. A rule of a table strikes no glyph of its
/// cells, and one passing through the gap between two words of one run
/// strikes none either; a line of a grid drawn over the text strikes a glyph
/// wherever it does not fall in a space or between two glyphs, and the
/// lines of a set drawn together go with it (see below).
pub(super) fn lines_clear_of_text(
    spans: &[TextSpan],
    lines: &[crate::elements::PathContent],
) -> Vec<crate::elements::PathContent> {
    const BUCKET: f32 = 16.0;
    // Past this many look-ups the search stops and the lines stand as drawn.
    const BUDGET: usize = 4_000_000;
    let lo_hi = |a: f32, b: f32| (a.min(b), a.max(b));
    let bucket = |v: f32| (v / BUCKET).floor() as i64;
    // Each run under each bucket of x it spans, and of y.
    let mut by_x: std::collections::HashMap<i64, Vec<usize>> = std::collections::HashMap::new();
    let mut by_y: std::collections::HashMap<i64, Vec<usize>> = std::collections::HashMap::new();
    let mut registered = 0usize;
    // A run is placed on the page; one past this reach of the origin, in any
    // direction, is not looked at.
    const REACH: f32 = 1.0e6;
    for (i, s) in spans.iter().enumerate() {
        let (x0, x1) = lo_hi(s.bbox.x, s.bbox.x + s.bbox.width);
        let (y0, y1) = lo_hi(s.bbox.y, s.bbox.y + s.bbox.height);
        if crate::utils::is_blank(&s.text)
            || ![x0, x1, y0, y1]
                .iter()
                .all(|v| v.is_finite() && v.abs() <= REACH)
        {
            continue;
        }
        let (bx0, bx1, by0, by1) = (bucket(x0), bucket(x1), bucket(y0), bucket(y1));
        registered = registered
            .saturating_add((bx1 - bx0 + 1) as usize)
            .saturating_add((by1 - by0 + 1) as usize);
        if registered > BUDGET {
            return lines.to_vec();
        }
        for b in bx0..=bx1 {
            by_x.entry(b).or_default().push(i);
        }
        for b in by0..=by1 {
            by_y.entry(b).or_default().push(i);
        }
    }
    let mut glyphs: Vec<Option<Vec<crate::model::TextChar>>> =
        (0..spans.len()).map(|_| None).collect();
    let mut looked = 0usize;
    let mut strikes = |line: &crate::elements::PathContent| -> Vec<i64> {
        let r = line.rendered_bbox();
        let (lx0, lx1) = lo_hi(r.x, r.x + r.width);
        let (ly0, ly1) = lo_hi(r.y, r.y + r.height);
        let vertical = line.is_vertical_line(2.0);
        let horizontal = !vertical && line.is_horizontal_line(2.0);
        if !vertical && !horizontal {
            return Vec::new();
        }
        let (at, candidates) = if vertical {
            let x = (lx0 + lx1) / 2.0;
            (x, by_x.get(&bucket(x)))
        } else {
            let y = (ly0 + ly1) / 2.0;
            (y, by_y.get(&bucket(y)))
        };
        let Some(candidates) = candidates else {
            return Vec::new();
        };
        let mut crossed: Vec<i64> = Vec::new();
        let mut struck: Vec<i64> = Vec::new();
        let mut lines_struck: Vec<i64> = Vec::new();
        for &i in candidates {
            looked += 1;
            if looked > BUDGET {
                return Vec::new();
            }
            let s = &spans[i];
            let (x0, x1) = lo_hi(s.bbox.x, s.bbox.x + s.bbox.width);
            let (y0, y1) = lo_hi(s.bbox.y, s.bbox.y + s.bbox.height);
            let crosses = if vertical {
                x0 < at && at < x1 && ly0 <= (y0 + y1) / 2.0 && (y0 + y1) / 2.0 <= ly1
            } else {
                y0 < at && at < y1 && lx0 < x1 && x0 < lx1
            };
            if !crosses {
                continue;
            }
            // A text line by its middle, for verticals; a run, for horizontals.
            let id = if vertical {
                ((y0 + y1) / 2.0).round() as i64
            } else {
                i as i64
            };
            let text_line = ((y0 + y1) / 2.0).round() as i64;
            crossed.push(id);
            let in_middle_band = !vertical && {
                let h = y1 - y0;
                y0 + 0.3 * h < at && at < y1 - 0.3 * h
            };
            if !vertical && !in_middle_band {
                continue;
            }
            let chars = glyphs[i].get_or_insert_with(|| s.to_chars());
            // Each glyph looked at counts against the bound too.
            looked = looked.saturating_add(chars.len());
            if looked > BUDGET {
                return Vec::new();
            }
            let hit = chars.iter().filter(|g| !g.char.is_whitespace()).any(|g| {
                let (gx0, gx1) = lo_hi(g.bbox.x, g.bbox.x + g.bbox.width);
                let w = gx1 - gx0;
                if vertical {
                    gx0 + 0.2 * w < at && at < gx1 - 0.2 * w
                } else {
                    let mid = (gx0 + gx1) / 2.0;
                    lx0 < mid && mid < lx1
                }
            });
            if hit {
                struck.push(id);
                lines_struck.push(text_line);
            }
        }
        crossed.sort_unstable();
        crossed.dedup();
        struck.sort_unstable();
        struck.dedup();
        let least = if vertical { 3 } else { 2 };
        if struck.len() >= least && 4 * struck.len() >= crossed.len() {
            lines_struck.sort_unstable();
            lines_struck.dedup();
            lines_struck
        } else {
            Vec::new()
        }
    };
    let struck: Vec<Vec<i64>> = lines.iter().map(&mut strikes).collect();
    // The lines of one drawn set — one direction, one extent along it, one
    // stroke — stand or fall together. A set is a grid drawn over running
    // text when two of its lines or more, a quarter of them or more, strike
    // the text, on six text lines or more between them; its other lines fall
    // in spaces only by chance. A line alone, or a set striking a label or
    // two — a plot's gridlines through its labels — stands.
    let set_of = |l: &crate::elements::PathContent| {
        let r = l.rendered_bbox();
        let vertical = l.is_vertical_line(2.0);
        let (a, b) = if vertical {
            lo_hi(r.y, r.y + r.height)
        } else {
            lo_hi(r.x, r.x + r.width)
        };
        (
            vertical,
            a.round() as i64,
            b.round() as i64,
            (l.stroke_width * 100.0).round() as i64,
        )
    };
    // Per set: its lines, those striking text, the text lines struck, and
    // where its lines stand across their direction.
    type Set = (usize, usize, std::collections::BTreeSet<i64>, Vec<f32>);
    type SetKey = (bool, i64, i64, i64);
    let mut sets: std::collections::HashMap<SetKey, Set> = std::collections::HashMap::new();
    for (l, hit) in lines.iter().zip(&struck) {
        if l.is_vertical_line(2.0) || l.is_horizontal_line(2.0) {
            let key = set_of(l);
            let r = l.rendered_bbox();
            let across = if key.0 {
                r.x + r.width / 2.0
            } else {
                r.y + r.height / 2.0
            };
            let e = sets
                .entry(key)
                .or_insert_with(|| (0, 0, std::collections::BTreeSet::new(), Vec::new()));
            e.0 += 1;
            e.3.push(across);
            if !hit.is_empty() {
                e.1 += 1;
                e.2.extend(hit.iter().copied());
            }
        }
    }
    let strikes_text =
        |(n, hit, text_lines, _): &Set| *hit >= 2 && 4 * hit >= *n && text_lines.len() >= 6;
    // The horizontal rules that stand, by y and extent across.
    let rules: Vec<(f32, f32, f32)> = lines
        .iter()
        .filter(|l| !l.is_vertical_line(2.0) && l.is_horizontal_line(2.0))
        .filter(|l| !sets.get(&set_of(l)).is_some_and(strikes_text))
        .map(|l| {
            let r = l.rendered_bbox();
            let (x0, x1) = lo_hi(r.x, r.x + r.width);
            (r.y + r.height / 2.0, x0, x1)
        })
        .collect();
    // A set of column rules is a table's lattice when standing rules close it
    // at both its ends, across all its columns, and most of the text inside
    // lies within its cells, crossing no rule. Long text overflowing across
    // empty cells runs through the column rules on its lines; a layout grid
    // running past the page's edges closes no cells, and words set over it
    // cross its lines.
    let lattice = |key: &SetKey, xs: &[f32]| -> bool {
        const TOL: f32 = 2.0;
        let (bottom, top) = (key.1 as f32, key.2 as f32);
        let mut xs = xs.to_vec();
        xs.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        let (Some(&left), Some(&right)) = (xs.first(), xs.last()) else {
            return false;
        };
        if right - left <= TOL {
            return false;
        }
        let mut ys: Vec<f32> = rules
            .iter()
            .filter(|&&(y, x0, x1)| {
                x0 <= left + TOL && x1 >= right - TOL && (bottom - TOL..=top + TOL).contains(&y)
            })
            .map(|r| r.0)
            .collect();
        ys.sort_by(|a, b| crate::utils::safe_float_cmp(*a, *b));
        let closed = ys.first().is_some_and(|&y| y <= bottom + TOL)
            && ys.last().is_some_and(|&y| y >= top - TOL);
        if !closed {
            return false;
        }
        let (mut within, mut in_cells) = (0usize, 0usize);
        for s in spans.iter().filter(|s| !crate::utils::is_blank(&s.text)) {
            let (x0, x1) = lo_hi(s.bbox.x, s.bbox.x + s.bbox.width);
            let (y0, y1) = lo_hi(s.bbox.y, s.bbox.y + s.bbox.height);
            let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
            if !(left < cx && cx < right && bottom < cy && cy < top) {
                continue;
            }
            within += 1;
            let crosses_column = xs.iter().any(|&x| x0 + TOL < x && x < x1 - TOL);
            let crosses_row = ys.iter().any(|&y| y0 + TOL < y && y < y1 - TOL);
            if !crosses_column && !crosses_row {
                in_cells += 1;
            }
        }
        within > 0 && 2 * in_cells > within
    };
    let falls: std::collections::HashSet<SetKey> = sets
        .iter()
        .filter(|(key, set)| strikes_text(set) && !(key.0 && lattice(key, &set.3)))
        .map(|(key, _)| *key)
        .collect();
    let over_text = |l: &crate::elements::PathContent| {
        (l.is_vertical_line(2.0) || l.is_horizontal_line(2.0)) && falls.contains(&set_of(l))
    };
    lines.iter().filter(|l| !over_text(l)).cloned().collect()
}

/// Detect tables using vector lines and text spans (main entry point for hybrid detection).
pub fn detect_tables_with_lines(
    spans: &[TextSpan],
    lines: &[crate::elements::PathContent],
    config: &TableDetectionConfig,
) -> Vec<Table> {
    detect_tables_with_lines_sharing(spans, lines, config, &std::cell::OnceCell::new())
}

/// `tables` without the rows of one that a larger table reads: a row every
/// span of which is a cell's of a table with more rows. Two ruled grids drawn
/// overlapping by a stroke or two — a title strip over a table, its lower
/// boxes the table's header cells — both hold the header's runs, and the text
/// of the header was read twice. A span is one table's; the table with more
/// rows keeps it (of two alike, the one found first). A table left with no
/// rows is dropped, and one that lost rows is judged again as any table is.
pub(super) fn without_rows_a_larger_table_reads(tables: Vec<Table>) -> Vec<Table> {
    fn key(s: &TextSpan) -> (u32, u32, &str) {
        (s.bbox.x.to_bits(), s.bbox.y.to_bits(), s.text.as_str())
    }
    let spans_of = |row: &TableRow| -> Vec<(u32, u32, String)> {
        row.cells
            .iter()
            .flat_map(|c| c.spans.iter())
            .filter(|s| !crate::utils::is_blank(&s.text))
            .map(|s| {
                let (x, y, t) = key(s);
                (x, y, t.to_string())
            })
            .collect()
    };
    let mut order: Vec<usize> = (0..tables.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(tables[i].rows.len()));
    let mut claimed: std::collections::HashSet<(u32, u32, String)> =
        std::collections::HashSet::new();
    let mut tables: Vec<Option<Table>> = tables.into_iter().map(Some).collect();
    for i in order {
        let Some(mut table) = tables[i].take() else {
            continue;
        };
        let before = table.rows.len();
        table.rows.retain(|row| {
            let spans = spans_of(row);
            spans.is_empty() || !spans.iter().all(|k| claimed.contains(k))
        });
        for row in &table.rows {
            claimed.extend(spans_of(row));
        }
        if table.rows.len() != before {
            if table.rows.is_empty() {
                continue;
            }
            table.bbox = table
                .rows
                .iter()
                .flat_map(|r| r.cells.iter().flat_map(|c| c.spans.iter()))
                .map(|s| s.bbox)
                .reduce(|a, b| a.union(&b));
            if !is_valid_table(&table) {
                continue;
            }
        }
        tables[i] = Some(table);
    }
    tables.into_iter().flatten().collect()
}

/// Whether a table read between rules lies over a table already found.
///
/// A band whose rules no table holds can still enclose a table found from the
/// grid: the rule under a running head and the rule over the foot band the
/// whole body of the page, a grid inside it. Read as a table, the band's rows
/// hold the grid's again, and the grid's text is read twice. A band over a
/// table already found is not one; its text outside that table is read with
/// the page.
pub(super) fn band_over_a_table_found(band: &Table, found: &[Table]) -> bool {
    let Some(bb) = band.bbox else { return false };
    found.iter().any(|t| {
        t.bbox.is_some_and(|tb| {
            let x = (tb.x + tb.width).min(bb.x + bb.width) - tb.x.max(bb.x);
            let y = (tb.y + tb.height).min(bb.y + bb.height) - tb.y.max(bb.y);
            x > SNAP_TOL && y > SNAP_TOL
        })
    })
}

/// [`detect_tables_with_lines`], with its text-only search reading `spans`
/// into `blocks` as [`text_table_candidates_sharing`] does.
pub(crate) fn detect_tables_with_lines_sharing(
    spans: &[TextSpan],
    lines: &[crate::elements::PathContent],
    config: &TableDetectionConfig,
    blocks: &std::cell::OnceCell<TextBlocks>,
) -> Vec<Table> {
    if !config.enabled || spans.is_empty() {
        return Vec::new();
    }
    // Text alone reads no lines, and pays nothing for sorting them.
    if (config.horizontal_strategy, config.vertical_strategy)
        == (TableStrategy::Text, TableStrategy::Text)
    {
        return detect_tables_from_spans_column_aware(spans, config);
    }
    // Lines drawn through the text rule no cells; they still frame a figure,
    // so the figure tests below see every line drawn.
    let drawn = lines;
    // A table whose cells the drawn rules close may be headed by an empty
    // stub cell ([`is_valid_table_headed_by_a_stub`]); the rules are read
    // once, and only for a table the plain check refuses.
    let drawn_edges = std::cell::OnceCell::new();
    let valid = |t: &Table| {
        is_valid_table(t)
            || (is_valid_table_headed_by_a_stub(t)
                && cells_are_ruled_boxes_in(t, drawn_edges.get_or_init(|| RuleEdges::of(drawn))))
            // A box the page draws, its heading across its columns.
            || (is_valid_ruled_table_under_a_spanning_heading(t)
                && cells_are_ruled_boxes_in(t, drawn_edges.get_or_init(|| RuleEdges::of(drawn))))
    };
    // A band left open at a table's edge, a line set in the gap between
    // ruled blocks, is no row of the box beside it: the box alone is the
    // table when it is a row of closed boxes. Only a table with a row of
    // one cell across all its columns at its top or foot is looked at.
    let keep = |t: Table| -> Option<Table> {
        let edge_band = |r: Option<&crate::structure::table_extractor::TableRow>| {
            r.is_some_and(|r| r.cells.len() == 1 && r.cells[0].colspan as usize >= t.col_count)
        };
        if t.col_count >= 2 && (edge_band(t.rows.first()) || edge_band(t.rows.last())) {
            let e = drawn_edges.get_or_init(|| RuleEdges::of(drawn));
            if let Some(inner) = without_an_open_band_at_its_edge(&t, e) {
                if is_one_row_of_closed_boxes(&inner, e) {
                    return Some(inner);
                }
            }
        }
        valid(&t).then_some(t)
    };
    let clear = lines_clear_of_text(spans, lines);
    let lines = clear.as_slice();
    if let (TableStrategy::Lines, TableStrategy::Lines) =
        (config.horizontal_strategy, config.vertical_strategy)
    {
        // Try intersection-based detection first; fall back to cluster-based.
        let tables = detect_tables_from_intersections(spans, lines, config);
        if !tables.is_empty() {
            return tables.into_iter().filter_map(keep).collect();
        }
        let clusters = group_lines_into_clusters(lines, config);
        let mut tables = Vec::new();
        for cluster in clusters {
            tables.append(&mut detect_tables_in_cluster(spans, lines, &cluster, config));
        }
        return tables.into_iter().filter_map(keep).collect();
    }
    // Both / hybrid strategy: try intersection-based first, then cluster, then H-rule bounded,
    // then text fallback.
    let mut final_tables = detect_tables_from_intersections(spans, lines, config);
    if final_tables.is_empty() {
        let clusters = group_lines_into_clusters(lines, config);
        for cluster in clusters {
            final_tables.append(&mut detect_tables_in_cluster(spans, lines, &cluster, config));
        }
    }
    {
        // The rules drawn as lines (a box's sides bound the box, not rows of
        // text).
        let rule_paths: Vec<crate::elements::PathContent> = lines
            .iter()
            .filter(|p| !p.is_rectangle() || p.is_horizontal_line(2.0) || p.is_vertical_line(2.0))
            .cloned()
            .collect();
        let (mut h_edges, _) = extract_edges(&rule_paths);
        snap_and_merge(&mut h_edges);
        // The rules no table found so far holds.
        h_edges.retain(|e| {
            !final_tables.iter().any(|t| {
                t.bbox.is_some_and(|b| {
                    e.coord >= b.y - SNAP_TOL
                        && e.coord <= b.y + b.height + SNAP_TOL
                        && e.end > b.x
                        && e.start < b.x + b.width
                })
            })
        });
        if h_edges.len() >= 2 {
            let mut band_tables =
                detect_tables_from_horizontal_rules(spans, &h_edges, config, true, &[]);
            // The page draws its columns where its rules' pieces meet (each
            // piece a stroke of its own, ISO 32000-1 §8.5.3): a table read
            // from the text alone with a cell across such a junction
            // contradicts the drawing, and is no reading of it.
            let dividers = {
                let (h, v) = extract_edges(lines);
                junction_dividers(&h, &v, Some(spans))
            };
            if !dividers.is_empty() {
                band_tables.retain(|t| !cell_runs_across_a_divider(t, &dividers));
            }
            // A logical table ruled between row *bands* (a rule under the
            // header, or between groups of rows) is emitted here as one
            // fragment per band. Merge vertically-adjacent same-column
            // fragments BEFORE the min-row filter so a table cut into e.g. a
            // [3, 2] pair rejoins into [5] instead of losing its short band to
            // the guard below. Bands sit ~one inter-row pitch apart (the rule
            // stroke + leading), so scale the vertical tolerance to the
            // fragments' median row height rather than the abutting-fragment
            // default. Safety rests on the unchanged column gating in
            // `can_merge_tables` (equal col_count + matched X-start/width): a
            // lone spurious 2-row prose strip has no same-column neighbour, so
            // it stays short and is still dropped — the guard's intent holds.
            let row_h = median_fragment_row_height(&band_tables);
            let y_tol = (row_h * 1.5).max(3.0);
            band_tables = consolidate_adjacent_table_fragments_with_tol(band_tables, 2.0, y_tol);
            // H-rule bounded detection lacks vertical-line evidence —
            // columns come from text-edge clustering alone (same shape as
            // the text-only fallback below).  Two-row results are
            // virtually always prose that happens to live between
            // decorative rules (annotation underlines, page borders);
            // require three rows of evidence before promoting — unless the
            // two rows are ruled apart as well as above and below, which
            // decorative rules around a paragraph never are
            // (`two_rows_ruled_apart`).
            band_tables.retain(|t| t.rows.len() >= 3 || two_rows_ruled_apart(t, &h_edges));
            // Vertical ruling or boxes standing among a band's own rules make
            // it a grid's or a figure's, for the grid pipelines; a grid, a
            // frame or a figure elsewhere on the page, or a frame around the
            // band, does not.
            band_tables.retain(|t| {
                let Some(b) = t.bbox else { return true };
                let (x0, x1, y0, y1) = (b.x, b.x + b.width, b.y, b.y + b.height);
                let among: Vec<crate::elements::PathContent> = lines
                    .iter()
                    .filter(|p| {
                        let r = p.rendered_bbox();
                        let (rx0, rx1) = (r.x.min(r.x + r.width), r.x.max(r.x + r.width));
                        let (ry0, ry1) = (r.y.min(r.y + r.height), r.y.max(r.y + r.height));
                        let meets = rx1 >= x0 - SNAP_TOL
                            && rx0 <= x1 + SNAP_TOL
                            && ry1 >= y0 - SNAP_TOL
                            && ry0 <= y1 + SNAP_TOL;
                        let encloses = rx0 < x0 - SNAP_TOL
                            && rx1 > x1 + SNAP_TOL
                            && ry0 < y0 - SNAP_TOL
                            && ry1 > y1 + SNAP_TOL;
                        meets && !encloses
                    })
                    .cloned()
                    .collect();
                let own_rules: Vec<Edge> = h_edges
                    .iter()
                    .filter(|e| e.coord >= y0 - SNAP_TOL && e.coord <= y1 + SNAP_TOL)
                    .copied()
                    .collect();
                !has_vertical_ruling_evidence(&among, &own_rules)
            });
            band_tables.retain(|band| !band_over_a_table_found(band, &final_tables));
            final_tables.extend(band_tables);
        }
    }
    let mut final_tables: Vec<Table> = final_tables.into_iter().filter_map(keep).collect();
    // Column dividers: the vertical rules, grouped by their extent. Two
    // or more of one extent bound a table that tall. A rule joins the first
    // group whose ends are within 2 pt of its own; the groups are found by
    // their bottom end in 2 pt buckets (two either side, for rounding), and
    // the first in the groups' order passing that test is the one a scan
    // finds. A group whose end is not a finite number is within 2 pt of
    // nothing and is not bucketed.
    let bucket = |v: f32| (v / 2.0).floor() as i64;
    let mut dividers: Vec<(f32, f32, Vec<f32>)> = Vec::new();
    let mut by_bottom: HashMap<i64, Vec<usize>> = HashMap::new();
    for p in lines.iter().filter(|p| p.is_vertical_line(2.0)) {
        let b = p.rendered_bbox();
        let (x, y0, y1) = (b.x + b.width / 2.0, b.y, b.y + b.height);
        let found = if y0.is_finite() {
            let k = bucket(y0);
            (k.saturating_sub(2)..=k.saturating_add(2))
                .filter_map(|j| by_bottom.get(&j))
                .flatten()
                .copied()
                .filter(|&g| {
                    crate::work::add(crate::work::Work::DividerGroups, 1);
                    let (a, c, _) = &dividers[g];
                    (a - y0).abs() <= 2.0 && (c - y1).abs() <= 2.0
                })
                .min()
        } else {
            None
        };
        match found {
            Some(g) => dividers[g].2.push(x),
            None => {
                if y0.is_finite() {
                    by_bottom
                        .entry(bucket(y0))
                        .or_default()
                        .push(dividers.len());
                }
                dividers.push((y0, y1, vec![x]));
            },
        }
    }
    // Dividers drawn a row at a time are one group: segments at the same x
    // positions that touch end to end. Each group's positions are sorted
    // once (the same order a sort per comparison gave), and the groups are
    // found by their count and their first position in 2 pt buckets, which
    // a join leaves as they are.
    let sorted = |xs: &Vec<f32>| {
        let mut s = xs.clone();
        s.sort_by(|p, q| crate::utils::safe_float_cmp(*p, *q));
        s
    };
    let same_positions = |a: &[f32], b: &[f32]| {
        a.len() == b.len() && a.iter().zip(b).all(|(p, q)| (p - q).abs() <= 2.0)
    };
    dividers.sort_by(|a, b| crate::utils::safe_float_cmp(a.0, b.0));
    // Taken bottom up, a group whose top lies more than 3 pt below the
    // divider being joined meets no later divider either (its top grows only
    // when one joins it), so it leaves its bucket; only where every bottom is
    // a finite number and the sort put them in ascending order.
    let ascending =
        dividers.iter().all(|d| d.0.is_finite()) && dividers.windows(2).all(|w| w[0].0 <= w[1].0);
    let mut joined: Vec<(f32, f32, Vec<f32>)> = Vec::new();
    let mut joined_sorted: Vec<Vec<f32>> = Vec::new();
    let mut by_first: HashMap<(usize, i64), Vec<usize>> = HashMap::new();
    for (y0, y1, xs) in dividers {
        let xs_sorted = sorted(&xs);
        let first = xs_sorted.first().copied().filter(|v| v.is_finite());
        let found = first.and_then(|f| {
            let k = bucket(f);
            if ascending {
                for j in k.saturating_sub(2)..=k.saturating_add(2) {
                    if let Some(groups) = by_first.get_mut(&(xs_sorted.len(), j)) {
                        groups.retain(|&g| {
                            (joined[g].1 + 3.0).partial_cmp(&y0) != Some(std::cmp::Ordering::Less)
                        });
                    }
                }
            }
            (k.saturating_sub(2)..=k.saturating_add(2))
                .filter_map(|j| by_first.get(&(xs_sorted.len(), j)))
                .flatten()
                .copied()
                .filter(|&g| {
                    crate::work::add(crate::work::Work::DividerGroups, 1);
                    joined[g].1 + 3.0 >= y0 && same_positions(&joined_sorted[g], &xs_sorted)
                })
                .min()
        });
        match found {
            Some(g) => joined[g].1 = joined[g].1.max(y1),
            None => {
                if let Some(f) = first {
                    by_first
                        .entry((xs_sorted.len(), bucket(f)))
                        .or_default()
                        .push(joined.len());
                }
                joined.push((y0, y1, xs));
                joined_sorted.push(xs_sorted);
            },
        }
    }
    let mut dividers = joined;
    dividers.retain(|(_, _, xs)| xs.len() >= 2);
    // A table that holds a group of dividers, runs past their ends, and lies
    // between two others — it begins where the dividers of the table above it
    // end and ends where those of the table below it begin — is the page
    // between two tables, not a table of its own (a form's boxes, stacked row on
    // row, abut on one side at most): a table ruled under its header and between two rows, with
    // dividers and no frame, read as the stretch from the table above it down
    // to the table below it, and the consolidation then chained all three into
    // one. A table whose dividers merely stand in its header and
    // footer rows (a booktabs table) has no such neighbours and is kept.
    let bounded_by_its_dividers = |band: &Table| {
        let Some(bb) = band.bbox else { return true };
        let (top, bottom) = (bb.y + bb.height, bb.y);
        let within_x = |xs: &Vec<f32>| {
            xs.iter()
                .filter(|x| **x >= bb.x - 2.0 && **x <= bb.x + bb.width + 2.0)
                .count()
                >= 2
        };
        let holds_a_shorter_group = dividers.iter().any(|(y0, y1, xs)| {
            within_x(xs)
                && (y1.min(top) - y0.max(bottom)) > 0.5 * (y1 - y0)
                && (top > y1 + 3.0 || bottom < y0 - 3.0)
        });
        let begins_where_one_above_ends = dividers
            .iter()
            .any(|(y0, y1, xs)| within_x(xs) && (top - y0).abs() <= 3.0 && *y1 > top);
        let ends_where_one_below_begins = dividers
            .iter()
            .any(|(y0, y1, xs)| within_x(xs) && (bottom - y1).abs() <= 3.0 && *y0 < bottom);
        !(holds_a_shorter_group && begins_where_one_above_ends && ends_where_one_below_begins)
    };
    // A grid table that runs past the dividers it holds is not bounded by them
    // (the page between two tables read as a table's rows): it is dropped,
    // and the rules' own extent is read below.
    // It is also strictly between two other tables: one ends where it begins
    // and one begins where it ends, and none overlaps its rows. A fragment
    // that shares its rows with another table is not that page.
    let boxes: Vec<Option<crate::geometry::Rect>> = final_tables.iter().map(|t| t.bbox).collect();
    let between_two_tables = |i: usize, bb: &crate::geometry::Rect| {
        let (top, bottom) = (bb.y + bb.height, bb.y);
        let beside = |o: &crate::geometry::Rect| o.x < bb.x + bb.width && bb.x < o.x + o.width;
        let others = || {
            boxes
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .filter_map(|(_, o)| o.as_ref())
                .filter(|o| beside(o))
        };
        let above = others().any(|o| (o.y - top).abs() <= 3.0);
        let below = others().any(|o| (o.y + o.height - bottom).abs() <= 3.0);
        let overlapped = others().any(|o| (o.y + o.height).min(top) - o.y.max(bottom) > 3.0);
        above && below && !overlapped
    };
    let mut at = 0;
    final_tables.retain(|t| {
        let i = at;
        at += 1;
        bounded_by_its_dividers(t) || !t.bbox.is_some_and(|bb| between_two_tables(i, &bb))
    });
    // The intersection grid is built from closed cells, so a rule-bounded
    // band whose rows are closed on only some sides never becomes a group.
    // A booktabs table whose row-groups are separated by full-width rules,
    // with hairlines between a few of its columns and a shaded last row per
    // group, yields a grid for the groups whose shaded rows and hairlines
    // close their cells — and nothing for a group's unshaded rows: they are
    // bounded above and below by rules and crossed by the hairlines, but
    // their outer cells have no side. The grid's own slice of that group is
    // its one shaded row, which the section-divider split then isolates and
    // the validity filter drops, so the group's rows fall to the prose flow
    // while the two groups beside it read as tables.
    //
    // ISO 32000-1:2008 §14.8.4.3.4 (docs/spec/pdf.md:37805) makes a row the
    // element that holds its cells, and a row-group bounded by rules is a
    // run of such rows whether or not every cell is boxed. So the rule
    // bands are read as well, with the detector the rules-only page uses,
    // and a band's table is kept where no grid table already covers it.
    if !final_tables.is_empty() {
        // Rules only: a shaded row's rectangle contributes an edge too, and
        // that edge would split a group's band at the shaded row.
        let rules: Vec<crate::elements::PathContent> = lines
            .iter()
            .filter(|p| p.is_horizontal_line(2.0))
            .cloned()
            .collect();
        let (mut h_edges, _) = extract_edges(&rules);
        if h_edges.len() >= 2 {
            snap_and_merge(&mut h_edges);
            // Grid tables with a box of positive size: a band wholly inside
            // one is covered by it (`covered` below), and where every band
            // is, none is searched.
            let grids: Vec<crate::geometry::Rect> = final_tables
                .iter()
                .filter_map(|t| t.bbox)
                .filter(|b| b.width > 0.0 && b.height > 0.0)
                .collect();
            let mut banded =
                detect_tables_from_horizontal_rules(spans, &h_edges, config, false, &grids);
            // Bands the grid already reads are dropped BEFORE adjacent
            // bands are consolidated: every rule pair of the table is a
            // band, and consolidating them first fuses the whole table into
            // one fragment that overlaps a grid table and is thrown away
            // with the group the grid missed.
            // Covered means a grid table spans most of the BAND's height:
            // the grid's one-row slice of a shaded row overlaps the band
            // it was cut from, and must not count as reading it.
            let covered = |band: &Table| {
                let Some(bb) = band.bbox else { return true };
                final_tables.iter().any(|t| {
                    t.bbox.is_some_and(|lb| {
                        let overlap = (lb.y + lb.height).min(bb.y + bb.height) - lb.y.max(bb.y);
                        overlap > 0.5 * bb.height
                            && lb.x < bb.x + bb.width
                            && bb.x < lb.x + lb.width
                    })
                })
            };
            // And a band is read only where it continues a grid table:
            // spanning most of THAT table's measure, and no more than a
            // couple of rows away. A form's field labels sit between rules
            // with no grid table beside them; a model summary's three lines
            // sit under a layers table but cover a fifth of its width. A
            // row-group of the same table runs its whole measure.
            let continues_a_grid_table = |band: &Table| {
                let Some(bb) = band.bbox else { return false };
                final_tables.iter().any(|t| {
                    t.bbox.is_some_and(|lb| {
                        let x_overlap = (lb.x + lb.width).min(bb.x + bb.width) - lb.x.max(bb.x);
                        let gap = if bb.y > lb.y + lb.height {
                            bb.y - (lb.y + lb.height)
                        } else {
                            lb.y - (bb.y + bb.height)
                        };
                        x_overlap >= 0.8 * lb.width && gap <= 24.0
                    })
                })
            };
            banded
                .retain(|b| bounded_by_its_dividers(b) && !covered(b) && continues_a_grid_table(b));
            // A table the rules bound that no grid table covers is read from
            // the text inside them: two or more column dividers of one extent
            // and two or more rules across that extent make a table whether or
            // not its frame is drawn.
            for (y0, y1, xs) in &dividers {
                let across: Vec<&Edge> = h_edges
                    .iter()
                    .filter(|e| e.coord >= y0 - 2.0 && e.coord <= y1 + 2.0)
                    .collect();
                if across.len() < 2 {
                    continue;
                }
                let x_start = across.iter().map(|e| e.start).fold(f32::INFINITY, f32::min);
                let x_end = across
                    .iter()
                    .map(|e| e.end)
                    .fold(f32::NEG_INFINITY, f32::max);
                if !xs.iter().all(|x| *x >= x_start - 2.0 && *x <= x_end + 2.0)
                    || x_end - x_start < DIVIDED_REGION_MIN_WIDTH
                {
                    continue;
                }
                let region_covered = final_tables.iter().chain(banded.iter()).any(|t| {
                    t.bbox.is_some_and(|tb| {
                        let overlap = (tb.y + tb.height).min(*y1) - tb.y.max(*y0);
                        overlap > 0.5 * (y1 - y0) && tb.x < x_end && x_start < tb.x + tb.width
                    })
                });
                if region_covered {
                    continue;
                }
                let region_spans: Vec<TextSpan> = spans
                    .iter()
                    .filter(|sp| {
                        let c = sp.bbox.center();
                        c.y >= y0 - 2.0
                            && c.y <= y1 + 2.0
                            && c.x >= x_start - 2.0
                            && c.x <= x_end + 2.0
                    })
                    .cloned()
                    .collect();
                // The rules the region holds, closed by a frame at its extent:
                // the grid of closed cells reads it like any ruled table.
                use crate::elements::PathContent;
                let mut region_lines: Vec<PathContent> = vec![
                    PathContent::line(x_start, *y1, x_end, *y1),
                    PathContent::line(x_start, *y0, x_end, *y0),
                    PathContent::line(x_start, *y0, x_start, *y1),
                    PathContent::line(x_end, *y0, x_end, *y1),
                ];
                for e in &across {
                    region_lines.push(PathContent::line(e.start, e.coord, e.end, e.coord));
                }
                for x in xs {
                    region_lines.push(PathContent::line(*x, *y0, *x, *y1));
                }
                for table in detect_tables_from_intersections(&region_spans, &region_lines, config)
                {
                    if table.rows.len() >= 3 && is_valid_table(&table) {
                        banded.push(table);
                    }
                }
            }
            let row_h = median_fragment_row_height(&banded);
            let y_tol = (row_h * 1.5).max(3.0);
            banded = consolidate_adjacent_table_fragments_with_tol(banded, 2.0, y_tol);
            banded.retain(|t| t.rows.len() >= 3);
            banded.retain(is_valid_table);
            final_tables.extend(banded);
        }
    }

    // Only allow text-based fallback if BOTH strategies permit it AND the caller
    // explicitly enabled text-only detection (config.text_fallback=true).
    // This prevents extract_text() callers (text_fallback=false) from
    // spuriously running span-column detection alongside ruling-line tables:
    // report-style PDFs with decorative horizontal rules (e.g. swimming results)
    // would otherwise have all their data detected as a text table that renders
    // the page content a second time, causing duplicate extraction.
    // Callers that want text-based table detection (to_markdown, to_html) set
    // config.text_fallback=true explicitly.
    let allow_text_fallback = config.text_fallback
        && config.horizontal_strategy != TableStrategy::Lines
        && config.vertical_strategy != TableStrategy::Lines;

    if allow_text_fallback {
        // Text-only detection (no ruling lines) infers columns from word
        // x-alignment alone — two rows of column-aligned words is the
        // signature of ordinary prose (a title + a wrapped body line), not a
        // table. Require at least three rows of evidence before promoting a
        // span cluster to a table. Each candidate is judged as read whole and
        // again as shaped ([`shaped_text_table`]): the shaping tidies a table
        // and makes none of rows these tests refuse read whole.
        let passes = |t: &Table| {
            passes_spatial_quality_gate(t) && (t.rows.len() >= 3 || two_full_rows_apart(t))
        };
        let text_candidates: Vec<Table> = text_table_candidates_sharing(spans, config, blocks)
            .into_iter()
            .filter(|t| passes(t))
            .filter_map(shaped_text_table)
            .filter(|t| passes(t))
            .collect();
        for text_table in text_candidates {
            if let Some(text_bbox) = text_table.bbox {
                let overlapping: Vec<usize> = final_tables
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| {
                        t.bbox.is_some_and(|line_bbox| {
                            line_bbox.intersects(&text_bbox)
                                || line_bbox.contains_rect(&text_bbox)
                                || text_bbox.contains_rect(&line_bbox)
                        })
                    })
                    .map(|(i, _)| i)
                    .collect();
                if overlapping.is_empty() {
                    final_tables.push(text_table);
                } else if extends_ruled_parts(&text_table, &overlapping, &final_tables) {
                    // The ruled tables are parts of this wider table — its
                    // last columns ruled, the rest not — and give way to it.
                    for i in overlapping.into_iter().rev() {
                        final_tables.remove(i);
                    }
                    final_tables.push(text_table);
                }
            }
        }
    }
    // Whatever path built them, the cells of a figure's plots are not a
    // table's — unless every cell is a box of drawn rules: a lattice is a
    // table whatever boxes stand beside it (see `cells_are_ruled_boxes_in`,
    // which tells a lattice from a strip of a chart's scale).
    final_tables.retain(|t| {
        !labels_of_boxed_regions(t, drawn)
            || cells_are_ruled_boxes_in(t, drawn_edges.get_or_init(|| RuleEdges::of(drawn)))
    });
    // Boxes that hold rows of lines side by side are cut into those rows.
    final_tables = final_tables
        .into_iter()
        .map(with_rows_of_framed_lines)
        .collect();
    let mut final_tables = without_rows_a_larger_table_reads(final_tables);
    // Top of the page first, whichever pass found the table.
    final_tables.sort_by(|a, b| {
        let top = |t: &Table| t.bbox.map_or(f32::NEG_INFINITY, |b| b.y + b.height);
        crate::utils::safe_float_cmp(top(b), top(a))
    });
    final_tables
}

#[cfg(test)]
mod index_equivalence_tests {
    /// Keys follow float order, and a negative zero takes the key of zero.
    #[test]
    fn test_an_ordered_key_follows_float_order_and_joins_the_zeros() {
        assert_eq!(super::ordered_key(-0.0), super::ordered_key(0.0));
        let xs = [-1e6f32, -2.5, -1e-6, 0.0, 1e-6, 2.5, 1e6];
        for w in xs.windows(2) {
            assert!(super::ordered_key(w[0]) < super::ordered_key(w[1]), "{w:?}");
        }
    }

    use super::*;

    /// A value from a small set of awkward ones, or a number in ±1000.
    fn value(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let r = (*state >> 33) as u32;
        match r % 23 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            4 => 1e7,
            _ => ((r >> 5) % 2000) as f32 / 1.0 - 1000.0 + ((r >> 16) % 8) as f32 * 0.75,
        }
    }

    #[test]
    fn test_edges_strictly_between_two_bounds_are_those_a_scan_accepts() {
        let mut state = 23u64;
        for _ in 0..400 {
            let n = 1 + (value(&mut state).abs() as usize % 40);
            let edges: Vec<Edge> = (0..n)
                .map(|_| Edge {
                    coord: value(&mut state),
                    start: value(&mut state),
                    end: value(&mut state),
                })
                .collect();
            let index = EdgesByCoord::new(&edges);
            for _ in 0..20 {
                let (lo, hi) = (value(&mut state), value(&mut state));
                let mut scan: Vec<usize> = (0..n)
                    .filter(|&i| edges[i].coord > lo && edges[i].coord < hi)
                    .collect();
                let mut found: Vec<usize> = index
                    .strictly_between(lo, hi)
                    .filter(|&i| edges[i].coord > lo && edges[i].coord < hi)
                    .collect();
                scan.sort_unstable();
                found.sort_unstable();
                assert_eq!(
                    found,
                    scan,
                    "({lo}, {hi}) over {:?}",
                    edges.iter().map(|e| e.coord).collect::<Vec<_>>()
                );
                // A scan's `any` and the index's agree.
                assert_eq!(found.is_empty(), scan.is_empty());
            }
        }
    }

    #[test]
    fn test_the_edges_near_a_line_and_the_first_boundary_near_it_are_those_a_scan_finds() {
        let mut state = 37u64;
        for _ in 0..400 {
            let n = 1 + (value(&mut state).abs() as usize % 40);
            let edges: Vec<Edge> = (0..n)
                .map(|_| Edge {
                    coord: value(&mut state),
                    start: 0.0,
                    end: 1.0,
                })
                .collect();
            let index = EdgesByCoord::new(&edges);
            let mut sorted: Vec<f32> = edges
                .iter()
                .map(|e| e.coord)
                .filter(|v| v.is_finite())
                .collect();
            sorted.sort_by(f32::total_cmp);
            for _ in 0..20 {
                let at = value(&mut state);
                let near: Vec<usize> = index
                    .near(at)
                    .into_iter()
                    .filter(|&i| (edges[i].coord - at).abs() <= SNAP_TOL)
                    .collect();
                let scan: Vec<usize> = (0..n)
                    .filter(|&i| (edges[i].coord - at).abs() <= SNAP_TOL)
                    .collect();
                assert_eq!(near, scan, "near {at}");
                let ascending = finite_ascending(&sorted);
                let first = first_within_tol(&sorted, sorted.len(), at, ascending);
                let scan_first = (0..sorted.len()).find(|&i| (sorted[i] - at).abs() <= SNAP_TOL);
                assert_eq!(first, scan_first, "first within tolerance of {at} in {sorted:?}");
            }
        }
    }
}

#[cfg(test)]
mod paper_coloured_fill_tests {
    use super::*;
    use crate::model::Color;

    fn filled(x: f32, y: f32, w: f32, h: f32, c: Color) -> crate::elements::PathContent {
        let mut p = crate::elements::PathContent::rect(x, y, w, h).with_fill(c);
        p.stroke_color = None;
        p
    }

    /// A box only filled in white bounds no cell; a grey one does, and so
    /// does a white one drawn over a coloured fill.
    #[test]
    fn test_a_white_fill_only_box_draws_no_edges() {
        let white = Color::new(1.0, 1.0, 1.0);
        let (h, v) = extract_edges(&[filled(72.0, 700.0, 236.0, 10.9, white)]);
        assert!(h.is_empty() && v.is_empty(), "white box: {h:?} {v:?}");
        let (h, v) = extract_edges(&[filled(
            72.0,
            700.0,
            236.0,
            10.9,
            Color::new(0.92, 0.92, 0.92),
        )]);
        assert!(!h.is_empty() || !v.is_empty(), "a grey box is a cell");
        let (h, v) = extract_edges(&[
            filled(60.0, 690.0, 260.0, 40.0, Color::new(0.2, 0.3, 0.8)),
            filled(72.0, 700.0, 236.0, 10.9, white),
        ]);
        assert!(
            h.len() + v.len() >= 6,
            "a white box over a coloured one is visible: {h:?} {v:?}"
        );
    }

    /// A coloured fill of a malformed, huge height is still found under a
    /// white box, and costs no band per point of its height.
    #[test]
    fn test_a_fill_of_huge_height_is_found_under_a_white_box() {
        let white = Color::new(1.0, 1.0, 1.0);
        let (h, v) = extract_edges(&[
            filled(60.0, -1.0e30, 260.0, 2.0e30, Color::new(0.2, 0.3, 0.8)),
            filled(72.0, 700.0, 236.0, 10.9, white),
        ]);
        assert!(h.len() + v.len() >= 2, "the white box over it is visible: {h:?} {v:?}");
    }

    /// A white box taller than a page of bands, over nothing coloured, paints
    /// nothing and bounds no cell, as a short one does.
    #[test]
    fn test_a_tall_white_box_over_nothing_draws_no_edges() {
        let white = Color::new(1.0, 1.0, 1.0);
        let (h, v) = extract_edges(&[filled(0.0, 0.0, 612.0, 20000.0, white)]);
        assert!(h.is_empty() && v.is_empty(), "{h:?} {v:?}");
    }

    /// A heat map's lightest row, 0.985 grey, its cells side by side over a
    /// row of darker cells of the same widths, is a row of cells; one such
    /// box alone paints as the white page does and bounds no cell.
    #[test]
    fn test_a_heat_maps_lightest_row_over_darker_rows_bounds_its_cells() {
        let light = Color::new(0.985, 0.985, 0.985);
        let dark = Color::new(0.925, 0.925, 0.925);
        let (h, v) = extract_edges(&[
            filled(151.6, 615.9, 63.9, 9.8, light),
            filled(215.5, 615.9, 26.1, 9.8, light),
            filled(151.6, 606.1, 63.9, 9.8, dark),
            filled(215.5, 606.1, 26.1, 9.8, dark),
        ]);
        assert!(h.len() + v.len() >= 16, "every box bounds a cell: {h:?} {v:?}");
        let (h, v) = extract_edges(&[filled(151.6, 615.9, 63.9, 9.8, light)]);
        assert!(h.is_empty() && v.is_empty(), "{h:?} {v:?}");
    }

    /// The white cells of a line-item row, side by side under the dark cells
    /// of the header row of their widths, bound their cells.
    #[test]
    fn test_white_cells_under_a_drawn_header_row_bound_their_cells() {
        let white = Color::new(1.0, 1.0, 1.0);
        let dark = Color::new(0.24, 0.24, 0.23);
        let (h, v) = extract_edges(&[
            filled(71.3, 700.0, 298.8, 24.0, dark),
            filled(370.1, 700.0, 56.7, 24.0, dark),
            filled(71.3, 660.8, 298.8, 39.2, white),
            filled(370.1, 660.8, 56.7, 39.2, white),
        ]);
        assert!(h.len() + v.len() >= 16, "{h:?} {v:?}");
    }

    /// Every white row of a line-item table bounds its cells, the rows under
    /// the first too: their columns of boxes reach the dark header row.
    #[test]
    fn test_white_rows_under_the_first_reach_the_header_through_their_column() {
        let white = Color::new(1.0, 1.0, 1.0);
        let dark = Color::new(0.24, 0.24, 0.23);
        let mut boxes = vec![
            filled(71.3, 700.0, 298.8, 24.0, dark),
            filled(370.1, 700.0, 56.7, 24.0, dark),
        ];
        for k in 1..=3 {
            let y = 700.0 - 20.0 * k as f32;
            boxes.push(filled(71.3, y, 298.8, 20.0, white));
            boxes.push(filled(370.1, y, 56.7, 20.0, white));
        }
        let (h, v) = extract_edges(&boxes);
        assert!(h.len() + v.len() >= 32, "every box bounds a cell: {h:?} {v:?}");
    }

    /// White cells under one dark header bar drawn across both their
    /// columns bound their cells: the bar heads every column it covers.
    #[test]
    fn test_white_cells_under_one_header_bar_across_their_columns_bound_their_cells() {
        let white = Color::new(1.0, 1.0, 1.0);
        let dark = Color::new(0.24, 0.24, 0.23);
        let (h, v) = extract_edges(&[
            filled(71.3, 700.0, 355.5, 24.0, dark),
            filled(71.3, 680.0, 298.8, 20.0, white),
            filled(370.1, 680.0, 56.7, 20.0, white),
            filled(71.3, 660.0, 298.8, 20.0, white),
            filled(370.1, 660.0, 56.7, 20.0, white),
        ]);
        assert!(h.len() + v.len() >= 20, "every box bounds a cell: {h:?} {v:?}");
    }

    /// Two callouts set edge to edge, bar against bar and body against
    /// body, draw a grid of two columns: from their paths alone they are a
    /// table's header row over its body row, and are read as one.
    #[test]
    fn test_two_callouts_edge_to_edge_draw_a_grid() {
        let white = Color::new(1.0, 1.0, 1.0);
        let bar = Color::new(0.2, 0.3, 0.7);
        let (h, v) = extract_edges(&[
            filled(72.0, 700.0, 200.0, 18.0, bar),
            filled(72.0, 640.0, 200.0, 60.0, white),
            filled(272.0, 700.0, 200.0, 18.0, bar),
            filled(272.0, 640.0, 200.0, 60.0, white),
        ]);
        assert!(h.len() + v.len() >= 16, "{h:?} {v:?}");
    }

    /// Two callouts side by side, each a coloured bar over a white body,
    /// are no grid: each bar stands alone in its row.
    #[test]
    fn test_two_callouts_side_by_side_bound_only_their_bars() {
        let white = Color::new(1.0, 1.0, 1.0);
        let bar = Color::new(0.2, 0.3, 0.7);
        let (h, v) = extract_edges(&[
            filled(72.0, 700.0, 200.0, 18.0, bar),
            filled(72.0, 640.0, 200.0, 60.0, white),
            filled(300.0, 700.0, 200.0, 18.0, bar),
            filled(300.0, 640.0, 200.0, 60.0, white),
        ]);
        assert_eq!(h.len() + v.len(), 8, "only the bars are boxes: {h:?} {v:?}");
    }

    /// A callout's white body under its coloured title bar, alone in its
    /// row, is no cell; nor are a paragraph's near-white shaded lines, edge
    /// to edge in one column.
    #[test]
    fn test_a_callout_body_and_near_white_line_shading_bound_no_cells() {
        let white = Color::new(1.0, 1.0, 1.0);
        let bar = Color::new(0.2, 0.3, 0.7);
        let (h, v) = extract_edges(&[
            filled(72.0, 700.0, 300.0, 18.0, bar),
            filled(72.0, 640.0, 300.0, 60.0, white),
        ]);
        assert_eq!(h.len() + v.len(), 4, "only the bar is a box: {h:?} {v:?}");
        let shade = Color::new(0.99, 0.99, 0.99);
        let lines: Vec<_> = (0..6)
            .map(|k| filled(45.4, 700.0 - 10.9 * k as f32, 251.6, 10.9, shade))
            .collect();
        let (h, v) = extract_edges(&lines);
        assert!(h.is_empty() && v.is_empty(), "{h:?} {v:?}");
    }

    /// A thin white bar is a rule though nothing coloured is passed under it:
    /// a caller may hand over the rules without the fills they are drawn on.
    #[test]
    fn test_a_thin_white_bar_is_a_rule_without_the_fill_under_it() {
        let white = Color::new(1.0, 1.0, 1.0);
        let (h, _) = extract_edges(&[filled(72.0, 700.0, 236.0, 0.8, white)]);
        assert!(!h.is_empty(), "the bar is a row rule");
    }
}

#[cfg(test)]
mod rule_reach_tests {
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
}

#[cfg(test)]
mod extent_tests {
    use super::*;

    /// A run whose centre is within the snap tolerance outside the grid is in
    /// it only when a quarter of its extent or more is inside: a line set just
    /// under the bottom rule, its em box over the rule by a point, is not.
    #[test]
    fn test_a_run_just_under_a_grid_is_outside_it() {
        let ys = [289.1, 317.9, 359.6];
        // An 8 pt line on baseline 282.24: centre 286.24, box 282.24..290.24.
        assert_eq!(grid_interval_for_extent(286.24, 282.24, 290.24, &ys, true), None);
        assert_eq!(grid_interval_for_extent(286.24, 282.24, 290.24, &ys, false), None);
        // A run straddling the rule, half of it inside, is in the first row.
        assert_eq!(grid_interval_for_extent(287.6, 284.1, 294.1, &ys, true), Some(0));
        // A run inside is in its row whatever its extent.
        assert_eq!(grid_interval_for_extent(300.0, 296.0, 304.0, &ys, true), Some(0));
    }
}

#[cfg(test)]
mod title_band_tests {
    use super::*;

    fn cell(x1: f32, y1: f32, x2: f32, y2: f32) -> IntersectionCell {
        IntersectionCell { x1, y1, x2, y2 }
    }

    fn line_of_text(x: f32, y: f32, width: f32) -> TextSpan {
        TextSpan {
            text: "Part two heading".to_string(),
            bbox: crate::geometry::Rect::new(x, y, width, 8.0),
            font_size: 8.0,
            ..Default::default()
        }
    }

    fn v(x: f32, start: f32, end: f32) -> Edge {
        Edge {
            coord: x,
            start,
            end,
        }
    }

    /// A two-column grid at y 100..140, and above it a frame-wide cell at
    /// y 140..160 holding a line of text (group 0 is the cell, group 1 the
    /// grid's four cells).
    fn page() -> (Vec<Vec<usize>>, Vec<IntersectionCell>, Vec<TextSpan>) {
        let cells = vec![
            cell(100.0, 140.0, 300.0, 160.0),
            cell(100.0, 100.0, 200.0, 120.0),
            cell(200.0, 100.0, 300.0, 120.0),
            cell(100.0, 120.0, 200.0, 140.0),
            cell(200.0, 120.0, 300.0, 140.0),
        ];
        (vec![vec![0], vec![1, 2, 3, 4]], cells, vec![line_of_text(110.0, 146.0, 120.0)])
    }

    /// The frame's sides drawn through the cell make it the grid's title row.
    #[test]
    fn test_a_frame_cell_with_drawn_sides_heads_the_grid_below() {
        let (groups, cells, spans) = page();
        let sides = [
            v(100.0, 100.0, 160.0),
            v(300.0, 100.0, 160.0),
            v(200.0, 100.0, 140.0),
        ];
        let out = with_title_bands(groups, &cells, &spans, &sides);
        assert_eq!(out.len(), 1, "{out:?}");
        assert!(out[0].contains(&0), "{out:?}");
    }

    /// The same cell with no rule down its sides is a gap between rules, and
    /// the text set in it is no row of the grid.
    #[test]
    fn test_a_gap_with_undrawn_sides_is_no_title_row() {
        let (groups, cells, spans) = page();
        let sides = [
            v(100.0, 100.0, 140.0),
            v(300.0, 100.0, 140.0),
            v(200.0, 100.0, 140.0),
        ];
        let out = with_title_bands(groups, &cells, &spans, &sides);
        assert_eq!(out.len(), 2, "{out:?}");
        assert!(!out.iter().any(|g| g.contains(&0) && g.len() > 1), "{out:?}");
    }
}
